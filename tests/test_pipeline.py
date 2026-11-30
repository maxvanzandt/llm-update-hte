"""Regression tests for the nuisance/evaluator boundary and the zero-penalty comparison."""
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd
import torch

from src.nuisance.encoding import load_cache
from src.nuisance.experiment import fit_fold
from src.nuisance.io import GROUP, KEY, PREDICTION, read_development, read_handoff, read_prompts
from src.nuisance.models import Settings, arm_batches, mmd_squared


class PipelineTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.root = Path(cls.tmp.name) / "synthetic"
        subprocess.run(["bash", "scripts/smoke.sh", str(cls.root)], check=True)
        cls.prompt_path = cls.root / "input/prompts.csv"
        cls.manifest_path = cls.root / "input/manifest.csv"
        cls.prompts = read_prompts(cls.prompt_path)
        cls.bench = cls.prompts.benchmark.to_numpy()
        cls.matrix, cls.meta = load_cache(cls.root / "cache", cls.prompts)
        cls.dev = read_development(cls.manifest_path, cls.prompts, "dev", "test", "binary")
        cls.dev["row"] = cls.dev.prompt_id.map(pd.Series(cls.prompts.index, index=cls.prompts.prompt_id))
        group = next(iter(cls.dev.groupby(GROUP)))[1]
        cls.train = group[group.fold != "0"]
        cls.valid = group[group.fold == "0"]
        torch.set_num_threads(1)

    def csv(self, path):
        return pd.read_csv(self.root / path, dtype={col: str for col in [*KEY, "fold"]})

    def test_exports_against_factual_manifest(self):
        full = self.csv("full/predictions.csv")
        self.assertEqual(full.columns.tolist(), PREDICTION)
        self.assertEqual(len(full), 864)
        diag = self.csv("full/fold_diagnostics.csv").set_index([*GROUP, "fold", "method"])
        self.assertEqual(len(diag), 36)
        self.assertTrue(diag.id_overlap.eq(0).all())
        for method in ("frozen", "projection", "cfr"):
            p = full[full.method == method].merge(self.dev, on=[*KEY, "fold"], how="outer",
                                                  validate="one_to_one", indicator=True)
            self.assertTrue(p._merge.eq("both").all())
            for (scheme, seed, fold), rows in p.groupby([*GROUP, "fold"]):
                stats = diag.loc[(scheme, seed, fold, method)]
                for arm in (0, 1):
                    subset = rows[rows.A == arm]
                    train = self.dev.query("assignment_scheme == @scheme and seed == @seed and fold != @fold and A == @arm")
                    self.assertEqual(len(train), stats[f"n_train_v{arm+1}"])
                    self.assertEqual(len(subset), stats[f"n_valid_v{arm+1}"])
                    prob = subset[f"mu_v{arm+1}"]
                    self.assertTrue(prob.between(0, 1).all())
                    likelihood = np.where(subset.Y == 1, prob, 1-prob)
                    self.assertAlmostEqual(-np.log(likelihood).mean(), stats[f"valid_logloss_v{arm+1}"])
                if method != "frozen":
                    self.assertGreaterEqual(stats.train_mmd2, 0)
                    self.assertAlmostEqual(stats.train_weighted_mmd2, stats.train_mmd2 * stats.mmd_weight)
        first = self.csv("first_baseline/predictions.csv")
        pd.testing.assert_frame_equal(first, full.iloc[:len(first)].reset_index(drop=True))
        self.assertEqual(json.loads((self.root / "full/run.json").read_text())["spec"]["data_kind"], "synthetic")

    def test_encoder_cache_and_truncation(self):
        text = self.prompts.prompt_text
        self.assertEqual(self.meta["unique_texts"], text.nunique())
        expected = text.str.split().str.len().gt(10).groupby(self.prompts.benchmark).sum().to_dict()
        self.assertEqual(expected, self.meta["truncated_by_benchmark"])
        np.testing.assert_array_equal(self.matrix[2], self.matrix[83])
        stamp = (self.root / "cache/embeddings.npy").stat().st_mtime_ns
        subprocess.run([sys.executable, "-m", "nuisance", "encode", "--prompts", str(self.prompt_path),
                        "--cache", str(self.root / "cache"), "--encoder", "synthetic-hash", "--max-tokens", "10"], check=True)
        self.assertEqual(stamp, (self.root / "cache/embeddings.npy").stat().st_mtime_ns)
        with self.assertRaisesRegex(ValueError, "Prompt table"):
            load_cache(self.root / "cache", self.prompts.assign(prompt_text="changed"))

    def test_excluded_outcomes_cannot_change_predictions(self):
        settings = Settings(epochs=2, batch_size=8)
        for method in ["frozen", "projection", "cfr"]:
            def predict(valid):
                return fit_fold(self.train, valid, self.matrix, self.bench, method, settings, "cpu")[0]
            pd.testing.assert_frame_equal(predict(self.valid), predict(self.valid.assign(Y=1-self.valid.Y)),
                                          check_exact=True)

    def test_zero_weight_is_identical(self):
        settings = Settings(mmd_weight=0, epochs=3, batch_size=8)
        def predict(method):
            result, _ = fit_fold(self.train, self.valid, self.matrix, self.bench, method, settings, "cpu")
            return result[["mu_v1", "mu_v2"]]
        pd.testing.assert_frame_equal(predict("projection"), predict("cfr"), check_exact=True)

    def test_mmd_and_batch_membership(self):
        z = torch.tensor([[1., 2.], [3., 4.], [6., 7.]])
        self.assertEqual(mmd_squared(z, torch.tensor([0, 0, 1])).item(), 32)
        arms = np.array([0]*20 + [1]*3)
        batches = list(arm_batches(arms, 4, np.random.default_rng(1)))
        self.assertEqual(sorted(np.concatenate(batches)), list(range(len(arms))))
        self.assertTrue(all(set(arms[b]) == {0, 1} for b in batches))

    def test_invalid_manifests_fail_before_fitting(self):
        raw = pd.read_csv(self.manifest_path, dtype=str, keep_default_na=False)
        path = self.root / "invalid.csv"
        def reject(frame, message):
            frame.to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, message):
                read_development(path, self.prompts, "dev", "test", "binary")
        reject(pd.concat([raw, raw.iloc[:1]]), "Duplicate key")
        for key, value, message in [("prompt_id", "unknown", "absent"), ("A", "2", "A must"),
                                    ("e", "1", "propensity"), ("Y", "0.5", "score"),
                                    ("split", "deev", "split"), ("fold", "", "missing")]:
            changed = raw.copy()
            changed.loc[0, key] = value
            reject(changed, message)
        reject(raw.assign(A=np.where(raw.fold == "0", "1", "0")), "Missing treatment arm")
        with self.assertRaisesRegex(ValueError, "overlap"):
            fit_fold(self.valid, self.valid, self.matrix, self.bench, "frozen", Settings(), "cpu")
        duplicate = pd.concat([self.prompts, self.prompts.iloc[:1]])
        duplicate.to_csv(path, index=False)
        with self.assertRaisesRegex(ValueError, "Duplicate key"):
            read_prompts(path)

    def test_single_class_arm_and_unseen_benchmark(self):
        train = self.train.copy()
        train.loc[train.A == 0, "Y"] = 1
        benchmarks = self.bench.copy()
        benchmarks[self.valid.row] = "unseen"
        valid = self.valid.assign(A=0)
        pred, diag = fit_fold(train, valid, self.matrix, benchmarks, "frozen", Settings(), "cpu")
        self.assertTrue(np.isfinite(pred[["mu_v1", "mu_v2"]]).all().all())
        self.assertEqual(diag["n_valid_v2"], 0)
        self.assertIsNone(diag["valid_logloss_v2"])


class ParquetHandoffTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        work = TemporaryDirectory()
        cls.addClassCleanup(work.cleanup)
        cls.root = Path(work.name) / "synthetic-handoff"
        subprocess.run(["bash", "scripts/smoke.sh", str(cls.root), "handoff"], check=True)
        cls.inputs = cls.root / "input"
        cls.prompts = read_prompts(cls.inputs / "prompts_for_rep.parquet")
        cls.folds = cls.inputs / "folds.csv"
        cls.masked = cls.inputs / "masked.parquet"

    def test_native_exports(self):
        embeddings = pd.read_parquet(self.root / "emb_synthetic_hash.parquet")
        matrix, _ = load_cache(self.root / "cache", self.prompts)
        self.assertEqual(embeddings.columns.tolist(), ["prompt_id", *[f"emb_{i}" for i in range(64)]])
        self.assertEqual(embeddings.prompt_id.tolist(), self.prompts.prompt_id.tolist())
        np.testing.assert_array_equal(embeddings.iloc[:, 1:].to_numpy(), matrix)
        self.assertIn("SYN-extra", embeddings.prompt_id.tolist())
        full = pd.read_parquet(self.root / "full/predictions.parquet")
        self.assertEqual(full.columns.tolist(), ["prompt_id", "fold", "seed", "setting", "method", "mu_v1", "mu_v2"])
        self.assertEqual(full.fold.dtype.kind, "i")
        self.assertEqual(full.seed.dtype.kind, "i")
        self.assertEqual(len(full), 1008)
        self.assertFalse(full.duplicated(["prompt_id", "fold", "seed", "setting", "method"]).any())
        fold_map = pd.read_csv(self.folds)
        p = full.merge(fold_map, on=["prompt_id", "fold"], validate="many_to_one")
        self.assertEqual(len(p), len(full))
        self.assertEqual(p.groupby(["method", "seed", "setting", "split"]).size().unique().tolist(), [72, 12])
        self.assertTrue(full[["mu_v1", "mu_v2"]].apply(lambda col: col.between(0, 1)).all().all())
        diagnostics = pd.read_csv(self.root / "full/fold_diagnostics.csv")
        test = diagnostics[diagnostics.prediction_split == "test"]
        self.assertEqual(len(test), 12)
        self.assertTrue((test.n_train_v1 + test.n_train_v2).eq(72).all())
        self.assertTrue(test[["valid_logloss_v1", "valid_logloss_v2"]].isna().all().all())

    def test_fixed_folds_and_heldout_outcomes(self):
        def load(path):
            return read_handoff(path, self.folds, self.prompts, "dev", "test", "binary")

        dev_only, test_only = load(self.masked)
        raw = pd.read_parquet(self.masked)
        path = self.root / "alternate.parquet"
        heldout = test_only.rename(columns={"assignment_scheme": "setting"}).astype({"fold": int, "seed": int})
        pd.concat([raw, heldout.assign(T=999, Y=999, pi=999)]).to_parquet(path)
        dev, test = load(path)
        pd.testing.assert_frame_equal(dev, dev_only)
        pd.testing.assert_frame_equal(test, test_only)
        raw.assign(fold=99).to_parquet(path)
        with self.assertRaisesRegex(ValueError, "authoritative"):
            load(path)
        raw.iloc[1:].to_parquet(path)
        with self.assertRaisesRegex(ValueError, "missing development rows"):
            load(path)
        paired = self.prompts.rename(columns={"prompt_text": "prompt"}).assign(y_v1=0, y_v2=1)
        paired.to_parquet(path)
        with self.assertRaisesRegex(ValueError, "paired-outcome file"):
            read_prompts(path)


if __name__ == "__main__":
    unittest.main()
