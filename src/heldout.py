"""Held-out (test-set) tau_hat for Quan's dev-only learners, mirroring difficulty.py's fold == -1 branch.

Run from the repo root:
  python src/heldout.py --encoder minilm=runs/real/cache512 [--encoder bge_m3=runs/real/cache_bge_m3_512] \
      --reference runs/real/zoo_0d03c1b/minilm512 --out runs/heldout/tau_hat_q.parquet

Learners (Quan's code, imported unchanged from src/nuisance/; nothing there is modified):
  q_zoo_<enc>            zoo-difficulty net (zoo_difficulty.zoo_mlp) -> predicted difficulty
                         -> projection_diagnostics.difficulty_effect (benchmark + scaled difficulty, ridge on psi)
  q_psi_small_l2_30      regularized psi projection (width 8, text L2 0.05), 30 epochs
  q_psi_small_l2_early   same, epoch chosen by early stopping on one tuning fold (his rule, see below)

Held-out logic (as in difficulty.fold_predictions with k == "-1"):
  * psi target on ALL dev rows, with out-of-fold mu (MiniLM `frozen` nuisance fit on the other dev folds)
  * dev-side difficulty input = out-of-fold predictions (model fit on the other folds' zoo labels);
    test-side = model fit on all dev zoo labels. Zoo labels are used on training (dev) rows only.
  * final models are fit on all of dev and predict the test prompts; tau clipped to [-1, 1]
  * early stopping: his tuning fold is fold_names[(i + 1) % n] for outer fold i; with the test set
    as outer position -1 this is fold_names[0]. Tuning trains on the other dev folds with nested
    psi targets, picks the epoch on fold 0, then the all-dev refit is read at that epoch.

Validation: the same path with his ridge difficulty predictor (zoo_difficulty `ridge`, MiniLM) must
reproduce difficulty.py's test `predicted_difficulty` tau_hat from --reference (asserted).

Leakage: the manifest must have null Y on every test row (checked on load, LeakageError otherwise);
T/Y/pi come only from masked_for_quan.parquet via Quan's read_handoff, which keeps dev rows only.
Paired scores are never read (every input passes causal_io.guard_input).
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
import causal_io as cio  # noqa: E402
from src.nuisance.difficulty import (ZOO_MODELS, predict_projection, projection_epochs,  # noqa: E402
                                     read_difficulty, ridge)
from src.nuisance.encoding import load_cache  # noqa: E402
from src.nuisance.io import GROUP, read_handoff, read_json, read_prompts, read_table  # noqa: E402
from src.nuisance.models import Settings, fold_features, frozen  # noqa: E402
from src.nuisance.projection_diagnostics import (CHECKPOINTS, TEXT_L2, WIDTH, choose_epoch,  # noqa: E402
                                                 difficulty_effect, pseudo)
from src.nuisance.zoo_difficulty import zoo_mlp  # noqa: E402

FEATURES = {"zoo": "bench_zoo_difficulty_{enc}", "psi": "bench_psi_projection_small"}


def load_dev_test(manifest: Path, folds: Path, prompts: pd.DataFrame):
    """Dev rows (with factual Y) and test keys. Refuses a manifest that carries test Y."""
    raw = pd.read_parquet(cio.guard_input(manifest), columns=["split", "Y"])
    if raw.loc[raw["split"] == "test", "Y"].notna().any():
        raise cio.LeakageError(f"{manifest} carries test-split Y; use masked_for_quan.parquet")
    cio.guard_input(folds)
    dev, test = read_handoff(manifest, folds, prompts, "dev", "test", "binary")
    offsets = pd.Series(prompts.index, index=prompts.prompt_id)
    dev = dev.assign(row=dev.prompt_id.map(offsets).astype(int))
    test = test.assign(row=test.prompt_id.map(offsets).astype(int))
    assert "Y" not in test.columns
    return dev, test


def difficulty_scores(text, labels, difficulty, benchmarks, dev_rows, test_rows, folds, settings):
    """Out-of-fold (dev) and all-dev (test) predicted difficulty from zoo labels on training rows only."""
    out = {m: {"dev": np.full(len(dev_rows), np.nan), "test": None} for m in ("ridge", "zoo_mlp")}
    for k in sorted(set(folds)):
        valid, train = folds == k, folds != k
        x, xv = fold_features(text, benchmarks, dev_rows[train], dev_rows[valid])
        out["ridge"]["dev"][valid] = ridge(x[0], difficulty[train], settings.ridge).predict(xv[0]).clip(0, 1)
        out["zoo_mlp"]["dev"][valid] = 1 - zoo_mlp(x[0], xv[0], labels[train]).mean(axis=1)
    x, xv = fold_features(text, benchmarks, dev_rows, test_rows)
    out["ridge"]["test"] = ridge(x[0], difficulty, settings.ridge).predict(xv[0]).clip(0, 1)
    out["zoo_mlp"]["test"] = 1 - zoo_mlp(x[0], xv[0], labels).mean(axis=1)
    return out


def run_config(dev, test, base, benchmarks, settings, small, diff_scores, device):
    """All test-set effects for one (setting, seed)."""
    folds = dev.fold.to_numpy()
    names = sorted(set(folds))
    loc, tloc = dev.row.to_numpy(), test.row.to_numpy()
    a, y = dev.A.to_numpy(), dev.Y.to_numpy()
    seed = int(dev.seed.iloc[0])
    cache = {}

    def mu_excluding(excluded):                        # MiniLM nuisance fit without `excluded` folds
        excluded = tuple(sorted(excluded))
        if excluded not in cache:
            valid = np.isin(folds, excluded)
            train = ~valid
            assert set(a[train]) == {0, 1}
            x, xv = fold_features(base, benchmarks, loc[train], loc[valid])
            mu = np.full((len(dev), 2), np.nan)
            mu[valid], _ = frozen(x, xv, a[train], y[train], settings)
            cache[excluded] = mu
        return cache[excluded]

    def target(excluded=()):                           # psi on dev rows outside `excluded`, mu out-of-fold
        keep = ~np.isin(folds, excluded)
        mu = np.full((len(dev), 2), np.nan)
        for f in names:
            if f not in excluded:
                mu[folds == f] = mu_excluding((*excluded, f))[folds == f]
        return pseudo(dev.loc[keep], mu[keep])

    psi = target()
    assert np.isfinite(psi).all()
    out = {}

    # difficulty learners: benchmark one-hot + scaled difficulty, ridge on psi (fit on all dev)
    xb, xbv = fold_features(None, benchmarks, loc, tloc)
    for m, s in diff_scores.items():
        out[m] = difficulty_effect(xb, xbv, psi, s["dev"], s["test"], settings).clip(-1, 1)

    # regularized psi projection: early-stopping epoch on tuning fold names[0], then all-dev refit
    stop = names[0]
    tune_train = folds != stop
    tx, tv = fold_features(base, benchmarks, loc[tune_train], loc[folds == stop])
    epoch, curve = choose_epoch(tx, tv, target((stop,)), pseudo(dev.loc[folds == stop], mu_excluding((stop,))[folds == stop]),
                                small, seed, device, TEXT_L2)
    x, xv = fold_features(base, benchmarks, loc, tloc)
    for e, model in projection_epochs(x, psi, small, seed, device, text_l2=TEXT_L2):
        if e in (epoch, small.epochs):
            pred, _ = predict_projection(model, xv, device)
            if e == epoch:
                out["psi_small_l2_early"] = pred.clip(-1, 1)
            if e == small.epochs:
                out["psi_small_l2_30"] = pred.clip(-1, 1)
    return out, epoch, curve


def main(args) -> None:
    t0 = time.time()
    ref_run = read_json(args.reference / "run.json")
    settings = Settings(**ref_run["spec"]["settings"])
    small = replace(settings, width=WIDTH, epochs=CHECKPOINTS[-1])
    prompts = read_prompts(cio.guard_input(args.prompts))
    dev, test = load_dev_test(args.manifest, args.folds, prompts)
    base, base_meta = load_cache(args.base_cache, prompts)
    if base_meta != ref_run["spec"]["encoder"]:
        raise ValueError("MiniLM nuisance cache differs from the reference run")
    benchmarks = prompts.benchmark.to_numpy()
    configs = list(dev.groupby(GROUP))
    template = configs[0][1].reset_index(drop=True)
    for _, g in configs:
        assert g[["prompt_id", "fold"]].reset_index(drop=True).equals(template[["prompt_id", "fold"]])
    test_groups = dict(list(test.groupby(GROUP)))
    t_template = test_groups[configs[0][0]].reset_index(drop=True)
    folds = template.fold.to_numpy()
    difficulty = read_difficulty(cio.guard_input(args.zoo_labels), template.prompt_id)
    labels = read_table(args.zoo_labels, ["prompt_id", *ZOO_MODELS]).set_index("prompt_id").loc[template.prompt_id].to_numpy(float)

    scores = {}
    for spec in args.encoder:
        tag, path = spec.split("=", 1)
        text, meta = load_cache(Path(path), prompts)
        if meta["spec"]["max_tokens"] != 512:
            raise ValueError(f"{tag}: expected a 512-token cache")
        scores[tag] = difficulty_scores(text, labels, difficulty, benchmarks, template.row.to_numpy(),
                                        t_template.row.to_numpy(), folds, settings)
        print(f"difficulty scores ready: {tag} ({time.time() - t0:.0f}s)", flush=True)

    rows, epochs = [], []
    for key, g in configs:
        g = g.reset_index(drop=True)
        tg = test_groups[key].reset_index(drop=True)
        assert tg.prompt_id.equals(t_template.prompt_id)
        diff_inputs = {f"{m}_{tag}": s[m] for tag, s in scores.items() for m in ("ridge", "zoo_mlp")}
        eff, epoch, curve = run_config(g, tg, base, benchmarks, settings, small, diff_inputs, args.device)
        setting, seed = key[0], int(key[1])
        epochs.append(dict(setting=setting, seed=seed, tuning_fold=sorted(set(folds))[0], selected_epoch=epoch,
                           curve=";".join(f"{e}:{m:.5f}" for e, m in curve)))
        base_keys = tg[["prompt_id"]].assign(setting=setting, seed=seed, estimator="dr")
        for name, tau in eff.items():
            if name == "ridge_minilm":                 # == difficulty.py predicted_difficulty (validation only)
                method, feat = "q_check_ridge_minilm", "bench_predicted_difficulty_minilm"
            elif name.startswith("ridge_"):
                enc = name.split("_", 1)[1]
                method, feat = f"q_ridge_{enc}", f"bench_predicted_difficulty_{enc}"
            elif name.startswith("zoo_mlp_"):
                enc = name.split("_", 2)[2]
                method, feat = f"q_zoo_{enc}", FEATURES["zoo"].format(enc=enc)
            else:
                method, feat = f"q_{name}", FEATURES["psi"]
            rows.append(base_keys.assign(method=method, features=feat, tau_hat=tau))
        print(f"{setting} seed {seed}: early-stop epoch {epoch} ({time.time() - t0:.0f}s)", flush=True)

    tau = pd.concat(rows, ignore_index=True)[cio.TAU_COLS]
    # validation against difficulty.py's own held-out predicted_difficulty
    if "minilm" in scores:
        ref = pd.read_parquet(args.reference / "tau_hat.parquet")
        ref = ref[ref.method == "predicted_difficulty"].set_index(["setting", "seed", "prompt_id"]).tau_hat
        mine = tau[tau.method == "q_check_ridge_minilm"].set_index(["setting", "seed", "prompt_id"]).tau_hat
        np.testing.assert_allclose(mine.loc[ref.index].to_numpy(), ref.to_numpy(), atol=1e-6, rtol=0)
        print(f"validation: q_check_ridge_minilm reproduces difficulty.py predicted_difficulty on test "
              f"(max |diff| {np.abs(mine.loc[ref.index].to_numpy() - ref.to_numpy()).max():.2e})")
    tau = tau[~tau.method.str.startswith("q_check_")]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tau.to_parquet(args.out, index=False)
    pd.DataFrame(epochs).to_csv(cio.RESULTS / "heldout_psi_epochs.csv", index=False)
    print(f"wrote {args.out} ({len(tau):,} rows; methods {sorted(tau.method.unique())}) and "
          f"results/heldout_psi_epochs.csv in {time.time() - t0:.0f}s")


def cli():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prompts", type=Path, default=cio.DATA / "prompts_for_rep.parquet")
    ap.add_argument("--folds", type=Path, default=cio.DATA / "folds.csv")
    ap.add_argument("--manifest", type=Path, default=cio.DATA / "masked_for_quan.parquet")
    ap.add_argument("--zoo-labels", type=Path, default=cio.DATA / "zoo_labels_dev.parquet")
    ap.add_argument("--base-cache", type=Path, default=ROOT / "runs/real/cache512",
                    help="MiniLM-512 cache for the Claude nuisance (as in Quan's runs)")
    ap.add_argument("--encoder", action="append", default=[], help="tag=cache_dir for difficulty encoders")
    ap.add_argument("--reference", type=Path, required=True, help="difficulty.py output dir (settings, validation)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cpu")
    return ap.parse_args()


if __name__ == "__main__":
    a = cli()
    if not a.encoder:
        a.encoder = [f"minilm={a.base_cache}"]
    main(a)
