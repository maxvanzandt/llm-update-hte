"""Fit complete nuisance models on the complements of fixed development folds."""
from dataclasses import asdict
import hashlib
from importlib.metadata import version
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd

from .encoding import load_cache
from .io import (GROUP, KEY, PREDICTION, checksums, publish, read_development, read_handoff, read_json, read_prompts,
                 table_hash, unique, verify_checksums, write_json)
from .models import Settings, fold_features, frozen, projected

METHODS = ["frozen", "projection", "cfr"]
BENCHMARK_ONLY = "benchmark_only"


def verify_predictions(frame, dev, methods):
    key = [*KEY, "fold", "method"]
    expected = dev[[*KEY, "fold"]].merge(pd.DataFrame({"method": methods}), how="cross")
    unique(frame, key)
    complete = expected.merge(frame[key], on=key, how="outer", indicator=True, validate="one_to_one")
    if not complete._merge.eq("both").all():
        raise ValueError("Out-of-fold coverage differs from manifest")
    probs = frame[["mu_v1", "mu_v2"]].to_numpy()
    if not np.isfinite(probs).all() or (probs < 0).any() or (probs > 1).any():
        raise ValueError("Invalid outcome predictions")


def fit_fold(train, valid, matrix, benchmarks, method, settings, device, *, heldout=False):
    if set(train.prompt_id) & set(valid.prompt_id):
        raise ValueError("Training and prediction prompt IDs overlap")
    text = None if method == BENCHMARK_ONLY else matrix
    train_x, valid_x = fold_features(text, benchmarks, train.row.to_numpy(), valid.row.to_numpy())
    a, y = train.A.to_numpy(), train.Y.to_numpy(dtype=float)
    identity = valid.iloc[0][[*GROUP, "fold"]].to_dict()
    seed = int.from_bytes(hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).digest()[:4], "big")
    if method in ("frozen", BENCHMARK_ONLY):
        pred, extra = frozen(train_x, valid_x, a, y, settings)
    else:
        weight = settings.mmd_weight if method == "cfr" else 0.0
        pred, extra = projected(train_x, valid_x, a, y, settings, seed, device, weight)

    result = valid[[*KEY, "fold"]].assign(method=method, mu_v1=pred[:, 0], mu_v2=pred[:, 1])
    record = dict(**identity, method=method, fit_seed=seed, id_overlap=0,
                  prediction_split="test" if heldout else "dev", n_predicted=len(valid), **extra)
    for arm in (0, 1):
        record[f"n_train_v{arm+1}"] = int((a == arm).sum())
        if heldout:
            continue
        mask = valid.A.to_numpy() == arm
        actual = valid.Y.to_numpy()[mask]
        p = np.clip(pred[mask, arm].astype(float), 1e-15, 1 - 1e-15)
        record[f"n_valid_v{arm+1}"] = len(p)
        record[f"valid_logloss_v{arm+1}"] = -np.mean(actual * np.log(p) + (1-actual) * np.log1p(-p)) if len(p) else None
    return result, record


def fit(args):
    settings = Settings(**(read_json(args.config) if args.config else {}))
    settings.validate()
    prompts = read_prompts(args.prompts)
    if args.folds:
        dev, test = read_handoff(args.manifest, args.folds, prompts, args.dev_label, args.heldout_label, args.outcome)
    else:
        dev = read_development(args.manifest, prompts, args.dev_label, args.heldout_label, args.outcome)
    if args.first_config:
        first = dev[GROUP].iloc[0]
        dev = dev.loc[dev[GROUP].eq(first).all(axis=1)].copy()
    if args.scheme is not None:
        dev = dev.loc[dev.assignment_scheme.eq(args.scheme)].copy()
    if args.seed is not None:
        dev = dev.loc[dev.seed.eq(args.seed)].copy()
    if dev.empty:
        raise ValueError("No development rows for selected scheme and seed")
    eligible = dev[[*KEY, "fold"]]
    if args.predict_test:
        test = test.merge(dev[GROUP].drop_duplicates(), on=GROUP, validate="many_to_one")
        if test.empty:
            raise ValueError("--predict-test requires held-out IDs in the fold map")
        eligible = pd.concat([eligible, test[eligible.columns]], ignore_index=True)
    methods = args.methods
    if len(set(methods)) != len(methods):
        raise ValueError("Duplicate method requested")
    matrix, encoder = (None, None)
    if set(methods) & set(METHODS):
        matrix, encoder = load_cache(args.cache, prompts)
        if encoder["spec"]["synthetic_encoder"] and args.data_kind != "synthetic":
            raise ValueError("Synthetic smoke encoder requires --data-kind synthetic")
    versions = {p: version(p) for p in ("numpy", "scipy", "pandas", "torch", "scikit-learn")}
    package = Path(__file__).parent
    spec = dict(data_kind=args.data_kind, outcome=args.outcome, settings=asdict(settings),
                settings_candidates_per_method=1, tuning="fixed in advance; no early stopping",
                dev_label=args.dev_label, heldout_label=args.heldout_label, methods=methods,
                handoff_format=bool(args.folds),
                test_keys_sha256=table_hash(test[[*KEY, "fold"]]) if args.predict_test else None,
                configs=dev[GROUP].drop_duplicates().to_dict("records"),
                devices={m: "cpu" if m in ("frozen", BENCHMARK_ONLY) else args.device for m in methods},
                development_sha256=table_hash(dev), encoder=encoder, versions=versions,
                python=platform.python_version(), code_sha256=checksums(package, sorted(p.name for p in package.glob("*.py"))))
    if args.out.exists():
        previous = read_json(args.out / "run.json")
        if previous["spec"] != spec:
            raise ValueError(f"{args.out} contains a different run. Use a fresh output directory")
        verify_checksums(args.out, previous["files"])
        print(f"Reused verified export {args.out}")
        return

    offsets = pd.Series(prompts.index, index=prompts.prompt_id)
    dev["row"] = dev.prompt_id.map(offsets)
    if args.predict_test:
        test["row"] = test.prompt_id.map(offsets)
        test_groups = dict(list(test.groupby(GROUP)))
    benchmarks = prompts.benchmark.to_numpy()
    predictions, diagnostics = [], []
    for method in methods:
        for config, group in dev.groupby(GROUP):
            for fold, valid in group.groupby("fold"):
                train = group.loc[group.fold.ne(fold)]
                result, record = fit_fold(train, valid, matrix, benchmarks, method, settings, args.device)
                predictions.append(result)
                diagnostics.append(record)
            if args.predict_test:
                result, record = fit_fold(group, test_groups[config], matrix, benchmarks, method,
                                          settings, args.device, heldout=True)
                predictions.append(result)
                diagnostics.append(record)

    frame = pd.concat(predictions, ignore_index=True)[PREDICTION]
    verify_predictions(frame, eligible, methods)

    def write(stage):
        frame.to_csv(stage / "predictions.csv", index=False)
        files = ["predictions.csv", "fold_diagnostics.csv"]
        if args.folds:
            handoff = frame.rename(columns={"assignment_scheme": "setting"})
            handoff = handoff[["prompt_id", "fold", "seed", "setting", "method", "mu_v1", "mu_v2"]]
            handoff = handoff.astype({"fold": "int64", "seed": "int64"})
            handoff.to_parquet(stage / "predictions.parquet", index=False)
            files.append("predictions.parquet")
        pd.DataFrame(diagnostics).to_csv(stage / "fold_diagnostics.csv", index=False)
        write_json(stage / "run.json", dict(spec=spec, prediction_rows=len(frame), fitted_folds=len(diagnostics),
                   oof_prediction_rows=len(dev) * len(methods),
                   test_prediction_rows=(len(eligible) - len(dev)) * len(methods),
                   files=checksums(stage, files)))

    publish(args.out, write)
    print(f"Exported {len(frame)} prediction pairs from {len(diagnostics)} fits to {args.out}")
