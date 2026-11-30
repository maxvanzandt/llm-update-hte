"""Prepare factual assignments, fit a common DR learner, and evaluate held-out predictions."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from .nuisance.encoding import load_cache
from .nuisance.experiment import BENCHMARK_ONLY, METHODS, verify_predictions
from .nuisance.io import (FOLDS, GROUP, KEY, MASKED, PREDICTION, checksums, nonempty,
                          publish, read_handoff, read_json, read_prompts, read_table, sha256,
                          unique, verify_checksums, write_json)
from .nuisance.models import fold_features

PAIRED = ["prompt_id", "split", "fold", "y_v1", "y_v2"]
TEST_KEYS = ["prompt_id", "fold", "setting", "seed", "method"]
BASELINES = ["ipw_ridge", "ipw_constant"]


def fold_map(path):
    folds = read_table(path, FOLDS)
    nonempty(folds, FOLDS)
    unique(folds, ["prompt_id"])
    dev = folds.split.eq("dev")
    test = folds.split.eq("test")
    if (not (dev | test).all() or not dev.any() or not test.any()
            or not folds.loc[dev, "fold"].str.fullmatch(r"0|[1-9][0-9]*").all()
            or not folds.loc[test, "fold"].eq("-1").all()):
        raise ValueError("Expected nonnegative development folds and held-out fold -1")
    return folds.astype({"fold": "int64"})


def paired_scores(path, folds, *, test_only=False):
    # This reader is used only by the upstream masker and the downstream evaluator.
    options = {"filters": [("split", "==", "test")]} if test_only else {}
    rows = pd.read_parquet(path, columns=PAIRED, **options)
    rows["prompt_id"] = rows.prompt_id.astype("string").fillna("")
    unique(rows, ["prompt_id"])
    paired = rows.merge(folds, on=FOLDS, how="outer", indicator=True, validate="one_to_one")
    if not paired._merge.eq("both").all():
        raise ValueError("Paired outcomes do not match the fixed IDs, splits, and folds")
    if not paired[["y_v1", "y_v2"]].isin([0, 1]).all().all():
        raise ValueError("Paired scores must both be binary")
    return paired[PAIRED].sort_values("prompt_id").reset_index(drop=True)


def snapshot_spec(data_kind, **inputs):
    return {"data_kind": data_kind, "code_sha256": sha256(Path(__file__)), **inputs}


def existing(out, spec):
    if not out.exists():
        return False
    run = read_json(out / "run.json")
    if run["spec"] != spec:
        raise ValueError(f"Existing snapshot differs from this run: {out}. Choose a fresh output directory.")
    verify_checksums(out, run["files"])
    print(f"Reused verified snapshot {out}")
    return True


def save_snapshot(out, spec, tables):
    def write(stage):
        for name, table in tables.items():
            if name.endswith(".parquet"):
                table.to_parquet(stage / name, index=False)
            else:
                table.to_csv(stage / name, index=False)
        write_json(stage / "run.json", {"spec": spec, "files": checksums(stage, tables),
                                       "rows": {name: len(table) for name, table in tables.items()}})

    publish(out, write)
    print(f"Published {out}: " + ", ".join(f"{name} ({len(table):,} rows)" for name, table in tables.items()))


def mask(args):
    if len(set(args.seeds)) != len(args.seeds) or min(args.seeds) < 0:
        raise ValueError("Masking seeds must be unique nonnegative integers")
    spec = snapshot_spec(args.data_kind, prompts=sha256(args.prompts), folds=sha256(args.folds),
                         paired=sha256(args.paired), seeds=args.seeds, benchmark_bounds=[0.2, 0.8])
    if existing(args.out, spec):
        return
    prompts = read_prompts(args.prompts)
    folds = fold_map(args.folds)
    paired = paired_scores(args.paired, folds)
    eligible = paired.merge(prompts[["prompt_id", "benchmark"]], on="prompt_id", how="left", validate="one_to_one")
    if eligible.benchmark.isna().any():
        raise ValueError("Eligible prompt IDs are absent from the prompt table")
    benchmarks = sorted(eligible.benchmark.unique())
    if len(benchmarks) < 2:
        raise ValueError("Benchmark-dependent assignment requires at least two benchmarks")
    rates = dict(zip(benchmarks, np.linspace(0.2, 0.8, len(benchmarks))))
    scheme_rates = {"uniform": np.full(len(eligible), 0.5),
                    "benchmark_dependent": eligible.benchmark.map(rates).to_numpy(dtype=float)}
    draws = []
    for i, (setting, pi) in enumerate(scheme_rates.items()):
        for seed in args.seeds:
            rng = np.random.default_rng([seed, i])
            t = (rng.random(len(eligible)) < pi).astype("int8")
            y = np.where(t == 1, eligible.y_v2, eligible.y_v1).astype("int8")
            draws.append(eligible[["prompt_id", "split", "fold", "benchmark"]].assign(setting=setting, seed=seed, T=t, Y=y, pi=pi))
    all_rows = pd.concat(draws, ignore_index=True)
    overlap = all_rows.groupby(["setting", "seed", "split", "benchmark"]).agg(
        n=("T", "size"), assigned_v2=("T", "sum"), pi=("pi", "first")
    ).reset_index()
    overlap["assigned_v1"] = overlap.n - overlap.assigned_v2
    save_snapshot(args.out, spec, {"masked.parquet": all_rows[MASKED], "assignment_counts.csv": overlap})


def aipw_score(a, y, e, m0, m1):
    return m1 - m0 + a * (y - m1) / e - (1 - a) * (y - m0) / (1 - e)


def fit_cate(args):
    if not np.isfinite(args.ridge) or args.ridge <= 0:
        raise ValueError("--ridge must be finite and positive")
    cache_metadata = args.cache / "encoder.json"
    spec = snapshot_spec(args.data_kind, prompts=sha256(args.prompts), folds=sha256(args.folds),
                         masked=sha256(args.masked), nuisance=sha256(args.nuisance),
                         encoder_metadata=sha256(cache_metadata), ridge=args.ridge)
    if existing(args.out, spec):
        return
    prompts = read_prompts(args.prompts)
    matrix, encoder = load_cache(args.cache, prompts)
    if encoder["spec"]["synthetic_encoder"] and args.data_kind != "synthetic":
        raise ValueError("Synthetic encoder requires --data-kind synthetic")
    dev, test = read_handoff(args.masked, args.folds, prompts, "dev", "test", "binary")
    columns = [*TEST_KEYS, "mu_v1", "mu_v2"]
    nuisance = read_table(args.nuisance, columns).rename(columns={"setting": "assignment_scheme"})
    nonempty(nuisance, [*KEY, "fold", "method"])
    nuisance = nuisance.astype({"mu_v1": "float64", "mu_v2": "float64"})
    methods = sorted(nuisance.method.unique())
    if not set(methods).issubset([BENCHMARK_ONLY, *METHODS]):
        raise ValueError(f"Unexpected nuisance methods: {methods}")
    has_test = nuisance.fold.eq("-1").any()
    eligible = pd.concat([dev[[*KEY, "fold"]], test[[*KEY, "fold"]]]) if has_test else dev
    verify_predictions(nuisance, eligible, methods)
    nuisance_dev = nuisance.loc[nuisance.fold.ne("-1")]
    joined = nuisance_dev[PREDICTION].merge(dev, on=[*KEY, "fold"], validate="many_to_one")
    index = pd.Series(prompts.index, index=prompts.prompt_id)
    benchmarks = prompts.benchmark.to_numpy()
    test_groups = dict(list(test.groupby(GROUP)))
    output, diagnostics = [], []
    for config, train in dev.groupby(GROUP):
        target = test_groups.get(config)
        if target is None or set(train.prompt_id) & set(target.prompt_id):
            raise ValueError(f"No disjoint held-out prompts for {config}")
        train_idx = train.prompt_id.map(index).to_numpy(dtype=int)
        test_idx = target.prompt_id.map(index).to_numpy(dtype=int)
        x, xt = (np.column_stack(parts) for parts in fold_features(matrix, benchmarks, train_idx, test_idx))
        a, y, e = (train[col].to_numpy() for col in ("A", "Y", "e"))
        ipw = aipw_score(a, y, e, 0, 0)
        by_method = joined.loc[joined.assignment_scheme.eq(config[0]) & joined.seed.eq(config[1])]
        scores = {}
        for method, rows in by_method.groupby("method"):
            rows = rows.set_index("prompt_id").loc[train.prompt_id]
            scores[method] = aipw_score(a, y, e, rows.mu_v1.to_numpy(), rows.mu_v2.to_numpy())
        scores.update({base: ipw for base in BASELINES})
        for method, score in scores.items():
            if method == "ipw_constant":
                tau = np.full(len(xt), score.mean())
            else:
                tau = Ridge(alpha=len(x) * args.ridge).fit(x, score).predict(xt)
            if not np.isfinite(tau).all():
                raise ValueError(f"Nonfinite CATE predictions for {config} and {method}")
            output.append(target.assign(method=method, tau_hat=np.clip(tau, -1, 1)))
            diagnostics.append(dict(setting=config[0], seed=int(config[1]), method=method, n_dev=len(x),
                                    n_test=len(xt), pseudo_outcome_mean=score.mean(), pseudo_outcome_sd=score.std()))
    frame = pd.concat(output, ignore_index=True).rename(columns={"assignment_scheme": "setting"})
    frame = frame[[*TEST_KEYS, "tau_hat"]].astype({"fold": "int64", "seed": "int64"})
    unique(frame, TEST_KEYS)
    save_snapshot(args.out, spec, {"heldout_predictions.parquet": frame, "cate_diagnostics.csv": pd.DataFrame(diagnostics)})


def summarize(rows):
    err = rows.tau_hat - rows.delta
    if rows.tau_hat.nunique() > 1 and rows.delta.nunique() > 1:
        correlation = rows.tau_hat.corr(rows.delta)
    else:
        correlation = np.nan
    # Include all ties at the rank cutoff to avoid arbitrary prompt-ID selection.
    rank = int(np.ceil(0.2 * len(rows)))
    threshold = rows.tau_hat.nsmallest(rank).iloc[-1]
    low = rows.loc[rows.tau_hat.le(threshold)]
    return dict(n=len(rows), rmse=np.sqrt(np.mean(err**2)), mae=err.abs().mean(), correlation=correlation,
                mean_predicted_effect=rows.tau_hat.mean(), mean_observed_difference=rows.delta.mean(),
                observed_regression_rate=rows.delta.lt(0).mean(), low_prediction_n=len(low),
                low_prediction_mean_difference=low.delta.mean(), low_prediction_regression_rate=low.delta.lt(0).mean())


def evaluate(args):
    spec = snapshot_spec(args.data_kind, predictions=sha256(args.predictions), folds=sha256(args.folds),
                         prompts=sha256(args.prompts), paired=sha256(args.paired))
    if existing(args.out, spec):
        return
    fold_rows = fold_map(args.folds)
    test = fold_rows.loc[fold_rows.split.eq("test")]
    scores = paired_scores(args.paired, test, test_only=True)
    prompts = read_prompts(args.prompts)
    pred = read_table(args.predictions, [*TEST_KEYS, "tau_hat"])
    nonempty(pred, [*TEST_KEYS, "tau_hat"])
    unique(pred, TEST_KEYS)
    pred = pred.astype({"fold": "int64", "seed": "int64", "tau_hat": "float64"})
    if not pred.tau_hat.between(-1, 1).all() or not pred.fold.eq(-1).all():
        raise ValueError("Expected bounded CATE predictions for test fold -1 only")
    pairs = pred.merge(scores, on=["prompt_id", "fold"], how="left", validate="many_to_one")
    groups = ["setting", "seed", "method"]
    if pairs.y_v1.isna().any() or not pairs.groupby(groups).size().eq(len(test)).all():
        raise ValueError("Every estimator/configuration must cover exactly the held-out prompt IDs")
    pairs = pairs.merge(prompts[["prompt_id", "benchmark"]], on="prompt_id", how="left", validate="many_to_one")
    if pairs.benchmark.isna().any():
        raise ValueError("Held-out prompt IDs are absent from the prompt table")
    pairs["delta"] = pairs.y_v2 - pairs.y_v1
    overall = [dict(zip(groups, key), **summarize(group)) for key, group in pairs.groupby(groups)]
    by_benchmark = [dict(zip([*groups, "benchmark"], key), **summarize(group))
                    for key, group in pairs.groupby([*groups, "benchmark"])]
    save_snapshot(args.out, spec, {"overall.csv": pd.DataFrame(overall), "by_benchmark.csv": pd.DataFrame(by_benchmark)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    masking = commands.add_parser("mask", help="produce a factual-only assignment table")
    cate = commands.add_parser("cate", help="fit the DR learner on development pseudo-outcomes")
    holdout = commands.add_parser("evaluate", help="compare fixed predictions to held-out paired scores")
    for cmd in (masking, cate, holdout):
        cmd.add_argument("--prompts", type=Path, required=True)
        cmd.add_argument("--folds", type=Path, required=True)
        cmd.add_argument("--out", type=Path, required=True)
        cmd.add_argument("--data-kind", choices=["real", "synthetic"], default="real")
    for cmd in (masking, holdout):
        cmd.add_argument("--paired", type=Path, required=True)
    masking.add_argument("--seeds", nargs="+", type=int, default=[260])
    cate.add_argument("--cache", type=Path, required=True)
    cate.add_argument("--masked", type=Path, required=True)
    cate.add_argument("--nuisance", type=Path, required=True)
    cate.add_argument("--ridge", type=float, default=0.01)
    holdout.add_argument("--predictions", type=Path, required=True)
    args = parser.parse_args()
    try:
        {"mask": mask, "cate": fit_cate, "evaluate": evaluate}[args.command](args)
    except (FileNotFoundError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
