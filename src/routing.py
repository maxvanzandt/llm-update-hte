"""Fit matched routing rules on masked development outcomes and score them separately."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from .causal import aipw_score, existing, fold_map, paired_scores, save_snapshot, snapshot_spec
from .nuisance.encoding import load_cache
from .nuisance.experiment import verify_predictions
from .nuisance.io import (GROUP, KEY, nonempty, read_handoff, read_json, read_prompts,
                          read_table, sha256, table_hash, unique)
from .nuisance.models import fold_features

BENCHMARK = "benchmark_only"
TEXT = "benchmark_plus_minilm"
DECISION_KEYS = ["prompt_id", "fold", "setting", "seed"]
FIT_FILE = "decisions.parquet"
OOF_METHOD = "frozen"
TEXT_POLICIES = {
    OOF_METHOD: TEXT,
    "projection": "benchmark_plus_minilm_projection",
    "cfr": "benchmark_plus_minilm_cfr",
}
PRIMARY_POLICIES = [BENCHMARK, TEXT]
ALL_POLICIES = [BENCHMARK, *TEXT_POLICIES.values()]
BOOTSTRAP_DRAWS = 2000
BOOTSTRAP_SEED = 260


def verify_export(path, data_kind):
    receipt = read_json(path.parent / "run.json")
    if receipt["spec"]["data_kind"] != data_kind or receipt["files"].get(path.name) != sha256(path):
        raise ValueError(f"Export or data kind differs from its run metadata: {path}")
    return receipt["spec"]


def fit(args):
    if not np.isfinite(args.ridge) or args.ridge <= 0:
        raise ValueError("--ridge must be finite and positive")
    nuisance_spec = verify_export(args.nuisance, args.data_kind)
    text_policies = TEXT_POLICIES if args.representation_learners else {OOF_METHOD: TEXT}
    policy_sources = {BENCHMARK: OOF_METHOD, **{name: method for method, name in text_policies.items()}}
    spec = snapshot_spec(
        args.data_kind, router_code=sha256(Path(__file__)), prompts=sha256(args.prompts),
        folds=sha256(args.folds), masked=sha256(args.masked), nuisance=sha256(args.nuisance),
        encoder=sha256(args.cache / "encoder.json"), ridge=args.ridge, oof_method=OOF_METHOD,
        model="ridge on out-of-fold AIPW targets", decision="v2 iff tau_hat > 0",
        policies=list(policy_sources), policy_nuisance_methods=policy_sources,
    )
    if existing(args.out, spec):
        return

    prompts = read_prompts(args.prompts)
    matrix, encoder = load_cache(args.cache, prompts)
    dev, test = read_handoff(args.masked, args.folds, prompts, "dev", "test", "binary")
    if test.empty:
        raise ValueError("Routing requires a fixed held-out split")
    if (nuisance_spec["development_sha256"] != table_hash(dev)
            or nuisance_spec["encoder"] != encoder):
        raise ValueError("The nuisance export was fit with different development inputs or embeddings")
    cols = [*DECISION_KEYS, "method", "mu_v1", "mu_v2"]
    nuisance = read_table(args.nuisance, cols).rename(columns={"setting": "assignment_scheme"})
    nuisance = nuisance.loc[nuisance.method.isin(text_policies) & nuisance.fold.ne("-1")].copy()
    nonempty(nuisance, [*KEY, "fold", "mu_v1", "mu_v2"])
    nuisance = nuisance.astype({"mu_v1": "float64", "mu_v2": "float64"})
    verify_predictions(nuisance, dev, list(text_policies))
    train = dev.merge(nuisance, on=[*KEY, "fold"], validate="one_to_many")
    train["pseudo"] = aipw_score(train.A, train.Y, train.e, train.mu_v1, train.mu_v2)
    if not np.isfinite(train.pseudo).all():
        raise ValueError("Nonfinite development pseudo-outcomes")

    prompt_row = pd.Series(prompts.index, index=prompts.prompt_id)
    labels = prompts.benchmark.to_numpy()
    test_groups = dict(list(test.groupby(GROUP)))
    decisions = []
    for config, rows in train.groupby(GROUP):
        target = test_groups[config]
        by_method = rows.groupby("method")
        train_ids = by_method.get_group(OOF_METHOD).prompt_id
        train_idx = train_ids.map(prompt_row).to_numpy(dtype=int)
        test_idx = target.prompt_id.map(prompt_row).to_numpy(dtype=int)
        (z, b), (zt, bt) = fold_features(matrix, labels, train_idx, test_idx)
        text_x, text_xt = np.column_stack((z, b)), np.column_stack((zt, bt))
        for policy, method in policy_sources.items():
            x, xt = (b, bt) if policy == BENCHMARK else (text_x, text_xt)
            pseudo = by_method.get_group(method).set_index("prompt_id").loc[train_ids, "pseudo"]
            tau = Ridge(alpha=len(x) * args.ridge).fit(x, pseudo).predict(xt)
            if not np.isfinite(tau).all():
                raise ValueError("Nonfinite held-out effect predictions")
            decisions.append(target.assign(policy=policy, tau_hat=np.clip(tau, -1, 1),
                                           route_v2=(tau > 0).astype("int8")))
    frame = pd.concat(decisions, ignore_index=True).rename(columns={"assignment_scheme": "setting"})
    frame = frame[[*DECISION_KEYS, "policy", "tau_hat", "route_v2"]].astype({"fold": "int64", "seed": "int64"})
    unique(frame, [*DECISION_KEYS, "policy"])
    save_snapshot(args.out, spec, {FIT_FILE: frame})


def score_routes(rows, challenger=TEXT, reference=BENCHMARK):
    """Score both locked choices against the same paired outcomes."""
    delta = rows.y_v2.astype(int) - rows.y_v1.astype(int)
    baseline = rows.y_v1 + rows[reference] * delta
    text = rows.y_v1 + rows[challenger] * delta
    return rows.assign(benchmark_correct=baseline, text_correct=text, gain=text - baseline,
                       disagreement=rows[challenger].ne(rows[reference]),
                       oracle_correct=rows[["y_v1", "y_v2"]].max(axis=1))


def summarize(rows, challenger=TEXT):
    changed = rows.loc[rows.disagreement, "gain"]
    n = len(rows)
    return {
        "n": n,
        "benchmark_only_accuracy": rows.benchmark_correct.mean(),
        "text_accuracy": rows.text_correct.mean(),
        "gain_pp": 100 * rows.gain.mean(),
        "always_v1_accuracy": rows.y_v1.mean(),
        "always_v2_accuracy": rows.y_v2.mean(),
        "oracle_accuracy": rows.oracle_correct.mean(),
        "oracle_headroom_pp": 100 * (rows.oracle_correct - rows.benchmark_correct).mean(),
        "disagreements": len(changed),
        "disagreement_rate": len(changed) / n,
        "switches_to_v2": int((rows.disagreement & rows[challenger].eq(1)).sum()),
        "switches_to_v1": int((rows.disagreement & rows[challenger].eq(0)).sum()),
        "wins_on_switches": int(changed.gt(0).sum()),
        "losses_on_switches": int(changed.lt(0).sum()),
        "ties_on_switches": int(changed.eq(0).sum()),
        "net_correct": int(rows.gain.sum()),
    }


def gain_interval(rows):
    groups = rows.groupby("group_id").gain.agg(["size", "sum"])
    sizes, gains = groups["size"].to_numpy(), groups["sum"].to_numpy()
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    estimates = np.empty(BOOTSTRAP_DRAWS)
    for i in range(BOOTSTRAP_DRAWS):
        index = rng.integers(len(groups), size=len(groups))
        estimates[i] = 100 * gains[index].sum() / sizes[index].sum()
    return np.quantile(estimates, [0.025, 0.975])


def evaluate(args):
    fitted = verify_export(args.decisions, args.data_kind)
    policies = fitted.get("policies")
    if (fitted.get("prompts") != sha256(args.prompts) or fitted.get("folds") != sha256(args.folds)
            or policies not in (PRIMARY_POLICIES, ALL_POLICIES)):
        raise ValueError("Routing inputs differ from the locked fit")
    compare_learners = policies == ALL_POLICIES
    spec = snapshot_spec(
        args.data_kind, router_code=sha256(Path(__file__)), prompts=sha256(args.prompts),
        folds=sha256(args.folds), decisions=sha256(args.decisions), paired=sha256(args.paired),
        bootstrap_draws=BOOTSTRAP_DRAWS, bootstrap_seed=BOOTSTRAP_SEED,
    )
    if existing(args.out, spec):
        return

    folds = fold_map(args.folds)
    test = folds.loc[folds.split.eq("test")]
    pred = read_table(args.decisions, [*DECISION_KEYS, "policy", "tau_hat", "route_v2"])
    nonempty(pred, [*DECISION_KEYS, "policy", "tau_hat", "route_v2"])
    unique(pred, [*DECISION_KEYS, "policy"])
    pred = pred.astype({"fold": "int64", "seed": "int64", "tau_hat": "float64", "route_v2": "int8"})
    if (set(pred.policy) != set(policies) or not pred.fold.eq(-1).all()
            or not pred.tau_hat.between(-1, 1).all()
            or not pred.route_v2.eq(pred.tau_hat.gt(0)).all()
            or not pred.prompt_id.isin(test.prompt_id).all()
            or not pred.groupby(["setting", "seed", "policy"]).size().eq(len(test)).all()):
        raise ValueError("Expected one valid decision per policy for every held-out prompt")
    wide = pred.pivot(index=DECISION_KEYS, columns="policy", values="route_v2").reset_index()
    if wide[policies].isna().any().any():
        raise ValueError("Each assignment setting and seed must include every fitted policy")
    info = read_table(args.prompts, ["prompt_id", "benchmark", "group_id"])
    nonempty(info, ["prompt_id", "benchmark", "group_id"])
    join = wide.merge(info, on="prompt_id", how="left", validate="many_to_one")
    if join.benchmark.isna().any() or join.groupby(["setting", "seed", "benchmark"])[BENCHMARK].nunique().gt(1).any():
        raise ValueError("The benchmark-only rule must make one decision per benchmark")

    outcomes = paired_scores(args.paired, test, test_only=True)
    rows = join.merge(outcomes, on=["prompt_id", "fold"], validate="many_to_one")
    overall, by_benchmark, vs_frozen = [], [], []
    for (setting, seed), held_out in rows.groupby(["setting", "seed"]):
        for method, policy in TEXT_POLICIES.items():
            if policy not in policies:
                continue
            identity = {"setting": setting, "seed": seed}
            if compare_learners:
                identity["nuisance_method"] = method
            group = score_routes(held_out, challenger=policy)
            lower, upper = gain_interval(group)
            overall.append({**identity, **summarize(group, policy),
                            "gain_ci95_low_pp": lower, "gain_ci95_high_pp": upper})
            for benchmark, sub in group.groupby("benchmark"):
                default = "v2" if sub[BENCHMARK].iloc[0] else "v1"
                by_benchmark.append({**identity, "benchmark": benchmark,
                                     "benchmark_default": default, **summarize(sub, policy)})
            if policy != TEXT:
                relative = score_routes(held_out, challenger=policy, reference=TEXT)
                lower, upper = gain_interval(relative)
                vs_frozen.append({
                    **identity, "n": len(relative), "frozen_accuracy": relative.benchmark_correct.mean(),
                    "learner_accuracy": relative.text_correct.mean(), "gain_pp": 100 * relative.gain.mean(),
                    "gain_ci95_low_pp": lower, "gain_ci95_high_pp": upper,
                    "disagreements": int(relative.disagreement.sum()), "net_correct": int(relative.gain.sum()),
                })
    outputs = {"overall.csv": pd.DataFrame(overall), "by_benchmark.csv": pd.DataFrame(by_benchmark)}
    if compare_learners:
        outputs["vs_frozen.csv"] = pd.DataFrame(vs_frozen)
    save_snapshot(args.out, spec, outputs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("fit", help="lock routing rules without reading paired scores")
    score = commands.add_parser("evaluate", help="score locked choices against paired held-out outcomes")
    for command in (train, score):
        command.add_argument("--prompts", type=Path, required=True)
        command.add_argument("--folds", type=Path, required=True)
        command.add_argument("--out", type=Path, required=True)
        command.add_argument("--data-kind", choices=["real", "synthetic"], default="real")
    train.add_argument("--masked", type=Path, required=True)
    train.add_argument("--nuisance", type=Path, required=True, help="verified out-of-fold prediction export")
    train.add_argument("--cache", type=Path, required=True)
    train.add_argument("--ridge", type=float, default=0.01)
    train.add_argument("--representation-learners", action="store_true",
                       help="also use the learned projection and CFR outcome predictions")
    score.add_argument("--decisions", type=Path, required=True)
    score.add_argument("--paired", type=Path, required=True)
    args = parser.parse_args()
    try:
        {"fit": fit, "evaluate": evaluate}[args.command](args)
    except (FileNotFoundError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
