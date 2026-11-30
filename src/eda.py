"""Explore development outcomes and check the prompt/fold handoff without fitting models."""
import argparse
from pathlib import Path

import pandas as pd

from .audit import clean_prompt, find_claude_cols, sha1
from .nuisance.io import sha256

ZERO_SHOT_SHA256 = "ba4f77f19517610a707c374e99322d7750c30fc4ae7ff5527888595a1e65d36d"


def outcomes(path, top):
    summary = pd.read_csv(path)
    cols = ["n", "wins", "ties", "regressions", "ties_both_right", "ties_both_wrong"]
    overall = summary.loc[summary.benchmark.eq("ALL"), cols].squeeze(axis=0)
    detail = summary.loc[summary.benchmark.ne("ALL")]
    if not detail[cols].sum().equals(overall) or not (
        summary.wins + summary.ties + summary.regressions == summary.n
    ).all():
        raise ValueError("Development outcome counts do not reconcile")
    print(f"Development prompts: {overall.n:,} across {len(detail)} benchmarks")
    for name in ("wins", "ties", "regressions"):
        print(f"{name}: {overall[name]:,} ({overall[name] / overall.n:.2%})")
    print(f"Both correct: {overall.ties_both_right / overall.n:.2%}")
    print(f"Both incorrect: {overall.ties_both_wrong / overall.n:.2%}")
    print(f"Accuracy change (v2 - v1): {100 * (overall.wins - overall.regressions) / overall.n:+.2f} pp")
    rows = detail.assign(dev_share_pct=100 * detail.n / overall.n,
                         change_pp=100 * (detail.wins - detail.regressions) / detail.n,
                         regression_pct=100 * detail.regressions / detail.n)
    print(rows.nlargest(top, "n")[["benchmark", "n", "dev_share_pct", "change_pp", "regression_pct"]]
          .round(2).to_string(index=False))
    return detail.set_index("benchmark")


def covariates(prompt_path, folds_path):
    cols = ["prompt_id", "prompt", "benchmark", "subtask", "group_id", "kept"]
    prompts = pd.read_parquet(prompt_path, columns=cols)
    folds = pd.read_csv(folds_path, usecols=["prompt_id", "split", "fold"],
                        dtype={"prompt_id": "string", "fold": "int64"}, keep_default_na=False)
    prompts["prompt_id"] = prompts.prompt_id.astype("string")
    if prompts[cols].isna().any().any() or not pd.api.types.is_bool_dtype(prompts.kept):
        raise ValueError("Prompt covariates must be complete and kept must be boolean")
    joined = prompts.merge(folds, on="prompt_id", how="outer", indicator=True, validate="one_to_one")
    kept = joined.loc[joined.kept.eq(True)].copy()
    if (joined._merge.eq("right_only").any() or not kept._merge.eq("both").all()
            or joined.loc[joined.kept.eq(False), "_merge"].eq("both").any()):
        raise ValueError("The fold map must cover exactly the kept prompts")
    kept["fold"] = kept.fold.astype("int64")
    valid = (kept.split.eq("dev") & kept.fold.ge(0)) | (kept.split.eq("test") & kept.fold.eq(-1))
    if not valid.all() or kept.groupby("group_id").split.nunique().gt(1).any():
        raise ValueError("Invalid split or duplicate group crosses the development/test boundary")
    dev = kept.loc[kept.split.eq("dev")].copy()
    if dev.groupby("group_id").fold.nunique().gt(1).any():
        raise ValueError("A duplicate group crosses development folds")
    dev["words"] = dev.prompt.str.split().str.len()
    dev["characters"] = dev.prompt.str.len()
    groups = kept.groupby("group_id").size()
    lengths = dev.groupby("benchmark").agg(
        n=("prompt_id", "size"), groups=("group_id", "nunique"),
        median_words=("words", "median"), p90_words=("words", lambda words: words.quantile(0.9)),
        median_characters=("characters", "median")
    )
    counts = pd.crosstab(kept.benchmark, kept.split)
    print(f"\nPaired-score prompt IDs: {len(prompts):,}. Binary analysis IDs: {len(kept):,}.")
    print(f"Development IDs: {len(dev):,}. Held-out IDs: {len(kept) - len(dev):,}.")
    print(f"Kept duplicate groups: {groups.gt(1).sum():,}. IDs in those groups: {groups[groups.gt(1)].sum():,}.")
    print(f"IDs in duplicate groups on development: {dev.group_id.duplicated(keep=False).sum():,}")
    print("Development rows by fold:", dev.fold.value_counts().sort_index().to_dict())
    print("\nBenchmark coverage and development prompt lengths (whitespace words, not tokenizer tokens)")
    print(counts.join(lengths).round(1).sort_values("n", ascending=False).to_string())
    print("\nLargest MMLU subjects by development prompt count")
    print(dev.loc[dev.benchmark.eq("mmlu"), "subtask"].value_counts().head(10).to_string())
    print("\nPrompt IDs outside the binary analysis by benchmark")
    print(prompts.loc[~prompts.kept, "benchmark"].value_counts().to_string())
    return dev.drop(columns="_merge")


def load_dev_scores(dev, paired, routerbench):
    if paired:
        scores = pd.read_parquet(paired, columns=["prompt_id", "y_v1", "y_v2"],
                                 filters=[("split", "==", "dev")])
    else:
        if sha256(routerbench) != ZERO_SHOT_SHA256:
            raise ValueError("The RouterBench file does not match the official zero-shot SHA-256")
        raw = pd.read_pickle(routerbench)
        v1, v2 = find_claude_cols(raw.columns)
        if "sample_id" in raw and raw.sample_id.notna().all() and raw.sample_id.is_unique:
            ids = raw.sample_id.astype(str)
        else:
            ids = raw.prompt.map(clean_prompt).map(sha1)
        scores = raw[[v1, v2]].rename(columns={v1: "y_v1", v2: "y_v2"}).assign(prompt_id=ids)
        scores = scores.loc[scores.prompt_id.isin(dev.prompt_id)]
    scores["prompt_id"] = scores.prompt_id.astype("string")
    merged = dev.merge(scores, on="prompt_id", how="outer", indicator=True, validate="one_to_one")
    if not merged._merge.eq("both").all() or not merged[["y_v1", "y_v2"]].isin([0, 1]).all().all():
        raise ValueError("Expected exactly one binary score pair per fixed development prompt")
    merged["change"] = merged.y_v2.astype(int) - merged.y_v1.astype(int)
    return merged


def paired_breakdowns(dev, reference):
    def counts(rows, keys):
        table = rows.assign(win=rows.change.eq(1), regress=rows.change.eq(-1)).groupby(keys, observed=True).agg(
            n=("change", "size"), wins=("win", "sum"), regressions=("regress", "sum")
        )
        return table.assign(change_pp=100 * (table.wins - table.regressions) / table.n,
                            regression_pct=100 * table.regressions / table.n)

    by_benchmark = counts(dev, ["benchmark"])
    columns = ["n", "wins", "regressions"]
    if not by_benchmark[columns].sort_index().equals(reference[columns].sort_index()):
        raise ValueError("Row-level scores do not reproduce the checked-in development totals by benchmark")
    mmlu = counts(dev.loc[dev.benchmark.eq("mmlu")], ["subtask"])
    if not mmlu.empty:
        print("\nDevelopment MMLU outcomes by subject, largest subjects first")
        print(mmlu.sort_values("n", ascending=False).round(2).to_string())

    # Make length bins separately within each benchmark to avoid comparing their different prompt formats.
    for benchmark, rows in dev.groupby("benchmark"):
        if len(rows) < 100 or rows.words.nunique() < 4:
            continue
        bins = pd.qcut(rows.words, q=4, duplicates="drop")
        print(f"\nDevelopment outcomes by prompt length for {benchmark}")
        print(counts(rows.assign(words=bins), ["words"]).round(2).to_string())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, default=Path("results/dev_wins_ties_regressions.csv"))
    parser.add_argument("--prompts", type=Path, help="audited prompt Parquet, optional")
    parser.add_argument("--folds", type=Path, help="fixed fold CSV, optional")
    scores = parser.add_mutually_exclusive_group()
    scores.add_argument("--paired", type=Path, help="audited paired-score Parquet, optional")
    scores.add_argument("--routerbench", type=Path, help="official RouterBench zero-shot pickle, optional")
    parser.add_argument("--top", type=int, default=10)
    args = parser.parse_args()
    if bool(args.prompts) != bool(args.folds):
        parser.error("--prompts and --folds must be supplied together")
    if (args.paired or args.routerbench) and not args.prompts:
        parser.error("Score analysis requires the prompt table and fixed folds")
    if args.top < 1:
        parser.error("--top must be positive")
    reference = outcomes(args.summary, args.top)
    if args.prompts:
        dev = covariates(args.prompts, args.folds)
        if not dev.groupby("benchmark").size().sort_index().equals(reference.n.sort_index()):
            raise ValueError("The prompt/fold handoff disagrees with the development counts by benchmark")
        if args.paired or args.routerbench:
            paired_breakdowns(load_dev_scores(dev, args.paired, args.routerbench), reference)


if __name__ == "__main__":
    main()
