"""Data audit for the Claude v1 -> v2 RouterBench project.

Run from the repo root:  python src/audit.py

Outputs (data/ is git-ignored):
  data/prompts_full.parquet        all kept prompts with v1/v2 + non-Claude scores, stratum
  data/prompts_for_rep.parquet     prompt_id, group_id, benchmark, subtask, prompt, kept, stratum
                                   (all rows with both v1/v2 scores; kept = 0/1-scored subset)
  data/folds.csv                   prompt_id, split (dev/test), fold (0-4 in dev, -1 in test)
  results/dev_wins_ties_regressions.csv            (by benchmark)
  results/dev_wins_ties_regressions_by_stratum.csv
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import re
from pathlib import Path

import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download
from sklearn.model_selection import StratifiedGroupKFold

SEED = 260
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results"
HF_REPO = "withmartian/routerbench"
HF_FILE = "routerbench_0shot.pkl"
MIN_STRATUM = 25          # strata with fewer kept prompts are merged
SMALL_STRATUM = "small_other"


def section(title: str) -> None:
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


def sha1(s: str) -> str:
    return hashlib.sha1(s.encode("utf-8")).hexdigest()


def clean_prompt(raw: str) -> str:
    """RouterBench stores prompts as the repr of a list of turns; join them."""
    s = str(raw).strip()
    if s.startswith("["):
        try:
            turns = ast.literal_eval(s)
            if isinstance(turns, (list, tuple)):
                return "\n\n".join(str(t).strip() for t in turns)
        except (ValueError, SyntaxError):
            pass
    return s


def normalize(s: str) -> str:
    return re.sub(r"\s+", " ", s.lower()).strip()


def to_benchmark(eval_name: str) -> str:
    return "mmlu" if eval_name.startswith("mmlu-") else eval_name


def make_strata(benchmark: pd.Series, subtask: pd.Series) -> pd.Series:
    """MMLU -> its subtask; other benchmarks -> benchmark name.

    Strata with < MIN_STRATUM kept prompts are merged: small MMLU subtasks into
    'mmlu_other'; small non-MMLU benchmarks (each is a single-subtask benchmark)
    are pooled into SMALL_STRATUM.
    """
    raw = subtask.where(benchmark == "mmlu", benchmark)
    n = raw.map(raw.value_counts())
    small = n < MIN_STRATUM
    merged = np.where(benchmark == "mmlu", "mmlu_other", SMALL_STRATUM)
    return raw.where(~small, pd.Series(merged, index=raw.index))


def find_claude_cols(cols: list[str]) -> tuple[str, str]:
    score_cols = [c for c in cols if "|" not in c]
    claude = [c for c in score_cols if "claude" in c.lower() and "instant" not in c.lower()]
    v1 = [c for c in claude if re.search(r"v1\b", c)]
    v2 = [c for c in claude if re.search(r"v2\b", c)]
    assert len(v1) == 1 and len(v2) == 1, f"ambiguous Claude columns: {claude}"
    return v1[0], v2[0]


def assign_folds(df: pd.DataFrame, fixed_folds: Path | None) -> pd.DataFrame:
    if fixed_folds is not None:
        folds = pd.read_csv(fixed_folds, usecols=["prompt_id", "split", "fold"],
                            dtype={"prompt_id": str, "fold": "int64"}, keep_default_na=False)
        df = df.merge(folds, on="prompt_id", how="outer", indicator=True, validate="one_to_one")
        if not df._merge.eq("both").all():
            raise ValueError("The fixed fold file must cover exactly the binary analysis prompt IDs")
        dev, test = df.split.eq("dev"), df.split.eq("test")
        if not ((dev & df.fold.ge(0)) | (test & df.fold.eq(-1))).all() or not (dev.any() and test.any()):
            raise ValueError("Expected development folds numbered from zero and held-out fold -1")
        return df.drop(columns="_merge")

    df = df.reset_index(drop=True)
    outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    _, test_idx = next(outer.split(df, df["stratum"], df["group_id"]))
    df["split"] = "dev"
    df.loc[test_idx, "split"] = "test"
    df["fold"] = -1

    dev = df[df["split"] == "dev"]
    inner = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    for k, (_, va) in enumerate(inner.split(dev, dev["stratum"], dev["group_id"])):
        df.loc[dev.index[va], "fold"] = k
    return df


def main(source: Path | None = None, data: Path = DATA, results: Path = RESULTS,
         fixed_folds: Path | None = None) -> None:
    data.mkdir(parents=True, exist_ok=True)
    results.mkdir(parents=True, exist_ok=True)

    # ---------------------------------------------------------------- load
    section("Load")
    source = source or data / HF_FILE
    if not source.is_file():
        if source != data / HF_FILE:
            raise SystemExit(f"RouterBench source not found: {source}")
        source = Path(hf_hub_download(HF_REPO, HF_FILE, repo_type="dataset", local_dir=data))
    df = pd.read_parquet(source) if source.suffix == ".parquet" else pd.read_pickle(source)
    print(f"{source.name}: {df.shape[0]} rows x {df.shape[1]} cols")

    section("All columns")
    for c in df.columns:
        print(" ", c)

    model_cols = [c for c in df.columns
                  if "|" not in c and c not in {"sample_id", "prompt", "eval_name",
                                                "oracle_model_to_route_to"}]
    section("Model score columns")
    for c in model_cols:
        print(" ", c)

    V1, V2 = find_claude_cols(list(df.columns))
    print(f"\nClaude v1 column: {V1!r}   Claude v2 column: {V2!r}   (claude-instant excluded)")

    # ------------------------------------------------- rows with both scores
    section("Rows with both Claude scores")
    n0 = len(df)
    df = df.dropna(subset=[V1, V2]).copy()
    print(f"kept {len(df)} / {n0}; dropped {n0 - len(df)} with a missing v1 or v2 score")

    df["subtask"] = df["eval_name"]
    df["benchmark"] = df["eval_name"].map(to_benchmark)

    # ---------------------------------------------- unique score values
    section("Unique score values per eval_name (v1 ∪ v2)")
    vals = (df.groupby("subtask")[[V1, V2]]
              .apply(lambda g: sorted(set(np.unique(g[V1])) | set(np.unique(g[V2])))))
    binary = vals.map(lambda v: set(v) <= {0.0, 1.0})
    n_by = df.groupby("subtask").size()
    with pd.option_context("display.max_rows", None, "display.width", 200,
                           "display.max_colwidth", 120):
        out = pd.DataFrame({"n": n_by, "binary": binary,
                            "values": vals.map(lambda v: [float(x) for x in v])})
        print(out.sort_values(["binary", "n"], ascending=[True, False]))

    section("Dropped: non-0/1 eval_names")
    bad = binary[~binary].index
    for s in bad:
        print(f"  {s:<30} n={n_by[s]:>6}  values={[float(x) for x in vals[s]]}")
    print(f"total flagged kept=False: {int(n_by[bad].sum())} rows across {len(bad)} eval_names "
          "(reason: score not in {0, 1}); they stay in prompts_for_rep only")
    df["kept"] = df["subtask"].isin(binary[binary].index)

    # ---------------------------------------- ids (on all rows with both scores)
    section("prompt_id")
    df["prompt_raw"] = df["prompt"]
    df["prompt"] = df["prompt_raw"].map(clean_prompt)
    if "sample_id" in df.columns and df["sample_id"].notna().all() and df["sample_id"].is_unique:
        df["prompt_id"] = df["sample_id"].astype(str)
        print("using sample_id (present and unique)")
    else:
        df["prompt_id"] = df["prompt"].map(sha1)
        print("sample_id missing or not unique -> SHA-1 of cleaned prompt")
    assert df["prompt_id"].is_unique, "prompt_id not unique"

    section("group_id (duplicates by normalized text)")
    df["group_id"] = df["prompt"].map(lambda s: sha1(normalize(s))[:16])
    for label, sub in [("all rows with both scores", df), ("kept (0/1) rows", df[df["kept"]])]:
        sizes = sub.groupby("group_id").size()
        dup = sizes[sizes > 1]
        print(f"[{label}] n={len(sub)}  unique groups: {len(sizes)}  "
              f"duplicate groups (size > 1): {len(dup)}, covering {int(dup.sum())} rows; "
              f"max group size {int(sizes.max())}")
        if len(dup):
            dup_rows = sub[sub["group_id"].isin(dup.index)]
            cross = dup_rows.groupby("group_id")["benchmark"].nunique()
            print(f"  duplicate groups spanning >1 benchmark: {int((cross > 1).sum())}")
            print("  duplicate rows by benchmark: "
                  + ", ".join(f"{b}={n}" for b, n in dup_rows["benchmark"].value_counts().items()))
    mixed = df.groupby("group_id")["kept"].nunique()
    print(f"groups mixing kept and non-kept rows: {int((mixed > 1).sum())}")

    rep = df[["prompt_id", "group_id", "benchmark", "subtask", "prompt", "kept"]].copy()

    df = df[df["kept"]].copy()
    df["y_v1"] = df[V1].astype(int)
    df["y_v2"] = df[V2].astype(int)
    print(f"\nkept for analysis: {len(df)} rows, {df['benchmark'].nunique()} benchmarks "
          f"({df['subtask'].nunique()} eval_names; mmlu-* collapsed to 'mmlu')")

    # ---------------------------------------------------------- strata
    section(f"Strata (MMLU subtask, else benchmark; < {MIN_STRATUM} kept merged)")
    raw_st = df["subtask"].where(df["benchmark"] == "mmlu", df["benchmark"])
    df["stratum"] = make_strata(df["benchmark"], df["subtask"])
    merged = raw_st[raw_st != df["stratum"]]
    for tgt in sorted(df.loc[merged.index, "stratum"].unique()):
        srcs = raw_st[(df["stratum"] == tgt) & (raw_st != tgt)].value_counts()
        print(f"{tgt} <- " + ", ".join(f"{k} ({v})" for k, v in srcs.items()))
    sizes = df["stratum"].value_counts()
    print(f"\n{len(sizes)} strata (min size {sizes.min()}):")
    print(sizes.to_string())
    # non-kept rows have no stratum (strata are defined on kept prompts only)
    rep["stratum"] = rep["prompt_id"].map(df.set_index("prompt_id")["stratum"])

    # ----------------------------------------------------------- splits
    section("Published splits and folds" if fixed_folds else "Grouped, stratum-stratified split (seed 260)")
    df = assign_folds(df, fixed_folds)

    # sanity: no group crosses split or fold
    assert df.groupby("group_id")["split"].nunique().max() == 1
    assert df[df.split == "dev"].groupby("group_id")["fold"].nunique().max() == 1

    print(df["split"].value_counts(normalize=True).round(3).to_string())
    print("\ndev fold sizes:")
    print(df[df.split == "dev"]["fold"].value_counts().sort_index().to_string())
    with pd.option_context("display.max_rows", None):
        for col in ["stratum", "benchmark"]:
            share = df.groupby(col)["split"].agg(n="size", test_share=lambda s: (s == "test").mean())
            print(f"\ntest share by {col} (range {share.test_share.min():.3f}"
                  f"-{share.test_share.max():.3f}):")
            print(share.round(3).to_string())

    # -------------------------------------------- wins / ties / regressions
    section("Dev only: v2 vs v1 wins / ties / regressions")
    dev = df[df["split"] == "dev"].copy()
    d = dev["y_v2"] - dev["y_v1"]
    dev["outcome"] = np.select([d > 0, d < 0], ["win", "regression"], "tie")
    dev["tie_type"] = np.where(dev["outcome"] != "tie", "",
                               np.where(dev["y_v1"] == 1, "both_right", "both_wrong"))

    def summarize(g: pd.DataFrame) -> pd.Series:
        n = len(g)
        w = int((g.outcome == "win").sum())
        r = int((g.outcome == "regression").sum())
        t = n - w - r
        return pd.Series({
            "n": n, "wins": w, "ties": t, "regressions": r,
            "ties_both_right": int((g.tie_type == "both_right").sum()),
            "ties_both_wrong": int((g.tie_type == "both_wrong").sum()),
            "win_rate": w / n, "tie_rate": t / n, "regression_rate": r / n,
            "acc_v1": g.y_v1.mean(), "acc_v2": g.y_v2.mean(),
            "ate": g.y_v2.mean() - g.y_v1.mean(),
        })

    def wtr_table(by: str) -> pd.DataFrame:
        overall = summarize(dev).to_frame().T.assign(**{by: "ALL"})
        per = dev.groupby(by).apply(summarize, include_groups=False).reset_index()
        t = pd.concat([overall, per], ignore_index=True)
        int_cols = ["n", "wins", "ties", "regressions", "ties_both_right", "ties_both_wrong"]
        t[int_cols] = t[int_cols].astype(int)
        return t[[by] + [c for c in t.columns if c != by]]

    wtr = wtr_table("benchmark")
    wtr_s = wtr_table("stratum")
    with pd.option_context("display.width", 200, "display.max_rows", None,
                           "display.float_format", "{:.3f}".format):
        print(wtr.to_string(index=False))
        print("\nby stratum:")
        print(wtr_s.to_string(index=False))

    # ------------------------------------------------------------ save
    section("Save")
    other_models = [c for c in model_cols if "claude" not in c.lower()]
    full_cols = (["prompt_id", "group_id", "benchmark", "subtask", "stratum", "split", "fold",
                  "prompt", "prompt_raw", "y_v1", "y_v2", V1, V2] + other_models)
    df[full_cols].to_parquet(data / "prompts_full.parquet", index=False)
    rep.to_parquet(data / "prompts_for_rep.parquet", index=False)
    print(f"prompts_for_rep: {len(rep)} rows, kept={int(rep['kept'].sum())}, "
          f"not kept={int((~rep['kept']).sum())}")
    df[["prompt_id", "split", "fold"]].to_csv(data / "folds.csv", index=False)
    wtr.to_csv(results / "dev_wins_ties_regressions.csv", index=False)
    wtr_s.to_csv(results / "dev_wins_ties_regressions_by_stratum.csv", index=False)
    for p in [data / "prompts_full.parquet", data / "prompts_for_rep.parquet",
              data / "folds.csv", results / "dev_wins_ties_regressions.csv",
              results / "dev_wins_ties_regressions_by_stratum.csv"]:
        print("wrote", p)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="local RouterBench Parquet or the official pickle")
    parser.add_argument("--data-dir", type=Path, default=DATA)
    parser.add_argument("--results-dir", type=Path, default=RESULTS)
    parser.add_argument("--fixed-folds", type=Path, help="reuse the published fold CSV")
    args = parser.parse_args()
    main(args.source, args.data_dir, args.results_dir, args.fixed_folds)
