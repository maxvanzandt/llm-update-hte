"""Validate an externally produced tau_hat file and merge it into data/tau_hat.parquet.

Run from the repo root:  python src/append_tau.py runs/real/zoo_0d03c1b/minilm512/tau_hat.parquet

For learners that output tau_hat directly (e.g. Quan's difficulty.py) instead of mu_v1/mu_v2
predictions for estimate.py. The file must:
  * have exactly the evaluator columns (prompt_id, setting, seed, method, estimator, features, tau_hat)
  * cover exactly the test prompts (folds.csv) for every setting x seed in masked.parquet,
    once per (method, estimator, features)
  * not use the reserved reference method name bench_mean
Rows in data/tau_hat.parquet with the same (method, estimator, features) are replaced.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import causal_io as cio

RESERVED = {"bench_mean"}


def main(src: Path, out: Path) -> None:
    t = pd.read_parquet(cio.guard_input(src))
    if list(t.columns) != cio.TAU_COLS:
        raise ValueError(f"{src}: columns must be exactly {cio.TAU_COLS}; got {list(t.columns)}")
    t["prompt_id"] = t["prompt_id"].astype(str)
    t["seed"] = t["seed"].astype(int)
    if set(t["method"]) & RESERVED:
        raise ValueError(f"{src}: reserved method name {sorted(set(t['method']) & RESERVED)}")
    if not np.isfinite(t["tau_hat"].to_numpy(float)).all():
        raise ValueError(f"{src}: non-finite tau_hat")
    folds = pd.read_csv(cio.DATA / "folds.csv", dtype={"prompt_id": str})
    test_ids = set(folds.loc[folds.split == "test", "prompt_id"])
    if not set(t["prompt_id"]) <= test_ids:
        raise ValueError(f"{src}: contains non-test prompts")
    m = pd.read_parquet(cio.DATA / "masked.parquet", columns=["setting", "seed"]).drop_duplicates()
    want = set(map(tuple, m[["setting", "seed"]].astype({"seed": int}).to_numpy()))
    key = ["setting", "seed", "method", "estimator", "features"]
    if t.duplicated(["prompt_id", *key]).any():
        raise ValueError(f"{src}: duplicate (prompt_id, {', '.join(key)}) rows")
    for cfg, g in t.groupby(["method", "estimator", "features"]):
        got = set(map(tuple, g[["setting", "seed"]].drop_duplicates().to_numpy()))
        if got != want:
            raise ValueError(f"{src}: {cfg} covers settings/seeds {sorted(got)}, expected {sorted(want)}")
        n = g.groupby(["setting", "seed"])["prompt_id"].nunique()
        if not (n == len(test_ids)).all():
            raise ValueError(f"{src}: {cfg} does not cover all {len(test_ids)} test prompts per setting x seed")

    new_keys = set(map(tuple, t[["method", "estimator", "features"]].drop_duplicates().to_numpy()))
    if out.exists():
        old = pd.read_parquet(out)
        keep = ~old[["method", "estimator", "features"]].apply(tuple, axis=1).isin(new_keys)
        t = pd.concat([old[keep], t], ignore_index=True)
    t = t.sort_values(["setting", "seed", "method", "estimator", "features", "prompt_id"])
    t.to_parquet(out, index=False)
    print(f"merged {sorted(new_keys)} from {src} into {out} ({len(t):,} rows total)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", type=Path)
    ap.add_argument("--out", type=Path, default=cio.DATA / "tau_hat.parquet")
    a = ap.parse_args()
    main(a.src, a.out)
