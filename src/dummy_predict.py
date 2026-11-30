"""Stand-in for Quan's learners: simple cell-mean outcome models in his prediction format.

Run from the repo root:  python src/dummy_predict.py

Methods (per arm, factual dev Y only):
  const               global mean of Y
  bench_mean          mean of Y within benchmark        (fallback: global)
  bench_subject_mean  mean of Y within stratum          (fallback: benchmark, then global)

For each setting x seed: dev prompts get out-of-fold predictions (fit on the other 4 dev
folds); test prompts get predictions from a fit on all of dev.

Output: data/preds_dummy.parquet with columns exactly as in HANDOFF.md:
  prompt_id, fold, seed, setting, method, mu_v1, mu_v2
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import causal_io as cio

METHODS = {"const": [], "bench_mean": ["benchmark"], "bench_subject_mean": ["benchmark", "stratum"]}


def cell_means(train: pd.DataFrame, target: pd.DataFrame, levels: list[str]) -> pd.DataFrame:
    """Per-arm mean of Y in the finest cell of `levels`, falling back to coarser cells."""
    cio.assert_fit_rows(train)
    out = pd.DataFrame(index=target.index)
    for arm, col in [(0, "mu_v1"), (1, "mu_v2")]:
        tr = train[train["T"] == arm]
        if tr.empty:
            raise ValueError(f"no training rows in arm {arm}")
        mu = pd.Series(float(tr["Y"].mean()), index=target.index)        # global
        for depth in range(1, len(levels) + 1):                           # finer cells override
            keys = levels[:depth]
            m = tr.groupby(keys)["Y"].mean().rename("m").reset_index()
            hit = target[keys].merge(m, on=keys, how="left")["m"].to_numpy(dtype=float)
            mu = mu.where(np.isnan(hit), hit)
        out[col] = mu.to_numpy(dtype=float)
    return out


def predict_config(g: pd.DataFrame) -> pd.DataFrame:
    dev = g[g["split"] == "dev"]
    test = g[g["split"] == "test"]
    parts = []
    for method, levels in METHODS.items():
        for k in sorted(dev["fold"].unique()):
            held = dev[dev["fold"] == k]
            parts.append(cell_means(dev[dev["fold"] != k], held, levels).assign(method=method))
        parts.append(cell_means(dev, test, levels).assign(method=method))
    pred = pd.concat(parts)
    pred = g[["prompt_id", "fold", "seed", "setting"]].loc[pred.index].assign(
        method=pred["method"].to_numpy(), mu_v1=pred["mu_v1"].to_numpy(), mu_v2=pred["mu_v2"].to_numpy())
    return pred


def main(masked_path: Path, out: Path) -> None:
    m = cio.load_masked(masked_path)
    preds = []
    for (setting, seed), g in m.groupby(["setting", "seed"], sort=True):
        p = predict_config(g)
        assert len(p) == len(g) * len(METHODS)
        preds.append(p)
        print(f"{setting:<13} seed {seed}: {len(p):,} rows")
    preds = pd.concat(preds, ignore_index=True)[cio.PRED_COLS]
    preds = preds.sort_values(["setting", "seed", "method", "prompt_id"]).reset_index(drop=True)
    preds.to_parquet(out, index=False)
    cio.load_predictions(out)                     # validates the HANDOFF format
    print(f"wrote {out} ({len(preds):,} rows; methods {list(METHODS)})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--masked", type=Path, default=cio.DATA / "masked.parquet")
    ap.add_argument("--out", type=Path, default=cio.DATA / "preds_dummy.parquet")
    a = ap.parse_args()
    main(a.masked, a.out)
