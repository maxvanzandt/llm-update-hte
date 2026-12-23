"""Table 2: the focused per-setting table of representation learners, from results/eval_summary.csv.

Run from the repo root after src/evaluate.py:  python src/make_table2.py

Selects the routers below from eval_summary.csv (written by evaluate.py), labels them, and writes
results/eval_representations.csv. No numbers are computed here; every value is copied from
eval_summary.csv.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

import causal_io as cio

SETTINGS = ["rand50", "bench_mild", "bench_strong"]
# (label, method, estimator, features), in table order
LEARNERS = [
    ("bench_mean DR [bench] (ref)", "bench_mean", "dr", "bench"),
    ("Q benchmark_dr", "benchmark_dr", "dr", "bench"),
    ("Q minilm_ridge_dr", "minilm_ridge_dr", "dr", "bench_text"),
    ("Q predicted_difficulty", "predicted_difficulty", "dr", "bench_predicted_difficulty"),
    ("Q psi_projection", "psi_projection", "dr", "bench_psi_projection"),
    ("q_zoo_minilm (held-out)", "q_zoo_minilm", "dr", "bench_zoo_difficulty_minilm"),
    ("q_psi_small_l2_30 (held-out)", "q_psi_small_l2_30", "dr", "bench_psi_projection_small"),
    ("q_psi_small_l2_early (held-out)", "q_psi_small_l2_early", "dr", "bench_psi_projection_small"),
    ("emb final stage: MiniLM-512 + bench", "bench_mean", "dr", "emb:emb_minilm512"),
    ("anchored: m_b + λ·g(MiniLM-512)", "bench_mean", "anchored", "emb:emb_minilm512"),
]
KEYS = ["setting", "learner", "method", "estimator", "features"]
COLUMNS = ["acc_mean", "acc_std", "d_acc_vs_ref_mean", "d_acc_lo_mean", "d_acc_hi_mean",
           "d_acc_ci_excl0_seeds", "bottom10_D_mean", "d_bottom10_vs_ref_mean", "d_bottom10_lo_mean",
           "d_bottom10_hi_mean", "bottom10_within_D_mean", "always_v1", "always_v2", "oracle"]


def main(summary: Path, out: Path) -> None:
    s = pd.read_csv(summary)
    spec = pd.DataFrame([dict(setting=st, learner=lab, method=m, estimator=e, features=f)
                         for st in SETTINGS for lab, m, e, f in LEARNERS])
    t = spec.merge(s, on=["setting", "method", "estimator", "features"], how="left", validate="one_to_one")
    missing = t[t["acc_mean"].isna()]
    if len(missing):
        raise ValueError(f"rows missing from {summary.name}:\n{missing[KEYS].to_string(index=False)}")
    t[KEYS + COLUMNS].to_csv(out, index=False)
    print(f"wrote {out}: {len(t)} rows")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--summary", type=Path, default=cio.RESULTS / "eval_summary.csv")
    ap.add_argument("--out", type=Path, default=cio.RESULTS / "eval_representations.csv")
    a = ap.parse_args()
    main(a.summary, a.out)
