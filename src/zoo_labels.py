"""Model-zoo auxiliary labels for Quan's zoo_aux learner (HANDOFF.md section 6b). DEV ONLY.

Run from the repo root after src/audit.py:  python src/zoo_labels.py

Output: data/zoo_labels_dev.parquet with prompt_id, the 8 non-Claude models' 0/1 outcomes, and
difficulty = 1 - mean of the 8. Dev prompts only (per data/folds.csv); no Claude scores.
"""

from __future__ import annotations

import pandas as pd

import causal_io as cio
from diagnostics import OTHERS

OUT = cio.DATA / "zoo_labels_dev.parquet"
FORBIDDEN = {"claude-v1", "claude-v2", "claude-instant-v1", "y_v1", "y_v2", "D"}


def main() -> None:
    folds = pd.read_csv(cio.DATA / "folds.csv", dtype={"prompt_id": str})
    dev_ids = set(folds.loc[folds.split == "dev", "prompt_id"])
    full = pd.read_parquet(cio.DATA / "prompts_full.parquet", columns=["prompt_id", "split", *OTHERS])
    full["prompt_id"] = full["prompt_id"].astype(str)
    z = full[full.prompt_id.isin(dev_ids) & (full.split == "dev")].drop(columns="split")
    assert len(z) == len(dev_ids), "every kept dev prompt must appear exactly once"
    assert z[OTHERS].isin([0, 1]).all().all(), "model outcomes must be 0/1"
    z[OTHERS] = z[OTHERS].astype("int8")
    z["difficulty"] = 1.0 - z[OTHERS].mean(axis=1)
    z = z.sort_values("prompt_id").reset_index(drop=True)
    assert not (set(z.columns) & FORBIDDEN)
    z.to_parquet(OUT, index=False)
    print(f"wrote {OUT}: {len(z)} dev prompts, columns {list(z.columns)}")


if __name__ == "__main__":
    main()
