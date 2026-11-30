"""Shared I/O and leakage guards for the causal side (dummy_predict, estimate, evaluate).

Ground rules enforced here:
  * Assignment (T, Y, pi) is read only from data/masked.parquet, never re-generated.
  * Estimation code sees factual Y on dev rows only: `load_masked` nulls test Y on load,
    and `assert_dev_only` checks every frame that reaches a fit.
  * The paired scores (prompts_full.parquet) are readable only via `load_paired_test`,
    which only evaluate.py may call, and which returns test prompts only.
"""

from __future__ import annotations

import inspect
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

SEED = 260
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results"

PAIRED_FILE = "prompts_full.parquet"
PAIRED_COLS = {"y_v1", "y_v2", "claude-v1", "claude-v2"}
MASKED_COLS = ["prompt_id", "split", "fold", "stratum", "benchmark", "setting", "seed", "T", "Y", "pi"]
PRED_COLS = ["prompt_id", "fold", "seed", "setting", "method", "mu_v1", "mu_v2"]   # HANDOFF.md
TAU_COLS = ["prompt_id", "setting", "seed", "method", "estimator", "features", "tau_hat"]
EVAL_MODULE = "evaluate"


class LeakageError(AssertionError):
    """Raised when estimation code would see test outcomes or paired scores."""


def guard_input(path: Path | str) -> Path:
    """Every file read by estimation code goes through this: no paired-score files."""
    path = Path(path)
    if path.name == PAIRED_FILE:
        raise LeakageError(f"estimation code may not read the paired scores: {path}")
    if path.suffix == ".parquet":
        cols = set(pq.read_schema(path).names)
        if cols & PAIRED_COLS:
            raise LeakageError(f"{path} contains paired-score columns {sorted(cols & PAIRED_COLS)}")
    return path


def load_masked(path: Path | str = DATA / "masked.parquet") -> pd.DataFrame:
    """The masked table with Y removed on the test split (estimation never sees it)."""
    m = pd.read_parquet(guard_input(path), columns=MASKED_COLS)
    m["prompt_id"] = m["prompt_id"].astype(str)
    m["Y"] = m["Y"].astype("Float64")
    m.loc[m["split"] == "test", "Y"] = pd.NA
    assert_dev_only(m)
    return m


def assert_dev_only(df: pd.DataFrame) -> None:
    """Fail if any test-split row carries an outcome, or paired columns are present."""
    if set(df.columns) & PAIRED_COLS:
        raise LeakageError(f"paired-score columns present: {sorted(set(df.columns) & PAIRED_COLS)}")
    if "Y" in df.columns and "split" in df.columns:
        if df.loc[df["split"] == "test", "Y"].notna().any():
            raise LeakageError("test-split Y is visible to estimation code")


def assert_fit_rows(df: pd.DataFrame) -> None:
    """Rows used to fit anything must be dev rows with a factual Y."""
    assert_dev_only(df)
    if not (df["split"] == "dev").all():
        raise LeakageError("fit rows include non-dev prompts")
    if df["Y"].isna().any():
        raise LeakageError("fit rows include missing Y")


def load_paired_test(path: Path | str = DATA / PAIRED_FILE) -> pd.DataFrame:
    """Test-split paired scores. Only src/evaluate.py may call this."""
    caller = Path(inspect.stack()[1].filename).stem
    if caller != EVAL_MODULE:
        raise LeakageError(f"only {EVAL_MODULE}.py may read paired scores (called from {caller})")
    p = pd.read_parquet(path, columns=["prompt_id", "split", "benchmark", "y_v1", "y_v2"],
                        filters=[("split", "==", "test")])
    if not (p["split"] == "test").all():
        raise LeakageError("paired-score read returned non-test rows")
    p["prompt_id"] = p["prompt_id"].astype(str)
    return p.sort_values("prompt_id").reset_index(drop=True)


def load_predictions(path: Path | str) -> pd.DataFrame:
    p = pd.read_parquet(guard_input(path))
    if list(p.columns) != PRED_COLS:
        raise ValueError(f"{path}: columns must be exactly {PRED_COLS} (HANDOFF.md); got {list(p.columns)}")
    p["prompt_id"] = p["prompt_id"].astype(str)
    if not p[["mu_v1", "mu_v2"]].apply(np.isfinite).all().all():
        raise ValueError(f"{path}: non-finite mu")
    return p
