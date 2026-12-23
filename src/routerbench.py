"""Load the local RouterBench 0-shot pickle for all 11 models on the binary analysis prompts.

    from routerbench import load_routerbench
    df = load_routerbench()        # 28,590 rows: prompt_id, split, fold, eval_name, benchmark, prompt, 11 models

Reads data/routerbench_0shot.pkl (never downloads) and restricts it to the prompts in
data/folds.csv, reusing that file's dev/test split and dev folds (0-4; test = -1).

WARNING: the result holds claude-v1 / claude-v2 for every prompt, test included. Do not pass it
to estimation code; causal_io's leakage guards do not see in-memory frames.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
PKL = DATA / "routerbench_0shot.pkl"
FOLDS = DATA / "folds.csv"
N_PROMPTS = 28_590
META = {"sample_id", "prompt", "eval_name", "oracle_model_to_route_to",
        "prompt_id", "split", "fold", "benchmark"}


def model_columns(cols) -> list[str]:
    """The 11 model score columns (no per-model cost/response columns, which contain '|')."""
    return [c for c in cols if "|" not in c and c not in META]


def load_routerbench(pkl: Path = PKL, folds: Path = FOLDS) -> pd.DataFrame:
    if not pkl.is_file():
        raise FileNotFoundError(f"{pkl} not found; this loader does not download")
    raw = pd.read_pickle(pkl)
    models = model_columns(raw.columns)
    assert len(models) == 11, f"expected 11 models, found {len(models)}: {models}"

    f = pd.read_csv(folds, usecols=["prompt_id", "split", "fold"],
                    dtype={"prompt_id": str, "fold": "int64"}, keep_default_na=False)
    assert len(f) == N_PROMPTS and f.prompt_id.is_unique

    raw = raw.assign(prompt_id=raw["sample_id"].astype(str))
    assert raw.prompt_id.is_unique
    df = f.merge(raw[["prompt_id", "eval_name", "prompt", *models]],
                 on="prompt_id", how="left", validate="one_to_one", indicator=True)
    missing = int((df.pop("_merge") != "both").sum())
    assert missing == 0, f"{missing} fold prompt_ids not in {pkl.name}"

    assert df[models].notna().all().all(), "missing model scores on analysis prompts"
    assert df[models].isin([0, 1]).all().all(), "non-0/1 model scores on analysis prompts"
    df[models] = df[models].astype("int8")
    assert ((df.split == "dev") & (df.fold >= 0) | (df.split == "test") & (df.fold == -1)).all()

    df["benchmark"] = df["eval_name"].where(~df["eval_name"].str.startswith("mmlu-"), "mmlu")
    cols = ["prompt_id", "split", "fold", "eval_name", "benchmark", "prompt", *models]
    return df[cols].sort_values("prompt_id").reset_index(drop=True)


if __name__ == "__main__":
    d = load_routerbench()
    m = model_columns(d.columns)
    print(f"{len(d)} prompts x {len(m)} models; split {d.split.value_counts().to_dict()}; "
          f"dev folds {d[d.split == 'dev'].fold.value_counts().sort_index().to_dict()}")
    print("accuracy (dev):")
    print(d.loc[d.split == "dev", m].mean().sort_values(ascending=False).round(3).to_string())
