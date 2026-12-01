"""Export a verified encoder cache (Quan's `python -m nuisance encode` output) to a parquet file.

Run from the repo root:
  python src/export_embeddings.py runs/real/cache512 data/emb_minilm512.parquet
  python src/export_embeddings.py runs/real/cache_bge_m3_512 data/emb_bgem3.parquet

Output columns: prompt_id, emb_0 ... emb_{d-1}, one row per prompt in data/prompts_for_rep.parquet.
The cache is checked with Quan's own load_cache (prompt-table hash, file checksums, row order).
Embedding files stay out of git (data/ is ignored).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.nuisance.encoding import load_cache  # noqa: E402  (Quan's code, imported unchanged)
from src.nuisance.io import read_prompts  # noqa: E402


def main(cache: Path, out: Path, prompts_path: Path) -> None:
    prompts = read_prompts(prompts_path)
    matrix, meta = load_cache(cache, prompts)
    spec = meta["spec"]
    print("encoder spec:", json.dumps({k: spec[k] for k in
          ("encoder", "revision", "max_tokens", "truncation_side", "pooling", "l2_normalized")}))
    X = np.asarray(matrix, dtype=np.float32)
    norms = np.linalg.norm(X, axis=1)
    assert np.isfinite(X).all() and np.allclose(norms, 1, atol=1e-3), "embeddings must be finite and L2-normalized"
    df = pd.DataFrame(X, columns=[f"emb_{i}" for i in range(X.shape[1])])
    df.insert(0, "prompt_id", prompts["prompt_id"].astype(str).to_numpy())
    assert df["prompt_id"].is_unique
    df.to_parquet(out, index=False)
    print(f"wrote {out}: {len(df)} prompts x {X.shape[1]} dims")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cache", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--prompts", type=Path, default=ROOT / "data" / "prompts_for_rep.parquet")
    a = ap.parse_args()
    main(a.cache, a.out, a.prompts)
