#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
root="${1:-runs/synthetic}"
py="${PYTHON_BIN:-python3}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
case "${2:-csv}" in
  csv)
    "$py" scripts/synthetic_fixture.py "$root/input"
    prompts="$root/input/prompts.csv"
    manifest="$root/input/manifest.csv"
    encoding=(--encoder synthetic-hash)
    handoff=(--data-kind synthetic)
    ;;
  handoff)
    "$py" scripts/synthetic_fixture.py "$root/input" --handoff
    prompts="$root/input/prompts_for_rep.parquet"
    manifest="$root/input/masked.parquet"
    encoding=(--encoder synthetic-hash --embeddings-out "$root/emb_synthetic_hash.parquet")
    handoff=(--data-kind synthetic --folds "$root/input/folds.csv" --predict-test)
    ;;
  *) echo "Format must be csv or handoff" >&2; exit 2 ;;
esac
base=(--prompts "$prompts" --cache "$root/cache" --device cpu)
"$py" -m nuisance encode "${base[@]}" "${encoding[@]}" --max-tokens 10 --batch-size 13
fit=(fit "${base[@]}" --manifest "$manifest" "${handoff[@]}")
"$py" -m nuisance "${fit[@]}" --methods frozen --first-config --out "$root/first_baseline"
"$py" -m nuisance "${fit[@]}" --out "$root/full"
