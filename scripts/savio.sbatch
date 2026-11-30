#!/usr/bin/env bash
#SBATCH --job-name=stat260-nuisance
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=02:00:00
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
stage="${1:-full}"
root="${RUN_DIR:-runs/real}"
py="${PYTHON_BIN:-python3}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS" MKL_NUM_THREADS="$OMP_NUM_THREADS"
base=(--prompts "${PROMPTS:-data/prompts_for_rep.parquet}" --cache "$root/cache")
fit=(fit "${base[@]}" --manifest "${MANIFEST:-data/masked_for_quan.parquet}" --dev-label "${DEV_LABEL:-dev}"
     --heldout-label "${HELDOUT_LABEL:-test}")
encoding=(--encoder "${ENCODER:-sentence-transformers/all-MiniLM-L6-v2}")
if [[ -n "${ENCODER_POOLING:-}" ]]; then encoding+=(--pooling "$ENCODER_POOLING"); fi
if [[ "${HANDOFF_FORMAT:-parquet}" == parquet ]]; then
  fit+=(--folds "${FOLDS:-data/folds.csv}" --predict-test)
  encoding+=(--embeddings-out "${EMBEDDINGS_OUT:-data/emb_minilm.parquet}")
fi
if [[ -n "${MODEL_CONFIG:-}" ]]; then fit+=(--config "$MODEL_CONFIG"); fi
case "$stage" in
  encode|baseline|full) ;;
  *) echo "Stage must be encode, baseline or full" >&2; exit 2 ;;
esac
"$py" -m nuisance encode "${base[@]}" "${encoding[@]}" --device "${DEVICE:-cuda}" \
    --revision "${ENCODER_REVISION:-c9745ed1d9f207416be6d2e6f8de32d1f16199bf}" \
    --batch-size "${ENCODE_BATCH_SIZE:-64}" --max-tokens "${MAX_TOKENS:-256}"
if [[ "$stage" == encode ]]; then exit 0; fi
"$py" -m nuisance "${fit[@]}" --methods frozen --first-config --out "$root/first_baseline"
if [[ "$stage" == full ]]; then "$py" -m nuisance "${fit[@]}" --device "${DEVICE:-cuda}" --out "$root/full"; fi
