#!/usr/bin/env bash
#SBATCH --job-name=stat260-bge-m3
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=02:00:00

# From the Mac repository root, package the exact inputs, code and offline weights:
#   bash scripts/savio_bge_m3.sbatch stage
# On Savio, unpack the archive and submit from the extracted directory.
#   export PYTHON_BIN="$(command -v python)"  # after activating CUDA PyTorch
#   sbatch --account=YOUR_ACCOUNT --partition=savio4_gpu --gres=gpu:A5000:1 \
#     --cpus-per-task=4 --qos=a5k_gpu4_normal scripts/savio_bge_m3.sbatch full
# Replace the GPU partition, type, CPU count and QoS to match your allocation.
# Use encode for embeddings only, or fit for CPU-only fitting from an existing cache.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"

stage="${1:-full}"
release="runs/real/zoo_0d03c1b"
inputs="$release/inputs"
mini="runs/real/cache512"
reference="$release/minilm512"
work="$release/zoo_work"
encoder="BAAI/bge-m3"
revision="5617a9f61b028005a4858fdac845db406aefb181"
weight_sha256="b5e0ce3470abf5ef3831aa1bd5553b486803e83251590ab7ff35a117cf6aad38"
weights=(config.json tokenizer.json tokenizer_config.json special_tokens_map.json sentencepiece.bpe.model pytorch_model.bin)

fail() { printf '%s\n' "$*" >&2; exit 1; }

if [[ "$stage" == stage ]]; then
  bundle="${STAGE_OUT:-$release/savio_bge_m3.tar}"
  snapshot="$release/hf/hub/models--BAAI--bge-m3/snapshots/$revision"
  files=(
    scripts/savio_bge_m3.sbatch nuisance.py requirements.txt
    src/nuisance/{__init__,__main__,difficulty,encoding,experiment,io,models,projection_diagnostics,zoo_difficulty}.py
    "$inputs"/{prompts_for_rep.parquet,folds.csv,masked_for_quan.parquet,zoo_labels_dev.parquet}
    "$mini"/{embeddings.npy,encoder.json,prompt_ids.json}
    "$reference"/{run.json,tau_dev.parquet}
    "$work/targets"
    "$release/zoo_minilm/routing_dev.csv"
  )
  for file in "${weights[@]}"; do files+=("$snapshot/$file"); done
  for file in "${files[@]}"; do [[ -r "$file" ]] || fail "Missing staging input: $file"; done
  [[ ! -e "$bundle" ]] || fail "Archive already exists: $bundle"
  mkdir -p "$(dirname "$bundle")"
  partial=$(mktemp "$(dirname "$bundle")/.savio-bge-m3.XXXXXXXX")
  trap 'rm -f "$partial"' EXIT
  COPYFILE_DISABLE=1 tar -cf "$partial" "${files[@]}"
  mv "$partial" "$bundle"
  printf 'Savio transfer archive: %s\n' "$bundle"
  exit 0
fi

case "$stage" in
  encode|fit|full) ;;
  *) fail "Usage: bash scripts/savio_bge_m3.sbatch {stage|encode|fit|full}" ;;
esac

py="${PYTHON_BIN:-python3}"
command -v "$py" >/dev/null || fail "Activate your Savio Python environment or set PYTHON_BIN."
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS" MKL_NUM_THREADS="$OMP_NUM_THREADS"
export PYTHONUNBUFFERED=1
cache="${BGE_CACHE:-$release/cache_bge_m3_512}"
out="${BGE_OUT:-$release/zoo_bge_m3}"
prompts="$inputs/prompts_for_rep.parquet"
[[ -r "$prompts" ]] || fail "Run from the extracted bundle directory. Missing $prompts"

if [[ "$stage" != encode ]]; then
  for file in "$inputs/folds.csv" "$inputs/masked_for_quan.parquet" "$inputs/zoo_labels_dev.parquet" \
              "$mini/encoder.json" "$reference/run.json" "$reference/tau_dev.parquet"; do
    [[ -r "$file" ]] || fail "Missing comparison input: $file"
  done
  [[ ! -e "$out" ]] || fail "Comparison output exists: $out. Set BGE_OUT to a fresh path."
fi

if [[ "$stage" != fit ]]; then
  export HF_HUB_CACHE="${BGE_HF_CACHE:-$PWD/$release/hf/hub}"
  export HF_HUB_OFFLINE=1
  snapshot="$HF_HUB_CACHE/models--BAAI--bge-m3/snapshots/$revision"
  if [[ ! -d "$cache" ]]; then
    for file in "${weights[@]}"; do
      [[ -s "$snapshot/$file" ]] || fail "Missing offline encoder file: $snapshot/$file"
    done
    printf '%s  %s\n' "$weight_sha256" "$snapshot/pytorch_model.bin" | sha256sum -c -
    "$py" - <<'PY'
import torch
import transformers

version = torch.__version__.split("+")[0].split(".")
if tuple(map(int, version[:2])) < (2, 6):
    raise SystemExit("Use a CUDA build of PyTorch 2.6 or later for the pinned BGE-M3 weights.")
if not torch.cuda.is_available():
    raise SystemExit("CUDA is unavailable. Check the GPU request and the PyTorch environment.")
print(f"GPU: {torch.cuda.get_device_name(0)} | PyTorch {torch.__version__} | Transformers {transformers.__version__}")
PY
  fi
  "$py" -m nuisance encode --prompts "$prompts" --cache "$cache" \
    --encoder "$encoder" --revision "$revision" --pooling cls \
    --max-tokens 512 --batch-size "${BGE_BATCH_SIZE:-32}" --device cuda
fi

if [[ "$stage" != encode ]]; then
  [[ -r "$cache/encoder.json" ]] || fail "BGE-M3 embeddings are missing. Run the encode stage first."
  "$py" -m src.nuisance.zoo_difficulty \
    --prompts "$prompts" --folds "$inputs/folds.csv" \
    --manifest "$inputs/masked_for_quan.parquet" --zoo-labels "$inputs/zoo_labels_dev.parquet" \
    --reference "$reference" --minilm-cache "$mini" --encoder-cache "$cache" \
    --work "$work" --out "$out" --tag bge_m3
  printf 'Comparison files: %s/routing_dev.csv and %s/routing_dev_by_benchmark.csv\n' "$out" "$out"
fi
