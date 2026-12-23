#!/usr/bin/env bash
#SBATCH --job-name=stat260-bge-m3-embed
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --time=03:00:00
#SBATCH --output=runs/scf_bge_m3_%j.log
#
# BGE-M3 embeddings for all 36,497 prompts on an SCF GPU node.
# Adapted from scripts/savio_bge_m3.sbatch (encode stage only), with Quan's exact settings:
#   BAAI/bge-m3 @ 5617a9f61b028005a4858fdac845db406aefb181, CLS pooling, L2-normalized, 512 tokens.
# CPU estimate on the course machine: ~5 h (97 s per 200 prompts), hence the GPU job.
#
# Usage (from the repo root on SCF, stat260proj env with CUDA torch active):
#   sbatch scripts/scf_bge_m3_embed.sh            # encode + export
# Outputs (git-ignored): runs/real/cache_bge_m3_512/  and  data/emb_bgem3.parquet
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"

py="${PYTHON_BIN:-python}"
encoder="BAAI/bge-m3"
revision="5617a9f61b028005a4858fdac845db406aefb181"
weight_sha256="b5e0ce3470abf5ef3831aa1bd5553b486803e83251590ab7ff35a117cf6aad38"
prompts="data/prompts_for_rep.parquet"
cache="${BGE_CACHE:-runs/real/cache_bge_m3_512}"
out="${BGE_EMB_OUT:-data/emb_bgem3.parquet}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-$PWD/runs/hf/hub}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}" MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}" PYTHONUNBUFFERED=1

fail() { printf '%s\n' "$*" >&2; exit 1; }
[[ -r "$prompts" ]] || fail "Run from the repo root (missing $prompts)."
[[ ! -e "$cache" ]] || fail "Cache exists: $cache. Set BGE_CACHE to a fresh path."

"$py" - <<'PY'
import torch, transformers
v = tuple(map(int, torch.__version__.split("+")[0].split(".")[:2]))
if v < (2, 6):
    raise SystemExit("Use PyTorch 2.6 or later for the pinned BGE-M3 weights.")
if not torch.cuda.is_available():
    raise SystemExit("CUDA is unavailable. Check --gres=gpu:1 and that torch is a CUDA build.")
print(f"GPU: {torch.cuda.get_device_name(0)} | PyTorch {torch.__version__} | Transformers {transformers.__version__}")
PY

# Fetch the pinned weights (SCF nodes have internet), then verify Quan's checksum.
"$py" - "$revision" <<'PY'
import sys
from huggingface_hub import snapshot_download
snapshot_download("BAAI/bge-m3", revision=sys.argv[1], allow_patterns=[
    "config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
    "sentencepiece.bpe.model", "pytorch_model.bin"])
PY
snapshot="$HF_HUB_CACHE/models--BAAI--bge-m3/snapshots/$revision"
printf '%s  %s\n' "$weight_sha256" "$snapshot/pytorch_model.bin" | sha256sum -c -
export HF_HUB_OFFLINE=1

"$py" -m nuisance encode --prompts "$prompts" --cache "$cache" \
  --encoder "$encoder" --revision "$revision" --pooling cls \
  --max-tokens 512 --batch-size "${BGE_BATCH_SIZE:-32}" --device cuda

"$py" src/export_embeddings.py "$cache" "$out"
echo "Done: $cache and $out"
