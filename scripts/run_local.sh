#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

stage="${1:-full}"
py="${PYTHON_BIN:-.venv/bin/python}"
input="${DATA_DIR:-data}"
output="${RUN_DIR:-runs/real}"
source_path="${ROUTERBENCH_SOURCE:-}"
threads="${OMP_NUM_THREADS:-4}"
data_kind=real
encoder=(--embeddings-out "$input/emb_minilm.parquet")

case "$stage" in
  setup)
    if [[ -z "${PYTHON_BIN:-}" && ! -x "$py" ]]; then
      python3 -m venv --system-site-packages .venv
    fi
    exec "$py" -m pip install -r requirements.txt
    ;;
  smoke|smoke-complete|encode|baseline|full|complete) ;;
  *) echo "Usage: bash scripts/run_local.sh [setup|smoke|smoke-complete|encode|baseline|full|complete] [handoff.zip]" >&2; exit 2 ;;
esac

if [[ -z "${PYTHON_BIN:-}" && ! -x "$py" ]]; then py=python3; fi
if [[ "$stage" == smoke ]]; then
  PYTHON_BIN="$py" exec bash scripts/smoke.sh "${RUN_DIR:-runs/synthetic-mac}" handoff
fi
if [[ "$stage" == smoke-complete ]]; then
  stage=complete
  data_kind=synthetic
  output="${RUN_DIR:-runs/synthetic-complete}"
  input="$output/data"
  "$py" scripts/synthetic_fixture.py "$output/source" --routerbench
  source_path="$output/source/synthetic_routerbench.parquet"
  encoder=(--encoder synthetic-hash --max-tokens 10 --embeddings-out "$input/emb_synthetic_hash.parquet")
  threads=1
fi
export OMP_NUM_THREADS="$threads" OPENBLAS_NUM_THREADS="$threads" MKL_NUM_THREADS="$threads"
prompts="$input/prompts_for_rep.parquet"
folds="$input/folds.csv"
paired="$input/prompts_full.parquet"
default_manifest="$input/masked.parquet"
if [[ -f "$input/masked_for_quan.parquet" ]]; then default_manifest="$input/masked_for_quan.parquet"; fi
manifest="${MANIFEST:-$default_manifest}"
if [[ "$data_kind" == synthetic ]]; then manifest="$input/masked.parquet"; fi

archive="${2:-$input/handoff_for_quan.zip}"
if [[ $# -lt 2 && ! -f "$archive" && -f "$HOME/Downloads/handoff_for_quan.zip" ]]; then
  archive="$HOME/Downloads/handoff_for_quan.zip"
fi
if [[ "$data_kind" == synthetic ]]; then archive=""; fi
if [[ -f "$archive" ]]; then
  "$py" - "$archive" "$input" <<'PY'
from pathlib import Path, PurePosixPath
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from zipfile import ZipFile
import os
import sys

archive, target = map(Path, sys.argv[1:])
wanted = {"prompts_for_rep.parquet", "folds.csv"}
with ZipFile(archive) as bundle:
    members = {}
    for member in bundle.infolist():
        name = PurePosixPath(member.filename).name
        if member.is_dir() or name not in wanted:
            continue
        if name in members:
            raise SystemExit(f"Archive contains multiple copies of {name}: {archive}")
        members[name] = member
    missing = wanted - members.keys()
    if missing:
        raise SystemExit(f"Archive is missing {', '.join(sorted(missing))}: {archive}")

    target.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target) as temp:
        for name, member in members.items():
            destination = target / name
            if destination.exists():
                continue
            staged = Path(temp) / name
            with bundle.open(member) as source, staged.open("wb") as stream:
                copyfileobj(source, stream)
            try:
                os.link(staged, destination)
            except FileExistsError:
                continue
            print(f"Extracted {destination}")
PY
elif [[ $# -ge 2 ]]; then
  echo "Handoff archive not found: $archive" >&2
  exit 1
fi

if [[ "$stage" == complete && ( ! -f "$prompts" || ! -f "$folds" || ! -f "$paired" ) ]]; then
  if [[ -f "$prompts" || -f "$folds" || -f "$paired" ]]; then
    echo "Incomplete audit in $input. Supply the missing audit files or use a fresh DATA_DIR for a new audit." >&2
    exit 1
  fi
  audit=(--data-dir "$input" --results-dir "$output/audit")
  if [[ -n "$source_path" ]]; then audit+=(--source "$source_path"); fi
  "$py" -m src.audit "${audit[@]}"
fi

if [[ ! -f "$prompts" ]]; then
  echo "Missing $prompts. Get Max's handoff_for_quan.zip and pass its path to this script." >&2
  exit 1
fi

base=(--prompts "$prompts" --cache "$output/cache" --device cpu)
if [[ "$stage" == complete && ! -f "$manifest" && ( -z "${MANIFEST:-}" || "$data_kind" == synthetic ) ]]; then
  masking=(mask --prompts "$prompts" --folds "$folds" --paired "$paired"
           --data-kind "$data_kind" --out "$output/masking")
  if [[ "$data_kind" == synthetic ]]; then masking+=(--seeds 260 261 262); fi
  "$py" -m src.causal "${masking[@]}"
  manifest="$output/masking/masked.parquet"
fi
"$py" -m nuisance encode "${base[@]}" "${encoder[@]}"
if [[ "$stage" == encode ]]; then exit 0; fi

missing=0
for path in "$folds" "$manifest"; do
  if [[ ! -f "$path" ]]; then
    echo "Missing $path. Embeddings are ready and can be reused when the fitting inputs arrive." >&2
    missing=1
  fi
done
if [[ "$missing" == 1 ]]; then exit 1; fi

fit=(fit "${base[@]}" --manifest "$manifest" --folds "$folds" --predict-test --data-kind "$data_kind")
"$py" -m nuisance "${fit[@]}" --methods frozen --first-config --out "$output/first_baseline"
if [[ "$stage" == full || "$stage" == complete ]]; then
  "$py" -m nuisance "${fit[@]}" --out "$output/full"
fi
if [[ "$stage" == complete ]]; then
  causal=(--prompts "$prompts" --folds "$folds" --data-kind "$data_kind")
  "$py" -m src.causal cate "${causal[@]}" --cache "$output/cache" --masked "$manifest" \
    --nuisance "$output/full/predictions.parquet" --out "$output/cate"
  "$py" -m src.causal evaluate "${causal[@]}" --paired "$paired" \
    --predictions "$output/cate/heldout_predictions.parquet" --out "$output/evaluation"
fi
