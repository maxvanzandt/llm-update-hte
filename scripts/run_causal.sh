#!/usr/bin/env bash
# Causal side, pipeline steps 4-5: predictions -> CATE estimates -> evaluation.
# Run from the repo root with the stat260proj env active (or set PYTHON).
# Prereqs: python src/audit.py && python src/mask.py  (data/masked.parquet, data/prompts_full.parquet)
#
#   bash scripts/run_causal.sh                       # dummy predictors end to end
#   PREDS=data/preds_quan.parquet bash scripts/run_causal.sh   # also estimate from Quan's predictions
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-python}"

"$PY" src/dummy_predict.py
for feat in bench bench_subject; do
  "$PY" src/estimate.py --preds data/preds_dummy.parquet --features "$feat"
done
# text in the final stage, on the bench_mean nuisance (needs data/emb_minilm512.parquet; see HANDOFF section 7)
for emb in data/emb_minilm512.parquet data/emb_bgem3.parquet; do
  if [[ -f "$emb" ]]; then
    "$PY" src/estimate.py --preds data/preds_dummy.parquet --methods bench_mean --features "emb:$emb"
    "$PY" src/estimate.py --preds data/preds_dummy.parquet --methods bench_mean --features "emb:$emb" --final anchored
  fi
done
if [[ -n "${PREDS:-}" ]]; then
  for feat in bench bench_subject ${EMB:+emb:$EMB}; do
    "$PY" src/estimate.py --preds "$PREDS" --features "$feat"
  done
fi
"$PY" src/evaluate.py
