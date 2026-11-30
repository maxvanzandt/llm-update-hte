# Difficulty and representation experiments

The completed runs use the development mask, folds and zoo labels from commit `0d03c1b`. The encoder comparisons use frozen 512-token MiniLM and BGE-M3 embeddings and share the MiniLM Claude nuisance targets. Their aggregate development scores are in [results/representation_runs](../results/representation_runs/). Each table reports estimates across three assignment settings and five seeds. Assignments reuse prompts across seeds.

| Table | Run |
|---|---|
| `minilm_initial_routing.csv`, `minilm_initial_difficulty.csv` | Benchmark-only ridge, benchmark with frozen text features, predicted zoo difficulty, and the original ψ-trained projection. |
| `projection_diagnostics.csv`, `projection_epoch_selection.csv` | Smaller regularized ψ projection at 30 epochs and with nested early stopping. Includes the measured-difficulty development diagnostic and the original controls. |
| `minilm_zoo_routing.csv`, `minilm_zoo_by_benchmark.csv` | Full MiniLM comparison of ridge difficulty prediction and an eight-output model trained on zoo model correctness. |
| `hellaswag_encoder_pilot.csv` | A paired MiniLM/BGE-M3 development pilot with 50 HellaSwag prompts from each of five published folds. |
| `bge_m3_zoo_routing.csv`, `bge_m3_zoo_by_benchmark.csv` | Full BGE-M3 comparison of ridge and the eight-output model on the same development prompts as MiniLM. Savio job `42402425`. |

The eight-output model uses a 16-unit tanh layer, a binary cross-entropy loss over the eight zoo models, and 12 epochs of AdamW with fixed seed 260. The mean predicted error rate is the difficulty input. The routing head uses benchmark and that scalar. It uses the same doubly robust targets and ridge specification for each encoder and difficulty predictor. Zoo labels used for training a difficulty predictor are restricted to its training folds. The measured-difficulty diagnostic supplies measured scores for the scored development fold.

## Full MiniLM runs

Keep the published `prompts_for_rep.parquet`, `folds.csv`, `masked_for_quan.parquet`, and `zoo_labels_dev.parquet` together. For the published results, use the bytes from `0d03c1b`. Run from the project root with the Python environment activated.

```bash
release=runs/real/zoo_0d03c1b
mkdir -p "$release/inputs"
for file in prompts_for_rep.parquet folds.csv masked_for_quan.parquet zoo_labels_dev.parquet; do
  git show "0d03c1b:data/$file" > "$release/inputs/$file"
done

export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
python -m nuisance encode \
  --prompts "$release/inputs/prompts_for_rep.parquet" --cache runs/real/cache512 \
  --max-tokens 512 --device cpu

inputs=(
  --prompts "$release/inputs/prompts_for_rep.parquet"
  --folds "$release/inputs/folds.csv"
  --manifest "$release/inputs/masked_for_quan.parquet"
  --zoo-labels "$release/inputs/zoo_labels_dev.parquet"
)

python -m src.nuisance.difficulty "${inputs[@]}" \
  --cache runs/real/cache512 --out "$release/minilm512"
python -m src.nuisance.projection_diagnostics "${inputs[@]}" \
  --cache runs/real/cache512 --reference "$release/minilm512" \
  --out "$release/projection_diagnostics"
python -m src.nuisance.zoo_difficulty "${inputs[@]}" \
  --minilm-cache runs/real/cache512 --encoder-cache runs/real/cache512 \
  --reference "$release/minilm512" --work "$release/zoo_work" \
  --out "$release/zoo_minilm" --tag minilm
```

The initial MiniLM run can also use its existing cache and `minilm512` output. The diagnostics and zoo comparison use the initial run's `run.json` and `tau_dev.parquet`. Per-prompt predictions, model weights and embedding caches live under `runs/`. The initial run's `tau_hat.parquet` contains held-out effect estimates in the evaluator format. The diagnostic and encoder comparison commands score development data.

## BGE-M3 on Savio

Use the pinned revision `5617a9f61b028005a4858fdac845db406aefb181`, CLS pooling, L2 normalization, and a 512-token limit. Stage `config.json`, `tokenizer.json`, `tokenizer_config.json`, `special_tokens_map.json`, `sentencepiece.bpe.model` and `pytorch_model.bin` under:

```text
runs/real/zoo_0d03c1b/hf/hub/models--BAAI--bge-m3/snapshots/5617a9f61b028005a4858fdac845db406aefb181/
```

From an existing local run, create the transfer archive with `bash scripts/savio_bge_m3.sbatch stage`. The archive contains the code, published input snapshot, reference estimates and offline weights. Transfer it to Savio using the [data transfer node](https://docs-research-it.berkeley.edu/services/high-performance-computing/user-guide/data/transferring-data/using-scp-savio/), then extract it into a working directory.

Activate a CUDA-enabled PyTorch environment (2.6 or later), with the project's other Python dependencies. Submit from the extracted directory. The example below uses the [Savio4 A5000 configuration](https://docs-research-it.berkeley.edu/services/high-performance-computing/user-guide/running-your-jobs/scheduler-examples/). Use the allocation, partition and QoS available to your account.

```bash
export PYTHON_BIN="$(command -v python)"
sbatch --account=YOUR_ACCOUNT --partition=savio4_gpu --gres=gpu:A5000:1 \
  --cpus-per-task=4 --qos=a5k_gpu4_normal scripts/savio_bge_m3.sbatch full
```

The `full` job creates the BGE-M3 cache and fits the two difficulty routing models. Use `encode` for a GPU encoding-only job and `fit` for CPU fitting from a completed BGE-M3 cache. The full comparison writes to `runs/real/zoo_0d03c1b/zoo_bge_m3/`. For a separate run, set `BGE_OUT` to a fresh output directory.

For the matched 250-prompt pilot, set `HF_HUB_CACHE` to the workspace cache, then run the following after the full MiniLM comparison.

```bash
export HF_HUB_CACHE="$PWD/runs/real/zoo_0d03c1b/hf/hub" HF_HUB_OFFLINE=1
python -m src.nuisance.encode_zoo_pilot
python -m src.nuisance.zoo_encoder_pilot
```
