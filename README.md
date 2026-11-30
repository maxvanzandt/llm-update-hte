# llm-update-hte
Heterogeneous effects of LLM version updates (Claude v1 -> v2) on RouterBench, comparing frozen vs. CATE-trained text representations

## Reproducibility

```bash
conda env create -f environment.yml
conda activate stat260proj
python src/audit.py
```

pip/venv users can use `pip install -r requirements.txt` (Python 3.11) instead.

- All randomness uses seed 260.
- Data files other than `data/prompts_for_rep.parquet`, `data/folds.csv` and `data/masked_for_quan.parquet` are not in git; `python src/audit.py` regenerates them from RouterBench (and `python src/mask.py` regenerates the masked tables).
- Audit splits use seed 260. Factual assignment uses the seeds in the published mask.
- The published learner inputs are `data/prompts_for_rep.parquet`, `data/folds.csv` and `data/masked_for_quan.parquet`. Keep generated embeddings, predictions and paired scores local.
- GPU note: environment.yml installs CPU torch. For GPU training, install the CUDA build of the same torch version from pytorch.org.

## RouterBench audit and exploration

Run `python -m src.eda --prompts data/prompts_for_rep.parquet --folds data/folds.csv` for the benchmark mix, prompt lengths and duplicate groups in the published split. To rebuild the audit from a local zero-shot export and reuse the published folds, run `python -m src.audit --source data/routerbench_0shot.pkl --fixed-folds data/folds.csv --data-dir runs/audit/data --results-dir runs/audit/results`.

The [EDA notebook](notebooks/routerbench_eda.ipynb) generates tables and charts for the published folds. It requires the official zero-shot pickle at `data/routerbench_0shot.pkl` and a notebook environment with Matplotlib.

See [representation experiments](docs/REPRESENTATION_RUNS.md) for the ψ projection, zoo difficulty, BGE-M3 pilot and full Savio job.

## Prompt embeddings and outcome models

The pipeline exports one pair of out-of-fold expected correctness scores per development prompt, assignment scheme, seed and method. The Parquet handoff can also include test-prompt predictions from models fit on all development rows. `mu_v1` corresponds to Claude v1 (`A=0`) and `mu_v2` to Claude v2 (`A=1`). The teammate running the common doubly robust estimator can join these predictions to the factual manifest.

### Input contract

The project handoff uses these files under `data/`.

| File | Fields used |
|---|---|
| `prompts_for_rep.parquet` | `prompt_id,prompt,benchmark`. The full prompt table is eligible for encoding. |
| `folds.csv` | `prompt_id,split,fold`. This supplies the kept IDs and fixed folds. Test uses fold `-1`. |
| `masked_for_quan.parquet` | `prompt_id,fold,setting,seed,T,Y,pi`. Pass its actual path with `--manifest` and the fold map with `--folds`. The join checks fold identity and complete development coverage for each setting and seed. |

The original CSV interface remains available when `--folds` is omitted. String keys preserve leading zeros and benchmark names such as `NA`. Quote CSV prompt text that contains commas or newlines.

| File | Required columns | Unit and checks |
|---|---|---|
| `inputs/prompts.csv` | `prompt_id,prompt_text,benchmark` | One nonempty row per distinct ID. Additional prompts, including test prompts, can appear in the unsupervised cache. |
| `inputs/manifest.csv` | `prompt_id,split,fold,assignment_scheme,seed,A,Y,e` | One row per ID, scheme and seed. Every ID must join to the prompt table. Supply the fixed split, folds, assignments and propensities. |

Use `split=dev` for development and `split=test` for held-out rows. Configure different spellings with `--dev-label` and `--heldout-label`. A development-only manifest is also valid. Test rows may leave `fold,A,Y,e` blank. Only development rows enter supervised preprocessing, fitting and factual validation diagnostics. The original CSV interface exports development predictions. In the Parquet handoff, `--predict-test` uses test IDs and folds from the fold map and test covariates from the prompt table. Its additional fits train on all of development.

For the binary correctness subset, supply `A` and `Y` in {0,1} and `0 < e < 1`. Each fold complement must contain both assignments. The excluded fold may contain a single arm. Supply the agreed subset upstream. For a deliberately selected bounded fractional score, `--outcome fractional` allows [0,1] targets and uses the same sigmoid mean model and fractional cross-entropy. Propensities are validated and remain available to the teammate in the manifest.

### Methods

The default encoder is a pinned revision of `sentence-transformers/all-MiniLM-L6-v2`. It embeds prompt text alone, with right truncation at 256 tokens including special tokens, attention-mask mean pooling and L2 normalization. Each distinct text goes through the frozen model once, even if multiple prompt IDs share it. Token lengths before truncation determine the per-benchmark truncation counts, measured in prompt IDs. Override the model, immutable revision, token limit, pooling and batch size with the encoding flags. BGE-M3 defaults to CLS pooling. The cache contains the CPU float32 matrix `embeddings.npy`, its row order in `prompt_ids.json`, and settings, counts and checksums in `encoder.json`. Encoding follows the [model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2).

For each scheme, seed and excluded development fold, fit a new standardization of text features and a one-hot benchmark encoder on the complementary folds. An unseen benchmark maps to all zeros. The three text-based methods receive the same standardized text and benchmark covariates.

| Method | Predictor and training objective |
|---|---|
| `benchmark_only` | The frozen baseline's two regularized logistic regressions using only the one-hot benchmark. This reference can run before embeddings are available. |
| `frozen` | Two independent logistic regressions. In each arm, minimize mean factual log loss plus `ridge / 2` times the squared parameter norm. Regularizing the intercept also gives finite estimates when every training outcome in one arm is identical. |
| `projection` | A shared linear text layer with tanh activation produces 32 features. Concatenate the one-hot benchmark with these features. Two linear output heads produce logits. Optimize the mean binary cross-entropy of the assigned head using AdamW. |
| `cfr` | The same projection, heads, initialization, batch order and factual loss. Add a configurable weight times the squared maximum mean discrepancy (MMD) between the two arms' projected text features. |

For a batch with projected vectors $z_i$, the CFR term is $\lambda\lVert\bar z_1-\bar z_0\rVert_2^2$. This is the biased empirical squared MMD with linear kernel $k(u,v)=u^\top v$. It balances projected feature means. Benchmark enters the heads separately. Each epoch randomly partitions each arm across batches, visiting each training row once and including both arms in every batch. Small arms may require batches larger than the target size. The diagnostic MMD is calculated once over the whole training fold with the final weights. The unpenalized model calls the same function with $\lambda=0$.

All methods have one prespecified configuration and zero tuning trials. Neural fits use 30 epochs without early stopping. No validation outcomes select preprocessing, parameters, epoch or method. The baseline uses L-BFGS to convergence. Set JSON overrides with `fit --config path/to/settings.json`. For example, `{"mmd_weight": 0.05, "epochs": 20}`. Each export records all actual settings, seeds, package versions, code hashes and input fingerprints.

For a development-only reference, run `fit --methods benchmark_only` with the prompt, fold, and masked tables. The reference needs no embedding cache. After encoding, pass `--methods benchmark_only frozen projection cfr` to compare all four with the same inputs and folds.

### Reproduce the synthetic CPU run

The fixture uses a deterministic hash encoder and runs offline. The first command tests the original CSV contract, and the second tests Max’s Parquet handoff. To exercise the local audit, mask, fit and evaluation on synthetic inputs, run `bash scripts/run_local.sh smoke-complete`.

```bash
bash scripts/smoke.sh runs/synthetic-csv csv
bash scripts/smoke.sh runs/synthetic-max-handoff handoff
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m unittest discover -s tests -v
```

### Run on the published inputs

Use the same cache for every method, setting and seed. The first fit below exports one frozen baseline configuration before the full experiment. Replace `--first-config` with `--scheme NAME --seed SEED` to select a specific configuration.

```bash
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4

python -m nuisance encode \
  --prompts data/prompts_for_rep.parquet --cache runs/real/cache512 \
  --max-tokens 512 --embeddings-out data/emb_minilm_512.parquet --device cpu

python -m nuisance fit --prompts data/prompts_for_rep.parquet --cache runs/real/cache512 \
  --manifest data/masked_for_quan.parquet --folds data/folds.csv --predict-test \
  --methods frozen --first-config --out runs/real/minilm512_baseline

python -m nuisance fit --prompts data/prompts_for_rep.parquet --cache runs/real/cache512 \
  --manifest data/masked_for_quan.parquet --folds data/folds.csv --predict-test \
  --methods benchmark_only frozen projection cfr --out runs/real/minilm512_full
```

For Savio, use the CUDA-compatible PyTorch build in the cluster environment. Make the pinned weights available to the compute job in its Hugging Face cache or copy the complete matching embedding cache and Parquet export from your Mac. Set `--device cuda` for GPU encoding and the learned models.

Alternatively, submit the batch script from the repository root in the prepared environment. Account and partition are submission parameters. The example resource flags follow Berkeley's Savio4 A5000 configuration. Set the account to your allocation and choose the GPU, CPU and QoS flags appropriate for your partition. [Savio scheduler examples](https://docs-research-it.berkeley.edu/services/high-performance-computing/user-guide/running-your-jobs/scheduler-examples/)

```bash
export SAVIO_ACCOUNT=your_allocation SAVIO_PARTITION=savio4_gpu
export PYTHON_BIN="$(command -v python3)" MAX_TOKENS=512
sbatch --account="$SAVIO_ACCOUNT" --partition="$SAVIO_PARTITION" \
  --gres=gpu:A5000:1 --cpus-per-task=4 --qos=a5k_gpu4_normal scripts/savio.sbatch full
```

The `full` job runs encoding, publishes the first baseline, then runs the full experiment. Use the stage `encode` or `baseline` to stop earlier. Use `PROMPTS`, `MANIFEST`, `FOLDS`, `EMBEDDINGS_OUT` and `RUN_DIR` for different paths. Use `MODEL_CONFIG` for model settings and `DEV_LABEL` and `HELDOUT_LABEL` for split labels. To run the original CSV workflow on Savio, set `HANDOFF_FORMAT=csv` and provide the two CSV paths with `PROMPTS` and `MANIFEST`. A rerun verifies and reuses matching snapshots. Changed data or settings require a new output path. Each directory appears only after its contents have been written successfully.

Use a different `RUN_DIR` and `EMBEDDINGS_OUT` for each encoder. With `MAX_TOKENS=512`, set the encoder variables as follows.

| Encoder | `ENCODER` | `ENCODER_REVISION` | `ENCODER_POOLING` |
|---|---|---|---|
| MPNet | `sentence-transformers/all-mpnet-base-v2` | `e8c3b32edf5434bc2275fc9bab85f82640a19130` | `mean` |
| BGE-M3 | `BAAI/bge-m3` | `5617a9f61b028005a4858fdac845db406aefb181` | `cls` |

### Teammate handoff

| File under `runs/real/minilm512_full/` | How to use it |
|---|---|
| `predictions.parquet` | Columns are `prompt_id,fold,seed,setting,method,mu_v1,mu_v2`. For a selected method, join on `prompt_id,fold,seed,setting`. Fold `-1` marks test predictions. The original CSV column names are also available in `predictions.csv`. |
| `fold_diagnostics.csv` | One row per method, scheme, seed and fold, with arm counts, training/prediction ID overlap, and excluded-fold factual log loss by arm. Empty development arm losses indicate zero validation rows in that arm. Test predictions have no factual diagnostics. Projection rows include final training MMD squared and its weighted value. |
| `run.json` | Data kind, fixed settings, actual configurations, encoder provenance, row counts, code and file checksums. |

For an integration check, the Parquet files under `runs/synthetic-max-handoff/` match the synthetic inputs in its `input/` directory. Max retains the paired outcomes and owns CATE fitting and held-out evaluation.

## Matched routing comparison

For each setting and seed, both rules fit ridge regression on the same development AIPW targets computed from the frozen MiniLM outcome predictions. One rule uses benchmark and the other uses benchmark plus the 512-token MiniLM embeddings. Both choose Claude v2 for a positive effect estimate and Claude v1 otherwise.

```bash
python3 -m src.routing fit \
  --prompts data/prompts_for_rep.parquet --folds data/folds.csv \
  --masked data/masked_for_quan.parquet --cache runs/real/cache512 \
  --nuisance runs/real/minilm512_full/predictions.parquet --out runs/real/router512_fit

python3 -m src.routing evaluate \
  --prompts data/prompts_for_rep.parquet --folds data/folds.csv \
  --decisions runs/real/router512_fit/decisions.parquet --paired data/prompts_full.parquet \
  --out runs/real/router512_evaluation
```

The fit command records held-out decisions and checksums before scoring. The evaluation reports paired accuracy gains, wins and losses on switches, and oracle headroom overall and by benchmark. The overall 95% percentile interval resamples normalized prompt groups 2,000 times with both fitted rules fixed. The test set is shared across settings.

For the secondary comparison, add `--representation-learners` to the fit command and use a separate output directory such as `runs/real/router512_learners_fit`. The fit adds one text router each for the learned projection and CFR. They use the same final MiniLM features, ridge penalty, and decision threshold as the frozen outcome-model router. Each uses AIPW targets from its own out-of-fold outcome predictions. The benchmark-only reference still uses targets from the frozen outcome models. Point the evaluation command to the new decisions and a separate output directory. Its `vs_frozen.csv` reports the paired change from each learned outcome model, with frozen outcome models as the reference.
