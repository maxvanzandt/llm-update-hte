# Handoff spec: Max ↔ Quan

All files live in `data/`. Seed 260. Join everything on `prompt_id` (string).

`data/` is git-ignored except for four files: `prompts_for_rep.parquet`, `folds.csv` (section 1), `masked_for_quan.parquet` (section 3) and `zoo_labels_dev.parquet` (section 6b). Everything else in `data/` stays local.

## Rules

- **Models only ever see factual Y from the masked table, never paired scores.**
- **Learners train only on dev rows with non-null `Y`.** Test `Y` is null in `masked_for_quan.parquet` and is never used for fitting or tuning.
- `data/prompts_full.parquet` (the paired v1/v2 scores) and `data/masked.parquet` (masked table with test Y) are Max's only. They are for evaluation and are **never committed**.
- **Single source of truth for assignment: src/mask.py → data/masked_for_quan.parquet. Learner code must read T, Y, pi from that file and never re-mask.**

## Open TODOs

- **TODO (Quan): `scripts/run_local.sh complete` can re-mask.** If the manifest file is missing (and `MANIFEST` is unset), it runs `python -m src.causal mask` and trains on that output instead of `data/masked_for_quan.parquet`. Two things are wrong with that:
  - **It uses a different rule from `src/mask.py`:** settings `uniform` and `benchmark_dependent`, π from 0.2 to 0.8 across benchmarks in **alphabetical** order (not by difficulty), not recentered to 0.5 and not clipped, independent Bernoulli draws (not complete randomization within benchmark), and RNG `default_rng([seed, i])`.
  - **The default manifest falls back to `data/masked.parquet`** (Max's local file with test Y) when `masked_for_quan.parquet` is absent.

  `src/nuisance/` itself is clean: it reads T, Y and pi only through `read_handoff`, uses dev Y only, and its RNG is limited to minibatch shuffling. `scripts/savio.sbatch` and `scripts/smoke.sh` never call the `causal.py` masker; `smoke.sh` uses a synthetic fixture. Suggested fix: make `run_local.sh` fail if `data/masked_for_quan.parquet` is missing on real data, and limit `causal.py mask` to `--data-kind synthetic`.
- **Minor (Quan):** `run_local.sh` still looks for `handoff_for_quan.zip`. That zip was retired, and the inputs now come via `git pull`.

## Changelog

- **2026-11-30: Quan's learner branch merged** (`quan/learner-handoff`): `src/nuisance/`, `src/causal.py`, `src/routing.py`, `src/eda.py`, `scripts/`, `tests/`. scipy is pinned at 1.17.1.

- **2026-11-29: stratum re-split.** The dev/test split and the 5 dev folds were redone, stratified on `stratum` instead of `benchmark`. `folds.csv` and `prompts_for_rep.parquet` changed (assignments differ from the earlier benchmark-stratified version), so `git pull` and **refit anything built on the old folds**.

---

## 1. To Quan: prompts and folds

Get them with **`git pull`**. These are the only two files in `data/` that are tracked in git:

- `data/prompts_for_rep.parquet`: all 36.5k prompts, with the `kept` flag
- `data/folds.csv`: test = −1

Neither file contains any model scores.

### `data/prompts_for_rep.parquet`

One row per RouterBench prompt that has both Claude v1 and v2 scores (36,497 rows).

| column | type | notes |
|---|---|---|
| `prompt_id` | str | RouterBench `sample_id` (unique) |
| `group_id` | str | shared by exact duplicates after lowercasing + whitespace collapse |
| `benchmark` | str | `eval_name`, with all `mmlu-*` collapsed to `mmlu` |
| `subtask` | str | original `eval_name` |
| `prompt` | str | cleaned text: the stored list of turns, joined with blank lines |
| `kept` | bool | True for the 0/1-scored subset used in the analysis (28,590 rows) |
| `stratum` | str | split stratum (below); null when `kept == False` |

The `kept == False` rows (7,907) come from benchmarks with non-binary scores: grade-school-math (7,450), consensus_summary (362), mtbench (41), mtbench-math (20), mtbench-reference (19), chinese_idioms (15). They are included so they can be embedded (e.g. for representation pretraining). They have no fold and are never part of evaluation.

### `data/folds.csv`

Covers **kept prompts only** (28,590 rows).

| column | type | notes |
|---|---|---|
| `prompt_id` | str | |
| `split` | str | `dev` (80%) or `test` (20%) |
| `fold` | int | 0–4 within dev; **test = −1** |

The splits are grouped by `group_id` and stratified by `stratum` (StratifiedGroupKFold, seed 260). The test share is 0.189–0.206 in every stratum, and the dev folds have 4,573–4,575 prompts each.

**Stratum:** the MMLU subtask for MMLU prompts, otherwise the benchmark name. Strata with fewer than 25 kept prompts are merged. Small MMLU subtasks would go into `mmlu_other` (none currently qualify, since the smallest has 100 prompts). Small non-MMLU benchmarks are pooled into `small_other`: 10 Chinese tasks of 15–21 prompts each plus test-match (3), 183 prompts in total. This gives 70 strata, with a minimum size of 25.

---

## 2. From Quan: embeddings

`data/emb_<encoder>.parquet`

| column | type | notes |
|---|---|---|
| `prompt_id` | str | |
| `emb_0` … `emb_d` | float | one column per dimension |

Record each encoder below:

| encoder (`<encoder>` in filename) | model name / checkpoint | max length (tokens) | truncation side | pooling | normalization | dim | rows covered |
|---|---|---|---|---|---|---|---|
| `minilm` (`data/emb_minilm.parquet`) | `sentence-transformers/all-MiniLM-L6-v2` @ revision `c9745ed1d9f207416be6d2e6f8de32d1f16199bf` | 512, including special tokens (`--max-tokens 512`; the code default is 256) | right | attention-mask mean | L2 | 384 | all 36,497 prompts in `prompts_for_rep` (each distinct text encoded once) |

Source: `src/nuisance/encoding.py` (`python -m nuisance encode --max-tokens 512`), as used in `docs/REPRESENTATION_RUNS.md` (cache `runs/real/cache512`). The encoder sees prompt text only, with no benchmark label. `BAAI/bge-m3` is supported as an alternative and defaults to CLS pooling.

---

## 3. To Quan: masked table

`data/masked_for_quan.parquet` (via `git pull`; generated by `src/mask.py`). One row per kept prompt × setting × seed: 28,590 × 3 × 5 = 428,850 rows.

**Masking rule:** assignment probability increases with benchmark difficulty (estimated from non-Claude models), recentered to a 50/50 overall split, with complete randomization within benchmark.

- Benchmark difficulty d_b is the mean error rate of the 8 non-Claude RouterBench models on **dev** prompts of benchmark b. The models are WizardLM-13B, gpt-3.5-turbo, gpt-4, code-llama-34b, llama-2-70b, mistral-7b, mixtral-8x7b and Yi-34B; claude-v1, claude-v2 and claude-instant are excluded. Assignment uses the 24 benchmarks, not subtasks or strata.
- For each setting and seed, exactly round(n_b · π_b) prompts of benchmark b (dev and test together) are drawn uniformly at random for T = 1. Then Y = claude-v2 if T = 1, else claude-v1.

**Settings:**

| setting | π_b | realized range |
|---|---|---|
| `rand50` | 0.5 for everyone | 0.5 |
| `bench_strong` | benchmarks sorted easiest → hardest by d_b get evenly spaced raw π from 0.20 to 0.80. A constant shift c (+0.19) brings the prompt-weighted mean to exactly 0.5, then values are clipped to [0.1, 0.9] and c is re-solved after clipping | 0.39–0.90 (4 benchmarks clipped at 0.9) |
| `bench_mild` | same, with raw spacing 0.35–0.65 (c = +0.096, no clipping) | 0.45–0.75 |
| `diff_mild`, `diff_strong` | within-benchmark difficulty percentile, π = 0.3 + 0.4·pct and 0.1 + 0.8·pct. Implemented but **disabled** (undecided) | – |

**Seeds:** 260, 261, 262, 263, 264. Each (setting, seed) pair has its own RNG stream.

| column | type | notes |
|---|---|---|
| `prompt_id` | str | |
| `split` | str | `dev` / `test` |
| `fold` | int8 | copied from `folds.csv` (test = −1) |
| `stratum` | str | |
| `benchmark` | str | assignment level |
| `setting` | str | `rand50`, `bench_mild`, `bench_strong` |
| `seed` | int16 | 260–264 |
| `T` | int8 | 0 = v1, 1 = v2 (the observed arm) |
| `Y` | Int8 | observed 0/1 correctness under `T`; **null on the test split** |
| `pi` | float | true propensity π_b used to assign `T` |

Train only on rows with `split == "dev"` (equivalently, non-null `Y`) for the matching `setting` and `seed`.

---

## 4. From Quan: predictions

| column | type | notes |
|---|---|---|
| `prompt_id` | str | |
| `fold` | int | |
| `seed` | int | matches the masked table |
| `setting` | str | matches the masked table |
| `method` | str | representation / model name |
| `mu_v1` | float | predicted E[Y \| x, T = 0] |
| `mu_v2` | float | predicted E[Y \| x, T = 1] |

- **Dev rows:** out-of-fold. The prediction for fold k comes from a model fit on the other dev folds.
- **Test rows:** come from models fit on all of dev.
- Each model is trained only on dev rows of `masked_for_quan.parquet` with non-null `Y`, for the matching `setting` and `seed`.
- Return one row per prompt (dev and test) × setting × seed × method.

---

## 5. Causal side: estimation and evaluation (Max)

`bash run_causal.sh` runs `dummy_predict → estimate (bench, bench_subject) → evaluate`. It needs `data/masked.parquet` and `data/prompts_full.parquet` from `src/audit.py` and `src/mask.py`.

**Plugging in Quan's predictions:** pass the file to `estimate.py`, then re-run `evaluate.py`:

```bash
python src/estimate.py --preds data/preds_quan.parquet --features bench
python src/estimate.py --preds data/preds_quan.parquet --features emb:data/emb_minilm.parquet
python src/evaluate.py
# or: PREDS=data/preds_quan.parquet EMB=data/emb_minilm.parquet bash run_causal.sh
```

The predictions file must have exactly the section 4 columns, in order (`prompt_id, fold, seed, setting, method, mu_v1, mu_v2`). It must cover every kept prompt (dev and test) for every setting × seed × method, and its folds must match `folds.csv`. `estimate.py` checks all of this. Results from several prediction files accumulate in `data/tau_hat.parquet`, keyed by (method, estimator, features), so method names must be unique across files. `bench_mean` is reserved for the reference router.

**Learners that output τ̂ directly** (e.g. `src/nuisance/difficulty.py`, which writes `tau_hat.parquet`) skip `estimate.py`. Merge their test file with `python src/append_tau.py <tau_hat.parquet>`, then run `python src/evaluate.py`. `append_tau.py` checks:
- the exact evaluator columns;
- coverage of every test prompt for every setting × seed;
- test prompts only;
- no use of the reserved name `bench_mean`.

Their DR nuisance and final stage are the learner's own, not `estimate.py`'s shared ridge. `zoo_difficulty.py` and `projection_diagnostics.py` write dev outputs only. Their held-out τ̂ now comes from `src/heldout.py` (section 7).

**Guards (`src/causal_io.py`):**
- Estimation reads T, Y and pi only from `data/masked.parquet`, and test Y is nulled on load.
- Every fit asserts that its rows are dev rows with a factual Y.
- Any file named `prompts_full.parquet`, or containing `y_v1`/`y_v2`, is refused.
- Paired scores can be read only from `src/evaluate.py`, and only for test prompts.
- These guards are tested in `tests/test_causal_side.py`.

**Estimators** (`src/estimate.py`; output `data/tau_hat.parquet`, test prompts only, columns `prompt_id, setting, seed, method, estimator, features, tau_hat`):
- `plugin`: τ̂ = mu_v2 − mu_v1. This doesn't depend on the final-stage features, so `features = "none"`.
- `dr`: ψ = mu_v2 − mu_v1 + T(Y − mu_v2)/π − (1−T)(Y − mu_v1)/(1−π) on dev, using out-of-fold mu and the stored pi. Then ridge of ψ on the features, with alpha chosen by 5-fold CV over the fixed grouped dev folds (`RidgeCV`, alphas 10^-3 to 10^4), predicting test.
- Features: `bench` (one-hot benchmark), `bench_subject` (one-hot stratum), or `emb:<file>` (embeddings + one-hot benchmark). All methods use the same regressor and features.

**Dummy predictors** (`src/dummy_predict.py` → `data/preds_dummy.parquet`, in the section 4 format):
- `const`, `bench_mean` and `bench_subject_mean` are per-arm cell means of factual dev Y.
- Fallback when a cell has no observations for an arm: stratum, then benchmark, then global.
- Dev predictions are out-of-fold; test predictions come from a fit on all of dev.

**Evaluation outputs** (`src/evaluate.py`, test prompts only, D = y_v2 − y_v1):

| file | contents |
|---|---|
| `results/eval_long.csv` | One row per setting × seed × method × estimator × features. Columns: routing accuracy, always-v1/v2, oracle, gap closed, share routed to v2, mean τ̂, mean D, bottom-10% D (overall and within-benchmark), RMSE, Δ vs reference with 95% bootstrap CIs (accuracy, bottom-10% D) |
| `results/eval_summary.csv` | The same metrics as mean and sd over the 5 seeds, plus mean CI bounds and the number of seeds whose CI excludes 0 |
| `results/eval_checks.txt` | Sanity checks and notes |
| `results/estimate_diagnostics.csv` | Per fit: ψ mean/sd, chosen alpha, n |

Definitions:
- **Routing:** route to v2 if τ̂ ≥ 0 (ties at exactly 0 go to v2).
- **Reference router:** `bench_mean` × `dr` × `bench`. Gap closed = (acc − acc_ref)/(oracle − acc_ref).
- **Bottom-10%:** the ⌈10%⌉ lowest τ̂, with ties broken by a fixed random key (seed 260). The within-benchmark version takes ⌈10%⌉ of each benchmark and pools them.
- **Bootstrap:** 2,000 resamples of test prompts (seed 260), with the same resamples for every row.

---

## 6. Learned representations

[Representation runs](../REPRESENTATION_RUNS.md) lists the implemented ψ projection, predicted zoo difficulty, early-stopping diagnostics and encoder comparisons.

The initial ψ and difficulty fits follow the existing fold contract:
- Dev predictions are out-of-fold: fold k comes from a fit on the other dev folds.
- Test predictions come from a fit on all of dev.
- Training uses only dev rows of `masked_for_quan.parquet` with non-null Y, for the matching `setting` and `seed`.
- No re-masking (see Rules).
- Test-time input is prompt text + benchmark only.

### 6a. ψ-trained projection (`method = psi_projection`)

- **Architecture:** the same projection as `projection`/`cfr` (shared linear text layer + tanh → z), with the one-hot benchmark as an additional input to the output head.
- **Target:** the DR pseudo-outcome ψ = mu_v2 − mu_v1 + T(Y − mu_v2)/π − (1−T)(Y − mu_v1)/(1−π). It uses the known π (`pi` column) and mu that are themselves **out-of-fold**: the mu for a training prompt must come from a nuisance model that never saw that prompt. When fitting the projection for fold k, compute ψ only on the training folds, using nuisance predictions cross-fitted within those folds.
- **Loss:** squared error (ψ − τ̂)². The output is τ̂ directly.
- **Outputs:**
  - Direct effect estimates in `tau_hat.parquet` in the evaluator format. Use `tau_dev.parquet` for out-of-fold development estimates.
  - The learned representation z for each prompt (see 6c).

### 6b. Proposed joint model-zoo auxiliary training (`method = zoo_aux`)

The implemented zoo learners predict difficulty from text in a separate stage. The joint outcome and auxiliary objective below is a proposed extension.

- **Architecture:** the shared projection z feeds the main outcome heads (mu_v1, mu_v2, factual loss as in `projection`) plus an auxiliary multi-task head. The auxiliary head predicts the 8 non-Claude models' 0/1 outcomes (WizardLM-13B, gpt-3.5-turbo, gpt-4, code-llama-34b, llama-2-70b, mistral-7b, mixtral-8x7b, Yi-34B), with a summed binary cross-entropy and a fixed weight.
- **Auxiliary labels** are used on **training prompts only**, never for held-out-fold or test prompts. At prediction time the auxiliary head is ignored, and the input is text + benchmark only.
- **Label source:** the auxiliary labels are not in Quan's current inputs. They are in `data/zoo_labels_dev.parquet` (via `git pull`; generated by `src/zoo_labels.py`): `prompt_id`, the 8 model columns (int8 0/1) and `difficulty` = 1 − mean of the 8, for the 22,872 kept dev prompts only. Test-prompt labels are never shipped.
- **Motivation:** see `results/diagnostics/SUMMARY.md` §3. The capability profile closes about 20–24% of the bench-only → oracle gap on dev, as an upper bound.
- **Outputs:** predictions in the section 4 format (mu_v1, mu_v2), plus representations (6c).

### 6c. Representation file (both learners)

`data/rep_<method>.parquet` with columns `prompt_id, fold, seed, setting, method, z_0 … z_k`:
- One row per kept prompt × setting × seed.
- Dev rows hold the out-of-fold z, from the model that did not train on that fold. Test rows (fold −1) come from the model fit on all of dev.
- Max uses these as final-stage features. `estimate.py --features emb:<file>` currently expects one embedding per `prompt_id`, so it will need a small extension to key on (prompt_id, setting, seed) before these files can plug in.

---

## 7. Held-out representation learners, text final stage, anchored learner (Max, 2026-11-30)

Branch `max/heldout-and-anchored`. Quan's `src/nuisance/` and `scripts/` are imported unchanged, not modified.

**Embedding files** (git-ignored, regenerate as shown):

| file | contents | how |
|---|---|---|
| `data/emb_minilm512.parquet` | `prompt_id, emb_0…emb_383`, all 36,497 prompts | `python src/export_embeddings.py runs/real/cache512 data/emb_minilm512.parquet`. The cache comes from `python -m nuisance encode --max-tokens 512` (MiniLM @ `c9745ed…`, mean pooling, L2) and is verified by Quan's `load_cache` |
| `data/emb_bgem3.parquet` | `prompt_id, emb_0…emb_1023` | **Not yet run.** The CPU estimate is about 5 h (97 s per 200 prompts), so it runs on SCF: `sbatch scf/bge_m3_embed.sh` (BGE-M3 @ `5617a9f…`, CLS pooling, L2, 512 tokens, weight SHA-256 checked) |

**New code (Max):**
- **`src/export_embeddings.py`:** encoder cache → embedding parquet.
- **`src/heldout.py`:** test-set τ̂ for Quan's dev-only learners, mirroring `difficulty.py`'s fold == −1 branch.
  - Fits on all of dev and predicts test. The ψ target is all-dev ψ with out-of-fold MiniLM `frozen` mu. Zoo labels are used on dev training rows only.
  - It refuses a manifest that carries test Y, and refuses paired-score files.
  - Validation: rerunning his ridge difficulty predictor through this path reproduces `difficulty.py`'s test `predicted_difficulty` exactly (max |diff| 0).
- **`src/estimate.py`:** gains `--methods` (choose the nuisance methods), short embedding labels (`emb:<file stem>`), and `--final anchored`.
- **`src/append_tau.py`:** checks and merges direct τ̂ files (section 5).

**Method names in `data/tau_hat.parquet`:**

| method | estimator | features | what |
|---|---|---|---|
| `benchmark_dr`, `minilm_ridge_dr`, `predicted_difficulty`, `psi_projection` | dr | as written by `difficulty.py` | Quan's `difficulty.py` held-out output, merged with `append_tau.py` |
| `q_zoo_minilm` | dr | `bench_zoo_difficulty_minilm` | zoo-difficulty net (`zoo_mlp`) → `difficulty_effect`, held-out (`heldout.py`) |
| `q_psi_small_l2_30` | dr | `bench_psi_projection_small` | regularized ψ projection (width 8, text L2 0.05), 30 epochs, held-out |
| `q_psi_small_l2_early` | dr | `bench_psi_projection_small` | same, early-stopped epoch (see below) |
| `bench_mean` | dr | `emb:emb_minilm512` | equal-footing text final stage: `bench_mean` nuisance, ridge of ψ on [MiniLM-512, benchmark one-hot] |
| `bench_mean` | anchored | `emb:emb_minilm512` | benchmark-anchored learner (below) |

- **Early stopping for `q_psi_small_l2_early`:** Quan's tuning-fold rule is `(i + 1) % n` for outer fold i. With test as outer position −1, that gives tuning fold 0. The epoch chosen on fold 0 is then read from the all-dev refit. Chosen epochs are in `results/heldout_psi_epochs.csv`.
- **BGE-M3 rows** (`q_zoo_bge_m3`, `q_ridge_bge_m3`, emb/anchored on `emb:emb_bgem3`): pending the SCF embeddings. Then run `python src/heldout.py --encoder minilm=runs/real/cache512 --encoder bge_m3=<cache> --reference runs/real/zoo_0d03c1b/minilm512 --out <file>` followed by `append_tau.py`, and the `estimate.py` commands in `run_causal.sh`.

**Anchored learner** (`estimate.py --features emb:<file> --final anchored`): τ̂(x) = m_b + λ·g(x).
- **m_b** is the benchmark router itself: the bench one-hot `RidgeCV` used for `bench_mean` DR [bench]. So λ = 0 reproduces `bench_mean` DR [bench] exactly (tested).
- **g** is a ridge of ψ − m_b on the standardized embedding.
- **Tuning:** λ ∈ {0, 0.1, 0.25, 0.5, 1} and g's α ∈ 10^0…10^6 minimize out-of-fold ψ MSE over the 5 grouped dev folds, with m_b refit inside each fold. Ties go to the smaller λ.
- **Output:** the chosen λ, α and the CV MSE vs λ = 0, per setting × seed, are in `results/anchored_lambda.csv`.

**Results:** `results/eval_representations.csv` (focused per-world table), plus `eval_long.csv` and `eval_summary.csv`.
