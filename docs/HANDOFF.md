# Handoff spec: Max ↔ Quan

All files live in `data/`. Seed 260. Join everything on `prompt_id` (string).

`data/` is git-ignored except for three files: `prompts_for_rep.parquet`, `folds.csv` (section 1) and `masked_for_quan.parquet` (section 3). Everything else in `data/` stays local.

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
| `minilm` (`data/emb_minilm.parquet`) | `sentence-transformers/all-MiniLM-L6-v2` @ revision `c9745ed1d9f207416be6d2e6f8de32d1f16199bf` | 256, including special tokens | right | attention-mask mean | L2 | 384 | all 36,497 prompts in `prompts_for_rep` (each distinct text encoded once) |

Source: `src/nuisance/encoding.py` defaults (`python -m nuisance encode`). The encoder sees prompt text only, with no benchmark label. `BAAI/bge-m3` is supported as an alternative and defaults to CLS pooling.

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
