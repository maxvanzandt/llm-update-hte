# Handoff spec: Max ↔ Quan

All files live in `data/`. Seed 260. Join everything on `prompt_id` (string).

`data/` is git-ignored except for the two input files in section 1. Everything else in `data/` stays local.

## Rule

**Models only ever see factual Y from the masked table, never paired scores.**
`data/prompts_full.parquet` (the paired v1/v2 scores) is for evaluation only. It is never an input to a model and is **never committed**.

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

The `kept == False` rows (7,907) come from benchmarks with non-binary scores: grade-school-math (7,450), consensus_summary (362), mtbench (41), mtbench-math (20), mtbench-reference (19), chinese_idioms (15). They are included so they can be embedded (e.g. for representation pretraining). They have no fold and are never part of evaluation.

### `data/folds.csv`

Covers **kept prompts only** (28,590 rows).

| column | type | notes |
|---|---|---|
| `prompt_id` | str | |
| `split` | str | `dev` (80%) or `test` (20%) |
| `fold` | int | 0–4 within dev; **test = −1** |

The splits are grouped by `group_id` and stratified by `benchmark` (StratifiedGroupKFold, seed 260).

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
| _TBD_ | | | | | | | |

---

## 3. To Quan: masked table (coming)

One row per (kept prompt × setting × seed). Only the factual outcome is revealed.

| column | type | notes |
|---|---|---|
| `prompt_id` | str | |
| `fold` | int | copied from `folds.csv` (test = −1) |
| `setting` | str | masking / assignment scenario name |
| `seed` | int | masking seed |
| `T` | int | 0 = v1, 1 = v2 (the observed arm) |
| `Y` | int | observed 0/1 correctness under `T` |
| `pi` | float | P(T = 1 \| x) used to assign `T` (true propensity) |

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
- Each model is trained only on the masked table's factual (`T`, `Y`) for the matching `setting` and `seed`.
