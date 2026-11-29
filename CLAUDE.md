# STAT 260 Final Project

**Project:** heterogeneous effects of the Claude v1 → v2 update on RouterBench prompts.

- Treatment T: v1 = 0, v2 = 1. Covariate x: prompt (embedding + benchmark).
- Target: tau(x) = E[Y(v2) − Y(v1) | x], Y = 0/1 correctness.
- Both outcomes are observed. We mask one per prompt to simulate observational logs, then evaluate against the true v2 − v1 difference.

## Roles
- **Max** owns the causal side: data audit, masking, DR pseudo-outcomes, CATE regressor, baselines, evaluation.
- **Quan** owns the representation models and returns out-of-fold mu_v1/mu_v2.

## Handoff file from Quan
Columns: `prompt_id, fold, seed, method, mu_v1, mu_v2`.

## Rules
- Data stays out of git (`data/`, `*.pkl`, `*.parquet`, `*.npy` are ignored).
- Seed 260.
- Code lives in `src/`.
- Code help only; interpretation and write-up are ours.

## Environment
`conda activate stat260proj` (Python 3.11; pandas, numpy, pyarrow, scikit-learn, huggingface_hub).
