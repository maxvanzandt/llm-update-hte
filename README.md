# Heterogeneous effects of the Claude v1 → v2 update on RouterBench

> **TODO (authors): two-sentence summary of the question and the main findings.**

![Mean D = Y(v2) − Y(v1) at each measured-difficulty level, HellaSwag and MMLU, dev and test](results/diagnostics/difficulty_levels.png)

*Mean per-prompt difference D = Y(v2) − Y(v1) in 0/1 correctness between Claude v2 and Claude v1, by
measured difficulty (how many of the 8 other RouterBench models got the prompt wrong), within HellaSwag
and MMLU, on the development and held-out test splits. Error bars are 95% CIs; the lower panels give the
number of prompts at each level. Made by `python src/evaluate.py --headroom-test`.*

**Paper:** [paper/paper.pdf](paper/paper.pdf) (to be added)

**Authors:** Maximilian Van Zandt and Quan Nguyen

## Setup

```bash
conda env create -f environment.yml && conda activate stat260proj     # Python 3.11
# or: pip install -r requirements.txt
```

All randomness uses seed 260. `environment.yml` installs CPU PyTorch; for GPU encoding install the CUDA
build of the same version.

## Getting the data

The data come from [RouterBench](https://huggingface.co/datasets/withmartian/routerbench)
(`withmartian/routerbench` on Hugging Face). Only the published split, `data/folds.csv`, is in git.
Everything else under `data/` is regenerated locally and ignored by git.

1. **Zero-shot RouterBench file.** `src/audit.py` downloads `routerbench_0shot.pkl` into `data/` if it is
   not already there. To fetch it yourself:

   ```bash
   python -c "from huggingface_hub import hf_hub_download as d; d('withmartian/routerbench', 'routerbench_0shot.pkl', repo_type='dataset', local_dir='data')"
   ```

   `src/diagnostics.py` likewise downloads `routerbench_5shot.pkl` into `data/hf5/` for its reliability check.

2. **Derived inputs.** Run from the repository root:

   ```bash
   python src/audit.py --fixed-folds data/folds.csv   # data/prompts_full.parquet, data/prompts_for_rep.parquet
   python src/mask.py                                 # data/masked.parquet, data/masked_for_quan.parquet
   python src/zoo_labels.py                           # data/zoo_labels_dev.parquet (dev only)
   ```

   Always pass `--fixed-folds data/folds.csv` so the audit reuses the published split.
   `prompts_for_rep.parquet`, `masked_for_quan.parquet` and `zoo_labels_dev.parquet` were tracked in
   git until the cleanup commit. The commands above regenerate them with identical contents. They are
   the inputs to the representation pipeline in `src/nuisance/`.

3. **Embeddings and outcome-model predictions** come from the representation pipeline. See
   [docs/REPRESENTATION_PIPELINE.md](docs/REPRESENTATION_PIPELINE.md) and
   [docs/REPRESENTATION_RUNS.md](docs/REPRESENTATION_RUNS.md). `src/export_embeddings.py` turns an
   encoder cache into `data/emb_minilm512.parquet`.

## Repository structure

```
src/                       reusable code and pipeline steps
  audit.py                 RouterBench audit: binary-graded subset, strata, split checks
  mask.py                  hide one Claude outcome per prompt (3 assignment settings x 5 seeds)
  causal_io.py             shared I/O and leakage guards (only evaluate.py reads test outcomes)
  dummy_predict.py         benchmark-mean outcome models (reference nuisance)
  estimate.py              DR pseudo-outcomes and CATE final stage -> data/tau_hat.parquet
  heldout.py, append_tau.py  held-out tau_hat for the representation learners
  evaluate.py              held-out evaluation; --decisions and --headroom-test diagnostics
  make_table2.py           Table 2 from results/eval_summary.csv
  diagnostics.py           dev diagnostics: heterogeneity, reliability, measured-difficulty headroom
  headroom_breakdown.py    breakdown of the headroom gain (dev)
  routerbench.py           loader for the 11-model RouterBench scores and costs
  zoo_labels.py, export_embeddings.py, eda.py
  nuisance/                representation learners and encoders (Quan Nguyen)
  causal.py, routing.py    an alternative pipeline, not used for the paper's results
experiments/
  benchmark_shortcut/      routing by benchmark identity vs per-prompt routers (own README)
scripts/                   shell and cluster drivers (run_causal.sh, smoke tests, Savio/SCF jobs)
notebooks/                 RouterBench EDA
results/                   outputs (CSV, figures); results/diagnostics/ for diagnostics
docs/                      representation pipeline and runs; docs/internal/ has working notes
paper/                     final paper (paper.pdf)
tests/                     unit and integration tests: python -m pytest tests
data/                      local data, ignored by git except folds.csv
```

## Reproducible outputs

The per-table reproduction commands will be finalized with the revised paper. The current outputs and
the code that writes them:

| Output | Files | Produced by |
|---|---|---|
| Table 1: selection bias | `results/eval_summary.csv`, `results/eval_checks.txt` | `bash scripts/run_causal.sh` (`dummy_predict.py` → `estimate.py` → `evaluate.py`) |
| Table 2: representation learners | `results/eval_representations.csv` | `python src/make_table2.py`, from `eval_summary.csv`; the learner rows need the representation runs, `src/heldout.py` and `src/append_tau.py` |
| Table 3: measured-difficulty headroom | `results/diagnostics/headroom.csv`, `headroom_bootstrap.csv` | `python src/diagnostics.py` |
| Table 4: encoder comparison | `results/representation_runs/*_zoo_routing.csv` | [docs/REPRESENTATION_RUNS.md](docs/REPRESENTATION_RUNS.md) |
| Figure 1: benchmark effects | `results/dev_wins_ties_regressions*.csv` | `python src/audit.py --fixed-folds data/folds.csv`; charts in `notebooks/routerbench_eda.ipynb` |
| Router-decision decomposition | `results/diagnostics/router_decisions*` | `python src/evaluate.py --decisions` |
| Headroom breakdown (dev) | `results/diagnostics/headroom_breakdown*`, `headroom_switch_difficulty.csv` | `python src/headroom_breakdown.py` |
| Headroom check on test | `results/diagnostics/headroom_test*` | `python src/evaluate.py --headroom-test` (after `headroom_breakdown.py`) |
| Difficulty figure (above) | `results/diagnostics/difficulty_levels.{png,csv}` | `python src/evaluate.py --headroom-test` |
| Benchmark-shortcut experiment | `experiments/benchmark_shortcut/` | `python experiments/benchmark_shortcut/run.py` (needs `data/emb_minilm512.parquet`) |

Run every command from the repository root.

## License

BSD 3-Clause; see [LICENSE](LICENSE).
