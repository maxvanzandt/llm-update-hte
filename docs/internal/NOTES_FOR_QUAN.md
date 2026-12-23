# Notes for Quan: what Max ran with your code (2026-11-30)

I'm taking over the remaining representation work. Nothing in `src/nuisance/` or `scripts/` was modified; everything below imports your functions unchanged. Details in HANDOFF.md §7. Branch `max/heldout-and-anchored`.

**Already run, so please don't duplicate:**

1. **`python -m nuisance encode --max-tokens 512`** (MiniLM @ `c9745ed…`) → `runs/real/cache512`, exported to `data/emb_minilm512.parquet` (git-ignored).
2. **`python -m src.nuisance.difficulty`** on the `0d03c1b` inputs, all 3 settings × 5 seeds → `runs/real/zoo_0d03c1b/minilm512`. Its dev numbers match your committed CSVs (max |Δ dr_value| 2e-4). Its test `tau_hat.parquet` (`benchmark_dr`, `minilm_ridge_dr`, `predicted_difficulty`, `psi_projection`) is merged into the evaluator and scored.
3. **Held-out τ̂ for your dev-only learners**, in `src/heldout.py`. It mirrors your `fold_predictions` k == "-1" branch: fit on all of dev, predict test.
   - Your **zoo-difficulty net** (`zoo_mlp` → `difficulty_effect`) becomes method `q_zoo_minilm`.
   - Your **regularized ψ projection** (width 8, text L2 0.05) becomes methods `q_psi_small_l2_30` and `q_psi_small_l2_early`.
   - For early stopping, the tuning fold is fold 0 (your `(i+1) % n` rule, with test at position −1).
   - Check: your ridge difficulty predictor run through this path reproduces `difficulty.py`'s test `predicted_difficulty` exactly.
4. **BGE-M3, not run yet.** It's about 5 h on our CPU, so I wrote `scf/bge_m3_embed.sh`, adapted from your `savio_bge_m3.sbatch` with the same revision, CLS pooling, 512 tokens and weight hash. If you already have the BGE-M3 cache from Savio job 42402425 (`cache_bge_m3_512`), sending it over saves the SCF run. I'd export it with `src/export_embeddings.py`, which runs your `load_cache` checks.

**Test-set results** are in `results/eval_representations.csv`. None of the text learners beats the benchmark router (`bench_mean` DR, ~0.645) by more than noise in any setting. `psi_projection` and `minilm_ridge_dr` are significantly worse.

**Still open on your side:** the `run_local.sh` re-mask fallback (HANDOFF "Open TODOs").
