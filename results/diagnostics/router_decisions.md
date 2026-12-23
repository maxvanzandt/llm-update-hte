# Test-set routing decisions for the Table 2 routers

Re-scored from `data/tau_hat.parquet` with `python src/evaluate.py --decisions`: route to v2 when tau_hat >= 0 (the rule in `evaluate.py`). Test prompts: 5718. Router rows are means over 3 masking settings x 5 seeds (15 runs). Accuracies match `results/eval_representations.csv` exactly. Per-prompt decisions are in `data/router_decisions_test.parquet` (git-ignored).

D cells on test (identical for all rows): both right 3015, both wrong 1542, v2-only right 558, v1-only right 603 (discordant 1161, 20.3% of test).

| router | acc | routed v2 | v2-only: chose v2 | v2-only: chose v1 | v1-only: chose v1 | v1-only: chose v2 | discordant routed correctly |
|---|---:|---:|---:|---:|---:|---:|---:|
| bench_mean DR [bench] (ref) | 0.6446 | 43.0% | 367.0 | 191.0 | 304.1 | 298.9 | 57.8% |
| Q benchmark_dr | 0.6447 | 42.1% | 364.1 | 193.9 | 307.5 | 295.5 | 57.8% |
| Q minilm_ridge_dr | 0.6380 | 51.5% | 346.5 | 211.5 | 286.9 | 316.1 | 54.6% |
| Q predicted_difficulty | 0.6449 | 42.5% | 368.6 | 189.4 | 303.8 | 299.2 | 57.9% |
| Q psi_projection | 0.6311 | 50.1% | 290.7 | 267.3 | 303.1 | 299.9 | 51.1% |
| q_zoo_minilm (held-out) | 0.6448 | 42.4% | 368.1 | 189.9 | 303.7 | 299.3 | 57.9% |
| q_psi_small_l2_30 (held-out) | 0.6406 | 51.3% | 373.4 | 184.6 | 274.3 | 328.7 | 55.8% |
| q_psi_small_l2_early (held-out) | 0.6411 | 52.1% | 385.3 | 172.7 | 265.8 | 337.2 | 56.1% |
| emb final stage: MiniLM-512 + bench | 0.6440 | 46.3% | 378.0 | 180.0 | 289.4 | 313.6 | 57.5% |
| anchored: m_b + λ·g(MiniLM-512) | 0.6444 | 44.3% | 371.0 | 187.0 | 298.7 | 304.3 | 57.7% |
| always-v1 | 0.6327 | 0.0% | 0.0 | 558.0 | 603.0 | 0.0 | 51.9% |
| always-v2 | 0.6249 | 100.0% | 558.0 | 0.0 | 0.0 | 603.0 | 48.1% |
| oracle | 0.7303 | 9.8% | 558.0 | 0.0 | 603.0 | 0.0 | 100.0% |

Counts are averages over 15 runs, so they can be fractional. `router_decisions_by_run.csv` has each run.
