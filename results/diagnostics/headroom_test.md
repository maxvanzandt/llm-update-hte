# Measured-difficulty headroom on test

Made by `python src/evaluate.py --headroom-test`. Both ridge rules from `src/headroom_breakdown.py` (benchmark one-hots, and the same + measured difficulty = 1 − mean of the 8 non-Claude models' outcomes) are fit once on all 22872 dev prompts and applied to the 5718 test prompts; route to v2 if the predicted D > 0. Measured difficulty uses the other models' grades on the prompt itself, so this remains an upper bound, not a deployable router. Fitted difficulty coefficient +0.266 (ridge alpha 31.6).

Test reference points: always-v1 0.6327, always-v2 0.6249, oracle 0.7303.

| group | n | benchmark rule | + difficulty | gain (pp) [95% CI] | contribution to overall (pp) [95% CI] |
|---|---:|---:|---:|---|---|
| all | 5718 | 0.6443 | 0.6623 | +1.80 [+1.14, +2.45] | +1.80 [+1.14, +2.45] |
| hellaswag | 2009 | 0.6078 | 0.6406 | +3.29 [+2.15, +4.43] | +1.15 [+0.75, +1.56] |
| mmlu | 2809 | 0.6629 | 0.6721 | +0.93 [+0.00, +1.85] | +0.45 [+0.00, +0.91] |
| rest | 900 | 0.6678 | 0.6800 | +1.22 [-0.33, +2.79] | +0.19 [-0.05, +0.44] |

Paired bootstrap: 2000 resamples of test prompts (seed [260, 4]), percentile CIs.

## Switches relative to the benchmark rule (test; dev out-of-fold in brackets)

| group | switch | switched | fixed | introduced | D=0 | net | contribution (pp) |
|---|---|---:|---:|---:|---:|---:|---:|
| hellaswag | any | 463 (23.0%) [1915] | 101 [386] | 35 [138] | 327 | +66 [+248] | +1.15 [+1.08] |
| hellaswag | v1->v2 | 0 (0.0%) [0] | 0 [0] | 0 [0] | 0 | +0 [+0] | +0.00 [+0.00] |
| hellaswag | v2->v1 | 463 (23.0%) [1915] | 101 [386] | 35 [138] | 327 | +66 [+248] | +1.15 [+1.08] |
| mmlu | any | 862 (30.7%) [3466] | 98 [405] | 72 [289] | 692 | +26 [+116] | +0.45 [+0.51] |
| mmlu | v1->v2 | 862 (30.7%) [3466] | 98 [405] | 72 [289] | 692 | +26 [+116] | +0.45 [+0.51] |
| mmlu | v2->v1 | 0 (0.0%) [0] | 0 [0] | 0 [0] | 0 | +0 [+0] | +0.00 [+0.00] |
| rest | any | 405 (45.0%) [1549] | 30 [122] | 19 [81] | 356 | +11 [+41] | +0.19 [+0.18] |
| rest | v1->v2 | 191 (21.2%) [597] | 11 [53] | 10 [41] | 170 | +1 [+12] | +0.02 [+0.05] |
| rest | v2->v1 | 214 (23.8%) [952] | 19 [69] | 9 [40] | 186 | +10 [+29] | +0.17 [+0.13] |
| all | any | 1730 (30.3%) [6930] | 229 [913] | 126 [508] | 1375 | +103 [+405] | +1.80 [+1.77] |
| all | v1->v2 | 1053 (18.4%) [4063] | 109 [458] | 82 [330] | 862 | +27 [+128] | +0.47 [+0.56] |
| all | v2->v1 | 677 (11.8%) [2867] | 120 [455] | 44 [178] | 513 | +76 [+277] | +1.33 [+1.21] |

Switched vs unswitched measured difficulty within benchmark (test; weighted by switched count): v1→v2 +0.398, v2→v1 -0.402. Per benchmark: `headroom_test_switch_difficulty.csv`.

## Mean D by measured-difficulty quintile (`difficulty_bins.png`, `difficulty_bins.csv`)

Quintiles are formed within each benchmark and split, equal-size by rank; difficulty takes only 9 values, so ties at bin edges are broken by a fixed random key (seed 260). CIs are normal (mean ± 1.96 SE).

| benchmark | quintile | dev difficulty range | dev mean D [95% CI] | test difficulty range | test mean D [95% CI] |
|---|---:|---|---|---|---|
| hellaswag | Q1 | 0.000–0.250 | -0.141 [-0.166, -0.116] | 0.000–0.250 | -0.137 [-0.187, -0.086] |
| hellaswag | Q2 | 0.250–0.500 | +0.001 [-0.024, +0.026] | 0.250–0.500 | -0.020 [-0.072, +0.033] |
| hellaswag | Q3 | 0.500–0.625 | +0.090 [+0.063, +0.118] | 0.500–0.625 | +0.112 [+0.062, +0.162] |
| hellaswag | Q4 | 0.625–0.750 | +0.187 [+0.159, +0.216] | 0.625–0.750 | +0.127 [+0.072, +0.182] |
| hellaswag | Q5 | 0.750–1.000 | +0.165 [+0.138, +0.192] | 0.750–1.000 | +0.097 [+0.044, +0.151] |
| mmlu | Q1 | 0.000–0.375 | -0.076 [-0.089, -0.063] | 0.125–0.375 | -0.071 [-0.098, -0.045] |
| mmlu | Q2 | 0.375–0.500 | -0.064 [-0.078, -0.050] | 0.375–0.500 | -0.053 [-0.078, -0.029] |
| mmlu | Q3 | 0.500–0.625 | -0.040 [-0.056, -0.023] | 0.500–0.625 | -0.060 [-0.095, -0.026] |
| mmlu | Q4 | 0.625–0.750 | -0.004 [-0.024, +0.016] | 0.625–0.750 | -0.032 [-0.068, +0.004] |
| mmlu | Q5 | 0.750–1.000 | +0.045 [+0.028, +0.063] | 0.750–1.000 | +0.043 [+0.007, +0.079] |
