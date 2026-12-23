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

## Mean D by measured-difficulty level (`difficulty_levels.png`, `difficulty_levels.csv`)

Measured difficulty takes 9 values (k of the 8 other models wrong). CIs are normal (mean ± 1.96 SE), given for n >= 20.

| benchmark | other models wrong | dev n | dev mean D [95% CI] | test n | test mean D [95% CI] |
|---|---:|---:|---|---:|---|
| hellaswag | 0/8 | 232 | -0.151 [-0.209, -0.092] | 63 | -0.048 [-0.160, +0.065] |
| hellaswag | 1/8 | 640 | -0.170 [-0.212, -0.129] | 142 | -0.148 [-0.242, -0.054] |
| hellaswag | 2/8 | 1043 | -0.100 [-0.130, -0.069] | 258 | -0.163 [-0.225, -0.100] |
| hellaswag | 3/8 | 1058 | -0.001 [-0.031, +0.029] | 276 | -0.022 [-0.083, +0.039] |
| hellaswag | 4/8 | 1525 | +0.087 [+0.059, +0.115] | 362 | +0.088 [+0.036, +0.141] |
| hellaswag | 5/8 | 1540 | +0.167 [+0.137, +0.197] | 371 | +0.170 [+0.113, +0.227] |
| hellaswag | 6/8 | 1128 | +0.215 [+0.180, +0.249] | 313 | +0.086 [+0.023, +0.150] |
| hellaswag | 7/8 | 620 | +0.153 [+0.111, +0.195] | 156 | +0.135 [+0.049, +0.220] |
| hellaswag | 8/8 | 247 | +0.036 [-0.016, +0.088] | 68 | +0.015 [-0.082, +0.111] |
| mmlu | 0/8 | 3 | +0.000 (n too small) | 0 | – |
| mmlu | 1/8 | 104 | -0.038 [-0.084, +0.007] | 27 | -0.148 [-0.285, -0.012] |
| mmlu | 2/8 | 1285 | -0.089 [-0.107, -0.071] | 327 | -0.098 [-0.135, -0.060] |
| mmlu | 3/8 | 2526 | -0.060 [-0.072, -0.048] | 615 | -0.031 [-0.051, -0.011] |
| mmlu | 4/8 | 2281 | -0.050 [-0.066, -0.035] | 578 | -0.081 [-0.114, -0.049] |
| mmlu | 5/8 | 1568 | -0.027 [-0.051, -0.004] | 400 | -0.055 [-0.097, -0.013] |
| mmlu | 6/8 | 1481 | +0.012 [-0.012, +0.037] | 368 | +0.005 [-0.043, +0.054] |
| mmlu | 7/8 | 1260 | +0.044 [+0.020, +0.067] | 321 | +0.047 [+0.001, +0.093] |
| mmlu | 8/8 | 725 | +0.059 [+0.031, +0.088] | 173 | +0.052 [-0.011, +0.115] |
