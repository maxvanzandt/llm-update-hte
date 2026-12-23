# Measured-difficulty headroom: where the +1.77 pp comes from

Dev only (n = 22872), out-of-fold over the 5 dev folds; reproduced exactly from `src/diagnostics.py` section 3 (ridge rows of `headroom.csv`): benchmark rule 0.6444 vs benchmark + measured difficulty 0.6621. Measured difficulty (1 − mean of the 8 non-Claude models' 0/1 outcomes on the same prompt) is not available for a new prompt, so this is an upper bound. Made by `python src/headroom_breakdown.py`.

The benchmark rule is cross-fitted, so it is constant within each benchmark x fold, but its sign differs across folds in 9 benchmarks (Chinese_character_riddles, abstract2title, arc-challenge, chinese-lantern-riddles, chinese_famous_novel, chinese_hard_translations, chinese_song_ci, chinese_tang_poetries, winogrande), all in *rest*. Switch direction is per prompt, relative to that prompt's own out-of-fold benchmark decision. Unswitched prompts keep their correctness, so the whole gain comes from switched prompts.

## By benchmark and switch direction

| group | switch | n group | switched | fixed | introduced | D=0 | net | contribution (pp of total) | within-group gain (pp) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| hellaswag | any | 8033 | 1915 (23.8%) | 386 | 138 | 1391 | +248 | +1.08 | +3.09 |
| hellaswag | v1->v2 | 8033 | 0 (0.0%) | 0 | 0 | 0 | +0 | +0.00 | +0.00 |
| hellaswag | v2->v1 | 8033 | 1915 (23.8%) | 386 | 138 | 1391 | +248 | +1.08 | +3.09 |
| mmlu | any | 11233 | 3466 (30.9%) | 405 | 289 | 2772 | +116 | +0.51 | +1.03 |
| mmlu | v1->v2 | 11233 | 3466 (30.9%) | 405 | 289 | 2772 | +116 | +0.51 | +1.03 |
| mmlu | v2->v1 | 11233 | 0 (0.0%) | 0 | 0 | 0 | +0 | +0.00 | +0.00 |
| rest | any | 3606 | 1549 (43.0%) | 122 | 81 | 1346 | +41 | +0.18 | +1.14 |
| rest | v1->v2 | 3606 | 597 (16.6%) | 53 | 41 | 503 | +12 | +0.05 | +0.33 |
| rest | v2->v1 | 3606 | 952 (26.4%) | 69 | 40 | 843 | +29 | +0.13 | +0.80 |
| all | any | 22872 | 6930 (30.3%) | 913 | 508 | 5509 | +405 | +1.77 | +1.77 |
| all | v1->v2 | 22872 | 4063 (17.8%) | 458 | 330 | 3275 | +128 | +0.56 | +0.56 |
| all | v2->v1 | 22872 | 2867 (12.5%) | 455 | 178 | 2234 | +277 | +1.21 | +1.21 |

*fixed*: the switch moved to the version that was right and the other wrong; *introduced*: the reverse; *D=0*: both versions equal, so no change.

## Measured difficulty: switched vs unswitched, same benchmark

| benchmark | benchmark rule (most folds) | switched | mean difficulty switched | unswitched | difference |
|---|---|---:|---:|---:|---:|
| mmlu | v1 | 3466 / 11233 | 0.848 | 0.438 | +0.410 |
| hellaswag | v2 | 1915 / 8033 | 0.178 | 0.614 | -0.436 |
| arc-challenge | v1 | 582 / 1176 | 0.339 | 0.261 | +0.078 |
| winogrande | v2 | 475 / 1014 | 0.337 | 0.532 | -0.195 |
| abstract2title | v2 | 159 / 204 | 0.001 | 0.014 | -0.013 |
| mbpp | v2 | 120 / 342 | 0.142 | 0.738 | -0.596 |
| bias_detection | v1 | 109 / 228 | 0.985 | 0.611 | +0.374 |
| Chinese_character_riddles | v1 | 40 / 80 | 0.994 | 0.931 | +0.062 |
| chinese_modern_poem_identification | v1 | 16 / 17 | 0.938 | 0.750 | +0.188 |
| chinese-remainder-theorem | v1 | 14 / 14 | 0.991 | nan | +nan |
| chinese_tang_poetries | v2 | 6 / 30 | 0.958 | 0.922 | +0.036 |
| chinese-lantern-riddles | v2 | 6 / 15 | 1.000 | 0.917 | +0.083 |
| chinese_chu_ci | v1 | 5 / 11 | 1.000 | 0.917 | +0.083 |
| chinese_hard_translations | v1 | 4 / 15 | 0.969 | 0.773 | +0.196 |
| chinese_homonym | v1 | 4 / 18 | 0.938 | 0.696 | +0.241 |
| chinese_famous_novel | v2 | 3 / 17 | 1.000 | 0.920 | +0.080 |
| chinese_poem | v1 | 3 / 12 | 0.917 | 0.958 | -0.042 |
| accounting_audit | v1 | 1 / 24 | 1.000 | 0.658 | +0.342 |
| chinese_song_ci | v2 | 1 / 11 | 0.875 | 0.875 | +0.000 |
| test-match | v1 | 1 / 3 | 1.000 | 0.438 | +0.562 |

Pooled within-benchmark difference (switched − unswitched mean difficulty, weighted by switched count): v1→v2 +0.385; v2→v1 -0.364 (both directions pooled: +0.074, which mixes opposite signs). Per-benchmark rows by direction and medians are in `headroom_switch_difficulty.csv`.
