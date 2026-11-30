# Diagnostics: how much of the benchmark-to-oracle gap is learnable? (dev only)

Source: `python src/diagnostics.py`, dev split (n = 22,872), seed 260. Full output in `log.txt` and the CSVs here. The test prompts were never loaded. Dev paired scores were used for exploration only.

## 1. Within-benchmark heterogeneity

**Key numbers**
- **Between MMLU subjects:** 0.58% of var(D) within MMLU, against a permutation-null level of 0.50%. Excess share 0.08%, permutation p = 0.19 (5,000 shuffles).
- **Between benchmarks:** 1.0% of var(D), against a null level of 0.10%. p = 0.0002.
- **Within:** the remaining ~99% of var(D) lies inside benchmarks and inside subjects.
- **Subject spread:** MMLU subject means run from −0.13 to +0.05, but the median standard error of a subject mean is 0.03.

**Plain reading:** benchmarks differ in their average effect, but MMLU subjects don't differ detectably beyond chance. Nearly all variation in D is prompt-to-prompt within a benchmark, and this test can't separate that variation from noise.

## 2. Noise vs signal (0-shot vs 5-shot)

**Key numbers**
- **Matching:** all 22,872 dev prompts matched by `sample_id`, each verified to contain the 0-shot question.
- **Excluded:** 1,416 prompts from 20 benchmarks, whose 5-shot entries are verbatim copies (identical text and identical scores).
- **Used:** 21,444 prompts (MMLU, hellaswag, arc-challenge, winogrande).
- **Correlation:** corr(D₀, D₅) = 0.064 overall. By benchmark: 0.13 MMLU, 0.11 hellaswag, 0.09 arc, −0.06 winogrande.
- **Sign agreement** when either D is nonzero: 0.12, against 0.08 expected by chance.
- **Per-model consistency:** item-level correlation between the two conditions is 0.26 for v1 and 0.37 for v2.

**Plain reading:** taken as test-retest reliability, roughly 94% of var(D) would look like noise. But 5-shot is not a clean replicate here. v2's accuracy drops sharply under 5-shot (hellaswag 0.63 → 0.32, arc 0.87 → 0.59) while v1's rises, so 0.064 is a loose lower bound on reliability, not an estimate of it.

## 3. Capability-profile headroom (upper bound)

The 8 non-Claude models' outcomes are **not available for a new prompt at test time**. These rows are an **upper bound** on what a representation could learn from these signals.

Dev reference points: always-v1 0.623, always-v2 0.629, oracle 0.734. All predictions are out-of-fold over the 5 dev folds.

| features | model | out-of-fold R² | routing acc | share of (oracle − bench-only) gap closed | bottom-10% D |
|---|---|---|---|---|---|
| (a) benchmark | ridge | 0.009 | 0.644 | — | −0.035 |
| (b) + 8 model outcomes | ridge | 0.042 | 0.663 | 20% | −0.118 |
| (c) + difficulty | ridge | 0.028 | 0.662 | 20% | −0.080 |
| (b) + 8 model outcomes | GBM | 0.054 | 0.666 | 24% | −0.167 |

**Paired bootstrap, ridge (95% CI):**
- (b) − (a): routing accuracy +0.018 [+0.015, +0.022]; R² +0.034 [+0.029, +0.039]; bottom-10% D −0.084 [−0.107, −0.061].
- (c) − (a): routing accuracy +0.018 [+0.014, +0.021].

The largest model coefficients in (b) are all negative: mistral-7b −0.105, code-llama-34b −0.079, llama-2-70b −0.073. When a weak model gets a prompt right, v2 − v1 tends to be lower.

**Plain reading:** the capability profile beats the benchmark alone by about 2 points of routing accuracy, or 20–24% of the remaining gap to the oracle. It also finds a bottom 10% that is 3–5 times more negative. A single difficulty score gets almost all of the routing gain. Even so, out-of-fold R² for D stays at or below 0.05.
