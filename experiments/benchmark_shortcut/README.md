# Benchmark-shortcut routing

How far does routing by **benchmark identity alone** get across the 11 RouterBench models?

```
python experiments/benchmark_shortcut/run.py      # from the repo root, ~15 min (logistic tuning)
```

- **Data:** `data/routerbench_0shot.pkl` restricted to the 28,590 binary-graded prompts in
  `data/folds.csv`, loaded with `src/routerbench.py` (`with_cost=True`). Nothing is downloaded.
- **Split:** the split in `folds.csv`. The SVM, the routing tables and the λ choices are all fit
  on dev (22,872 prompts). Test (5,718 prompts) is used only for scoring.
- **Benchmark:** `eval_name`, with `mmlu-*` collapsed to `mmlu`, giving 24 benchmarks
  (`test-match` has no test prompts).
- **Cost:** the pickle's `<model>|total_cost`, in USD per prompt.
- **Embeddings (per-prompt routers):** MiniLM from `data/emb_minilm512.parquet`, joined by
  `prompt_id`, not by position. The script checks that IDs are unique and cover every prompt,
  and that vectors are unit-norm. As an alignment check, 95.3% of sampled prompts have a
  nearest neighbour from the same benchmark (chance: 37%).

## Routers

| router | test acc | mean cost / prompt (USD) |
|---|---:|---:|
| best single model (gpt-4-1106-preview, chosen by dev accuracy) | 0.8204 | 0.001853 |
| oracle (any model correct) | 0.9552 | 0.000140 |
| true-label benchmark router | 0.8211 | 0.001813 |
| SVM benchmark router | 0.8211 | 0.001813 |

- **SVM benchmark classification accuracy on test: 1.0000** (0 errors in 5,718 prompts).
- **SVM settings:** TF-IDF word 1–2 grams (`sublinear_tf`, `min_df=2`) followed by `LinearSVC(C=1)`.
  The settings were not tuned.
- **Checks on the perfect score:** no test prompt appears word-for-word in dev. The smallest
  gap between the top two class scores on test is 0.115. A plain unigram TF-IDF SVM still
  makes only 1 error. Each benchmark has its own prompt format, so the benchmark is fully
  recoverable from the text, and the SVM router matches the true-label router exactly.
- **λ = 0 routing table:** 18 of 24 benchmarks go to gpt-4. The exceptions are small benchmarks
  with 11–30 dev prompts, where the "best dev model" is noisy (see `routing_table.csv`).
  That is why the true-label router beats always-gpt-4 by only 0.0007.
- **Oracle cost:** the cost of the cheapest model that got the prompt right. If no model did,
  it is the cost of the cheapest model overall.
- **Ties:** ties in dev accuracy, or in the cost-aware score, go to the model with the lower
  dev mean cost.

## Cost-aware version

- **Rule:** for each λ in {0} ∪ logspace(0, 5, 51), each benchmark gets the model that
  maximizes dev accuracy − λ × dev mean cost.
- **SVM vs true label:** the two curves are identical, because the SVM never misclassifies on test.

Selected points (test):

| λ | test acc | mean cost (USD) | vs gpt-4 alone |
|---:|---:|---:|---|
| 0 | 0.821 | 0.001813 | same accuracy |
| 50 | 0.820 | 0.001564 | −16% cost, same accuracy |
| 63 | 0.791 | 0.000866 | −53% cost, −2.9 pts |
| 126 | 0.704 | 0.000174 | −91% cost, −11.6 pts |
| 398 | 0.690 | 0.000133 | beats Yi-34B (0.674) at about the same cost |
| 3162 | 0.669 | 0.000110 | |
| ≥ 15849 | 0.267–0.279 | 0.000033 | mostly mistral-7b |

- **Frontier:** the curve meets gpt-4 and mistral-7b at its two ends. Some curve point is at
  least as accurate and no more expensive than each of Yi-34B, gpt-3.5, claude-instant,
  claude-v1/v2, llama-2-70b and code-llama. Mixtral-8x7b and WizardLM-13B fall in gaps between
  λ points. They lie below the straight line joining the neighbouring points, but no single
  point beats them on both accuracy and cost.
- **Claude:** claude-v1 and claude-v2 lie well inside the frontier. Their accuracy is near
  gpt-3.5 and their cost is about 10× higher.
- **Oracle gap:** the oracle (0.955 at 0.00014) sits far above the curve. That gap is
  per-prompt variation that benchmark identity does not capture.

## Per-prompt routers

All three are tuned by cross-fitting over the 5 dev folds, then refit on all of dev and
applied to test (code in `per_prompt.py`).

- **knn:** the predicted accuracy of each model is the mean correctness of the k nearest dev
  prompts (cosine similarity). k is chosen from {5, …, 400} by out-of-fold Brier score
  averaged over the 11 models: **k = 100** (`knn_tuning.csv`).
- **logreg:** one L2 logistic regression per model on MiniLM. Each model's C is chosen from
  {0.01, …, 30} by out-of-fold log loss. The chosen C is 0.3–3, inside the grid
  (`logreg_tuning.csv`).
- **logreg_bench:** the same, with 24 benchmark one-hots appended to the embedding. Test
  prompts use their true benchmark, which the SVM predicts perfectly anyway.
- **Routing rule:** per prompt and λ, pick the model maximizing predicted accuracy − λ × predicted cost.
- **Predicted cost:** for all three routers, this is the mean cost of each model on the k = 100
  nearest dev prompts. Realized test cost is used only for scoring. The benchmark router keeps
  its benchmark dev-mean cost.

At λ = 0 (accuracy only), on test:

| router | test acc | mean cost (USD) |
|---|---:|---:|
| benchmark (true label = SVM) | 0.8211 | 0.001813 |
| knn | 0.8241 | 0.001533 |
| logreg | 0.8237 | 0.001617 |
| logreg_bench | 0.8256 | 0.001584 |

So at λ = 0 the per-prompt routers are slightly more accurate and about 11–15% cheaper than
the benchmark router.

### Gain over the benchmark router at matched cost (`matched_cost.csv`)

**Operating point:** for each dev budget, each per-prompt router takes the λ whose
out-of-fold dev cost fits the budget and whose dev accuracy is highest.

**Comparator:** the benchmark router at **exactly the same test cost**. Its λ curve has only a
few distinct points, so the comparator is a random mix of the two neighbouring points on the
convex frontier of its test curve. The mix weight is set so the mean cost matches. Each
prompt's expected correctness under the mix keeps the comparison paired.

**CIs:** 95% paired bootstrap, 2,000 resamples of test prompts, seed 260. The CIs treat the
operating points as fixed.

**Bias:** the frontier is picked on test, so the comparison favours the benchmark router, if anything.

Matching cost matters. A first version compared the routers at the same dev budget without
matching test cost, and it showed gains of up to +15 pp, because the benchmark router often
landed far below the budget. Matched, the largest gain is +3.5 pp.

Gain in test accuracy, percentage points [95% CI]:

| test cost (USD) | knn | logreg | logreg_bench |
|---|---|---|---|
| ≈0.00004 | +2.3 [+1.4, +3.1] | +2.5 [+1.7, +3.4] | +2.6 [+1.9, +3.5] |
| ≈0.00005 | +3.5 [+2.5, +4.4] | +2.9 [+2.0, +3.9] | +3.1 [+2.1, +4.0] |
| ≈0.0001 | +2.1 [+1.1, +3.0] | +1.2 [+0.2, +2.1] | +1.8 [+0.9, +2.7] |
| ≈0.00014 | +1.5 [+0.6, +2.3] | +0.4 [−0.5, +1.2] | +0.9 [+0.1, +1.8] |
| ≈0.00016 | +1.1 [+0.2, +2.0] | +0.2 [−0.7, +1.1] | +0.7 [−0.1, +1.6] |
| 0.0002–0.0003 | +1.9 [+1.0, +2.7] | +0.7 [−0.2, +1.6] | +1.3 [+0.5, +2.2] |
| ≈0.0004 | +2.5 [+1.7, +3.3] | +1.6 [+0.8, +2.5] | +2.3 [+1.6, +3.1] |
| ≈0.001 | +1.8 [+1.2, +2.4] | +1.0 [+0.3, +1.8] | +1.7 [+1.0, +2.3] |
| ≈0.0015 | +1.2 [+0.8, +1.6] | +0.5 [+0.1, +1.0] | +0.8 [+0.4, +1.2] |

The last row uses the 1.5e-3 dev budget. At the 2e-3 dev budget, gains are +0.3 to +0.8 pp;
see the CSV.

- **Size of the gain:** at matched cost, the per-prompt routers beat routing on benchmark
  identity by about 1–3 pp over most of the cost range. The gain is smallest (≈1 pp or less,
  CIs touching 0 for logreg) around 0.00014–0.00016 USD, near Yi-34B's cost (0.00013).
- **Which router:** kNN has the largest gain at every cost level except the cheapest
  (≈0.00004), where logreg_bench leads. The differences between the three are mostly within
  their CIs. Adding benchmark
  one-hots to the logistic router helps by about 0.5 pp.
- **Oracle gap:** all of these routers remain far below the oracle (0.955 at 0.00014 USD).

## Files

| file | contents |
|---|---|
| `per_prompt.py` | kNN and logistic routers, embedding loading and checks |
| `routers.csv` | the fixed routers, plus the per-prompt routers at λ = 0: test accuracy, cost, SVM classification accuracy |
| `routing_table.csv` | λ = 0 model per benchmark, with dev n, dev accuracy and cost, test n, SVM test recall |
| `lambda_curve.csv` | λ, router, dev accuracy and cost (out-of-fold for the per-prompt routers), test accuracy and cost, number of distinct models used |
| `knn_tuning.csv`, `logreg_tuning.csv` | out-of-fold tuning scores for k and C |
| `matched_cost.csv` | dev budget, chosen λ, per-prompt vs cost-matched benchmark router on test, gain and 95% CI |
| `single_models.csv` | each model's dev and test accuracy and mean cost |
| `accuracy_vs_cost.png` | λ curves for the benchmark router and the three per-prompt routers (log-cost x-axis), the single models as points, and the oracle |
