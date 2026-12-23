# Benchmark-shortcut routing

How far does routing by **benchmark identity alone** get across the 11 RouterBench models?

```
python experiments/benchmark_shortcut/run.py      # from the repo root, ~20 s
```

- **Data:** `data/routerbench_0shot.pkl` restricted to the 28,590 binary-graded prompts in
  `data/folds.csv`, loaded with `src/routerbench.py` (`with_cost=True`). Nothing is downloaded.
- **Split:** the split in `folds.csv`. The SVM, the routing tables and the λ choices are all fit
  on dev (22,872 prompts). Test (5,718 prompts) is used only for scoring.
- **Benchmark:** `eval_name`, with `mmlu-*` collapsed to `mmlu`, giving 24 benchmarks
  (`test-match` has no test prompts).
- **Cost:** the pickle's `<model>|total_cost`, in USD per prompt.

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

## Files

| file | contents |
|---|---|
| `routers.csv` | the four fixed routers: test accuracy, cost, SVM classification accuracy |
| `routing_table.csv` | λ = 0 model per benchmark, with dev n, dev accuracy and cost, test n, SVM test recall |
| `lambda_curve.csv` | λ, router, test accuracy, test cost, number of distinct models used |
| `single_models.csv` | each model's dev and test accuracy and mean cost |
| `accuracy_vs_cost.png` | both λ curves (log-cost x-axis), the single models as points, and the oracle |
