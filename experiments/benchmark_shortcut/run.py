"""Benchmark-shortcut routing experiment on the 11 RouterBench models.

Run from the repo root:  python experiments/benchmark_shortcut/run.py

Everything is fit on the dev split (data/folds.csv); test is used only for scoring.

Routers
  best_single   the single model with the highest dev accuracy, for every prompt
  oracle        any model correct; cost = cheapest correct model (cheapest overall if none is)
  true_label    each benchmark goes to its best dev model (true test benchmark label)
  svm           TF-IDF word 1-2 gram + linear SVM predicts the benchmark from the prompt text,
                then routes with the true_label table
Ties in dev accuracy (or in the cost-aware score) go to the model with the lower dev mean cost.

Cost-aware: for each lambda, each benchmark's model maximizes dev acc - lambda * dev mean cost.

Outputs (this folder): routers.csv, routing_table.csv, lambda_curve.csv, single_models.csv,
accuracy_vs_cost.png
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
from routerbench import load_routerbench, model_columns  # noqa: E402

SEED = 260
LAMBDAS = np.concatenate([[0.0], np.logspace(0, 5, 51)])   # acc per USD/prompt


def pick(acc: pd.DataFrame, cost: pd.DataFrame, lam: float) -> pd.Series:
    """Per benchmark (row), the model maximizing acc - lam*cost; ties -> cheaper model."""
    score = acc - lam * cost
    out = {}
    for b in score.index:
        s = score.loc[b]
        best = s[np.isclose(s, s.max(), rtol=0, atol=1e-12)].index
        out[b] = cost.loc[b, best].idxmin()
    return pd.Series(out)


def route_scores(models_for: pd.Series, Y: np.ndarray, C: np.ndarray, cols: list[str]):
    """Test accuracy and mean cost when prompt i is sent to models_for[i]."""
    j = models_for.map({m: k for k, m in enumerate(cols)}).to_numpy()
    r = np.arange(len(j))
    return float(Y[r, j].mean()), float(C[r, j].mean())


def main() -> None:
    df, cost = load_routerbench(with_cost=True)
    models = model_columns(df.columns)
    dev = (df.split == "dev").to_numpy()
    test = ~dev
    Yte, Cte = df.loc[test, models].to_numpy(), cost.loc[test, models].to_numpy()
    bench_te = df.loc[test, "benchmark"].reset_index(drop=True)

    # dev per-benchmark accuracy and mean cost (benchmark x model)
    d = df[dev]
    acc_b = d.groupby("benchmark")[models].mean()
    cost_b = cost[dev].groupby(d["benchmark"].to_numpy())[models].mean().loc[acc_b.index]
    n_b = d.benchmark.value_counts().loc[acc_b.index]

    # single models
    singles = pd.DataFrame({"dev_acc": d[models].mean(), "dev_cost": cost[dev].mean(),
                            "test_acc": Yte.mean(0), "test_cost": Cte.mean(0)},
                           index=models).rename_axis("model").sort_values("dev_acc", ascending=False)
    singles.to_csv(HERE / "single_models.csv")
    best = singles.index[0]

    # SVM benchmark classifier: fit on dev prompts and labels only
    vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2)
    Xdev = vec.fit_transform(d.prompt)
    svm = LinearSVC(C=1.0, random_state=SEED).fit(Xdev, d.benchmark)
    pred_te = pd.Series(svm.predict(vec.transform(df.loc[test, "prompt"])))
    clf_acc = float((pred_te == bench_te).mean())

    # fixed routers
    table0 = pick(acc_b, cost_b, 0.0)
    rows = []
    a, c = route_scores(pd.Series([best] * test.sum()), Yte, Cte, models)
    rows.append(("best_single", a, c, f"always {best}"))
    correct = Yte == 1
    cheapest_correct = np.where(correct, Cte, np.inf).min(1)
    oracle_cost = np.where(correct.any(1), cheapest_correct, Cte.min(1))
    rows.append(("oracle", float(correct.any(1).mean()), float(oracle_cost.mean()),
                 "any model correct; cheapest correct model's cost"))
    a, c = route_scores(bench_te.map(table0), Yte, Cte, models)
    rows.append(("true_label", a, c, "best dev model per true benchmark"))
    a, c = route_scores(pred_te.map(table0), Yte, Cte, models)
    rows.append(("svm", a, c, f"best dev model per SVM-predicted benchmark (clf acc {clf_acc:.4f})"))
    routers = pd.DataFrame(rows, columns=["router", "test_acc", "test_cost", "note"])
    routers["svm_benchmark_clf_acc"] = [np.nan, np.nan, np.nan, clf_acc]
    routers.to_csv(HERE / "routers.csv", index=False)

    pd.DataFrame({"n_dev": n_b, "model": table0,
                  "dev_acc": [acc_b.loc[b, m] for b, m in table0.items()],
                  "dev_cost": [cost_b.loc[b, m] for b, m in table0.items()],
                  "n_test": bench_te.value_counts().reindex(acc_b.index).fillna(0).astype(int),
                  "svm_recall_test": [(pred_te[bench_te == b] == b).mean() if (bench_te == b).any()
                                      else np.nan for b in acc_b.index]}
                 ).rename_axis("benchmark").to_csv(HERE / "routing_table.csv")

    # cost-aware curves
    curve = []
    for lam in LAMBDAS:
        t = pick(acc_b, cost_b, lam)
        for name, labels in [("true_label", bench_te), ("svm", pred_te)]:
            a, c = route_scores(labels.map(t), Yte, Cte, models)
            curve.append((lam, name, a, c, int(t.nunique())))
    curve = pd.DataFrame(curve, columns=["lambda", "router", "test_acc", "test_cost", "n_models_used"])
    curve.to_csv(HERE / "lambda_curve.csv", index=False)

    # plot
    fig, ax = plt.subplots(figsize=(8, 5.5))
    for name, style in [("true_label", dict(color="#1f77b4", marker="o")),
                        ("svm", dict(color="#d62728", marker="s", linestyle="--"))]:
        g = curve[curve.router == name].sort_values("test_cost")
        ax.plot(g.test_cost, g.test_acc, ms=4, lw=1.5, label=f"{name} router (λ sweep)", **style)
    ax.scatter(singles.test_cost, singles.test_acc, color="0.3", zorder=3, s=25, label="single models")
    for m, r in singles.iterrows():
        ax.annotate(m.split("/")[-1], (r.test_cost, r.test_acc), fontsize=7,
                    xytext=(4, 2), textcoords="offset points")
    o = routers.set_index("router").loc["oracle"]
    ax.scatter([o.test_cost], [o.test_acc], marker="*", s=120, color="#2ca02c", zorder=3, label="oracle")
    ax.set_xscale("log")
    ax.set_xlabel("mean cost per prompt, test (USD, log scale)")
    ax.set_ylabel("test accuracy")
    ax.set_title("Benchmark-shortcut routers: accuracy vs cost (fit on dev, scored on test)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(HERE / "accuracy_vs_cost.png", dpi=150)

    with pd.option_context("display.width", 160, "display.float_format", "{:.6f}".format):
        print(routers.to_string(index=False))
        print(f"\nSVM benchmark classification accuracy (test): {clf_acc:.4f}")
        print("\nrouting table (lambda=0):")
        print(table0.to_string())
        print("\nsingle models:")
        print(singles.to_string())
        print("\nlambda curve (selected):")
        print(curve[curve["lambda"].isin(LAMBDAS[::5])].to_string(index=False))


if __name__ == "__main__":
    main()
