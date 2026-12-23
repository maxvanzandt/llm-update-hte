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

Per-prompt routers (per_prompt.py; MiniLM embeddings from data/emb_minilm512.parquet, joined by
prompt_id): knn, logreg, logreg_bench. For each lambda, each test prompt goes to the model
maximizing predicted acc - lambda * predicted cost.

Matched cost: for each dev budget, each per-prompt router takes the lambda whose dev
(out-of-fold) cost is within budget and whose dev accuracy is highest. Its test cost is then
matched exactly by the benchmark router, as a randomized mix of the two adjacent points on the
convex frontier of its test curve. The gain gets a paired bootstrap 95% CI over test prompts.

Outputs (this folder): routers.csv, routing_table.csv, lambda_curve.csv, single_models.csv,
knn_tuning.csv, logreg_tuning.csv, matched_cost.csv, accuracy_vs_cost.png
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
sys.path.insert(0, str(HERE))
from routerbench import DATA, load_routerbench, model_columns  # noqa: E402

import per_prompt as pp  # noqa: E402

SEED = 260
LAMBDAS = np.concatenate([[0.0], np.logspace(0, 5, 51)])   # acc per USD/prompt
BUDGETS = [4e-5, 6e-5, 1e-4, 1.5e-4, 2e-4, 3e-4, 5e-4, 1e-3, 1.5e-3, 2e-3]   # USD/prompt, on dev
N_BOOT = 2000
PER_PROMPT = ["knn", "logreg", "logreg_bench"]
STYLE = {"true_label": dict(color="#1f77b4", marker="o"),
         "knn": dict(color="#ff7f0e", marker="^"),
         "logreg": dict(color="#9467bd", marker="v"),
         "logreg_bench": dict(color="#2ca02c", marker="D")}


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

    # ---------------------------------------------------------- per-prompt routers
    X = pp.load_embeddings(DATA / "emb_minilm512.parquet", df.prompt_id)
    agree = pp.nn_benchmark_agreement(X, df.benchmark.to_numpy(), 3000, SEED)
    chance = float((df.benchmark.value_counts(normalize=True) ** 2).sum())
    print(f"embedding alignment check: nearest-neighbor benchmark agreement {agree:.3f} "
          f"(chance {chance:.3f})")
    assert agree > 0.9, "embeddings look misaligned with prompts"
    Xd, Xt = X[dev], X[test]
    Yd, Cd = d[models].to_numpy(float), cost[dev][models].to_numpy()
    folds = d.fold.to_numpy()

    print("knn ...", flush=True)
    knn = pp.knn_router(Xd, Xt, Yd, Cd, folds)
    knn["tuning"].to_csv(HERE / "knn_tuning.csv", index=False)
    print(f"  k = {knn['k']}")
    onehot = pd.get_dummies(df.benchmark).to_numpy(np.float32)
    F = np.hstack([X, onehot])
    print("logreg ...", flush=True)
    lr = pp.logreg_router(Xd, Xt, Yd, folds, models, SEED)
    print("logreg + benchmark ...", flush=True)
    lrb = pp.logreg_router(F[dev], F[test], Yd, folds, models, SEED)
    pd.concat([lr["tuning"].assign(features="minilm"),
               lrb["tuning"].assign(features="minilm+benchmark")]
              ).to_csv(HERE / "logreg_tuning.csv", index=False)
    pred = {"knn": knn, "logreg": lr, "logreg_bench": lrb}
    # (dev oof, test) predicted cost: kNN neighbor-mean cost, shared by the per-prompt routers
    pcost = (knn["oof_cost"], knn["test_cost"])

    # ---------------------------------------------------------- cost-aware curves
    bench_dev = d.benchmark.reset_index(drop=True)
    Ydv, Cdv = Yd, Cd
    curve, choice_te = [], {}     # choice_te[(router, lam)] = per-test-prompt model index
    midx = {m: k for k, m in enumerate(models)}
    for lam in LAMBDAS:
        t = pick(acc_b, cost_b, lam)
        jd = bench_dev.map(t).map(midx).to_numpy()
        dev_acc, dev_cost = Ydv[np.arange(len(jd)), jd].mean(), Cdv[np.arange(len(jd)), jd].mean()
        for name, labels in [("true_label", bench_te), ("svm", pred_te)]:
            jt = labels.map(t).map(midx).to_numpy()
            choice_te[(name, lam)] = jt
            curve.append((lam, name, dev_acc, dev_cost, *score_idx(jt, Yte, Cte), int(t.nunique())))
        for name in PER_PROMPT:
            jd = pp.route(pred[name]["oof"], pcost[0], lam)
            jt = pp.route(pred[name]["test"], pcost[1], lam)
            choice_te[(name, lam)] = jt
            curve.append((lam, name, *score_idx(jd, Ydv, Cdv), *score_idx(jt, Yte, Cte),
                          int(len(np.unique(jt)))))
    curve = pd.DataFrame(curve, columns=["lambda", "router", "dev_acc", "dev_cost", "test_acc",
                                         "test_cost", "n_models_used"])
    curve.to_csv(HERE / "lambda_curve.csv", index=False)

    lam0 = curve[curve["lambda"] == 0].set_index("router")
    routers = pd.concat([routers, pd.DataFrame(
        [(r, lam0.loc[r, "test_acc"], lam0.loc[r, "test_cost"], note, np.nan) for r, note in
         [("knn", f"lambda=0, k={knn['k']}"), ("logreg", "lambda=0, MiniLM"),
          ("logreg_bench", "lambda=0, MiniLM + benchmark one-hots")]],
        columns=routers.columns)], ignore_index=True)
    routers.to_csv(HERE / "routers.csv", index=False)

    # ---------------------------------------------------------- matched cost + bootstrap
    rng = np.random.default_rng(SEED)
    n_te = int(test.sum())
    W = rng.multinomial(n_te, np.full(n_te, 1 / n_te), size=N_BOOT).astype(np.float32) / n_te
    rows_te = np.arange(n_te)

    def at_budget(name, B):
        g = curve[(curve.router == name) & (curve.dev_cost <= B)]
        if g.empty:
            return None
        g = g.sort_values(["dev_acc", "dev_cost"], ascending=[False, True])
        return float(g.iloc[0]["lambda"])

    # Benchmark comparator at exactly the per-prompt router's test cost: a randomized mix of the
    # two adjacent points on the upper convex hull of the benchmark router's test (cost, acc)
    # points. Per-prompt expected correctness keeps the bootstrap paired. Picking the hull on test
    # favors the benchmark router, so the gains are, if anything, understated.
    bl = (curve[curve.router == "true_label"].sort_values(["test_cost", "test_acc"])
          .drop_duplicates("test_cost", keep="last"))          # one point per cost, most accurate
    hull = []
    for p_ in zip(bl.test_cost, bl.test_acc, bl["lambda"]):     # increasing cost
        if hull and p_[1] <= hull[-1][1]:
            continue                                            # dearer and not more accurate
        while len(hull) >= 2 and ((hull[-1][1] - hull[-2][1]) * (p_[0] - hull[-2][0])
                                  <= (p_[1] - hull[-2][1]) * (hull[-1][0] - hull[-2][0])):
            hull.pop()                                          # on or below the chord: not concave
        hull.append(p_)
    hc = np.array([h[0] for h in hull])

    def bench_at(c):
        """Per-test-prompt expected correctness of the benchmark mix whose mean cost is c."""
        if c <= hc[0] or c >= hc[-1]:
            h = hull[0] if c <= hc[0] else hull[-1]
            return Yte[rows_te, choice_te[("true_label", h[2])]].astype(float), h[0], 1.0, h[2], h[2]
        i = int(np.searchsorted(hc, c))
        lo_, hi_ = hull[i - 1], hull[i]
        w = (hi_[0] - c) / (hi_[0] - lo_[0])          # weight on the cheaper point
        y = (w * Yte[rows_te, choice_te[("true_label", lo_[2])]]
             + (1 - w) * Yte[rows_te, choice_te[("true_label", hi_[2])]])
        return y, c, w, lo_[2], hi_[2]

    matched = []
    for B in BUDGETS:
        for name in PER_PROMPT:
            lr_ = at_budget(name, B)
            if lr_ is None:
                continue
            jr = choice_te[(name, lr_)]
            cr = Cte[rows_te, jr].mean()
            yb, cb_cost, w, l_lo, l_hi = bench_at(cr)
            diff = Yte[rows_te, jr] - yb
            boot = W @ diff.astype(np.float32)
            lo, hi = np.percentile(boot, [2.5, 97.5])
            matched.append(dict(budget=B, router=name, lambda_router=lr_,
                                test_acc=Yte[rows_te, jr].mean(), test_cost=cr,
                                bench_test_acc=yb.mean(), bench_test_cost=cb_cost,
                                bench_mix_w_cheaper=w, bench_lambda_cheaper=l_lo,
                                bench_lambda_dearer=l_hi,
                                gain=diff.mean(), ci_lo=lo, ci_hi=hi))
    matched = pd.DataFrame(matched)
    matched.to_csv(HERE / "matched_cost.csv", index=False)

    # ---------------------------------------------------------- plot
    fig, ax = plt.subplots(figsize=(9, 6))
    for name in ["true_label", *PER_PROMPT]:
        g = curve[curve.router == name].sort_values("test_cost")
        lab = "benchmark router (true label = SVM)" if name == "true_label" else f"{name} router"
        ax.plot(g.test_cost, g.test_acc, ms=3.5, lw=1.4, label=f"{lab} (λ sweep)", **STYLE[name])
    ax.scatter(singles.test_cost, singles.test_acc, color="0.3", zorder=3, s=25, label="single models")
    for m, r in singles.iterrows():
        ax.annotate(m.split("/")[-1], (r.test_cost, r.test_acc), fontsize=7,
                    xytext=(4, 2), textcoords="offset points")
    o = routers.set_index("router").loc["oracle"]
    ax.scatter([o.test_cost], [o.test_acc], marker="*", s=120, color="#d62728", zorder=3, label="oracle")
    ax.set_xscale("log")
    ax.set_xlabel("mean cost per prompt, test (USD, log scale)")
    ax.set_ylabel("test accuracy")
    ax.set_title("Routers: accuracy vs cost (fit on dev, scored on test)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(HERE / "accuracy_vs_cost.png", dpi=150)

    with pd.option_context("display.width", 200, "display.float_format", "{:.6f}".format,
                           "display.max_columns", 20):
        print(routers.to_string(index=False))
        print(f"\nSVM benchmark classification accuracy (test): {clf_acc:.4f}")
        print("\nrouting table (lambda=0):")
        print(table0.to_string())
        print("\nsingle models:")
        print(singles.to_string())
        print("\nknn tuning:")
        print(knn["tuning"].to_string(index=False))
        print("\nlogreg chosen C:")
        t = pd.read_csv(HERE / "logreg_tuning.csv")
        print(t[t.chosen].pivot(index="model", columns="features", values="C").to_string())
        print("\nmatched cost:")
        print(matched.to_string(index=False))


def score_idx(j: np.ndarray, Y: np.ndarray, C: np.ndarray) -> tuple[float, float]:
    r = np.arange(len(j))
    return float(Y[r, j].mean()), float(C[r, j].mean())


if __name__ == "__main__":
    main()
