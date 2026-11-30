"""Exploratory diagnostics: how much of the benchmark-to-oracle gap is learnable?  DEV ONLY.

Run from the repo root:  python src/diagnostics.py

These diagnostics are exploratory and, unlike the estimation code, read dev paired scores
(D = y_v2 - y_v1) from data/prompts_full.parquet. Test prompts are dropped on load and an
assert checks that none remain. Nothing here feeds the estimators.

  1. Within-benchmark heterogeneity  variance of D per benchmark / MMLU subject (n >= 50);
                                     permutation tests (5,000, seed 260) of between-group variance
  2. Reliability                     D under 0-shot vs a 5-shot re-run of the same prompt
  3. Capability-profile headroom     cross-fitted prediction of D from benchmark (+ the 8 non-Claude
                                     models' outcomes or their mean) -- an UPPER BOUND, since those
                                     outcomes are not available for a new prompt at test time

Outputs: results/diagnostics/*.csv and log.txt
"""

from __future__ import annotations

import ast
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV

import causal_io as cio
from evaluate import bottom_k, bottom_order, bottom_within, boot_bottom_mean

OUT = cio.RESULTS / "diagnostics"
SEED = cio.SEED
N_PERM = 5000
N_BOOT = 2000
MIN_N = 50
OTHERS = ["WizardLM/WizardLM-13B-V1.2", "gpt-3.5-turbo-1106", "gpt-4-1106-preview",
          "meta/code-llama-instruct-34b-chat", "meta/llama-2-70b-chat", "mistralai/mistral-7b-chat",
          "mistralai/mixtral-8x7b-chat", "zero-one-ai/Yi-34B-Chat"]
FIVE_SHOT = cio.DATA / "hf5" / "routerbench_5shot.pkl"
HF_REPO = "withmartian/routerbench"


class Tee:
    def __init__(self, path):
        self.f = open(path, "w")

    def write(self, s):
        sys.__stdout__.write(s)
        self.f.write(s)

    def flush(self):
        sys.__stdout__.flush()
        self.f.flush()


def section(t):
    print(f"\n{'=' * 78}\n{t}\n{'=' * 78}")


def load_dev() -> pd.DataFrame:
    full = pd.read_parquet(cio.DATA / "prompts_full.parquet")
    dev = full[full["split"] == "dev"].copy()
    assert (dev["split"] == "dev").all() and len(dev) < len(full), "test prompts must be excluded"
    dev["prompt_id"] = dev["prompt_id"].astype(str)
    dev["D"] = (dev["y_v2"] - dev["y_v1"]).astype(float)
    dev["subject"] = np.where(dev["benchmark"] == "mmlu", dev["subtask"], dev["benchmark"])
    return dev.sort_values("prompt_id").reset_index(drop=True)


# --------------------------------------------------------------------------- 1
def between_var(D: np.ndarray, codes: np.ndarray, G: int) -> float:
    n = np.bincount(codes, minlength=G)
    s = np.bincount(codes, weights=D, minlength=G)
    m = D.mean()
    keep = n > 0
    return float((n[keep] * (s[keep] / n[keep] - m) ** 2).sum() / len(D))


def perm_test(D: np.ndarray, labels: np.ndarray, rng: np.random.Generator) -> dict:
    codes, uniq = pd.factorize(labels)
    G = len(uniq)
    obs = between_var(D, codes, G)
    null = np.array([between_var(D, rng.permutation(codes), G) for _ in range(N_PERM)])
    total = D.var()
    return dict(n=len(D), groups=G, total_var=total, between_var=obs,
                between_share=obs / total, null_between_share_mean=null.mean() / total,
                excess_between_share=(obs - null.mean()) / total,
                p_value=(1 + (null >= obs).sum()) / (1 + N_PERM))


def heterogeneity(dev: pd.DataFrame) -> None:
    section("1. Within-benchmark heterogeneity (dev)")
    rows = []
    for level, col in [("benchmark", "benchmark"), ("mmlu_subject", "subtask")]:
        sub = dev if level == "benchmark" else dev[dev["benchmark"] == "mmlu"]
        for name, g in sub.groupby(col):
            if len(g) >= MIN_N:
                rows.append(dict(level=level, unit=name, n=len(g), mean_D=g.D.mean(), var_D=g.D.var(ddof=1),
                                 win_rate=(g.D > 0).mean(), regression_rate=(g.D < 0).mean(),
                                 se_mean_D=g.D.std(ddof=1) / np.sqrt(len(g))))
    units = pd.DataFrame(rows)
    units.to_csv(OUT / "heterogeneity_units.csv", index=False)
    with pd.option_context("display.float_format", "{:.4f}".format, "display.width", 200):
        print(f"Benchmarks with n >= {MIN_N} (dev):")
        print(units[units.level == "benchmark"].drop(columns="level").sort_values("n", ascending=False).to_string(index=False))
        s = units[units.level == "mmlu_subject"].sort_values("mean_D")
        print(f"\nMMLU subjects (all {len(s)} have n >= {MIN_N}); mean D ranges {s.mean_D.min():+.3f} to "
              f"{s.mean_D.max():+.3f}; median se of a subject mean {s.se_mean_D.median():.3f}")
        print("lowest 5:\n" + s.head(5)[["unit", "n", "mean_D", "se_mean_D"]].to_string(index=False))
        print("highest 5:\n" + s.tail(5)[["unit", "n", "mean_D", "se_mean_D"]].to_string(index=False))

    rng = np.random.default_rng(SEED)
    mm = dev[dev.benchmark == "mmlu"]
    tests = [dict(test="between MMLU subjects (within MMLU)", **perm_test(mm.D.to_numpy(), mm.subtask.to_numpy(), rng)),
             dict(test="between benchmarks (all dev)", **perm_test(dev.D.to_numpy(), dev.benchmark.to_numpy(), rng))]
    perm = pd.DataFrame(tests)
    perm.to_csv(OUT / "heterogeneity_permutation.csv", index=False)
    print(f"\nPermutation tests ({N_PERM} label shuffles, seed {SEED}); statistic = n-weighted between-group "
          "variance of mean D. 'excess' = observed minus permutation-null mean, as a share of total var(D).")
    with pd.option_context("display.float_format", "{:.4g}".format, "display.width", 200):
        print(perm.to_string(index=False))
    print("\nVariance decomposition of D: only MMLU has several subjects; every other benchmark is a single "
          "subtask, so its variance is 100% within-subject.")
    r = perm.iloc[0]
    print(f"MMLU: between subjects {r.between_share:.2%} of var(D) (chance level {r.null_between_share_mean:.2%}), "
          f"within subjects {1 - r.between_share:.2%}.")


# --------------------------------------------------------------------------- 2
def clean(s) -> str:
    s = str(s).strip()
    if s.startswith("["):
        try:
            t = ast.literal_eval(s)
            if isinstance(t, (list, tuple)):
                return "\n\n".join(str(x).strip() for x in t)
        except (ValueError, SyntaxError):
            pass
    return s


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.lower()).strip()


def reliability(dev: pd.DataFrame) -> None:
    section("2. Noise vs signal: 0-shot vs 5-shot (dev)")
    if not FIVE_SHOT.exists():
        from huggingface_hub import hf_hub_download
        hf_hub_download(HF_REPO, FIVE_SHOT.name, repo_type="dataset", local_dir=FIVE_SHOT.parent)
    f = pd.read_pickle(FIVE_SHOT)
    f["sample_id"] = f["sample_id"].astype(str)
    f["q5"] = f["prompt"].map(clean).map(norm)
    q0 = dev.set_index("prompt_id")["prompt"].map(norm)

    # match: sample_id; if the id repeats in the 5-shot file, keep rows containing the 0-shot
    # question (last 200 normalized chars), then the first of those (in RouterBench the repeated
    # rows differ only in their few-shot examples and carry identical Claude scores).
    # Every match must contain the question.
    cand = f[f.sample_id.isin(q0.index)].copy()
    cand["tail_ok"] = [q0[i][-200:] in q for i, q in zip(cand.sample_id, cand.q5)]
    n_dup_ids = int(cand.sample_id.duplicated(keep=False).groupby(cand.sample_id).any().sum())
    cand = cand[cand.tail_ok]
    dup_scores_equal = int((cand[cand.sample_id.duplicated(keep=False)].groupby("sample_id")[["claude-v1", "claude-v2"]]
                            .nunique().max(axis=1) == 1).sum())
    cand = cand[~cand.sample_id.duplicated(keep="first")]
    m = dev.merge(cand[["sample_id", "q5", "claude-v1", "claude-v2"]].rename(
        columns={"sample_id": "prompt_id", "claude-v1": "v1_5", "claude-v2": "v2_5"}), on="prompt_id", how="left")
    m["matched"] = m["q5"].notna()
    m["identical_text"] = m["matched"] & (m["q5"] == m["prompt_id"].map(q0))
    m[["v1_5", "v2_5"]] = m[["v1_5", "v2_5"]].astype(float)
    m["binary5"] = m["v1_5"].isin([0, 1]) & m["v2_5"].isin([0, 1])
    m["same_scores"] = (m["v1_5"] == m["y_v1"]) & (m["v2_5"] == m["y_v2"])
    m["used"] = m["matched"] & ~m["identical_text"] & m["binary5"]

    match = m.groupby("benchmark").agg(n_dev=("prompt_id", "size"), matched=("matched", "sum"),
                                       identical_text=("identical_text", "sum"),
                                       identical_text_same_scores=("same_scores", lambda s: int((s & m.loc[s.index, "identical_text"]).sum())),
                                       used=("used", "sum")).reset_index()
    match.to_csv(OUT / "reliability_matching.csv", index=False)
    print(f"Matching: by sample_id ({int(m.matched.sum())}/{len(m)} dev prompts). {n_dup_ids} dev ids repeat in the "
          f"5-shot file (Claude scores equal across the repeats for {dup_scores_equal} of them); the first row containing "
          "the 0-shot question was kept. Every match contains the 0-shot question.")
    print(f"Excluded: {int(m.identical_text.sum())} matched prompts whose 5-shot text is identical to 0-shot. "
          f"Their Claude scores are identical in {int((m.identical_text & m.same_scores).sum())} of them, "
          "i.e. copied, not re-run, which would inflate reliability.")
    print(f"Used: {int(m.used.sum())} dev prompts (5-shot text differs and both 5-shot scores are binary).")
    print(match[match.matched > 0].to_string(index=False))

    u = m[m.used].copy()
    u["D5"] = u["v2_5"] - u["v1_5"]

    def stats(g):
        either = (g.D != 0) | (g.D5 != 0)
        agree = np.sign(g.D) == np.sign(g.D5)
        p0 = [(np.sign(g.D) == s).mean() for s in (-1, 0, 1)]
        p5 = [(np.sign(g.D5) == s).mean() for s in (-1, 0, 1)]
        chance = (p0[0] * p5[0] + p0[2] * p5[2]) / (1 - p0[1] * p5[1])
        return pd.Series(dict(n=len(g), corr_D=np.corrcoef(g.D, g.D5)[0, 1],
                              corr_y_v1=np.corrcoef(g.y_v1, g.v1_5)[0, 1], corr_y_v2=np.corrcoef(g.y_v2, g.v2_5)[0, 1],
                              n_either_nonzero=int(either.sum()), sign_agree=agree[either].mean(),
                              sign_agree_chance=chance, var_D0=g.D.var(), var_D5=g.D5.var()))

    accs = u.groupby("benchmark").agg(n=("D", "size"), acc_v1_0shot=("y_v1", "mean"), acc_v1_5shot=("v1_5", "mean"),
                                      acc_v2_0shot=("y_v2", "mean"), acc_v2_5shot=("v2_5", "mean"),
                                      mean_D_0shot=("D", "mean"), mean_D_5shot=("D5", "mean")).reset_index()
    accs.to_csv(OUT / "reliability_accuracy.csv", index=False)
    with pd.option_context("display.float_format", "{:.3f}".format, "display.width", 200):
        print("\nAccuracy under each condition (used prompts). Large condition-specific shifts, especially v2 under\n"
              "5-shot, mean the 5-shot D is not a clean replicate of the 0-shot D:")
        print(accs.to_string(index=False))

    rel = pd.concat([stats(u).to_frame().T.assign(benchmark="ALL"),
                     u.groupby("benchmark").apply(stats, include_groups=False).reset_index()], ignore_index=True)
    rel = rel[["benchmark"] + [c for c in rel.columns if c != "benchmark"]]
    rel.to_csv(OUT / "reliability.csv", index=False)
    with pd.option_context("display.float_format", "{:.4f}".format, "display.width", 200):
        print("\n" + rel.to_string(index=False))
    r = rel.iloc[0]
    print(f"\nReading as test-retest reliability: corr(D_0shot, D_5shot) = {r.corr_D:.3f}. If D = stable signal + "
          f"independent noise, about {r.corr_D:.0%} of var(D) is stable and about {1 - r.corr_D:.0%} looks like noise. "
          "CAVEAT: 5-shot is a different condition, not a pure replicate; real effect changes between conditions "
          "also lower the correlation, so this overstates the noise share (reliability is at least this). Here the "
          "condition shift is large (see the accuracy table: v2 drops sharply under 5-shot on hellaswag and "
          "arc-challenge while v1 rises), so the correlation is a loose lower bound, not a reliability estimate.")


# --------------------------------------------------------------------------- 3
def headroom(dev: pd.DataFrame) -> None:
    section("3. Capability-profile headroom (dev, cross-fitted over the 5 dev folds)")
    print("NOTE: the 8 non-Claude outcomes are NOT available for a new prompt at test time. These numbers are an\n"
          "UPPER BOUND on what a representation could learn from these signals, not an achievable test result.")
    benches = sorted(dev.benchmark.unique())
    B = (dev.benchmark.to_numpy()[:, None] == np.array(benches)[None, :]).astype(float)
    Y8 = dev[OTHERS].to_numpy(float)
    diff = (1 - Y8.mean(axis=1))[:, None]
    feats = {"a_bench": B, "b_bench+8models": np.hstack([B, Y8]), "c_bench+difficulty": np.hstack([B, diff])}
    names = {"a_bench": [f"bench={b}" for b in benches],
             "b_bench+8models": [f"bench={b}" for b in benches] + OTHERS,
             "c_bench+difficulty": [f"bench={b}" for b in benches] + ["difficulty"]}
    D, fold = dev.D.to_numpy(), dev.fold.to_numpy()
    y1, y2 = dev.y_v1.to_numpy(float), dev.y_v2.to_numpy(float)
    bench = dev.benchmark.to_numpy()

    def model(kind):
        if kind == "ridge":
            return RidgeCV(alphas=np.logspace(-3, 4, 15))
        return HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, max_leaf_nodes=15,
                                             early_stopping=False, random_state=SEED)

    preds = {}
    for kind in ["ridge", "gbm"]:
        for fs, X in feats.items():
            p = np.empty(len(D))
            for k in np.unique(fold):
                tr, te = fold != k, fold == k
                p[te] = model(kind).fit(X[tr], D[tr]).predict(X[te])
            preds[(kind, fs)] = p

    rng = np.random.default_rng(SEED)
    tie = rng.random(len(D))
    sst = ((D - D.mean()) ** 2).sum()
    rows = []
    for (kind, fs), p in preds.items():
        c = np.where(p > 0, y2, y1)
        rows.append(dict(model=kind, features=fs, oof_r2=1 - ((D - p) ** 2).sum() / sst, route_acc=c.mean(),
                         share_routed_v2=(p > 0).mean(), bottom10_D=D[bottom_k(p, tie)].mean(),
                         bottom10_within_D=D[bottom_within(p, tie, bench)].mean()))
    res = pd.DataFrame(rows)
    ref = dict(always_v1=y1.mean(), always_v2=y2.mean(), oracle=np.maximum(y1, y2).mean(), mean_D=D.mean())
    for k, v in ref.items():
        res[k] = v
    res.to_csv(OUT / "headroom.csv", index=False)
    with pd.option_context("display.float_format", "{:.4f}".format, "display.width", 200):
        print(f"\nalways-v1 {ref['always_v1']:.4f}  always-v2 {ref['always_v2']:.4f}  oracle {ref['oracle']:.4f}  "
              f"mean D {ref['mean_D']:+.4f}  (dev n={len(D)}; route to v2 if prediction > 0)")
        print(res.drop(columns=list(ref)).to_string(index=False))

    # paired bootstrap, same resamples for every comparison, in chunks
    brng = np.random.default_rng([SEED, 3])
    n, chunk = len(D), 200
    orders = {k: bottom_order(p, tie) for k, p in preds.items()}
    correct = {k: np.where(p > 0, y2, y1) for k, p in preds.items()}
    sq = {k: (D - p) ** 2 for k, p in preds.items()}
    acc = {k: [] for k in preds}
    bot = {k: [] for k in preds}
    r2 = {k: [] for k in preds}
    for start in range(0, N_BOOT, chunk):
        b = min(chunk, N_BOOT - start)
        idx = brng.integers(0, n, size=(b, n))
        counts = np.bincount((idx + np.arange(b)[:, None] * n).ravel(), minlength=b * n).reshape(b, n)
        sD, sD2 = counts @ D, counts @ (D ** 2)
        sst_b = sD2 - sD ** 2 / n
        for k in preds:
            acc[k].append(counts @ correct[k] / n)
            bot[k].append(boot_bottom_mean(counts, orders[k], D))
            r2[k].append(1 - (counts @ sq[k]) / sst_b)
    boot = []
    for kind in ["ridge", "gbm"]:
        base = (kind, "a_bench")
        for fs in ["b_bench+8models", "c_bench+difficulty"]:
            k = (kind, fs)
            for metric, store in [("oof_r2", r2), ("route_acc", acc), ("bottom10_D", bot)]:
                d = np.concatenate(store[k]) - np.concatenate(store[base])
                point = res.set_index(["model", "features"]).loc[k, metric] - res.set_index(["model", "features"]).loc[base, metric]
                boot.append(dict(model=kind, comparison=f"{fs} - a_bench", metric=metric, diff=point,
                                 ci_lo=np.quantile(d, 0.025), ci_hi=np.quantile(d, 0.975)))
    boot = pd.DataFrame(boot)
    boot.to_csv(OUT / "headroom_bootstrap.csv", index=False)
    with pd.option_context("display.float_format", "{:+.4f}".format, "display.width", 200):
        print(f"\nPaired bootstrap ({N_BOOT} resamples of dev prompts, same resamples for all rows), 95% percentile CI:")
        print(boot.to_string(index=False))

    m = RidgeCV(alphas=np.logspace(-3, 4, 15)).fit(feats["b_bench+8models"], D)
    coef = pd.DataFrame(dict(feature=names["b_bench+8models"], coef=m.coef_))
    coef["is_model"] = coef.feature.isin(OTHERS)
    coef = coef.reindex(coef.coef.abs().sort_values(ascending=False).index)
    coef.to_csv(OUT / "headroom_ridge_coefs_b.csv", index=False)
    print(f"\nTop 10 ridge coefficients, (b) fit on all dev (alpha={m.alpha_:.3g}); target D = y_v2 - y_v1, "
          "features are 0/1, conditional on benchmark:")
    with pd.option_context("display.float_format", "{:+.4f}".format):
        print(coef.head(10).to_string(index=False))
    print("\nModel coefficients only:")
    with pd.option_context("display.float_format", "{:+.4f}".format):
        print(coef[coef.is_model].to_string(index=False))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    sys.stdout = Tee(OUT / "log.txt")
    dev = load_dev()
    print(f"dev prompts: {len(dev)} (test prompts excluded; paired dev scores used for exploration only)")
    heterogeneity(dev)
    reliability(dev)
    headroom(dev)
    sys.stdout.flush()


if __name__ == "__main__":
    main()
