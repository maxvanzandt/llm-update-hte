"""Score tau_hat against the hidden truth on test prompts. The only reader of paired scores.

Run from the repo root:  python src/evaluate.py

Per setting x seed x method x estimator x features (test prompts only, D = y_v2 - y_v1):
  routing accuracy   route to v2 if tau_hat >= 0, else v1  (ties at exactly 0 go to v2)
  reference points   always-v1, always-v2, oracle = mean max(y_v1, y_v2)
  gap closed         (acc - acc_ref) / (oracle - acc_ref); ref = bench_mean x dr x bench features
  bottom-10% D       mean D over the ceil(10%) prompts with the lowest tau_hat (ties broken by
                     a fixed random key, seed 260), next to the overall mean D
  within-bench       same, ranking inside each benchmark (ceil(10%) of each), pooled
  rmse               sqrt(mean (tau_hat - D)^2)   (Proposition 2a)
  bootstrap          2,000 paired resamples of test prompts (seed 260), the same resamples for
                     every row: 95% percentile CIs for (row - ref) in routing accuracy and in
                     bottom-10% D
Outputs: results/eval_long.csv, results/eval_summary.csv, results/eval_checks.txt
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import causal_io as cio

N_BOOT = 2000
BOTTOM = 0.10
REF = ("bench_mean", "dr", "bench")
KEYS = ["setting", "seed", "method", "estimator", "features"]
CFG = ["method", "estimator", "features"]


def route_correct(tau: np.ndarray, y1: np.ndarray, y2: np.ndarray) -> np.ndarray:
    """Per-prompt correctness of the router: v2 when tau >= 0 (ties at 0 go to v2)."""
    return np.where(tau >= 0, y2, y1).astype(float)


def bottom_order(tau: np.ndarray, tie_key: np.ndarray) -> np.ndarray:
    """Prompt indices sorted by tau ascending; equal tau ordered by the fixed random key."""
    return np.lexsort((tie_key, tau))


def bottom_k(tau: np.ndarray, tie_key: np.ndarray, frac: float = BOTTOM) -> np.ndarray:
    k = int(np.ceil(frac * len(tau)))
    return bottom_order(tau, tie_key)[:k]


def bottom_within(tau: np.ndarray, tie_key: np.ndarray, groups: np.ndarray, frac: float = BOTTOM) -> np.ndarray:
    picked = []
    for g in np.unique(groups):
        idx = np.flatnonzero(groups == g)
        picked.append(idx[bottom_k(tau[idx], tie_key[idx], frac)])
    return np.concatenate(picked)


def boot_bottom_mean(counts: np.ndarray, order: np.ndarray, D: np.ndarray, frac: float = BOTTOM) -> np.ndarray:
    """Bottom-frac mean of D in each bootstrap resample, given multiplicity counts (B x N)."""
    k = int(np.ceil(frac * counts.shape[1]))
    C = counts[:, order]
    before = np.cumsum(C, axis=1) - C
    take = np.clip(k - before, 0, C)
    return (take * D[order]).sum(axis=1) / k


def main(tau_path: Path, paired_path: Path, results: Path) -> None:
    truth = cio.load_paired_test(paired_path)
    tau = pd.read_parquet(tau_path)
    tau["prompt_id"] = tau["prompt_id"].astype(str)
    ids = truth["prompt_id"].to_numpy()
    N = len(ids)
    y1, y2 = truth["y_v1"].to_numpy(float), truth["y_v2"].to_numpy(float)
    D = y2 - y1
    bench = truth["benchmark"].to_numpy()

    rng = np.random.default_rng(cio.SEED)
    tie_key = rng.random(N)
    idx = rng.integers(0, N, size=(N_BOOT, N))
    counts = np.bincount((idx + np.arange(N_BOOT)[:, None] * N).ravel(),
                         minlength=N_BOOT * N).reshape(N_BOOT, N).astype(np.int32)
    del idx

    always_v1, always_v2, oracle = y1.mean(), y2.mean(), np.maximum(y1, y2).mean()
    rows = []
    for (setting, seed), g in tau.groupby(["setting", "seed"], sort=True):
        vecs = {}
        for cfg, h in g.groupby(CFG, sort=True):
            h = h.set_index("prompt_id").reindex(ids)
            if h["tau_hat"].isna().any():
                raise ValueError(f"tau_hat does not cover all test prompts for {setting}/{seed}/{cfg}")
            vecs[cfg] = h["tau_hat"].to_numpy(float)
        if REF not in vecs:
            raise ValueError(f"reference {REF} missing for {setting}/{seed}")
        t_ref = vecs[REF]
        c_ref = route_correct(t_ref, y1, y2)
        acc_ref = c_ref.mean()
        boot_bot_ref = boot_bottom_mean(counts, bottom_order(t_ref, tie_key), D)
        for cfg, t in vecs.items():
            c = route_correct(t, y1, y2)
            acc = c.mean()
            d_acc_boot = counts @ (c - c_ref) / N
            d_bot_boot = boot_bottom_mean(counts, bottom_order(t, tie_key), D) - boot_bot_ref
            rows.append(dict(
                setting=setting, seed=int(seed), **dict(zip(CFG, cfg)), n_test=N,
                acc=acc, always_v1=always_v1, always_v2=always_v2, oracle=oracle,
                gap_closed=(acc - acc_ref) / (oracle - acc_ref),
                share_routed_v2=(t >= 0).mean(), mean_D=D.mean(), mean_tau=t.mean(),
                bottom10_D=D[bottom_k(t, tie_key)].mean(),
                bottom10_within_D=D[bottom_within(t, tie_key, bench)].mean(),
                rmse=np.sqrt(np.mean((t - D) ** 2)),
                d_acc_vs_ref=acc - acc_ref,
                d_acc_lo=np.quantile(d_acc_boot, 0.025), d_acc_hi=np.quantile(d_acc_boot, 0.975),
                d_bottom10_vs_ref=D[bottom_k(t, tie_key)].mean() - D[bottom_k(t_ref, tie_key)].mean(),
                d_bottom10_lo=np.quantile(d_bot_boot, 0.025), d_bottom10_hi=np.quantile(d_bot_boot, 0.975),
            ))
        print(f"evaluated {setting:<13} seed {seed}: {len(vecs)} configs")

    long = pd.DataFrame(rows)
    results.mkdir(exist_ok=True)
    long.to_csv(results / "eval_long.csv", index=False)

    metrics = ["acc", "gap_closed", "share_routed_v2", "mean_tau", "bottom10_D",
               "bottom10_within_D", "rmse", "d_acc_vs_ref", "d_bottom10_vs_ref"]
    grp = long.groupby(["setting", *CFG], sort=True)
    summary = grp[metrics].agg(["mean", "std"])
    summary.columns = [f"{a}_{b}" for a, b in summary.columns]
    for col in ["d_acc_lo", "d_acc_hi", "d_bottom10_lo", "d_bottom10_hi"]:
        summary[f"{col}_mean"] = grp[col].mean()
    summary["d_acc_ci_excl0_seeds"] = grp.apply(
        lambda x: int(((x.d_acc_lo > 0) | (x.d_acc_hi < 0)).sum()), include_groups=False)
    summary["d_bottom10_ci_excl0_seeds"] = grp.apply(
        lambda x: int(((x.d_bottom10_lo > 0) | (x.d_bottom10_hi < 0)).sum()), include_groups=False)
    summary["n_seeds"] = grp.size()
    for col in ["always_v1", "always_v2", "oracle", "mean_D"]:
        summary[col] = grp[col].first()
    summary = summary.reset_index()
    summary.to_csv(results / "eval_summary.csv", index=False)

    print_tables(summary)
    checks = sanity_checks(long, tau, truth, results)
    (results / "eval_checks.txt").write_text(checks)
    print("\n" + checks)
    print(f"wrote {results / 'eval_long.csv'}, {results / 'eval_summary.csv'}, {results / 'eval_checks.txt'}")


def print_tables(s: pd.DataFrame) -> None:
    for setting, g in s.groupby("setting", sort=False):
        r0 = g.iloc[0]
        print(f"\n=== {setting}  (always-v1 {r0.always_v1:.3f}, "
              f"always-v2 {r0.always_v2:.3f}, oracle {r0.oracle:.3f}, mean D {r0.mean_D:+.4f}; "
              f"ref = bench_mean DR [bench]; mean ± sd over {int(r0.n_seeds)} seeds)")
        print(f"{'method':<19}{'est':<7}{'features':<14}{'route acc':>15}{'Δacc vs ref [95% CI]':>28}"
              f"{'gap closed':>12}{'bot10 D':>10}{'bot10 within':>14}{'RMSE':>8}")
        order = {"plugin": 0, "dr": 1}
        g = g.assign(_o=g.estimator.map(order)).sort_values(["method", "_o", "features"])
        for _, r in g.iterrows():
            ci = f"{r.d_acc_vs_ref_mean:+.4f} [{r.d_acc_lo_mean:+.4f},{r.d_acc_hi_mean:+.4f}]"
            print(f"{r.method:<19}{r.estimator:<7}{r.features:<14}"
                  f"{r.acc_mean:>8.4f}±{r.acc_std:.4f}{ci:>28}{r.gap_closed_mean:>+12.3f}"
                  f"{r.bottom10_D_mean:>+10.4f}{r.bottom10_within_D_mean:>+14.4f}{r.rmse_mean:>8.4f}")


def sanity_checks(long: pd.DataFrame, tau: pd.DataFrame, truth: pd.DataFrame, results: Path) -> str:
    out, ok_all = [], True

    def check(name: str, ok: bool, detail: str) -> None:
        nonlocal ok_all
        ok_all &= bool(ok)
        out.append(f"[{'PASS' if ok else 'FAIL'}] {name}\n       {detail}")

    # 1. oracle bounds every router; always-v2 on test vs dev
    worst = (long.oracle - long.acc).min()
    check("oracle >= every router", worst >= -1e-12, f"min(oracle - acc) over {len(long)} rows = {worst:+.4f}")
    dev = pd.read_csv(results / "dev_wins_ties_regressions.csv").set_index("benchmark").loc["ALL"]
    a2 = long.always_v2.iat[0]
    check("always-v2 accuracy on test ≈ dev", abs(a2 - dev.acc_v2) < 0.02,
          f"test {a2:.4f} vs dev {dev.acc_v2:.4f} (|diff| {abs(a2 - dev.acc_v2):.4f} < 0.02); "
          f"always-v1 test {long.always_v1.iat[0]:.4f} vs dev {dev.acc_v1:.4f}")

    # 2. bench_mean DR sign by benchmark
    t = tau[(tau.method == "bench_mean") & (tau.estimator == "dr") & (tau.features == "bench")]
    t = t.merge(truth[["prompt_id", "benchmark"]], on="prompt_id")
    by = t.groupby(["setting", "benchmark"]).tau_hat.mean().unstack()
    for s in by.index:
        h, m = by.loc[s, "hellaswag"], by.loc[s, "mmlu"]
        check(f"bench_mean DR sign [{s}]: hellaswag > 0, mmlu < 0", h > 0 and m < 0,
              f"mean tau_hat hellaswag {h:+.4f}, mmlu {m:+.4f} (dev audit: hellaswag +0.055, mmlu -0.031)")

    # 3. Proposition 1 in miniature
    def mean_tau(setting, method, est, feat):
        x = long[(long.setting == setting) & (long.method == method) & (long.estimator == est) & (long.features == feat)]
        return x.set_index("seed").mean_tau, x.set_index("seed").mean_D
    if "rand50" in long.setting.values:
        p, _ = mean_tau("rand50", "bench_mean", "plugin", "none")
        d, _ = mean_tau("rand50", "bench_mean", "dr", "bench")
        r = tau[(tau.setting == "rand50") & (tau.method == "bench_mean")]
        w = r.pivot_table(index=["seed", "prompt_id"], columns="estimator", values="tau_hat")
        mad = (w["plugin"] - w["dr"]).abs().mean()
        diff = (p - d).abs().mean()
        check("rand50: bench_mean plug-in ≈ DR", diff < 0.01 and mad < 0.03,
              f"|mean tau plug-in - DR| averaged over seeds {diff:.4f} (< 0.01); "
              f"per-prompt mean |plug-in - DR| {mad:.4f} (< 0.03)")
    if "bench_strong" in long.setting.values:
        # Both estimators are fit on dev, so their estimand is the dev ATE (from the audit's
        # dev table). The test mean D differs from it by test-sample noise (shown for context).
        p, D = mean_tau("bench_strong", "const", "plugin", "none")
        d, _ = mean_tau("bench_strong", "const", "dr", "bench")
        ate = dev.ate
        bp, bd = (p - ate).mean(), (d - ate).mean()
        check("bench_strong: plug-in const biased, DR const not (vs true dev ATE)",
              abs(bp) > 0.01 and abs(bp) > 2 * abs(bd),
              f"true dev ATE {ate:+.4f}; mean tau (avg over seeds): plug-in const {p.mean():+.4f} "
              f"(bias {bp:+.4f}), DR const {d.mean():+.4f} (bias {bd:+.4f}); need |plug-in bias| > 0.01 "
              f"and > 2x |DR bias|. Per-seed bias plug-in {np.round((p - ate).to_numpy(), 4).tolist()}, "
              f"DR {np.round((d - ate).to_numpy(), 4).tolist()}. (Test mean D is {D.mean():+.4f}; "
              f"it differs from the dev ATE by test-sample noise, so it is not the bias reference.)")

    # 4. bottom-10% of bench_mean is worse than average
    x = long[(long.method == "bench_mean") & (long.estimator == "dr") & (long.features == "bench")]
    for s, g in x.groupby("setting"):
        check(f"bench_mean DR bottom-10% D < overall mean D [{s}]", (g.bottom10_D < g.mean_D).all(),
              f"bottom-10% D {g.bottom10_D.mean():+.4f} vs mean D {g.mean_D.mean():+.4f} "
              f"(holds in {(g.bottom10_D < g.mean_D).sum()}/{len(g)} seeds)")

    out.append(
        "\nNotes\n"
        "- Routing ties: tau_hat == 0 routes to v2.\n"
        "- When tau_hat is constant within a benchmark (bench features, bench_mean plug-in), the\n"
        "  within-benchmark bottom-10% is chosen entirely by the seed-260 tie-break key, so those\n"
        "  rows share one value; the same holds overall for const plug-in (constant tau_hat).\n"
        "- RMSE vs D is dominated by the irreducible variance of D in {-1, 0, 1}; compare rows by\n"
        "  differences, not levels.")
    out.insert(0, f"Sanity checks: {'ALL PASS' if ok_all else 'SOME FAILED'}\n")
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tau", type=Path, default=cio.DATA / "tau_hat.parquet")
    ap.add_argument("--paired", type=Path, default=cio.DATA / "prompts_full.parquet")
    ap.add_argument("--results", type=Path, default=cio.RESULTS)
    a = ap.parse_args()
    main(a.tau, a.paired, a.results)
