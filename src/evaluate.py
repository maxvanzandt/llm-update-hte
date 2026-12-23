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

With --decisions, instead: only the routers listed in results/eval_representations.csv (Table 2)
are re-scored with the same rule, and nothing above is rewritten. Writes
  data/router_decisions_test.parquet   per-prompt decision (chose_v2) per router x setting x seed
  results/diagnostics/router_decisions.csv / router_decisions.md   counts by D cell, averaged over
                                       the 3 settings x 5 seeds, plus always-v1/v2 and oracle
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


CELLS = ["both_right", "both_wrong", "v2_only_chose_v2", "v2_only_chose_v1",
         "v1_only_chose_v1", "v1_only_chose_v2"]


def cell_counts(chose_v2: np.ndarray, y1: np.ndarray, y2: np.ndarray) -> dict:
    """Test-prompt counts by D cell and the router's choice."""
    D = y2 - y1
    tie = D == 0
    return dict(both_right=int((tie & (y1 == 1)).sum()), both_wrong=int((tie & (y1 == 0)).sum()),
                v2_only_chose_v2=int(((D > 0) & chose_v2).sum()),
                v2_only_chose_v1=int(((D > 0) & ~chose_v2).sum()),
                v1_only_chose_v1=int(((D < 0) & ~chose_v2).sum()),
                v1_only_chose_v2=int(((D < 0) & chose_v2).sum()))


def decisions(tau_path: Path, paired_path: Path, results: Path, table: Path, out_parquet: Path) -> None:
    truth = cio.load_paired_test(paired_path)
    ids = truth["prompt_id"].to_numpy()
    N = len(ids)
    y1, y2 = truth["y_v1"].to_numpy(float), truth["y_v2"].to_numpy(float)
    t2 = pd.read_csv(table)
    configs = t2[["learner", *CFG]].drop_duplicates()
    tau = pd.read_parquet(tau_path)
    tau["prompt_id"] = tau["prompt_id"].astype(str)
    tau = tau.merge(configs, on=CFG, how="inner")

    rows, dec = [], []
    for (learner, setting, seed), g in tau.groupby(["learner", "setting", "seed"], sort=True):
        h = g.set_index("prompt_id").reindex(ids)
        if h["tau_hat"].isna().any():
            raise ValueError(f"tau_hat does not cover all test prompts for {learner}/{setting}/{seed}")
        t = h["tau_hat"].to_numpy(float)
        chose_v2 = t >= 0                                   # same rule as route_correct
        acc = route_correct(t, y1, y2).mean()
        rows.append(dict(learner=learner, setting=setting, seed=int(seed), acc=acc,
                         share_routed_v2=chose_v2.mean(), **cell_counts(chose_v2, y1, y2)))
        dec.append(pd.DataFrame(dict(prompt_id=ids, learner=learner, setting=setting, seed=int(seed),
                                     **dict(zip(CFG, g[CFG].iloc[0])), tau_hat=t, chose_v2=chose_v2)))
    runs = pd.DataFrame(rows)
    n_runs = runs.groupby("learner").size()
    if (n_runs != 15).any():
        raise ValueError(f"expected 3 settings x 5 seeds per router: {n_runs.to_dict()}")

    # reproduce Table 2 accuracy before reporting anything
    chk = runs.groupby(["setting", "learner"]).acc.mean().rename("acc_rerun").reset_index()
    chk = chk.merge(t2[["setting", "learner", "acc_mean"]], on=["setting", "learner"], validate="one_to_one")
    worst = (chk.acc_rerun - chk.acc_mean).abs().max()
    if worst > 1e-12:
        raise ValueError(f"re-scored accuracy differs from {table.name} by {worst}")

    out_parquet.parent.mkdir(exist_ok=True)
    pd.concat(dec, ignore_index=True).to_parquet(out_parquet, index=False)

    def finish(df: pd.DataFrame) -> pd.DataFrame:
        df["v2_only"] = df.v2_only_chose_v2 + df.v2_only_chose_v1
        df["v1_only"] = df.v1_only_chose_v1 + df.v1_only_chose_v2
        df["discordant"] = df.v2_only + df.v1_only
        df["discordant_routed_correctly"] = df.v2_only_chose_v2 + df.v1_only_chose_v1
        df["share_discordant_correct"] = df.discordant_routed_correctly / df.discordant
        df["acc_check"] = (df.both_right + df.discordant_routed_correctly) / N
        return df

    order = list(dict.fromkeys(t2.learner))
    avg = runs.groupby("learner")[["acc", "share_routed_v2", *CELLS]].mean().loc[order].reset_index()
    avg.insert(1, "n_runs", 15)
    ref = []
    for name, chose in [("always-v1", np.zeros(N, bool)), ("always-v2", np.ones(N, bool)),
                        ("oracle", (y2 - y1) > 0)]:
        c = np.where(chose, y2, y1)
        ref.append(dict(learner=name, n_runs=1, acc=np.maximum(y1, y2).mean() if name == "oracle" else c.mean(),
                        share_routed_v2=chose.mean(), **cell_counts(chose, y1, y2)))
    out = finish(pd.concat([avg, pd.DataFrame(ref)], ignore_index=True))
    assert np.allclose(out.acc, out.acc_check), "cell counts do not add up to routing accuracy"
    out = out.drop(columns="acc_check")
    out.insert(2, "n_test", N)
    diag = results / "diagnostics"
    diag.mkdir(exist_ok=True)
    out.to_csv(diag / "router_decisions.csv", index=False)
    runs.to_csv(diag / "router_decisions_by_run.csv", index=False)

    r0 = out.iloc[0]
    lines = [
        "# Test-set routing decisions for the Table 2 routers",
        "",
        f"Re-scored from `data/tau_hat.parquet` with `python src/evaluate.py --decisions`: route to v2 when "
        f"tau_hat >= 0 (the rule in `evaluate.py`). Test prompts: {N}. Router rows are means over 3 masking "
        "settings x 5 seeds (15 runs). Accuracies match `results/eval_representations.csv` exactly. "
        f"Per-prompt decisions are in `{out_parquet.relative_to(cio.ROOT)}` (git-ignored).",
        "",
        f"D cells on test (identical for all rows): both right {int(r0.both_right)}, both wrong "
        f"{int(r0.both_wrong)}, v2-only right {int(r0.v2_only)}, v1-only right {int(r0.v1_only)} "
        f"(discordant {int(r0.discordant)}, {r0.discordant / N:.1%} of test).",
        "",
        "| router | acc | routed v2 | v2-only: chose v2 | v2-only: chose v1 | v1-only: chose v1 | "
        "v1-only: chose v2 | discordant routed correctly |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, r in out.iterrows():
        lines.append(f"| {r.learner} | {r.acc:.4f} | {r.share_routed_v2:.1%} | {r.v2_only_chose_v2:.1f} | "
                     f"{r.v2_only_chose_v1:.1f} | {r.v1_only_chose_v1:.1f} | {r.v1_only_chose_v2:.1f} | "
                     f"{r.share_discordant_correct:.1%} |")
    lines += ["", "Counts are averages over 15 runs, so they can be fractional. `router_decisions_by_run.csv` "
              "has each run.", ""]
    (diag / "router_decisions.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tau", type=Path, default=cio.DATA / "tau_hat.parquet")
    ap.add_argument("--paired", type=Path, default=cio.DATA / "prompts_full.parquet")
    ap.add_argument("--results", type=Path, default=cio.RESULTS)
    ap.add_argument("--decisions", action="store_true",
                    help="only re-score the Table 2 routers and save per-prompt decisions (see docstring)")
    ap.add_argument("--table", type=Path, default=cio.RESULTS / "eval_representations.csv")
    ap.add_argument("--decisions-out", type=Path, default=cio.DATA / "router_decisions_test.parquet")
    a = ap.parse_args()
    if a.decisions:
        decisions(a.tau, a.paired, a.results, a.table, a.decisions_out)
    else:
        main(a.tau, a.paired, a.results)
