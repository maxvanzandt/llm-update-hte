"""Break down the measured-difficulty headroom gain (diagnostics.py section 3).  DEV ONLY.

Run from the repo root:  python src/headroom_breakdown.py

Re-fits the two ridge rows of results/diagnostics/headroom.csv exactly as diagnostics.headroom does
(RidgeCV on D, cross-fitted over the 5 dev folds; route to v2 if prediction > 0):
  benchmark rule   a_bench             benchmark one-hots
  difficulty rule  c_bench+difficulty  + measured difficulty = 1 - mean of the 8 non-Claude outcomes
and checks both routing accuracies against headroom.csv. Measured difficulty uses the other models'
outcomes on the prompt itself, so this is an upper-bound diagnostic, not a deployable router.

The gain is entirely from switched prompts (same decision -> same correctness). Breakdown by
benchmark group (hellaswag, mmlu, rest pooled), switch direction relative to the benchmark rule,
and whether the switch fixed an error (D points the new way), introduced one (D points the old
way) or changed nothing (D = 0). Also compares the measured difficulty of switched vs unswitched
prompts within each benchmark.

Outputs: results/diagnostics/headroom_breakdown.csv, headroom_switch_difficulty.csv,
         headroom_breakdown.md
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV

import causal_io as cio
from diagnostics import OTHERS, load_dev

OUT = cio.RESULTS / "diagnostics"
GROUPS = ["hellaswag", "mmlu", "rest"]


def oof_ridge(X: np.ndarray, D: np.ndarray, fold: np.ndarray) -> np.ndarray:
    p = np.empty(len(D))
    for k in np.unique(fold):
        tr, te = fold != k, fold == k
        p[te] = RidgeCV(alphas=np.logspace(-3, 4, 15)).fit(X[tr], D[tr]).predict(X[te])
    return p


def design(bench: np.ndarray, benches: list[str], difficulty: np.ndarray | None = None) -> np.ndarray:
    """Benchmark one-hots in the given benchmark order (+ measured difficulty), as diagnostics.headroom."""
    B = (bench[:, None] == np.array(benches)[None, :]).astype(float)
    return B if difficulty is None else np.hstack([B, difficulty[:, None]])


def measured_difficulty(frame: pd.DataFrame) -> np.ndarray:
    return 1 - frame[OTHERS].to_numpy(float).mean(axis=1)


def fit_rules(dev: pd.DataFrame) -> tuple[list[str], RidgeCV, RidgeCV]:
    """Both ridge rules fit on all of dev (same RidgeCV as diagnostics.headroom)."""
    benches = sorted(dev.benchmark.unique())
    bench, D = dev.benchmark.to_numpy(), dev.D.to_numpy()
    ra = RidgeCV(alphas=np.logspace(-3, 4, 15)).fit(design(bench, benches), D)
    rc = RidgeCV(alphas=np.logspace(-3, 4, 15)).fit(design(bench, benches, measured_difficulty(dev)), D)
    return benches, ra, rc


def switch_tables(bench, D, difficulty, va, vc, y1, y2):
    """Per-prompt frame plus the group x switch-direction table and the switched-vs-unswitched
    difficulty table. va / vc: chose v2 under the benchmark / difficulty rule."""
    ca, cc = np.where(va, y2, y1), np.where(vc, y2, y1)
    N = len(D)
    df = pd.DataFrame(dict(benchmark=bench, D=D, difficulty=difficulty, a_v2=va, c_v2=vc, delta=cc - ca))
    df["group"] = np.where(df.benchmark.isin(["hellaswag", "mmlu"]), df.benchmark, "rest")
    df["switch"] = np.select([va == vc, ~va & vc], ["none", "v1->v2"], "v2->v1")
    df["effect"] = np.select([df.switch == "none", df.delta > 0, df.delta < 0],
                             ["unswitched", "fixed", "introduced"], "no_change")

    rows = []
    for grp in [*GROUPS, "all"]:
        g = df if grp == "all" else df[df.group == grp]
        for sw in ["any", "v1->v2", "v2->v1"]:
            s = g[g.switch != "none"] if sw == "any" else g[g.switch == sw]
            n_fix, n_int = int((s.effect == "fixed").sum()), int((s.effect == "introduced").sum())
            rows.append(dict(group=grp, switch=sw, n_group=len(g), n_switched=len(s),
                             share_of_group=len(s) / len(g), fixed=n_fix, introduced=n_int,
                             no_change=int((s.effect == "no_change").sum()), net=n_fix - n_int,
                             contribution_pp=100 * (n_fix - n_int) / N,
                             within_group_gain_pp=100 * (n_fix - n_int) / len(g),
                             acc_benchmark_rule=ca[g.index].mean(), acc_difficulty_rule=cc[g.index].mean()))
    bd = pd.DataFrame(rows)
    gain = 100 * (cc.mean() - ca.mean())
    assert abs(bd.query("group == 'all' and switch == 'any'").contribution_pp.item() - gain) < 1e-9
    assert abs(bd.query("group != 'all' and switch == 'any'").contribution_pp.sum() - gain) < 1e-9

    drow = []
    for b, g in df.groupby("benchmark"):
        sw = g.switch != "none"
        for kind, m in [("any", sw), ("v1->v2", g.switch == "v1->v2"), ("v2->v1", g.switch == "v2->v1")]:
            drow.append(dict(benchmark=b, group=g.group.iat[0], switch=kind, n=len(g), n_switched=int(m.sum()),
                             n_unswitched=int((~sw).sum()),
                             mean_difficulty_switched=g.difficulty[m].mean() if m.any() else np.nan,
                             mean_difficulty_unswitched=g.difficulty[~sw].mean() if (~sw).any() else np.nan,
                             median_difficulty_switched=g.difficulty[m].median() if m.any() else np.nan,
                             median_difficulty_unswitched=g.difficulty[~sw].median() if (~sw).any() else np.nan,
                             benchmark_rule_v2=bool(g.a_v2.mean() > 0.5)))
    dd = pd.DataFrame(drow)
    dd["diff_mean"] = dd.mean_difficulty_switched - dd.mean_difficulty_unswitched
    return df, bd, dd


def pooled(dd: pd.DataFrame, kind: str) -> float:
    """Within-benchmark switched - unswitched mean difficulty, weighted by switched count."""
    x = dd[(dd.switch == kind) & (dd.n_switched > 0) & (dd.n_unswitched > 0)]
    return (x.diff_mean * x.n_switched).sum() / x.n_switched.sum() if len(x) else np.nan


def main() -> None:
    dev = load_dev()
    benches = sorted(dev.benchmark.unique())
    bench = dev.benchmark.to_numpy()
    difficulty = measured_difficulty(dev)
    D, fold = dev.D.to_numpy(), dev.fold.to_numpy()
    y1, y2 = dev.y_v1.to_numpy(float), dev.y_v2.to_numpy(float)

    pa = oof_ridge(design(bench, benches), D, fold)
    pc = oof_ridge(design(bench, benches, difficulty), D, fold)
    va, vc = pa > 0, pc > 0                                   # chose v2
    ca, cc = np.where(va, y2, y1), np.where(vc, y2, y1)

    ref = pd.read_csv(OUT / "headroom.csv").set_index(["model", "features"]).route_acc
    for v, key in [(ca, "a_bench"), (cc, "c_bench+difficulty")]:
        assert abs(v.mean() - ref[("ridge", key)]) < 1e-12, f"does not reproduce headroom.csv ridge {key}"
    N = len(D)
    gain = cc.mean() - ca.mean()
    print(f"reproduced headroom.csv: benchmark rule {ca.mean():.4f}, difficulty rule {cc.mean():.4f}, "
          f"gain {100 * gain:+.2f} pp (dev n={N})")

    df, bd, dd = switch_tables(bench, D, difficulty, va, vc, y1, y2)
    bd.to_csv(OUT / "headroom_breakdown.csv", index=False)
    dd.to_csv(OUT / "headroom_switch_difficulty.csv", index=False)

    # the cross-fitted benchmark rule is constant within benchmark x fold; it can flip across folds
    df["fold"] = fold
    assert df.groupby(["benchmark", "fold"]).a_v2.nunique().max() == 1
    share = df.groupby("benchmark").a_v2.mean()
    flips = sorted(share[(share > 0) & (share < 1)].index)

    def pp(x):
        return f"{x:+.2f}"

    L = ["# Measured-difficulty headroom: where the +{:.2f} pp comes from".format(100 * gain), "",
         "Dev only (n = {}), out-of-fold over the 5 dev folds; reproduced exactly from "
         "`src/diagnostics.py` section 3 (ridge rows of `headroom.csv`): benchmark rule {:.4f} vs "
         "benchmark + measured difficulty {:.4f}. Measured difficulty (1 − mean of the 8 non-Claude "
         "models' 0/1 outcomes on the same prompt) is not available for a new prompt, so this is an "
         "upper bound. Made by `python src/headroom_breakdown.py`.".format(N, ca.mean(), cc.mean()), "",
         "The benchmark rule is cross-fitted, so it is constant within each benchmark x fold, but its sign "
         f"differs across folds in {len(flips)} benchmarks ({', '.join(flips)}), all in *rest*. "
         "Switch direction is per prompt, relative to that prompt's own "
         "out-of-fold benchmark decision. Unswitched prompts keep their correctness, so the whole gain "
         "comes from switched prompts.", "",
         "## By benchmark and switch direction", "",
         "| group | switch | n group | switched | fixed | introduced | D=0 | net | contribution (pp of total) "
         "| within-group gain (pp) |", "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for _, r in bd.iterrows():
        L.append(f"| {r.group} | {r.switch} | {r.n_group} | {r.n_switched} ({r.share_of_group:.1%}) | {r.fixed} | "
                 f"{r.introduced} | {r.no_change} | {r.net:+d} | {pp(r.contribution_pp)} | "
                 f"{pp(r.within_group_gain_pp)} |")
    L += ["", "*fixed*: the switch moved to the version that was right and the other wrong; *introduced*: the "
          "reverse; *D=0*: both versions equal, so no change.", "",
          "## Measured difficulty: switched vs unswitched, same benchmark", "",
          "| benchmark | benchmark rule (most folds) | switched | mean difficulty switched | unswitched | difference |",
          "|---|---|---:|---:|---:|---:|"]
    for _, r in dd[(dd.switch == "any") & (dd.n_switched > 0)].sort_values("n_switched", ascending=False).iterrows():
        L.append(f"| {r.benchmark} | {'v2' if r.benchmark_rule_v2 else 'v1'} | {r.n_switched} / {r.n} | "
                 f"{r.mean_difficulty_switched:.3f} | {r.mean_difficulty_unswitched:.3f} | {r.diff_mean:+.3f} |")
    L += ["", "Pooled within-benchmark difference (switched − unswitched mean difficulty, weighted by "
          f"switched count): v1→v2 {pooled(dd, 'v1->v2'):+.3f}; v2→v1 {pooled(dd, 'v2->v1'):+.3f} "
          f"(both directions pooled: {pooled(dd, 'any'):+.3f}, which mixes opposite signs). Per-benchmark rows by direction and medians are in "
          "`headroom_switch_difficulty.csv`.", ""]
    (OUT / "headroom_breakdown.md").write_text("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
