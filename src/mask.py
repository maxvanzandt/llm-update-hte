"""Mask one Claude outcome per prompt to simulate observational logs.

Run from the repo root after src/audit.py:  python src/mask.py

Inputs:   data/prompts_full.parquet (kept prompts, paired scores, split/fold/stratum)
Outputs:  data/masked.parquet            all rows, factual Y everywhere      (Max only, not in git)
          data/masked_for_quan.parquet   same rows, Y = null on test split   (committed)
          results/mask_checks.csv
"""

from __future__ import annotations

import zlib
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results"

CONFIG = {
    "seeds": [260, 261, 262, 263, 264],
    "target_mean": 0.5,          # prompt-weighted mean of pi_b over all kept prompts
    "clip": (0.1, 0.9),
    "settings": {
        # pi = 0.5 for everyone
        "rand50":       {"enabled": True,  "kind": "constant", "pi": 0.5},
        # benchmarks sorted easiest -> hardest by d_b; evenly spaced raw pi in [lo, hi],
        # one constant shift c so the prompt-weighted mean is target_mean, then clip
        "bench_strong": {"enabled": True,  "kind": "bench", "lo": 0.20, "hi": 0.80},
        "bench_mild":   {"enabled": True,  "kind": "bench", "lo": 0.35, "hi": 0.65},
        # within-benchmark difficulty percentile: pi = a + b * pct  (undecided; off by default)
        "diff_mild":    {"enabled": False, "kind": "diff", "a": 0.3, "b": 0.4},
        "diff_strong":  {"enabled": False, "kind": "diff", "a": 0.1, "b": 0.8},
    },
}

CLAUDE = {"claude-v1", "claude-v2", "claude-instant-v1"}
META = {"prompt_id", "group_id", "benchmark", "subtask", "stratum", "split", "fold",
        "prompt", "prompt_raw", "y_v1", "y_v2"}
OUT_COLS = ["prompt_id", "split", "fold", "stratum", "benchmark", "setting", "seed", "T", "Y", "pi"]


def section(title: str) -> None:
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


def solve_shift(raw: np.ndarray, w: np.ndarray, target: float, lo: float, hi: float) -> float:
    """Find c with sum(w * clip(raw + c, lo, hi)) / sum(w) == target (monotone in c)."""
    f = lambda c: np.average(np.clip(raw + c, lo, hi), weights=w) - target
    a, b = -1.0, 1.0
    assert f(a) < 0 < f(b)
    for _ in range(200):
        m = (a + b) / 2
        a, b = (m, b) if f(m) < 0 else (a, m)
    return (a + b) / 2


def bench_pi(bench: pd.DataFrame, lo: float, hi: float) -> tuple[pd.Series, dict]:
    """bench: index benchmark, columns n_b, d_b. Returns pi_b and solve info."""
    order = bench.sort_values(["d_b"], kind="mergesort").index      # easiest -> hardest
    raw = pd.Series(np.linspace(lo, hi, len(order)), index=order)
    w = bench.loc[order, "n_b"].to_numpy(float)
    cmin, cmax = CONFIG["clip"]
    c0 = CONFIG["target_mean"] - np.average(raw.to_numpy(), weights=w)
    c = solve_shift(raw.to_numpy(), w, CONFIG["target_mean"], cmin, cmax)
    pi = raw.add(c).clip(cmin, cmax)
    info = {"shift_unclipped": c0, "shift": c,
            "n_clipped": int(((raw + c) < cmin).sum() + ((raw + c) > cmax).sum()),
            "weighted_mean": float(np.average(pi.loc[order], weights=w))}
    return pi.reindex(bench.index), info


def main() -> None:
    df = pd.read_parquet(DATA / "prompts_full.parquet")
    df = df.sort_values("prompt_id").reset_index(drop=True)
    others = [c for c in df.columns if c not in META and c not in CLAUDE]
    assert len(others) == 8, others
    section("Benchmark difficulty d_b (dev only)")
    print(f"non-Claude models ({len(others)}): {others}")

    df["err_other"] = 1.0 - df[others].mean(axis=1)            # per-prompt mean error
    bench = pd.DataFrame({
        "n_b": df.groupby("benchmark").size(),                  # all kept prompts (dev + test)
        "n_dev": df[df.split == "dev"].groupby("benchmark").size(),
        "d_b": df[df.split == "dev"].groupby("benchmark")["err_other"].mean(),
    })
    assert bench.notna().all().all(), "benchmark with no dev prompts"
    assert len(bench) == 24, len(bench)
    with pd.option_context("display.float_format", "{:.3f}".format):
        print(bench.sort_values("d_b").to_string())

    # per-prompt within-benchmark difficulty percentile (used only by diff_* settings)
    df["diff_pct"] = df.groupby("benchmark")["err_other"].rank(pct=True, method="average")

    enabled = {k: v for k, v in CONFIG["settings"].items() if v["enabled"]}
    print("\nenabled settings:", list(enabled),
          "| disabled:", [k for k in CONFIG["settings"] if k not in enabled])

    rows, check_rows, pi_tables = [], [], {}
    for name, cfg in enabled.items():
        section(f"Setting: {name}  {cfg}")
        if cfg["kind"] == "constant":
            pi_b = pd.Series(cfg["pi"], index=bench.index)
        elif cfg["kind"] == "bench":
            pi_b, info = bench_pi(bench, cfg["lo"], cfg["hi"])
            print(f"shift c: {info['shift']:+.4f} (unclipped solution {info['shift_unclipped']:+.4f}); "
                  f"benchmarks clipped: {info['n_clipped']}; "
                  f"prompt-weighted mean pi = {info['weighted_mean']:.6f}")
        if cfg["kind"] in {"constant", "bench"}:
            pi_i = df["benchmark"].map(pi_b).to_numpy()
        else:  # diff: per-prompt pi, Bernoulli assignment (complete randomization needs equal pi)
            pi_i = cfg["a"] + cfg["b"] * df["diff_pct"].to_numpy()

        pi_tables[name] = bench.assign(pi_b=pi_b if cfg["kind"] != "diff" else np.nan)

        for seed in CONFIG["seeds"]:
            rng = np.random.default_rng(np.random.SeedSequence([seed, zlib.crc32(name.encode())]))
            T = np.zeros(len(df), dtype=np.int8)
            if cfg["kind"] == "diff":
                T[:] = rng.random(len(df)) < pi_i
            else:
                for b in sorted(bench.index):                  # complete randomization within b
                    idx = np.flatnonzero(df["benchmark"].to_numpy() == b)
                    k = int(np.floor(len(idx) * pi_b[b] + 0.5))
                    T[rng.choice(idx, size=k, replace=False)] = 1
            Y = np.where(T == 1, df["y_v2"], df["y_v1"]).astype(np.int8)
            m = df[["prompt_id", "split", "fold", "stratum", "benchmark"]].copy()
            m["setting"], m["seed"], m["T"], m["Y"], m["pi"] = name, seed, T, Y, pi_i
            rows.append(m)

            dev = m["split"].to_numpy() == "dev"
            Td, Yd = T[dev], Y[dev]
            naive = Yd[Td == 1].mean() - Yd[Td == 0].mean()
            true = (df["y_v2"].to_numpy()[dev] - df["y_v1"].to_numpy()[dev]).mean()
            check_rows.append({"setting": name, "seed": seed, "level": "overall",
                               "v2_share": T.mean(), "v2_share_dev": Td.mean(),
                               "pi_min": pi_i.min(), "pi_max": pi_i.max(),
                               "naive_dev": naive, "true_ate_dev": true, "bias_dev": naive - true})

        cr = pd.DataFrame([r for r in check_rows if r["setting"] == name])
        with pd.option_context("display.float_format", "{:.4f}".format, "display.width", 200):
            print(cr.drop(columns=["setting", "level"]).to_string(index=False))
            print(f"mean over seeds: v2_share={cr.v2_share.mean():.4f}  naive_dev={cr.naive_dev.mean():+.4f}  "
                  f"true_ate_dev={cr.true_ate_dev.mean():+.4f}  bias_dev={cr.bias_dev.mean():+.4f}")
            share_b = (pd.concat(rows[-len(CONFIG["seeds"]):]).groupby("benchmark")["T"].mean())
            t = pi_tables[name].assign(realized_v2_share=share_b)
            print("\n" + t.sort_values("d_b").to_string())
        for b, r in t.iterrows():
            check_rows.append({"setting": name, "seed": np.nan, "level": "benchmark", "benchmark": b,
                               "n_b": r.n_b, "n_dev": r.n_dev, "d_b": r.d_b, "pi_b": r.pi_b,
                               "v2_share": r.realized_v2_share})

    masked = pd.concat(rows, ignore_index=True)[OUT_COLS]
    masked["T"] = masked["T"].astype("int8")
    masked["Y"] = masked["Y"].astype("Int8")
    masked["seed"] = masked["seed"].astype("int16")
    masked["fold"] = masked["fold"].astype("int8")

    quan = masked.copy()
    quan.loc[quan["split"] == "test", "Y"] = pd.NA

    section("Save + checks")
    masked.to_parquet(DATA / "masked.parquet", index=False)
    quan.to_parquet(DATA / "masked_for_quan.parquet", index=False)

    q = pd.read_parquet(DATA / "masked_for_quan.parquet")
    assert q.loc[q["split"] == "test", "Y"].isna().all(), "test-split Y leaked into masked_for_quan"
    assert q.loc[q["split"] == "dev", "Y"].notna().all()
    assert list(q.columns) == OUT_COLS, "unexpected columns in masked_for_quan"
    assert q.groupby(["setting", "seed"]).size().eq(len(df)).all()
    print(f"masked_for_quan: {len(q)} rows; test rows {int((q.split == 'test').sum())}, "
          f"non-null test Y: {int(q.loc[q.split == 'test', 'Y'].notna().sum())}  [assert passed]")

    checks = pd.DataFrame(check_rows)
    checks = checks[["setting", "level", "seed", "benchmark", "n_b", "n_dev", "d_b", "pi_b",
                     "v2_share", "v2_share_dev", "pi_min", "pi_max",
                     "naive_dev", "true_ate_dev", "bias_dev"]]
    checks.to_csv(RESULTS / "mask_checks.csv", index=False)
    for p in ["data/masked.parquet", "data/masked_for_quan.parquet", "results/mask_checks.csv"]:
        print("wrote", p)


if __name__ == "__main__":
    main()
