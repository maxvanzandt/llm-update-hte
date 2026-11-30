"""Turn any predictions file (HANDOFF format) into CATE estimates for test prompts.

Run from the repo root:
  python src/estimate.py --preds data/preds_dummy.parquet --features bench
  python src/estimate.py --preds data/preds_quan.parquet  --features emb:data/emb_minilm.parquet

For each setting x seed x method:
  plugin  tau_hat = mu_v2 - mu_v1 on test prompts
  dr      psi = mu_v2 - mu_v1 + T (Y - mu_v2) / pi - (1 - T) (Y - mu_v1) / (1 - pi)  on dev,
          using the stored pi and out-of-fold mu; ridge of psi on the features, alpha by
          5-fold CV over the fixed (grouped) dev folds; predict tau_hat on test.
The same regressor and features are used for every method.

Features (final stage):  bench          one-hot benchmark (24)
                         bench_subject  one-hot stratum (70)
                         emb:<file>     embeddings (prompt_id, emb_0..emb_d) + one-hot benchmark

Output: data/tau_hat.parquet  (prompt_id, setting, seed, method, estimator, features, tau_hat),
test prompts only. Rows for the same (method, estimator, features) are replaced; other rows
in an existing file are kept, so several prediction files and feature sets accumulate.
Plug-in rows do not depend on the final-stage features and carry features = "none".
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import PredefinedSplit

import causal_io as cio

ALPHAS = np.logspace(-3, 4, 15)


def dr_pseudo(T, Y, pi, mu_v1, mu_v2) -> np.ndarray:
    T, Y, pi, mu_v1, mu_v2 = (np.asarray(a, dtype=float) for a in (T, Y, pi, mu_v1, mu_v2))
    if not ((pi > 0) & (pi < 1)).all():
        raise ValueError("pi must lie strictly in (0, 1)")
    return mu_v2 - mu_v1 + T * (Y - mu_v2) / pi - (1 - T) * (Y - mu_v1) / (1 - pi)


def build_features(spec: str, rows: pd.DataFrame, cats: dict, emb: pd.DataFrame | None = None) -> np.ndarray:
    """Design matrix for `rows` (columns fixed by the category lists, so dev/test align)."""
    def onehot(col: str, cats: list[str]) -> np.ndarray:
        return (rows[col].to_numpy()[:, None] == np.asarray(cats)[None, :]).astype(float)

    if spec == "bench":
        return onehot("benchmark", cats["benchmark"])
    if spec == "bench_subject":
        return onehot("stratum", cats["stratum"])
    if spec.startswith("emb:"):
        e = emb.reindex(rows["prompt_id"].to_numpy())
        if e.isna().any().any():
            raise ValueError("embeddings missing for some prompts")
        return np.hstack([e.to_numpy(dtype=float), onehot("benchmark", cats["benchmark"])])
    raise ValueError(f"unknown --features {spec!r}")


def fit_final(X_dev: np.ndarray, psi: np.ndarray, dev_fold: np.ndarray) -> RidgeCV:
    model = RidgeCV(alphas=ALPHAS, cv=PredefinedSplit(dev_fold))
    return model.fit(X_dev, psi)


def estimate_config(g: pd.DataFrame, features: str, cats: dict,
                    emb: pd.DataFrame | None = None) -> tuple[list, list]:
    dev = g[g["split"] == "dev"]
    test = g[g["split"] == "test"]
    cio.assert_fit_rows(dev)
    cio.assert_dev_only(test)
    X_dev = build_features(features, dev, cats, emb)
    X_test = build_features(features, test, cats, emb)
    out, diag = [], []
    key = dict(setting=g["setting"].iat[0], seed=int(g["seed"].iat[0]))
    for method in sorted(g["method"].unique()):
        d = dev[dev["method"] == method]
        t = test[test["method"] == method]
        base = t[["prompt_id"]].assign(**key, method=method)
        out.append(base.assign(estimator="plugin", features="none",
                               tau_hat=(t["mu_v2"] - t["mu_v1"]).to_numpy()))
        psi = dr_pseudo(d["T"], d["Y"], d["pi"], d["mu_v1"], d["mu_v2"])
        Xd = X_dev[(dev["method"] == method).to_numpy()]
        Xt = X_test[(test["method"] == method).to_numpy()]
        model = fit_final(Xd, psi, d["fold"].to_numpy())
        out.append(base.assign(estimator="dr", features=features, tau_hat=model.predict(Xt)))
        diag.append(dict(**key, method=method, features=features, n_dev=len(d), n_test=len(t),
                         psi_mean=psi.mean(), psi_sd=psi.std(), alpha=model.alpha_))
    return out, diag


def main(preds_path: Path, masked_path: Path, features: str, out: Path) -> None:
    m = cio.load_masked(masked_path)
    p = cio.load_predictions(preds_path)
    cats = {"benchmark": sorted(m["benchmark"].unique()), "stratum": sorted(m["stratum"].unique())}
    emb = None
    if features.startswith("emb:"):
        e = pd.read_parquet(cio.guard_input(features[4:]))
        e["prompt_id"] = e["prompt_id"].astype(str)
        emb = e.set_index("prompt_id")[[c for c in e.columns if c.startswith("emb_")]]

    # join predictions to the masked table; coverage and fold checks
    j = p.merge(m, on=["prompt_id", "setting", "seed"], how="inner", suffixes=("", "_masked"),
                validate="many_to_one")
    if not (j["fold"] == j["fold_masked"]).all():
        raise ValueError("prediction folds disagree with masked.parquet")
    n_methods = p["method"].nunique()
    cfg = m.groupby(["setting", "seed"]).size()
    got = j.groupby(["setting", "seed"]).size()
    missing = [c for c in cfg.index if got.get(c, 0) != cfg[c] * n_methods]
    if missing:
        raise ValueError(f"predictions do not cover every prompt x method for {missing}")
    cio.assert_dev_only(j)
    j = j.sort_values(["setting", "seed", "method", "prompt_id"]).reset_index(drop=True)

    rows, diags = [], []
    for (setting, seed), g in j.groupby(["setting", "seed"], sort=True):
        r, d = estimate_config(g, features, cats, emb)
        rows += r
        diags += d
        print(f"{setting:<13} seed {seed}: " + ", ".join(
            f"{x['method']} alpha={x['alpha']:.3g}" for x in d))
    tau = pd.concat(rows, ignore_index=True)[cio.TAU_COLS]
    assert set(tau["prompt_id"]) <= set(m.loc[m["split"] == "test", "prompt_id"]), "non-test rows in tau_hat"

    if out.exists():
        old = pd.read_parquet(out)
        new_keys = set(map(tuple, tau[["method", "estimator", "features"]].drop_duplicates().to_numpy()))
        keep = ~old[["method", "estimator", "features"]].apply(tuple, axis=1).isin(new_keys)
        tau = pd.concat([old[keep], tau], ignore_index=True)
    tau = tau.sort_values(["setting", "seed", "method", "estimator", "features", "prompt_id"])
    tau.to_parquet(out, index=False)
    diag = pd.DataFrame(diags)
    dpath = cio.RESULTS / "estimate_diagnostics.csv"
    if dpath.exists():
        old = pd.read_csv(dpath)
        old = old[~old.set_index(["method", "features"]).index.isin(diag.set_index(["method", "features"]).index)]
        diag = pd.concat([old, diag], ignore_index=True)
    diag.to_csv(dpath, index=False)
    print(f"wrote {out} ({len(tau):,} rows total) and {dpath}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preds", type=Path, required=True)
    ap.add_argument("--masked", type=Path, default=cio.DATA / "masked.parquet")
    ap.add_argument("--features", default="bench")
    ap.add_argument("--out", type=Path, default=cio.DATA / "tau_hat.parquet")
    a = ap.parse_args()
    main(a.preds, a.masked, a.features, a.out)
