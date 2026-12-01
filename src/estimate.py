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

Final stage --final anchored (needs emb features):  tau(x) = m_b + lambda * g(x), where m_b is the
benchmark router (the bench one-hot ridge above, so lambda = 0 reproduces it exactly) and g is a ridge
of psi - m_b on the standardized embedding; lambda in {0, .1, .25, .5, 1} and g's alpha minimize
out-of-fold psi MSE over the grouped dev folds. Rows: estimator = "anchored".
--methods restricts which prediction methods are used as nuisance models.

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
LAMBDAS = (0.0, 0.1, 0.25, 0.5, 1.0)           # anchored learner: weight on the text residual model
G_ALPHAS = np.logspace(0, 6, 13)               # anchored learner: ridge penalties for g (standardized emb)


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


def ridge_path(Xtr: np.ndarray, r: np.ndarray, Xte: np.ndarray, alphas) -> np.ndarray:
    """Ridge predictions on Xte for every alpha (columns), via one SVD. Features standardized on Xtr."""
    mu, sd = Xtr.mean(0), Xtr.std(0)
    sd[sd == 0] = 1.0
    A, B = (Xtr - mu) / sd, (Xte - mu) / sd
    U, S, Vt = np.linalg.svd(A, full_matrices=False)
    Ur = U.T @ (r - r.mean())
    BV = B @ Vt.T
    return r.mean() + np.stack([BV @ (S / (S ** 2 + a) * Ur) for a in alphas], axis=1)


def fit_anchored(B_dev, E_dev, psi, dev_fold, B_test, E_test, lambdas=LAMBDAS, g_alphas=G_ALPHAS):
    """tau(x) = m_b + lambda * g(x).

    m_b: the benchmark router itself (fit_final on one-hot benchmark), so lambda = 0 reproduces
    bench_mean DR [bench] exactly. g: ridge of psi - m_b on standardized embeddings.
    (lambda, alpha) minimize out-of-fold MSE of psi over the grouped dev folds, with m_b refit inside
    each fold; ties go to the smaller lambda.
    """
    lambdas = np.asarray(lambdas, float)
    sse = np.zeros((len(lambdas), len(g_alphas)))
    for k in np.unique(dev_fold):
        tr, va = dev_fold != k, dev_fold == k
        m = fit_final(B_dev[tr], psi[tr], dev_fold[tr])
        m_tr, m_va = m.predict(B_dev[tr]), m.predict(B_dev[va])
        g = ridge_path(E_dev[tr], psi[tr] - m_tr, E_dev[va], g_alphas)          # (n_va, n_alpha)
        for i, lam in enumerate(lambdas):
            sse[i] += ((psi[va][:, None] - (m_va[:, None] + lam * g)) ** 2).sum(0)
    mse = sse / len(psi)
    i, j = min(np.ndindex(*mse.shape), key=lambda ij: (mse[ij], lambdas[ij[0]], ij[1]))
    lam = float(lambdas[i])
    m = fit_final(B_dev, psi, dev_fold)                                             # = the benchmark router
    tau = m.predict(B_test)
    if lam > 0:
        tau = tau + lam * ridge_path(E_dev, psi - m.predict(B_dev), E_test, [g_alphas[j]])[:, 0]
    info = dict(lam=lam, g_alpha=float(g_alphas[j]) if lam > 0 else np.nan, cv_mse=float(mse[i, j]),
                cv_mse_lambda0=float(mse[0].min()), m_alpha=float(m.alpha_))
    return tau, info


def estimate_config(g: pd.DataFrame, features: str, cats: dict,
                    emb: pd.DataFrame | None = None, final: str = "ridge",
                    label: str | None = None) -> tuple[list, list]:
    dev = g[g["split"] == "dev"]
    test = g[g["split"] == "test"]
    cio.assert_fit_rows(dev)
    cio.assert_dev_only(test)
    label = label or features
    X_dev = build_features(features, dev, cats, emb)
    X_test = build_features(features, test, cats, emb)
    if final == "anchored":
        if not features.startswith("emb:"):
            raise ValueError("--final anchored needs --features emb:<file>")
        B_dev = build_features("bench", dev, cats)
        B_test = build_features("bench", test, cats)
        n_emb = X_dev.shape[1] - B_dev.shape[1]
        E_dev, E_test = X_dev[:, :n_emb], X_test[:, :n_emb]
    out, diag = [], []
    key = dict(setting=g["setting"].iat[0], seed=int(g["seed"].iat[0]))
    for method in sorted(g["method"].unique()):
        d = dev[dev["method"] == method]
        t = test[test["method"] == method]
        base = t[["prompt_id"]].assign(**key, method=method)
        psi = dr_pseudo(d["T"], d["Y"], d["pi"], d["mu_v1"], d["mu_v2"])
        md, mt = (dev["method"] == method).to_numpy(), (test["method"] == method).to_numpy()
        if final == "anchored":
            tau, info = fit_anchored(B_dev[md], E_dev[md], psi, d["fold"].to_numpy(), B_test[mt], E_test[mt])
            out.append(base.assign(estimator="anchored", features=label, tau_hat=tau))
            diag.append(dict(**key, method=method, estimator="anchored", features=label, n_dev=len(d),
                             n_test=len(t), psi_mean=psi.mean(), psi_sd=psi.std(), alpha=info["m_alpha"], **info))
            continue
        out.append(base.assign(estimator="plugin", features="none",
                               tau_hat=(t["mu_v2"] - t["mu_v1"]).to_numpy()))
        model = fit_final(X_dev[md], psi, d["fold"].to_numpy())
        out.append(base.assign(estimator="dr", features=label, tau_hat=model.predict(X_test[mt])))
        diag.append(dict(**key, method=method, estimator="dr", features=label, n_dev=len(d), n_test=len(t),
                         psi_mean=psi.mean(), psi_sd=psi.std(), alpha=model.alpha_))
    return out, diag


def main(preds_path: Path, masked_path: Path, features: str, out: Path,
         final: str = "ridge", methods: list[str] | None = None) -> None:
    m = cio.load_masked(masked_path)
    p = cio.load_predictions(preds_path)
    if methods:
        missing = set(methods) - set(p["method"])
        if missing:
            raise ValueError(f"methods not in {preds_path}: {sorted(missing)}")
        p = p[p["method"].isin(methods)]
    label = f"emb:{Path(features[4:]).stem}" if features.startswith("emb:") else features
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
        r, d = estimate_config(g, features, cats, emb, final=final, label=label)
        rows += r
        diags += d
        print(f"{setting:<13} seed {seed}: " + ", ".join(
            f"{x['method']} alpha={x['alpha']:.3g}" + (f" lambda={x['lam']:g}" if "lam" in x else "") for x in d))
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
    dkey = ["method", "estimator", "features"]
    if dpath.exists():
        old = pd.read_csv(dpath)
        if "estimator" not in old:
            old.insert(old.columns.get_loc("features"), "estimator", "dr")
        old = old[~old.set_index(dkey).index.isin(diag.set_index(dkey).index)]
        diag = pd.concat([old, diag], ignore_index=True)
    diag.to_csv(dpath, index=False)
    print(f"wrote {out} ({len(tau):,} rows total) and {dpath}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preds", type=Path, required=True)
    ap.add_argument("--masked", type=Path, default=cio.DATA / "masked.parquet")
    ap.add_argument("--features", default="bench")
    ap.add_argument("--out", type=Path, default=cio.DATA / "tau_hat.parquet")
    ap.add_argument("--final", choices=["ridge", "anchored"], default="ridge")
    ap.add_argument("--methods", nargs="+", help="only these prediction methods (e.g. bench_mean)")
    a = ap.parse_args()
    main(a.preds, a.masked, a.features, a.out, a.final, a.methods)
