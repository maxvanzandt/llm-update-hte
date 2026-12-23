"""Per-prompt routers for the benchmark-shortcut experiment (imported by run.py).

All tuning is cross-fitted on the dev folds of data/folds.csv; test is only predicted.

  knn          mean correctness of the k nearest dev prompts (cosine on MiniLM), k tuned by
               out-of-fold Brier score averaged over the 11 models
  logreg       one L2 logistic regression per model on MiniLM, C tuned per model by
               out-of-fold log loss
  logreg_bench the same with benchmark one-hots appended

Each router returns out-of-fold dev predictions (for choosing lambda on dev) and test predictions
(refit on all of dev). Expected cost per prompt and model, used in acc - lambda*cost for all three
routers, is the mean cost of the k nearest dev prompts (embedding only; realized test cost is never
used to route).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss

K_GRID = [5, 10, 20, 50, 100, 200, 400]
C_GRID = [0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0]
CHUNK = 2048


def load_embeddings(path, prompt_ids: pd.Series) -> np.ndarray:
    """MiniLM rows aligned to prompt_ids by id (not by position), with integrity checks."""
    e = pd.read_parquet(path)
    e["prompt_id"] = e["prompt_id"].astype(str)
    assert e.prompt_id.is_unique, "duplicate prompt_id in embeddings"
    missing = ~prompt_ids.isin(e.prompt_id)
    assert not missing.any(), f"{int(missing.sum())} prompts have no embedding"
    X = e.set_index("prompt_id").loc[prompt_ids.to_numpy()].to_numpy(np.float32)
    assert np.isfinite(X).all() and np.allclose(np.linalg.norm(X, axis=1), 1, atol=1e-3)
    return X


def topk_neighbors(Q: np.ndarray, R: np.ndarray, k: int) -> np.ndarray:
    """Indices into R of the k most cosine-similar rows for each row of Q, most similar first."""
    out = np.empty((len(Q), k), dtype=np.int64)
    for s in range(0, len(Q), CHUNK):
        S = Q[s:s + CHUNK] @ R.T
        idx = np.argpartition(-S, k - 1, axis=1)[:, :k]
        order = np.argsort(-np.take_along_axis(S, idx, 1), axis=1)
        out[s:s + CHUNK] = np.take_along_axis(idx, order, 1)
    return out


def neighbor_means(nb: np.ndarray, V: np.ndarray, ks: list[int]) -> dict[int, np.ndarray]:
    """For each k, mean of V over the first k neighbors: (n_query, n_models)."""
    out = {k: np.empty((len(nb), V.shape[1])) for k in ks}
    for s in range(0, len(nb), CHUNK):
        cs = np.cumsum(V[nb[s:s + CHUNK]], axis=1)          # (chunk, kmax, models)
        for k in ks:
            out[k][s:s + CHUNK] = cs[:, k - 1] / k
    return out


def knn_router(Xd, Xt, Yd, Cd, folds):
    kmax = max(K_GRID)
    oof = {k: np.empty(Yd.shape) for k in K_GRID}
    oof_cost = {k: np.empty(Yd.shape) for k in K_GRID}
    for f in np.unique(folds):
        va, tr = np.flatnonzero(folds == f), np.flatnonzero(folds != f)
        nb = tr[topk_neighbors(Xd[va], Xd[tr], kmax)]
        for k, v in neighbor_means(nb, Yd, K_GRID).items():
            oof[k][va] = v
        for k, v in neighbor_means(nb, Cd, K_GRID).items():
            oof_cost[k][va] = v
    tuning = pd.DataFrame({"k": K_GRID, "oof_brier": [((oof[k] - Yd) ** 2).mean() for k in K_GRID]})
    k = int(tuning.loc[tuning.oof_brier.idxmin(), "k"])
    nb_t = topk_neighbors(Xt, Xd, k)
    pt = neighbor_means(nb_t, Yd, [k])[k]
    ct = neighbor_means(nb_t, Cd, [k])[k]
    return dict(k=k, tuning=tuning, oof=oof[k], test=pt, oof_cost=oof_cost[k], test_cost=ct)


def logreg_router(Fd, Ft, Yd, folds, models, seed):
    oof = np.empty(Yd.shape)
    pt = np.empty((len(Ft), Yd.shape[1]))
    rows = []
    for j, m in enumerate(models):
        y = Yd[:, j]
        preds = {c: np.empty(len(y)) for c in C_GRID}
        for f in np.unique(folds):
            va, tr = folds == f, folds != f
            for c in C_GRID:
                lr = LogisticRegression(C=c, max_iter=3000, random_state=seed)
                preds[c][va] = lr.fit(Fd[tr], y[tr]).predict_proba(Fd[va])[:, 1]
        losses = {c: log_loss(y, preds[c], labels=[0, 1]) for c in C_GRID}
        best = min(losses, key=losses.get)
        rows += [dict(model=m, C=c, oof_log_loss=l, chosen=c == best) for c, l in losses.items()]
        oof[:, j] = preds[best]
        lr = LogisticRegression(C=best, max_iter=3000, random_state=seed).fit(Fd, y)
        pt[:, j] = lr.predict_proba(Ft)[:, 1]
        print(f"  {m}: C={best} oof log loss {losses[best]:.4f}", flush=True)
    return dict(tuning=pd.DataFrame(rows), oof=oof, test=pt)


def route(pred_acc: np.ndarray, pred_cost: np.ndarray, lam: float) -> np.ndarray:
    """Per-prompt model index maximizing predicted acc - lam * predicted cost
    (ties -> lower predicted cost)."""
    score = pred_acc - lam * pred_cost
    tie = np.isclose(score, score.max(1, keepdims=True), rtol=0, atol=1e-12)
    return np.where(tie, pred_cost, np.inf).argmin(1)


def nn_benchmark_agreement(X: np.ndarray, bench: np.ndarray, n: int, seed: int) -> float:
    """Alignment sanity check: share of sampled prompts whose nearest other prompt shares the
    benchmark. A misaligned join would give roughly the chance rate."""
    rng = np.random.default_rng(seed)
    q = rng.choice(len(X), n, replace=False)
    S = X[q] @ X.T
    S[np.arange(n), q] = -np.inf
    return float((bench[S.argmax(1)] == bench[q]).mean())
