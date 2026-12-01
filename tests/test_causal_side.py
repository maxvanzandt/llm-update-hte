"""Tests for the causal side: DR identification, bottom-k determinism, leakage guards."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import causal_io as cio  # noqa: E402
import dummy_predict  # noqa: E402
import estimate  # noqa: E402
import evaluate  # noqa: E402


# ------------------------------------------------------------------ synthetic data
def synthetic(n=60_000, seed=260):
    """Two benchmarks with different baseline accuracy, effect and propensity.

    Benchmark 'hard': P(Y1)=0.35, P(Y0)=0.25 (tau=+0.10), pi=0.8
    Benchmark 'easy': P(Y1)=0.80, P(Y0)=0.90 (tau=-0.10), pi=0.2
    Half the prompts in each, so the true ATE is 0. The hard benchmark gets v2 more often
    and has lower accuracy, so naive arm means are confounded.
    """
    rng = np.random.default_rng(seed)
    bench = np.where(np.arange(n) % 2 == 0, "hard", "easy")
    p1 = np.where(bench == "hard", 0.35, 0.80)
    p0 = np.where(bench == "hard", 0.25, 0.90)
    pi = np.where(bench == "hard", 0.8, 0.2)
    y1 = rng.random(n) < p1
    y0 = rng.random(n) < p0
    T = (rng.random(n) < pi).astype(int)
    Y = np.where(T == 1, y1, y0).astype(float)
    df = pd.DataFrame(dict(prompt_id=[f"p{i:06d}" for i in range(n)], split="dev",
                           fold=np.arange(n) % 5, stratum=bench, benchmark=bench,
                           setting="syn", seed=seed, T=T, Y=Y, pi=pi))
    true_tau = np.where(bench == "hard", 0.10, -0.10)
    return df, true_tau


def test_dr_pseudo_outcome_unbiased_with_wrong_mu_and_plugin_biased():
    df, true_tau = synthetic()
    # deliberately wrong outcome models
    for mu_v1, mu_v2 in [(np.full(len(df), 0.5), np.full(len(df), 0.5)),
                         (np.full(len(df), 0.9), np.full(len(df), 0.1))]:
        psi = estimate.dr_pseudo(df["T"], df["Y"], df["pi"], mu_v1, mu_v2)
        assert abs(psi.mean() - true_tau.mean()) < 0.02
        for b, tau_b in [("hard", 0.10), ("easy", -0.10)]:
            assert abs(psi[df.benchmark == b].mean() - tau_b) < 0.03

    # const plug-in (global arm means) is confounded: v2 lands mostly on the hard benchmark
    mu = dummy_predict.cell_means(df, df, levels=[])
    plugin = (mu["mu_v2"] - mu["mu_v1"]).mean()
    assert plugin < -0.2, plugin                   # truth is 0
    psi = estimate.dr_pseudo(df["T"], df["Y"], df["pi"], mu["mu_v1"], mu["mu_v2"])
    assert abs(psi.mean()) < 0.02                  # DR with the same wrong mu is fine


def test_dr_final_stage_recovers_benchmark_effects():
    df, _ = synthetic()
    psi = estimate.dr_pseudo(df["T"], df["Y"], df["pi"], 0.5, 0.5)
    cats = {"benchmark": ["easy", "hard"], "stratum": ["easy", "hard"]}
    X = estimate.build_features("bench", df, cats)
    model = estimate.fit_final(X, psi, df["fold"].to_numpy())
    pred = model.predict(estimate.build_features("bench", pd.DataFrame({"benchmark": ["hard", "easy"]}), cats))
    assert abs(pred[0] - 0.10) < 0.04 and abs(pred[1] + 0.10) < 0.04


def test_bottom_k_deterministic_and_tie_break_by_seed():
    tau = np.array([0.0, -1.0, 0.0, 0.0, 2.0, -1.0, 0.0, 0.0, 0.0, 0.0])
    key_a = np.random.default_rng(260).random(len(tau))
    key_b = np.random.default_rng(260).random(len(tau))
    a = evaluate.bottom_k(tau, key_a, frac=0.3)
    assert np.array_equal(a, evaluate.bottom_k(tau, key_b, frac=0.3))      # same seed, same picks
    assert set(a[:2]) == {1, 5}                                            # strict minimum first
    zeros = np.flatnonzero(tau == 0)
    assert a[2] == zeros[np.argmin(key_a[zeros])]                          # tie broken by key
    # a different key can change the tie-break among the zeros, never the strict minima
    c = evaluate.bottom_k(tau, np.random.default_rng(1).random(len(tau)), frac=0.3)
    assert set(c[:2]) == {1, 5}
    # within-group version picks ceil(10%) of each group
    groups = np.array(["a"] * 5 + ["b"] * 5)
    w = evaluate.bottom_within(tau, key_a, groups, frac=0.1)
    assert len(w) == 2 and set(groups[w]) == {"a", "b"}


def test_bootstrap_bottom_mean_matches_direct_computation():
    rng = np.random.default_rng(0)
    n = 50
    tau, D, key = rng.normal(size=n), rng.integers(-1, 2, size=n).astype(float), rng.random(n)
    idx = rng.integers(0, n, size=(3, n))
    counts = np.stack([np.bincount(r, minlength=n) for r in idx])
    got = evaluate.boot_bottom_mean(counts, evaluate.bottom_order(tau, key), D)
    for b in range(3):
        rows = idx[b][np.lexsort((key[idx[b]], tau[idx[b]]))][: int(np.ceil(0.1 * n))]
        assert np.isclose(got[b], D[rows].mean())


def test_routing_ties_go_to_v2():
    c = evaluate.route_correct(np.array([0.0, -0.1, 0.1]), np.array([1, 1, 0]), np.array([0, 0, 1]))
    assert c.tolist() == [0.0, 1.0, 1.0]


# ------------------------------------------------------------------ leakage guards
def test_guard_rejects_paired_scores(tmp_path):
    named = tmp_path / "prompts_full.parquet"
    pd.DataFrame({"prompt_id": ["a"]}).to_parquet(named)
    with pytest.raises(cio.LeakageError):
        cio.guard_input(named)
    sneaky = tmp_path / "renamed.parquet"
    pd.DataFrame({"prompt_id": ["a"], "y_v1": [1], "y_v2": [0]}).to_parquet(sneaky)
    with pytest.raises(cio.LeakageError):
        cio.guard_input(sneaky)
    with pytest.raises(cio.LeakageError):          # estimate's predictions reader is guarded too
        cio.load_predictions(sneaky)


def test_only_evaluate_may_read_paired(tmp_path):
    p = tmp_path / "prompts_full.parquet"
    pd.DataFrame({"prompt_id": ["a"], "split": ["test"], "benchmark": ["b"],
                  "y_v1": [1], "y_v2": [0]}).to_parquet(p)
    with pytest.raises(cio.LeakageError):          # called from this test module, not evaluate.py
        cio.load_paired_test(p)


def _masked_with_test(tmp_path):
    df, _ = synthetic(n=200)
    df.loc[df.index[:40], "split"] = "test"
    df.loc[df.index[:40], "fold"] = -1
    path = tmp_path / "masked.parquet"
    df[cio.MASKED_COLS].to_parquet(path)
    return df, path


def test_load_masked_hides_test_y(tmp_path):
    df, path = _masked_with_test(tmp_path)
    m = cio.load_masked(path)
    assert m.loc[m.split == "test", "Y"].isna().all()
    assert m.loc[m.split == "dev", "Y"].notna().all()


def test_estimation_asserts_fire_on_test_y(tmp_path):
    df, _ = _masked_with_test(tmp_path)          # raw frame: test rows still carry Y
    with pytest.raises(cio.LeakageError):
        cio.assert_dev_only(df)
    with pytest.raises(cio.LeakageError):          # fitting on test rows
        dummy_predict.cell_means(df, df, ["benchmark"])
    g = df.assign(method="m", mu_v1=0.5, mu_v2=0.5)
    cats = {"benchmark": ["easy", "hard"], "stratum": ["easy", "hard"]}
    with pytest.raises(cio.LeakageError):
        estimate.estimate_config(g, "bench", cats)
    with pytest.raises(cio.LeakageError):          # paired columns smuggled into the frame
        cio.assert_dev_only(df.assign(y_v1=1))


# ------------------------------------------------------------------ anchored learner
def _bench_emb_data(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    bench = np.array(["a", "b", "c"])[rng.integers(0, 3, n)]
    df = pd.DataFrame(dict(prompt_id=[f"p{i:05d}" for i in range(n)], benchmark=bench, stratum=bench,
                           fold=np.arange(n) % 5))
    E = rng.normal(size=(n, 16))
    psi = np.select([bench == "a", bench == "b"], [0.2, -0.1], 0.0) + 0.3 * E[:, 0] + rng.normal(0, 1, n)
    return df, E, psi


def test_anchored_lambda0_reproduces_benchmark_router_exactly():
    df, E, psi = _bench_emb_data()
    cats = {"benchmark": ["a", "b", "c"], "stratum": ["a", "b", "c"]}
    dev, test = df.iloc[:2400], df.iloc[2400:]
    B_dev, B_test = estimate.build_features("bench", dev, cats), estimate.build_features("bench", test, cats)
    ref = estimate.fit_final(B_dev, psi[:2400], dev.fold.to_numpy()).predict(B_test)
    tau, info = estimate.fit_anchored(B_dev, E[:2400], psi[:2400], dev.fold.to_numpy(), B_test, E[2400:],
                                      lambdas=[0.0])
    assert info["lam"] == 0.0
    assert np.array_equal(tau, ref)                                  # exact, not approximate
    # with signal in the embedding the CV picks lambda > 0 and beats lambda = 0 out of fold
    tau2, info2 = estimate.fit_anchored(B_dev, E[:2400], psi[:2400], dev.fold.to_numpy(), B_test, E[2400:])
    assert info2["lam"] > 0 and info2["cv_mse"] < info2["cv_mse_lambda0"]


def test_anchored_end_to_end_lambda0_equals_bench_mean_dr(monkeypatch):
    df, E, psi = _bench_emb_data(n=1000)
    split = np.where(np.arange(1000) < 800, "dev", "test")
    rng = np.random.default_rng(1)
    g = df.assign(split=split, fold=np.where(split == "dev", df.fold, -1), setting="s", seed=260, method="bench_mean",
                  T=rng.integers(0, 2, 1000), pi=0.5, mu_v1=0.5, mu_v2=0.5)
    g["Y"] = pd.array(np.where(split == "dev", rng.integers(0, 2, 1000), np.nan), dtype="Float64")
    emb = pd.DataFrame(E, index=df.prompt_id, columns=[f"emb_{i}" for i in range(E.shape[1])])
    cats = {"benchmark": ["a", "b", "c"], "stratum": ["a", "b", "c"]}
    ref, _ = estimate.estimate_config(g, "bench", cats)
    ref = [r for r in ref if r.estimator.iat[0] == "dr"][0].tau_hat.to_numpy()
    monkeypatch.setattr(estimate.fit_anchored, "__defaults__", ((0.0,), estimate.G_ALPHAS))
    out, diag = estimate.estimate_config(g, "emb:x", cats, emb, final="anchored", label="emb:x")
    assert diag[0]["lam"] == 0.0
    assert np.array_equal(out[0].tau_hat.to_numpy(), ref)


def test_ridge_path_matches_sklearn():
    from sklearn.linear_model import Ridge
    rng = np.random.default_rng(3)
    X, Xt, r = rng.normal(size=(200, 5)) * 3 + 1, rng.normal(size=(20, 5)), rng.normal(size=200)
    mu, sd = X.mean(0), X.std(0)
    for a in (0.1, 10.0):
        want = Ridge(alpha=a).fit((X - mu) / sd, r).predict((Xt - mu) / sd)
        assert np.allclose(estimate.ridge_path(X, r, Xt, [a])[:, 0], want)


# ------------------------------------------------------------------ heldout.py leakage
def _handoff_files(tmp_path, test_y):
    import heldout  # noqa: F401  (imports Quan's modules)
    n = 100
    ids = [f"q{i:03d}" for i in range(n)]
    split = np.where(np.arange(n) < 80, "dev", "test")
    fold = np.where(split == "dev", np.arange(n) % 5, -1)
    prompts = pd.DataFrame(dict(prompt_id=ids, prompt=[f"text {i}" for i in range(n)],
                                benchmark=np.where(np.arange(n) % 2, "a", "b")))
    folds = pd.DataFrame(dict(prompt_id=ids, split=split, fold=fold))
    T = np.arange(n) % 2
    m = pd.DataFrame(dict(prompt_id=ids, split=split, fold=fold, stratum="s", benchmark=prompts.benchmark,
                          setting="rand50", seed=260, T=T.astype("int8"), pi=0.5))
    m["Y"] = pd.array(np.where(split == "dev", np.arange(n) % 3 == 0, test_y), dtype="Float64").astype("Int8") \
        if test_y is not None else pd.array(np.where(split == "dev", (np.arange(n) % 3 == 0).astype(float), np.nan)).astype("Int8")
    paths = {k: tmp_path / v for k, v in dict(p="prompts_for_rep.parquet", f="folds.csv", m="masked_for_quan.parquet").items()}
    prompts.to_parquet(paths["p"]); folds.to_csv(paths["f"], index=False); m[cio.MASKED_COLS].to_parquet(paths["m"])
    return paths


def test_heldout_refuses_manifest_with_test_y(tmp_path):
    import heldout
    from src.nuisance.io import read_prompts
    paths = _handoff_files(tmp_path, test_y=1.0)
    with pytest.raises(cio.LeakageError):
        heldout.load_dev_test(paths["m"], paths["f"], read_prompts(paths["p"]))


def test_heldout_loader_gives_no_test_y_and_dev_only_fit_rows(tmp_path):
    import heldout
    from src.nuisance.io import read_prompts
    paths = _handoff_files(tmp_path, test_y=None)
    dev, test = heldout.load_dev_test(paths["m"], paths["f"], read_prompts(paths["p"]))
    assert "Y" not in test.columns and (dev.split == "dev").all() and dev.Y.notna().all()
    assert set(test.prompt_id).isdisjoint(dev.prompt_id)


def test_heldout_refuses_paired_scores(tmp_path):
    import heldout
    from src.nuisance.io import read_prompts
    paths = _handoff_files(tmp_path, test_y=None)
    bad = tmp_path / "prompts_full.parquet"
    pd.read_parquet(paths["m"]).to_parquet(bad)
    with pytest.raises(cio.LeakageError):
        heldout.load_dev_test(bad, paths["f"], read_prompts(paths["p"]))
