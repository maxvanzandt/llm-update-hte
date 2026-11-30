"""Cross-fit a text-only difficulty score and a projection trained on DR pseudo-outcomes."""

import argparse
from dataclasses import asdict
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
import torch
from torch.nn import functional as F

from .encoding import load_cache
from .io import GROUP, checksums, nonempty, publish, read_handoff, read_json, read_prompts, read_table, sha256, unique, write_json
from .models import Projection, Settings, fold_features, frozen

METHODS = {
    "benchmark_dr": "bench",
    "minilm_ridge_dr": "bench_text",
    "predicted_difficulty": "bench_predicted_difficulty",
    "psi_projection": "bench_psi_projection",
}
ZOO_MODELS = [
    "WizardLM/WizardLM-13B-V1.2", "gpt-3.5-turbo-1106", "gpt-4-1106-preview",
    "meta/code-llama-instruct-34b-chat", "meta/llama-2-70b-chat", "mistralai/mistral-7b-chat",
    "mistralai/mixtral-8x7b-chat", "zero-one-ai/Yi-34B-Chat",
]
KEYS = ["prompt_id", "setting", "seed", "fold", "method"]
TAU_COLS = ["prompt_id", "setting", "seed", "method", "estimator", "features", "tau_hat"]


def read_difficulty(path, ids):
    cols = ["prompt_id", *ZOO_MODELS, "difficulty"]
    labels = read_table(path, cols)
    nonempty(labels, cols)
    unique(labels, ["prompt_id"])
    if set(labels.prompt_id) != set(ids):
        raise ValueError("Zoo labels must cover exactly the development prompt IDs")
    labels = labels.set_index("prompt_id").loc[ids]
    scores = labels[ZOO_MODELS].to_numpy(dtype=float)
    difficulty = labels.difficulty.to_numpy(dtype=float)
    if not np.isin(scores, [0, 1]).all() or not np.allclose(difficulty, 1 - scores.mean(axis=1), atol=1e-8, rtol=0):
        raise ValueError("Difficulty must equal one minus the mean of the eight binary zoo scores")
    return difficulty


def ridge(x, y, alpha):
    # Match the existing routing rule's penalty per observation.
    return Ridge(alpha=len(y) * alpha).fit(x, y)


def augmented(rows, mu):
    a, y, e = (rows[c].to_numpy() for c in ("A", "Y", "e"))
    base, update = mu.T
    return np.column_stack([base + (1 - a) * (y - base) / (1 - e),
                            update + a * (y - update) / e])


def projection_epochs(train, psi, settings, seed, device, *, text_l2=0):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    x, b = (torch.as_tensor(values, dtype=torch.float32, device=device) for values in train)
    y = torch.as_tensor(psi, dtype=torch.float32, device=device)
    model = Projection(x.shape[1], b.shape[1], settings.width, outputs=1).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings.learning_rate, weight_decay=settings.weight_decay)
    for epoch in range(1, settings.epochs + 1):
        model.train()
        order = rng.permutation(len(psi))
        for start in range(0, len(psi), settings.batch_size):
            idx = torch.as_tensor(order[start:start + settings.batch_size], device=device)
            pred, _ = model(x[idx], b[idx])
            loss = F.mse_loss(pred[:, 0], y[idx])
            if text_l2:
                # Penalize the text branch and its contribution to the effect head.
                weights = list(model.project.parameters()) + [model.heads.weight[:, :settings.width]]
                loss = loss + (text_l2 / 2) * sum(w.square().sum() for w in weights)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        yield epoch, model


def predict_projection(model, valid, device):
    model.eval()
    with torch.inference_mode():
        pred, z = model(*(torch.as_tensor(values, dtype=torch.float32, device=device) for values in valid))
    return pred[:, 0].cpu().numpy(), z.cpu().numpy()


def fit_projection(train, valid, psi, settings, seed, device):
    for _, model in projection_epochs(train, psi, settings, seed, device):
        pass
    return predict_projection(model, valid, device)


def fold_predictions(dev, test, matrix, benchmarks, difficulty, settings, device, difficulty_cache):
    """Yield valid rows, all tau estimates, and audit data for each outer fold and test."""
    folds = dev.fold.to_numpy()
    indices = np.arange(len(dev))
    fold_names = sorted(set(folds))
    if len(fold_names) < 3:
        raise ValueError("Nested cross-fitting needs at least three development folds")

    a, y = dev.A.to_numpy(), dev.Y.to_numpy()
    locations = np.r_[dev.row.to_numpy(), test.row.to_numpy()]
    outer_mu = np.full((len(dev), 2), np.nan)
    inner_mu = {k: np.full_like(outer_mu, np.nan) for k in fold_names}

    # A nuisance fit excluding both k and l can predict l for outer fold k,
    # and k for outer fold l. Difficulty uses the same splits across settings.
    for k, l in combinations(fold_names, 2):
        train = indices[(folds != k) & (folds != l)]
        valid = indices[(folds == k) | (folds == l)]
        if set(a[train]) != {0, 1}:
            raise ValueError(f"Nested nuisance training misses an arm when excluding folds {k} and {l}")
        x, xv = fold_features(matrix, benchmarks, locations[train], locations[valid])
        mu, _ = frozen(x, xv, a[train], y[train], settings)
        cache_key = (k, l)
        if cache_key not in difficulty_cache:
            dfit = ridge(x[0], difficulty[train], settings.ridge)
            difficulty_cache[cache_key] = dfit.predict(xv[0]).clip(0, 1)
        inner_mu[k][valid[folds[valid] == l]] = mu[folds[valid] == l]
        inner_mu[l][valid[folds[valid] == k]] = mu[folds[valid] == k]

    for k in fold_names:
        train, valid = indices[folds != k], indices[folds == k]
        x, xv = fold_features(matrix, benchmarks, locations[train], locations[valid])
        outer_mu[valid], _ = frozen(x, xv, a[train], y[train], settings)
        cache_key = (k,)
        if cache_key not in difficulty_cache:
            dfit = ridge(x[0], difficulty[train], settings.ridge)
            difficulty_cache[cache_key] = dfit.predict(xv[0]).clip(0, 1)

    difficulty_oof = np.empty(len(dev))
    for k in fold_names:
        difficulty_oof[folds == k] = difficulty_cache[(k,)]

    for k in [*fold_names, "-1"]:
        heldout = k == "-1"
        train = indices if heldout else indices[folds != k]
        valid = np.arange(len(dev), len(locations)) if heldout else indices[folds == k]
        rows = test if heldout else dev.iloc[valid]
        train_ids = set(dev.prompt_id.iloc[train])
        if not train_ids.isdisjoint(rows.prompt_id):
            raise ValueError("Outer training and prediction prompt IDs overlap")
        x, xv = fold_features(matrix, benchmarks, locations[train], locations[valid])
        train_mu = outer_mu if heldout else inner_mu[k]
        phi = augmented(dev.iloc[train], train_mu[train])
        psi = phi[:, 1] - phi[:, 0]
        if not np.isfinite(psi).all():
            raise ValueError("Nested nuisance predictions did not cover the outer training partition")

        if heldout:
            dtrain = difficulty_oof
            if (k,) not in difficulty_cache:
                dfit = ridge(x[0], difficulty[train], settings.ridge)
                difficulty_cache[(k,)] = dfit.predict(xv[0]).clip(0, 1)
        else:
            nested = np.empty(len(dev))
            for l in fold_names:
                if l != k:
                    in_pair = (folds == k) | (folds == l)
                    nested[folds == l] = difficulty_cache[tuple(sorted((k, l)))][folds[in_pair] == l]
            dtrain = nested[train]
        dvalid = difficulty_cache[(k,)]
        dscale = StandardScaler().fit(dtrain[:, None])

        def effect_fit(a, b):
            return ridge(a, psi, settings.ridge).predict(b)

        rng_seed = int(rows.seed.iloc[0])
        projection, z = fit_projection(x, xv, psi, settings, rng_seed, device)
        predictions = {
            "benchmark_dr": effect_fit(x[1], xv[1]),
            "minilm_ridge_dr": effect_fit(np.column_stack(x), np.column_stack(xv)),
            "predicted_difficulty": effect_fit(
                np.column_stack((x[1], dscale.transform(dtrain[:, None]))),
                np.column_stack((xv[1], dscale.transform(dvalid[:, None]))),
            ),
            "psi_projection": projection,
        }
        # Projected coordinates are fold-specific. The fitted head produces comparable scalar effects.
        estimates = None if heldout else augmented(rows, outer_mu[valid])
        yield rows, predictions, dvalid, z, estimates


def development_summary(dev_effects):
    scored = dev_effects.copy()
    scored["dr_value"] = np.where(scored.tau_hat.ge(0), scored.aug_v2, scored.aug_v1)
    scored["v2_share"] = scored.tau_hat.ge(0)
    scored["psi_squared_error"] = (scored.aug_v2 - scored.aug_v1 - scored.tau_hat) ** 2
    summary = scored.groupby(["setting", "seed", "method"], as_index=False).agg(
        n=("prompt_id", "size"), dr_value=("dr_value", "mean"),
        v2_share=("v2_share", "mean"), psi_mse=("psi_squared_error", "mean")
    )
    reference = summary.loc[summary.method.eq("benchmark_dr"), ["setting", "seed", "dr_value"]]
    summary = summary.merge(reference.rename(columns={"dr_value": "benchmark_value"}), on=["setting", "seed"])
    summary["delta_vs_benchmark_pp"] = 100 * (summary.dr_value - summary.benchmark_value)
    return summary.drop(columns="benchmark_value")


def difficulty_metrics(scored):
    observed = scored.true_difficulty
    rows = []
    for column in ("benchmark_mean_difficulty", "predicted_difficulty"):
        predicted = scored[column]
        residual = observed - predicted
        within = scored.groupby("benchmark")[[column, "true_difficulty"]].transform("mean")
        correlation = (observed - within.true_difficulty).corr(predicted - within[column])
        rows.append(dict(method=column, n=len(scored), mae=residual.abs().mean(),
                         rmse=np.sqrt(residual.pow(2).mean()), correlation=observed.corr(predicted),
                         within_benchmark_correlation=correlation))
    return pd.DataFrame(rows)


def run(args):
    if args.out.exists():
        raise FileExistsError(f"Output already exists: {args.out}")
    settings = Settings(**(read_json(args.config) if args.config else {}))
    settings.validate()
    prompts = read_prompts(args.prompts)
    dev, test = read_handoff(args.manifest, args.folds, prompts, "dev", "test", "binary")
    offsets = pd.Series(prompts.index, index=prompts.prompt_id)
    dev["row"] = dev.prompt_id.map(offsets).astype(int)
    test["row"] = test.prompt_id.map(offsets).astype(int)
    matrix, encoder = load_cache(args.cache, prompts)
    if encoder["spec"]["synthetic_encoder"] != (args.data_kind == "synthetic"):
        raise ValueError("Encoder cache does not match --data-kind")
    if args.seed is not None:
        dev = dev[dev.seed.eq(str(args.seed))]
    if args.setting is not None:
        dev = dev[dev.assignment_scheme.eq(args.setting)]
    if dev.empty or test.empty:
        raise ValueError("Need a selected development configuration and a held-out split")

    configs = list(dev.groupby(GROUP))
    dev_keys = configs[0][1][["prompt_id", "fold"]].reset_index(drop=True)
    difficulty = read_difficulty(args.zoo_labels, dev_keys.prompt_id)
    if any(not group[["prompt_id", "fold"]].reset_index(drop=True).equals(dev_keys) for _, group in configs):
        raise ValueError("Difficulty cache requires the same prompt IDs in each configuration's folds")
    test_groups = dict(list(test.groupby(GROUP)))
    test_ids = test_groups[configs[0][0]].prompt_id.reset_index(drop=True)
    if any(not test_groups[key].prompt_id.reset_index(drop=True).equals(test_ids) for key, _ in configs):
        raise ValueError("Difficulty cache requires the same ordered test IDs in each configuration")

    effects, representations = [], []
    difficulty_oof = []
    difficulty_cache = {}
    benchmarks = prompts.benchmark.to_numpy()
    label_rows = dev_keys.assign(benchmark=benchmarks[dev_keys.prompt_id.map(offsets).to_numpy(dtype=int)],
                                 true_difficulty=difficulty)
    for key, group in configs:
        print(f"Fitting {key[0]}, seed {key[1]}", flush=True)
        splits = fold_predictions(group, test_groups[key], matrix, benchmarks, difficulty, settings,
                                  args.device, difficulty_cache)
        for rows, predictions, dvalid, z, estimates in splits:
            heldout = estimates is None
            ident = rows[["prompt_id", *GROUP, "fold"]].rename(columns={"assignment_scheme": "setting"})
            ident = ident.astype({"fold": int, "seed": int}).reset_index(drop=True)
            if key == configs[0][0] and not heldout:
                on_fold = label_rows.fold.eq(rows.fold.iloc[0])
                labels = label_rows.loc[~on_fold]
                benchmark_means = labels.groupby("benchmark").true_difficulty.mean()
                scored = label_rows.loc[on_fold].assign(predicted_difficulty=dvalid)
                scored["benchmark_mean_difficulty"] = scored.benchmark.map(benchmark_means).fillna(
                    labels.true_difficulty.mean()
                )
                difficulty_oof.append(scored)
            if not np.isfinite(dvalid).all() or not np.isfinite(z).all():
                raise ValueError("Nonfinite learned representation")
            representations.append(ident.assign(method="predicted_difficulty", z_0=dvalid))
            representations.append(pd.concat([ident.assign(method="psi_projection"),
                                              pd.DataFrame(z, columns=[f"z_{i}" for i in range(z.shape[1])])], axis=1))
            for method, tau in predictions.items():
                if not np.isfinite(tau).all():
                    raise ValueError(f"Nonfinite effect prediction from {method}")
                result = ident.assign(method=method, estimator="dr", features=METHODS[method], tau_hat=tau.clip(-1, 1))
                if not heldout:
                    result = result.assign(aug_v1=estimates[:, 0], aug_v2=estimates[:, 1])
                effects.append(result)

    frame = pd.concat(effects, ignore_index=True)
    unique(frame, KEYS)
    if len(frame) != (len(dev) + sum(len(test_groups[k]) for k, _ in configs)) * len(METHODS):
        raise ValueError("Incomplete effect prediction coverage")
    dev_effects = frame.loc[frame.fold.ge(0)].copy()
    summary = development_summary(dev_effects)
    scored_difficulty = pd.concat(difficulty_oof, ignore_index=True)
    rep = pd.concat(representations, ignore_index=True)
    unique(rep, KEYS)
    if len(rep) != len(frame) // 2:
        raise ValueError("Incomplete representation coverage")

    def write(stage):
        dev_effects.to_parquet(stage / "tau_dev.parquet", index=False)
        frame.loc[frame.fold.eq(-1), TAU_COLS].to_parquet(stage / "tau_hat.parquet", index=False)
        summary.to_csv(stage / "routing_dev.csv", index=False)
        scored_difficulty.to_csv(stage / "difficulty_dev.csv", index=False)
        difficulty_metrics(scored_difficulty).to_csv(stage / "difficulty_metrics.csv", index=False)
        for method in ("predicted_difficulty", "psi_projection"):
            rep.loc[rep.method.eq(method)].dropna(axis=1, how="all").to_parquet(
                stage / f"rep_{method}.parquet", index=False
            )
        spec = dict(data_kind=args.data_kind, device=args.device, settings=asdict(settings),
                    methods=METHODS, input_sha256={field: sha256(getattr(args, field))
                                                  for field in ("prompts", "folds", "manifest", "zoo_labels")},
                    encoder=encoder, configs=[dict(zip(GROUP, k)) for k, _ in configs],
                    code_sha256=checksums(Path(__file__).parent, ["difficulty.py", "encoding.py", "io.py", "models.py"]))
        files = checksums(stage, sorted(p.name for p in stage.iterdir()))
        write_json(stage / "run.json", dict(spec=spec, n_dev_effects=len(dev_effects), n_test_effects=len(frame)-len(dev_effects),
                                          files=files))
    publish(args.out, write)
    print(f"Saved {len(dev_effects):,} development and {len(frame) - len(dev_effects):,} test effect estimates in {args.out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("prompts", "folds", "manifest", "zoo-labels", "cache", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--setting")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--data-kind", choices=["real", "synthetic"], default="real")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
