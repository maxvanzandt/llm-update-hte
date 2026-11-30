"""Compare projection regularization and measured versus text-predicted difficulty on dev."""

import argparse
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from .difficulty import (KEYS, augmented, development_summary, predict_projection, projection_epochs,
                         read_difficulty, ridge)
from .encoding import load_cache
from .io import GROUP, checksums, publish, read_handoff, read_json, read_prompts, sha256, unique, write_json
from .models import Settings, fold_features, frozen

WIDTH = 8
TEXT_L2 = 0.05
CHECKPOINTS = (1, 2, 4, 8, 12, 20, 30)
EPOCH_PATIENCE = 3
NEW_METHODS = ("psi_small_l2_30", "psi_small_l2_early", "observed_difficulty_dev_only")


def pseudo(rows, mu):
    phi = augmented(rows, mu)
    return phi[:, 1] - phi[:, 0]


def difficulty_effect(x, xv, target, train, valid, settings):
    scale = StandardScaler().fit(train[:, None])
    design = np.column_stack((x[1], scale.transform(train[:, None])))
    prediction_design = np.column_stack((xv[1], scale.transform(valid[:, None])))
    return ridge(design, target, settings.ridge).predict(prediction_design)


def choose_epoch(train, valid, y, yv, settings, seed, device, text_l2):
    scored = []
    best = (np.inf, 0)
    stalled = 0
    for epoch, model in projection_epochs(train, y, settings, seed, device, text_l2=text_l2):
        if epoch not in CHECKPOINTS:
            continue
        pred, _ = predict_projection(model, valid, device)
        mse = np.mean((yv - pred.clip(-1, 1)) ** 2)
        if not np.isfinite(mse):
            raise ValueError(f"Nonfinite tuning error at epoch {epoch}")
        scored.append((epoch, float(mse)))
        if (mse, epoch) < best:
            best = (mse, epoch)
            stalled = 0
        else:
            stalled += 1
        if stalled == EPOCH_PATIENCE:
            break
    return best[1], scored


def fit_config(dev, matrix, benchmarks, difficulty, settings, small, device, difficulty_cache):
    folds = dev.fold.to_numpy()
    fold_names = sorted(set(folds))
    if len(fold_names) < 4:
        raise ValueError("Early stopping with nested targets needs at least four development folds")
    locations = dev.row.to_numpy()
    a, y = dev.A.to_numpy(), dev.Y.to_numpy()
    seed = int(dev.seed.iloc[0])
    mu_cache = {}

    def nuisances(excluded):
        excluded = tuple(sorted(excluded))
        if excluded not in mu_cache:
            valid = np.isin(folds, excluded)
            train = ~valid
            if set(a[train]) != {0, 1}:
                raise ValueError(f"Both arms are required after excluding {excluded}")
            x, xv = fold_features(matrix, benchmarks, locations[train], locations[valid])
            mu = np.full((len(dev), 2), np.nan)
            mu[valid], _ = frozen(x, xv, a[train], y[train], settings)
            mu_cache[excluded] = mu
            if len(excluded) <= 2 and excluded not in difficulty_cache:
                score = np.full(len(dev), np.nan, dtype=np.float32)
                score[valid] = ridge(x[0], difficulty[train], settings.ridge).predict(xv[0]).clip(0, 1)
                difficulty_cache[excluded] = score
        return mu_cache[excluded]

    def training_target(excluded):
        eligible = ~np.isin(folds, excluded)
        mu = np.full((len(dev), 2), np.nan)
        for fold in fold_names:
            if fold not in excluded:
                selected = folds == fold
                mu[selected] = nuisances((*excluded, fold))[selected]
        return pseudo(dev.loc[eligible], mu[eligible])

    for i, out_fold in enumerate(fold_names):
        # Reserve the next numbered fold inside the outer training set for tuning.
        stop_fold = fold_names[(i + 1) % len(fold_names)]
        tune_train = ~np.isin(folds, (out_fold, stop_fold))
        tune_valid = folds == stop_fold
        tx, tv = fold_features(matrix, benchmarks, locations[tune_train], locations[tune_valid])
        train_psi = training_target((out_fold, stop_fold))
        valid_psi = pseudo(dev.loc[tune_valid], nuisances((out_fold, stop_fold))[tune_valid])
        epoch, curve = choose_epoch(tx, tv, train_psi, valid_psi, small, seed, device, TEXT_L2)

        # Refit both fixed and early-stopped predictions along the same optimization path.
        valid = folds == out_fold
        train = ~valid
        x, xv = fold_features(matrix, benchmarks, locations[train], locations[valid])
        target = training_target((out_fold,))
        effects = {}
        for e, model in projection_epochs(x, target, small, seed, device, text_l2=TEXT_L2):
            if e in (epoch, small.epochs):
                pred, _ = predict_projection(model, xv, device)
                if e == epoch:
                    effects[NEW_METHODS[1]] = pred
                if e == small.epochs:
                    effects[NEW_METHODS[0]] = pred

        # Compare the two difficulty inputs with identical scaling, ridge penalty and targets.
        nuisances((out_fold,))
        dtrain = np.full(len(dev), np.nan)
        for fold in fold_names:
            if fold != out_fold:
                idx = folds == fold
                dtrain[idx] = difficulty_cache[tuple(sorted((out_fold, fold)))][idx]
        predicted = difficulty_effect(x, xv, target, dtrain[train], difficulty_cache[(out_fold,)][valid], settings)
        effects[NEW_METHODS[2]] = difficulty_effect(x, xv, target, difficulty[train], difficulty[valid], settings)
        yield dev.loc[valid], effects, predicted, epoch, stop_fold, curve


def diagnostic_summary(all_effects):
    result = development_summary(all_effects)
    keys = ["prompt_id", "setting", "seed"]
    ref = (all_effects.loc[all_effects.method.eq("benchmark_dr"), keys + ["tau_hat"]]
           .rename(columns={"tau_hat": "benchmark_tau"}))
    diag = all_effects.merge(ref, on=keys, validate="many_to_one")
    diag["switch"] = diag.tau_hat.ge(0) != diag.benchmark_tau.ge(0)
    diag["abs_tau"] = diag.tau_hat.abs()
    dims = ["setting", "seed", "method"]
    stats = diag.groupby(dims, as_index=False).agg(switch_share=("switch", "mean"), mean_abs_tau=("abs_tau", "mean"))
    return result.merge(stats, on=dims, validate="one_to_one")


def run(args):
    if args.out.exists():
        raise FileExistsError(f"Choose a fresh output directory: {args.out}")
    ref_run = read_json(args.reference / "run.json")
    artifact = args.reference / "tau_dev.parquet"
    if ref_run["files"][artifact.name] != sha256(artifact):
        raise ValueError("Reference development predictions failed the checksum check")
    for name in ("prompts", "folds", "manifest", "zoo_labels"):
        if sha256(getattr(args, name)) != ref_run["spec"]["input_sha256"][name]:
            raise ValueError(f"Reference input differs: {name}")
    settings = Settings(**ref_run["spec"]["settings"])
    small = replace(settings, width=WIDTH, epochs=CHECKPOINTS[-1])
    prompts = read_prompts(args.prompts)
    dev, _ = read_handoff(args.manifest, args.folds, prompts, "dev", "test", "binary")
    if args.seed is not None:
        dev = dev.loc[dev.seed.eq(str(args.seed))]
    if args.setting is not None:
        dev = dev.loc[dev.assignment_scheme.eq(args.setting)]
    if dev.empty:
        raise ValueError("No matching settings and seeds")
    dev = dev.copy()
    offsets = pd.Series(prompts.index, index=prompts.prompt_id)
    dev["row"] = dev.prompt_id.map(offsets).astype(int)
    matrix, encoder = load_cache(args.cache, prompts)
    if encoder != ref_run["spec"]["encoder"]:
        raise ValueError("The frozen embedding cache differs from the original run")
    configs = list(dev.groupby(GROUP))
    fixed_order = configs[0][1][["prompt_id", "fold"]].reset_index(drop=True)
    if any(not group[["prompt_id", "fold"]].reset_index(drop=True).equals(fixed_order) for _, group in configs):
        raise ValueError("Assignment settings differ in development IDs or folds")
    difficulty = read_difficulty(args.zoo_labels, fixed_order.prompt_id)
    ref = pd.read_parquet(artifact)
    unique(ref, KEYS)
    ref_indexed = ref.loc[ref.method.eq("predicted_difficulty")].set_index(KEYS[:-1])
    benchmarks = prompts.benchmark.to_numpy()
    additional, tuning = [], []
    difficulty_cache = {}
    for (setting, seed), group in configs:
        splits = fit_config(group, matrix, benchmarks, difficulty, settings, small, args.device, difficulty_cache)
        for rows, preds, predicted, selected, inner, curve in splits:
            keys = rows[["prompt_id", "fold"]].assign(setting=setting, seed=int(seed))
            keys["fold"] = keys.fold.astype(int)
            keys = keys[KEYS[:-1]]
            scores = ref_indexed.loc[pd.MultiIndex.from_frame(keys)]
            np.testing.assert_allclose(scores.tau_hat.to_numpy(), predicted.clip(-1, 1), atol=1e-7, rtol=0,
                                       err_msg="Frozen-embedding difficulty control did not reproduce")
            matched = keys.assign(aug_v1=scores.aug_v1.to_numpy(), aug_v2=scores.aug_v2.to_numpy())
            for method, pred in preds.items():
                if not np.isfinite(pred).all():
                    raise ValueError(f"Nonfinite estimate from {method}")
                additional.append(matched.assign(method=method, tau_hat=pred.clip(-1, 1)))
            for epoch, mse in curve:
                tuning.append(dict(setting=setting, seed=int(seed), fold=int(keys.fold.iloc[0]),
                                   tuning_fold=int(inner), epoch=epoch, validation_psi_mse=mse,
                                   selected=epoch == selected))
        print(f"Completed {setting}, seed {seed}", flush=True)

    new = pd.concat(additional, ignore_index=True)
    unique(new, KEYS)
    if len(new) != len(dev) * len(NEW_METHODS) or not new.fold.ge(0).all():
        raise ValueError("Unexpected development prediction coverage")
    selected_configs = dev[GROUP].drop_duplicates().rename(columns={"assignment_scheme": "setting"})
    selected_configs["seed"] = selected_configs.seed.astype(int)
    reference = ref.merge(selected_configs, on=["setting", "seed"], validate="many_to_one")
    summary = diagnostic_summary(pd.concat([reference, new], ignore_index=True))
    tuning = pd.DataFrame(tuning)
    selected = tuning.loc[tuning.selected]
    if len(selected) != dev[["assignment_scheme", "seed", "fold"]].drop_duplicates().shape[0]:
        raise ValueError("Each outer fold must select one epoch")

    def write(stage):
        summary.to_csv(stage / "routing_dev.csv", index=False)
        tuning.to_csv(stage / "epoch_selection.csv", index=False)
        new.to_parquet(stage / "tau_dev_diagnostics.parquet", index=False)
        code_files = ["projection_diagnostics.py", "difficulty.py", "models.py", "io.py", "encoding.py"]
        spec = dict(data_kind=ref_run["spec"]["data_kind"], reference_sha256=sha256(artifact),
                    reference_run=ref_run["spec"], device=args.device, settings=asdict(small), text_l2=TEXT_L2,
                    checkpoints=CHECKPOINTS, patience=EPOCH_PATIENCE,
                    early_stopping="minimum clipped psi MSE on next development fold within outer training",
                    new_methods=NEW_METHODS, code_sha256=checksums(Path(__file__).parent, code_files))
        write_json(stage / "run.json", dict(spec=spec, n_new_effects=len(new),
                                           files=checksums(stage, sorted(p.name for p in stage.iterdir()))))
    publish(args.out, write)
    print(f"Saved {len(new):,} new development effects to {args.out}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("prompts", "folds", "manifest", "zoo-labels", "cache", "reference", "out"):
        parser.add_argument(f"--{arg}", type=Path, required=True)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--setting")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
