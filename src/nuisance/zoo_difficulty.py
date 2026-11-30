"""Compare text encoders and difficulty predictors with a fixed doubly robust routing head."""

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from .difficulty import KEYS, ZOO_MODELS, read_difficulty, ridge
from .encoding import load_cache
from .io import GROUP, checksums, publish, read_handoff, read_json, read_prompts, read_table, sha256, unique, verify_checksums, write_json
from .models import Settings, fold_features, frozen
from .projection_diagnostics import difficulty_effect, pseudo

MLP = {"width": 16, "epochs": 12, "batch_size": 256, "lr": 0.001, "weight_decay": 0.01, "seed": 260}
ENCODERS = {"minilm": "sentence-transformers/all-MiniLM-L6-v2", "bge_m3": "BAAI/bge-m3"}


def zoo_mlp(x, xv, labels):
    torch.manual_seed(MLP["seed"])
    rng = np.random.default_rng(MLP["seed"])
    tx, tv = (torch.as_tensor(z, dtype=torch.float32) for z in (x, xv))
    y = torch.as_tensor(labels, dtype=torch.float32)
    net = nn.Sequential(nn.Linear(x.shape[1], MLP["width"]), nn.Tanh(), nn.Linear(MLP["width"], y.shape[1]))
    opt = torch.optim.AdamW(net.parameters(), lr=MLP["lr"], weight_decay=MLP["weight_decay"])
    loss = nn.BCEWithLogitsLoss()
    for _ in range(MLP["epochs"]):
        order = rng.permutation(len(x))
        for pos in range(0, len(order), MLP["batch_size"]):
            idx = order[pos:pos + MLP["batch_size"]]
            opt.zero_grad()
            loss(net(tx[idx]), y[idx]).backward()
            opt.step()
    net.eval()
    with torch.inference_mode():
        return net(tv).sigmoid().numpy()


def array_snapshot(path, spec, calc):
    """Verify and reuse each completed fold or configuration after an interruption."""
    if not path.exists():
        arrays = calc()

        def save(stage):
            np.savez(stage / "array.npz", **arrays)
            write_json(stage / "run.json", {"spec": spec, "files": checksums(stage, ["array.npz"])})

        publish(path, save)
        return arrays
    meta = read_json(path / "run.json")
    if meta["spec"] != spec:
        raise ValueError(f"Checkpoint metadata differs: {path}")
    verify_checksums(path, meta["files"])
    with np.load(path / "array.npz", allow_pickle=False) as stored:
        return dict(stored)


def zoo_predictions(text, labels, difficulty, benchmarks, rows, folds, settings, cache, spec):
    """For each one- or two-fold exclusion, fit the models on its complement."""
    names = sorted(set(folds))
    pred = {}
    splits = [(k,) for k in names] + list(combinations(names, 2))
    for excluded in splits:
        valid = np.isin(folds, excluded)
        train = ~valid

        def calc():
            x, xv = fold_features(text, benchmarks, rows[train], rows[valid])
            p = zoo_mlp(x[0], xv[0], labels[train])
            return {
                "ridge": ridge(x[0], difficulty[train], settings.ridge).predict(xv[0]).clip(0, 1),
                "zoo_mlp": 1 - p.mean(axis=1),
                "correctness_by_model": p,
            }

        values = array_snapshot(cache / ("folds_" + "_".join(excluded)),
                                dict(spec, excluded=list(excluded)), calc)
        for name in ("ridge", "zoo_mlp"):
            v = values[name]
            if len(v) != valid.sum() or not np.isfinite(v).all() or (v < 0).any() or (v > 1).any():
                raise ValueError(f"Invalid difficulty predictions for {name}, {excluded}")
        pred[excluded] = values
        print(f"Difficulty scores available for excluded folds {','.join(excluded)}", flush=True)
    return pred


def nested_targets(rows, matrix, benchmarks, settings):
    """For each scored fold k, construct targets without using k or each target's own fold."""
    folds = rows.fold.to_numpy()
    indices = rows.row.to_numpy()
    a, y = rows.A.to_numpy(), rows.Y.to_numpy()
    names = sorted(set(folds))
    if len(names) < 3:
        raise ValueError("Nested difficulty and nuisance fits need at least three development folds")
    tau = np.full((len(names), len(rows)), np.nan)
    offsets = {k: i for i, k in enumerate(names)}
    for k, l in combinations(names, 2):
        valid = np.isin(folds, (k, l))
        train = ~valid
        if set(a[train]) != {0, 1}:
            raise ValueError(f"Missing a Claude assignment arm outside folds {k}, {l}")
        x, xv = fold_features(matrix, benchmarks, indices[train], indices[valid])
        mu, _ = frozen(x, xv, a[train], y[train], settings)
        psi = pseudo(rows.loc[valid], mu)
        tau[offsets[k], folds == l] = psi[folds[valid] == l]
        tau[offsets[l], folds == k] = psi[folds[valid] == k]
    return {"psi": tau}


def summary(frame):
    frame = frame.assign(
        routed_v2=frame.tau_hat.ge(0),
        changed=frame.tau_hat.ge(0) != frame.benchmark_tau.ge(0),
        value=np.where(frame.tau_hat.ge(0), frame.aug_v2, frame.aug_v1),
    )
    frame["delta_pp"] = 100 * (frame.aug_v2 - frame.aug_v1) * (
        frame.routed_v2.astype(int) - frame.benchmark_tau.ge(0).astype(int))
    keys = ["setting", "seed", "method"]
    out = []
    for by_benchmark in (False, True):
        group = [*keys, "benchmark"] if by_benchmark else keys
        table = frame.groupby(group, as_index=False).agg(
            n=("prompt_id", "size"), dr_value=("value", "mean"), delta_pp=("delta_pp", "mean"),
            switch_share=("changed", "mean"),
        )
        out.append(table)
    return out


def fit(args):
    if args.out.exists():
        raise FileExistsError(f"Choose a fresh output directory: {args.out}")
    reference = read_json(args.reference / "run.json")
    for k in ("prompts", "folds", "manifest", "zoo_labels"):
        if sha256(getattr(args, k)) != reference["spec"]["input_sha256"][k]:
            raise ValueError(f"Published input differs from the reference: {k}")
    verify_checksums(args.reference, {"tau_dev.parquet": reference["files"]["tau_dev.parquet"]})
    settings = Settings(**reference["spec"]["settings"])
    prompts = read_prompts(args.prompts)
    dev, _ = read_handoff(args.manifest, args.folds, prompts, "dev", "test", "binary")
    if args.setting is not None:
        dev = dev.loc[dev.assignment_scheme.eq(args.setting)]
    if args.seed is not None:
        dev = dev.loc[dev.seed.eq(str(args.seed))]
    if dev.empty:
        raise ValueError("No development rows match the requested assignment configuration")
    offsets = pd.Series(prompts.index, index=prompts.prompt_id)
    dev = dev.assign(row=dev.prompt_id.map(offsets).astype(int))
    base_text, base_meta = load_cache(args.minilm_cache, prompts)
    text, encoder = load_cache(args.encoder_cache, prompts)
    if base_meta != reference["spec"]["encoder"]:
        raise ValueError("Claude nuisance features differ from the reference run")
    data_kind = reference["spec"]["data_kind"]
    if data_kind == "real" and (
        encoder["spec"]["encoder"] != ENCODERS[args.tag] or encoder["spec"]["max_tokens"] != 512
    ):
        raise ValueError("Use the configured real encoder and a 512-token input limit")
    if encoder["spec"]["synthetic_encoder"] != (data_kind == "synthetic"):
        raise ValueError("Reference and difficulty encoder use different data kinds")

    configs = list(dev.groupby(GROUP))
    template = configs[0][1]
    fixed = template[["prompt_id", "fold"]].reset_index(drop=True)
    if any(not rows[["prompt_id", "fold"]].reset_index(drop=True).equals(fixed) for _, rows in configs):
        raise ValueError("The development ID order or folds vary by assignment configuration")
    difficulty = read_difficulty(args.zoo_labels, fixed.prompt_id)
    labels = read_table(args.zoo_labels, ["prompt_id", *ZOO_MODELS]).set_index("prompt_id").loc[fixed.prompt_id].to_numpy(float)
    benchmarks = prompts.benchmark.to_numpy()
    row_ids, folds = template.row.to_numpy(), template.fold.to_numpy()
    names = sorted(set(folds))
    code = checksums(Path(__file__).parent, ["zoo_difficulty.py", "difficulty.py", "encoding.py", "io.py",
                                            "models.py", "projection_diagnostics.py"])
    target_spec = dict(reference=reference["files"]["tau_dev.parquet"], base_encoder=base_meta, code=code)
    score_spec = dict(inputs=reference["spec"]["input_sha256"], encoder=encoder, mlp=MLP,
                      ridge=settings.ridge, code=code)
    predictions = zoo_predictions(text, labels, difficulty, benchmarks, row_ids, folds, settings,
                                  args.work / args.tag / "scores", score_spec)

    ref = pd.read_parquet(args.reference / "tau_dev.parquet")
    unique(ref, KEYS)
    context = ref.loc[ref.method.eq("predicted_difficulty")].set_index(KEYS[:-1])
    base_tau = ref.loc[ref.method.eq("benchmark_dr")].set_index(KEYS[:-1]).tau_hat
    effects, prompt_scores = [], []
    for out in names:
        valid = folds == out
        for method in ("ridge", "zoo_mlp"):
            prompt_scores.append(fixed.loc[valid].assign(method=f"{args.tag}_{method}",
                benchmark=benchmarks[row_ids[valid]], measured_difficulty=difficulty[valid],
                predicted_difficulty=predictions[(out,)][method]))
    for (setting, seed), rows in configs:
        psi = array_snapshot(args.work / "targets" / f"{setting}_{seed}", dict(target_spec, setting=setting, seed=seed),
                             lambda: nested_targets(rows, base_text, benchmarks, settings))["psi"]
        for i, out in enumerate(names):
            valid = folds == out
            train = ~valid
            keys = rows.loc[valid, ["prompt_id", "fold"]].assign(setting=setting, seed=int(seed))
            keys = keys.astype({"fold": int})[KEYS[:-1]]
            index = pd.MultiIndex.from_frame(keys)
            prior = context.loc[index]
            data = keys.assign(benchmark=benchmarks[row_ids[valid]], benchmark_tau=base_tau.loc[index].to_numpy(),
                               aug_v1=prior.aug_v1.to_numpy(), aug_v2=prior.aug_v2.to_numpy())
            x, xv = fold_features(None, benchmarks, row_ids[train], row_ids[valid])
            target = psi[i, train]
            if not np.isfinite(target).all():
                raise ValueError("Incomplete nested targets")
            for method in ("ridge", "zoo_mlp"):
                inner = np.full(len(rows), np.nan)
                for k in names:
                    if k != out:
                        pair = tuple(sorted((k, out)))
                        both = np.isin(folds, pair)
                        inner[folds == k] = predictions[pair][method][folds[both] == k]
                tau = difficulty_effect(x, xv, target, inner[train], predictions[(out,)][method], settings)
                if not np.isfinite(tau).all():
                    raise ValueError("Nonfinite routing effect")
                tau = tau.clip(-1, 1)
                if args.tag == "minilm" and method == "ridge":
                    np.testing.assert_allclose(tau, prior.tau_hat, atol=1e-7, rtol=0)
                effects.append(data.assign(method=f"{args.tag}_{method}", tau_hat=tau))
        print(f"Completed {setting}, seed {seed} ({args.tag})", flush=True)

    effects = pd.concat(effects, ignore_index=True)
    unique(effects, KEYS)
    if len(effects) != 2 * len(dev) or effects.fold.lt(0).any():
        raise ValueError("The exported effects do not cover exactly the development prompts")
    scores = pd.concat(prompt_scores, ignore_index=True)
    unique(scores, ["prompt_id", "method"])
    overall, groups = summary(effects)
    spec = dict(data_kind=data_kind, difficulty=score_spec, nuisance=target_spec, n_effects=len(effects))

    def write(stage):
        overall.to_csv(stage / "routing_dev.csv", index=False)
        groups.to_csv(stage / "routing_dev_by_benchmark.csv", index=False)
        scores.to_parquet(stage / "difficulty_dev.parquet", index=False)
        effects[[*KEYS, "tau_hat"]].to_parquet(stage / "tau_dev.parquet", index=False)
        write_json(stage / "run.json", dict(spec=spec, files=checksums(stage, sorted(p.name for p in stage.iterdir()))))

    publish(args.out, write)
    print(f"Exported {len(effects):,} development effects to {args.out}", flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("prompts", "folds", "manifest", "zoo-labels", "reference", "minilm-cache", "encoder-cache", "work", "out"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    cli.add_argument("--tag", choices=ENCODERS, required=True)
    cli.add_argument("--setting")
    cli.add_argument("--seed", type=int)
    fit(cli.parse_args())


if __name__ == "__main__":
    main()
