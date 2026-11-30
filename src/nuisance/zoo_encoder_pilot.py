"""Score a matched HellaSwag encoder pilot on the 250 preselected development prompts."""

from pathlib import Path

import numpy as np
import pandas as pd

from .difficulty import KEYS, ZOO_MODELS, read_difficulty
from .encoding import load_cache
from .io import GROUP, checksums, publish, read_handoff, read_prompts, read_table, sha256, write_json
from .models import Settings, fold_features
from .projection_diagnostics import difficulty_effect
from .zoo_difficulty import MLP, array_snapshot, summary, zoo_predictions


def run(root):
    inputs = root / "inputs"
    work = root / "bge_hellaswag_pilot"
    out = work / "results"
    if out.exists():
        raise FileExistsError(out)
    cohort = pd.read_csv(work / "cohort.csv", dtype={"prompt_id": str, "fold": str})
    blocks = []
    for path in sorted(work.glob("batch_*.npz")):
        with np.load(path, allow_pickle=False) as block:
            blocks.append((block["ids"], block["vectors"]))
    ids = np.concatenate([ids for ids, _ in blocks])
    if ids.tolist() != cohort.prompt_id.tolist():
        raise ValueError("BGE-M3 pilot cache does not cover the selected prompts in order")
    prompts = read_prompts(inputs / "prompts_for_rep.parquet")
    dev, _ = read_handoff(inputs / "masked_for_quan.parquet", inputs / "folds.csv", prompts, "dev", "test", "binary")
    configs = list(dev.groupby(GROUP))
    template = configs[0][1].reset_index(drop=True)
    offsets = pd.Series(prompts.index, index=prompts.prompt_id)
    sample = template[["prompt_id", "fold"]].merge(cohort, on=["prompt_id", "fold"], how="inner", validate="one_to_one")
    if len(sample) != 250 or not sample.groupby("fold").size().eq(50).all():
        raise ValueError("Unexpected cohort size")
    positions = pd.Series(template.index, index=template.prompt_id).loc[sample.prompt_id].to_numpy()
    row_index = offsets.loc[sample.prompt_id].to_numpy()
    benchmarks = prompts.benchmark.to_numpy()[row_index]
    if set(benchmarks) != {"hellaswag"}:
        raise ValueError("The pilot only covers HellaSwag")
    difficulty = read_difficulty(inputs / "zoo_labels_dev.parquet", template.prompt_id)[positions]
    labels = read_table(inputs / "zoo_labels_dev.parquet", ["prompt_id", *ZOO_MODELS])
    labels = labels.set_index("prompt_id").loc[sample.prompt_id].to_numpy(float)
    mini, _ = load_cache(root.parent / "cache512", prompts)
    order = pd.Series(np.arange(len(ids)), index=ids).loc[sample.prompt_id].to_numpy()
    bge = np.concatenate([vectors for _, vectors in blocks])[order]
    text = {"minilm": mini[row_index], "bge_m3": bge}

    folds = sample.fold.to_numpy()
    names = sorted(set(folds))
    local = np.arange(len(sample))
    settings = Settings()
    score_spec = dict(cohort_sha256=sha256(work / "cohort.csv"), mlp=MLP, ridge=settings.ridge)
    predictions, difficulty_rows = {}, []
    for tag, matrix in text.items():
        pred = zoo_predictions(matrix, labels, difficulty, benchmarks, local, folds, settings,
                               work / tag / "scores", dict(score_spec, encoder=tag))
        for i, fold in enumerate(names):
            valid = folds == fold
            for method in ("ridge", "zoo_mlp"):
                difficulty_rows.append(sample.loc[valid].assign(
                    method=f"{tag}_{method}", measured_difficulty=difficulty[valid],
                    predicted_difficulty=pred[(fold,)][method]))
        predictions[tag] = pred

    ref = pd.read_parquet(root / "minilm512/tau_dev.parquet", filters=[("method", "==", "benchmark_dr")])
    ref = ref.set_index(KEYS[:-1])
    result = []
    for (setting, seed), rows in configs:
        if not rows.prompt_id.reset_index(drop=True).equals(template.prompt_id):
            raise ValueError("Development order differs from the nuisance checkpoint order")
        target = root / "zoo_work/targets" / f"{setting}_{seed}" / "array.npz"
        with np.load(target, allow_pickle=False) as array:
            psi = array["psi"][:, positions]
        for i, out_fold in enumerate(names):
            valid = folds == out_fold
            train = ~valid
            keys = sample.loc[valid].assign(setting=setting, seed=int(seed)).astype({"fold": int})[KEYS[:-1]]
            base = ref.loc[pd.MultiIndex.from_frame(keys)]
            train_psi = psi[i, train]
            if not np.isfinite(train_psi).all():
                raise ValueError("Incomplete nested nuisance targets")
            frame = keys.assign(benchmark="hellaswag", benchmark_tau=train_psi.mean(),
                                aug_v1=base.aug_v1.to_numpy(), aug_v2=base.aug_v2.to_numpy())
            result.append(frame.assign(method="benchmark_dr", tau_hat=train_psi.mean()))
            x, xv = fold_features(None, benchmarks, local[train], local[valid])
            for tag, pred in predictions.items():
                for method in ("ridge", "zoo_mlp"):
                    inner = np.full(len(sample), np.nan)
                    for fold in names:
                        if fold != out_fold:
                            pair = tuple(sorted((out_fold, fold)))
                            both = np.isin(folds, pair)
                            inner[folds == fold] = pred[pair][method][folds[both] == fold]
                    tau = difficulty_effect(x, xv, train_psi, inner[train], pred[(out_fold,)][method], settings)
                    result.append(frame.assign(method=f"{tag}_{method}", tau_hat=tau.clip(-1, 1)))
    all_values = pd.concat(result, ignore_index=True)
    if all_values.duplicated(KEYS).any() or len(all_values) != len(sample)*len(configs)*5:
        raise ValueError("The pilot predictions have missing or duplicated keys")
    overall, _ = summary(all_values)
    oof = pd.concat(difficulty_rows, ignore_index=True)

    def save(stage):
        overall.to_csv(stage / "routing_dev.csv", index=False)
        oof.to_csv(stage / "difficulty_dev.csv", index=False)
        all_values[[*KEYS, "tau_hat"]].to_parquet(stage / "tau_dev.parquet", index=False)
        spec = dict(score_spec, n_prompts=len(sample), n_configs=len(configs), input="HellaSwag development-only pilot",
                    embedding_batch_sha256=checksums(work, [p.name for p in sorted(work.glob("batch_*.npz"))]),
                    code_sha256=checksums(Path(__file__).parent, [Path(__file__).name, "zoo_difficulty.py"]))
        write_json(stage / "run.json", dict(spec=spec, files=checksums(stage, sorted(p.name for p in stage.iterdir()))))

    publish(out, save)
    print(f"Completed matched pilot with {len(sample)} unique development prompts and {len(configs)} configurations", flush=True)


if __name__ == "__main__":
    run(Path("runs/real/zoo_0d03c1b"))
