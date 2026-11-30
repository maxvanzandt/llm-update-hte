"""File contracts, snapshot publication, and reproducibility helpers."""
import csv
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

PROMPTS = ["prompt_id", "prompt_text", "benchmark"]
MANIFEST = ["prompt_id", "split", "fold", "assignment_scheme", "seed", "A", "Y", "e"]
FOLDS = ["prompt_id", "split", "fold"]
MASKED = ["prompt_id", "fold", "setting", "seed", "T", "Y", "pi"]
GROUP = ["assignment_scheme", "seed"]
KEY = ["prompt_id", *GROUP]
PREDICTION = [*KEY, "fold", "method", "mu_v1", "mu_v2"]


def read_table(path, columns):
    # Select the contracted fields, including when the provider has extra metadata.
    if Path(path).name == "prompts_full.parquet":
        raise ValueError("The evaluator's paired-outcome file is outside the model pipeline")
    if Path(path).suffix == ".parquet":
        from pyarrow.parquet import read_schema

        header = read_schema(path).names
        require_columns(path, header, columns)
        return pd.read_parquet(path, columns=columns).astype("string").fillna("")
    with open(path, encoding="utf-8-sig", newline="") as stream:
        header = next(csv.reader(stream), [])
    require_columns(path, header, columns)
    return pd.read_csv(path, usecols=columns, dtype=str, keep_default_na=False)[columns]


def require_columns(path, header, columns):
    if {"y_v1", "y_v2"}.issubset(header):
        raise ValueError("The evaluator's paired-outcome file is outside the model pipeline")
    if any(header.count(name) != 1 for name in columns):
        raise ValueError(f"{path} must contain each of {columns} exactly once")


def nonempty(frame, columns):
    if frame.empty or any(frame[col].str.strip().eq("").any() for col in columns):
        raise ValueError(f"Empty table or missing values in {columns}")


def unique(frame, columns):
    if frame.duplicated(columns).any():
        raise ValueError(f"Duplicate key {columns}")


def read_prompts(path):
    if Path(path).suffix == ".parquet":
        rows = read_table(path, ["prompt_id", "prompt", "benchmark"]).rename(columns={"prompt": "prompt_text"})
    else:
        rows = read_table(path, PROMPTS)
    nonempty(rows, PROMPTS)
    unique(rows, ["prompt_id"])
    return rows.sort_values("prompt_id").reset_index(drop=True)


def read_development(path, prompts, dev_label, heldout_label, outcome):
    return development_rows(read_table(path, MANIFEST), prompts, dev_label, heldout_label, outcome)


def read_handoff(path, folds_path, prompts, dev_label, heldout_label, outcome):
    """Join Max's masked table to its authoritative fold map."""
    folds = read_table(folds_path, FOLDS)
    nonempty(folds, FOLDS)
    unique(folds, ["prompt_id"])
    if not folds.prompt_id.isin(prompts.prompt_id).all():
        raise ValueError("Fold map contains IDs absent from prompt table")
    if dev_label == heldout_label or not folds.split.isin([dev_label, heldout_label]).all():
        raise ValueError("Unexpected split label in fold map")
    dev_folds = folds.loc[folds.split.eq(dev_label)]
    test_folds = folds.loc[folds.split.eq(heldout_label)]
    if not dev_folds.fold.str.fullmatch(r"0|[1-9][0-9]*").all() or not test_folds.fold.eq("-1").all():
        raise ValueError("Handoff development folds must be nonnegative integers and test must use -1")

    masked = read_table(path, MASKED).rename(columns={"setting": "assignment_scheme", "T": "A", "pi": "e"})
    nonempty(masked, [*KEY, "fold"])
    unique(masked, KEY)
    if not masked.seed.str.fullmatch(r"0|-?[1-9][0-9]*").all():
        raise ValueError("Handoff seed must be an integer")
    rows = masked.merge(folds, on="prompt_id", how="left", suffixes=("", "_fixed"), validate="many_to_one")
    if rows.split.isna().any() or not rows.fold.eq(rows.fold_fixed).all():
        raise ValueError("Masked table disagrees with the authoritative prompt IDs or fold assignments")
    dev = development_rows(rows[MANIFEST], prompts, dev_label, heldout_label, outcome)
    for config, group in dev.groupby(GROUP):
        if len(group) != len(dev_folds):
            raise ValueError(f"Masked table is missing development rows for {config}")
    test = test_folds[["prompt_id", "fold"]].merge(dev[GROUP].drop_duplicates(), how="cross")
    test = test.sort_values([*GROUP, "prompt_id"]).reset_index(drop=True)
    return dev, test


def development_rows(rows, prompts, dev_label, heldout_label, outcome):
    nonempty(rows, [*KEY, "split"])
    unique(rows, KEY)
    if not rows.prompt_id.isin(prompts.prompt_id).all():
        raise ValueError("Manifest contains IDs absent from prompt table")
    if dev_label == heldout_label or not rows.split.isin([dev_label, heldout_label]).all():
        raise ValueError("Unexpected split label (configure --dev-label and --heldout-label)")
    dev = rows.loc[rows.split.eq(dev_label)].copy()
    nonempty(dev, ["fold", "A", "Y", "e"])
    if len(dev[GROUP].drop_duplicates()) != len(rows[GROUP].drop_duplicates()):
        raise ValueError("Assignment configuration has no development rows")
    for col in ["A", "Y", "e"]:
        dev[col] = pd.to_numeric(dev[col], errors="raise").astype("float64")
    if not dev.A.isin([0, 1]).all():
        raise ValueError("Development A must equal 0 or 1")
    dev["A"] = dev.A.astype(int)
    if not dev.Y.between(0, 1).all() or (outcome == "binary" and not dev.Y.isin([0, 1]).all()):
        raise ValueError(f"Invalid {outcome} development score")
    if not dev.e.between(0, 1, inclusive="neither").all():
        raise ValueError("Every development propensity must satisfy 0 < e < 1")
    for config, group in dev.groupby(GROUP):
        counts = pd.crosstab(group.fold, group.A).reindex(columns=[0, 1], fill_value=0)
        if (counts.sum(axis=0) - counts <= 0).any().any():
            raise ValueError(f"Missing treatment arm in nuisance training portion for {config}")
    return dev.sort_values([*GROUP, "fold", "prompt_id"]).reset_index(drop=True)


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def table_hash(rows):
    digest = hashlib.sha256()
    for row in rows.itertuples(index=False, name=None):
        digest.update(json.dumps(row, ensure_ascii=False).encode() + b"\n")
    return digest.hexdigest()


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf8")


def publish(path, writer):
    """Publish one complete immutable directory. A failed fit leaves no partial export."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent, prefix=".stage-") as tmp:
        stage = Path(tmp) / "snapshot"
        stage.mkdir()
        writer(stage)
        os.rename(stage, path)


def read_json(path):
    return json.loads(path.read_text(encoding="utf8"))


def checksums(path, names):
    return {name: sha256(path / name) for name in names}


def verify_checksums(path, expected):
    if checksums(path, expected) != expected:
        raise ValueError(f"File checksum mismatch in {path}")
