"""Frozen text-only encoders. No manifest or outcomes enter this module."""
import hashlib
from importlib.metadata import version
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from .io import checksums, publish, read_json, read_prompts, table_hash, verify_checksums, write_json

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
REVISION = "c9745ed1d9f207416be6d2e6f8de32d1f16199bf"
SMOKE = "synthetic-hash"


def synthetic_batch(texts, limit):
    # An offline frozen token-hashing encoder solely for exercising the pipeline.
    matrix = np.zeros((len(texts), 64), dtype=np.float32)
    lengths = []
    for row, text in enumerate(texts):
        tokens = text.casefold().split()
        lengths.append(len(tokens))
        for token in tokens[:limit]:
            code = hashlib.sha256(token.encode()).digest()
            matrix[row, code[0] % 64] += 1 if code[1] % 2 else -1
    matrix /= np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-12)
    return matrix, lengths


def transformer_batcher(encoder, revision, limit, device, pooling):
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(encoder, revision=revision)
    model = AutoModel.from_pretrained(encoder, revision=revision).to(device).eval()
    model.requires_grad_(False)
    capacity = min(tokenizer.model_max_length, getattr(model.config, "max_position_embeddings", limit))
    if limit > capacity:
        raise ValueError(f"Requested token limit {limit} exceeds encoder capacity {capacity}")
    tokenizer.truncation_side = "right"

    @torch.inference_mode()
    def encode(texts):
        # Count before truncating, including special tokens. Only one forward pass per text.
        lengths = tokenizer(texts, truncation=False, padding=False, verbose=False, return_length=True)["length"]
        batch = tokenizer(texts, padding=True, truncation=True, max_length=limit, return_tensors="pt").to(device)
        hidden = model(**batch).last_hidden_state
        if pooling == "cls":
            pooled = hidden[:, 0]
        else:
            mask = batch.attention_mask.unsqueeze(-1)
            pooled = (hidden * mask).sum(1) / mask.sum(1).clamp_min(1)
        return F.normalize(pooled, dim=1).float().cpu().numpy(), lengths

    return encode


def encode(args):
    if args.embeddings_out and args.embeddings_out.suffix != ".parquet":
        raise ValueError("--embeddings-out must have a .parquet extension")
    rows = read_prompts(args.prompts)
    synthetic = args.encoder == SMOKE
    revision = "sha256-v1" if synthetic else args.revision
    if not synthetic and not re.fullmatch(r"[0-9a-fA-F]{40}", revision):
        raise ValueError("Pass an immutable 40-character encoder commit as --revision")
    if args.encoder not in (MODEL, SMOKE) and revision == REVISION:
        raise ValueError("Supply the matching revision for the chosen encoder")
    pooling = args.pooling or ("cls" if args.encoder == "BAAI/bge-m3" else "mean")
    pooling_name = {"cls": "CLS token", "mean": "attention-mask mean"}[pooling]
    spec = dict(format_version=1, encoder=args.encoder, revision=revision,
                max_tokens=args.max_tokens, truncation_side="right", l2_normalized=True,
                pooling="signed token counts" if synthetic else pooling_name,
                prompts_sha256=table_hash(rows), synthetic_encoder=synthetic)
    if args.cache.exists():
        matrix, metadata = load_cache(args.cache, rows)
        if metadata["spec"] != spec:
            raise ValueError("Existing embedding cache has different settings")
        print(f"Reused verified cache {args.cache}")
        if args.embeddings_out:
            export_embeddings(args.embeddings_out, rows.prompt_id, matrix)
        return
    if args.batch_size < 1 or args.max_tokens < 2:
        raise ValueError("Specify a positive batch size and at least two tokens")
    if synthetic:
        def batcher(texts):
            return synthetic_batch(texts, args.max_tokens)
    else:
        batcher = transformer_batcher(args.encoder, revision, args.max_tokens, args.device, pooling)
    # Keep similarly sized prompts together so each batch needs less padding.
    # The matrix is remapped to the original prompt ID order below.
    texts = sorted(rows.prompt_text.drop_duplicates(), key=len)
    offsets = {text: i for i, text in enumerate(texts)}
    batches, lengths = [], []
    started = time.perf_counter()
    for start in range(0, len(texts), args.batch_size):
        vectors, sizes = batcher(texts[start:start + args.batch_size])
        batches.append(vectors)
        lengths.extend(sizes)
        if len(batches) % 100 == 0:
            elapsed = time.perf_counter() - started
            print(f"Encoded {len(lengths):,}/{len(texts):,} distinct texts in {elapsed:.0f}s", flush=True)
    indices = rows.prompt_text.map(offsets).to_numpy()
    matrix = np.concatenate(batches)[indices]
    if matrix.ndim != 2 or not np.isfinite(matrix).all():
        raise ValueError("Nonfinite or malformed embeddings")
    cut = np.array(lengths)[indices] > args.max_tokens
    truncated = rows.assign(cut=cut).groupby("benchmark").cut.sum().astype(int).to_dict()

    runtime = dict(device="cpu" if synthetic else args.device, batch_size=args.batch_size,
                   batch_order="ascending character count",
                   encoding_seconds=round(time.perf_counter() - started, 3),
                   numpy=version("numpy"), torch=version("torch"))
    if not synthetic:
        runtime["transformers"] = version("transformers")

    def write(stage):
        np.save(stage / "embeddings.npy", matrix, allow_pickle=False)
        write_json(stage / "prompt_ids.json", rows.prompt_id.tolist())
        write_json(stage / "encoder.json", dict(spec=spec, runtime=runtime, shape=list(matrix.shape), unique_texts=len(texts),
                   truncated_by_benchmark=truncated, files=checksums(stage, ["embeddings.npy", "prompt_ids.json"])))

    publish(args.cache, write)
    if args.embeddings_out:
        export_embeddings(args.embeddings_out, rows.prompt_id, matrix)
    print(f"Encoded {len(texts)} distinct texts for {len(rows)} prompt IDs into {args.cache}")


def export_embeddings(path, ids, matrix):
    frame = pd.DataFrame(matrix, columns=[f"emb_{i}" for i in range(matrix.shape[1])])
    frame.insert(0, "prompt_id", ids.astype("string"))
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        with TemporaryDirectory(dir=path.parent) as temp:
            staged = Path(temp) / path.name
            frame.to_parquet(staged, index=False)
            try:
                os.link(staged, path)
            except FileExistsError:
                pass
            else:
                print(f"Exported {len(frame):,} embeddings to {path}")
                return
    if not pd.read_parquet(path).equals(frame):
        raise ValueError(f"Existing embedding export differs from the verified cache: {path}")
    print(f"Verified existing embedding export {path}")


def load_cache(path, prompts):
    metadata = read_json(path / "encoder.json")
    if metadata["spec"]["prompts_sha256"] != table_hash(prompts):
        raise ValueError("Prompt table does not match embedding cache")
    verify_checksums(path, metadata["files"])
    if read_json(path / "prompt_ids.json") != prompts.prompt_id.tolist():
        raise ValueError("Embedding row order does not match prompt IDs")
    matrix = np.load(path / "embeddings.npy", mmap_mode="r", allow_pickle=False)
    if list(matrix.shape) != metadata["shape"] or matrix.shape[0] != len(prompts):
        raise ValueError("Invalid cached matrix shape")
    return matrix, metadata
