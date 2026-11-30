"""Generate a small, offline, factual-only contract fixture for integration tests."""
import argparse
import csv
from pathlib import Path

import numpy as np
import pandas as pd


def generate(folder, handoff=False):
    folder.mkdir(parents=True, exist_ok=True)
    topics = ["algebra", "reading", "logic"]
    prompts = []
    for i in range(84):
        topic = topics[i % 3]
        text = f"Synthetic {topic} question {i}: explain the answer"
        if i % 9 == 0:
            text += " in exactly two sentences with an example"
        if i == 83:
            text = prompts[2][1]  # Two distinct IDs can share text.
        prompts.append((f"SYN-{i:03d}", text, topic))
    with (folder / "prompts.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["prompt_id", "prompt_text", "benchmark"])
        writer.writerows(prompts)
    with (folder / "manifest.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["prompt_id", "split", "fold", "assignment_scheme", "seed", "A", "Y", "e"])
        for scheme in ["benchmark_dependent", "uniform"]:
            for seed in (11, 29):
                rng = np.random.default_rng(seed)
                for i, (pid, _, topic) in enumerate(prompts):
                    if i >= 72:
                        writer.writerow([pid, "test", "", scheme, seed, "", "", ""])
                        continue
                    topic_index = topics.index(topic)
                    e = [0.25, 0.5, 0.75][topic_index] if scheme == "benchmark_dependent" else 0.5
                    a = int(rng.random() < e)
                    probability = [0.55, 0.70, 0.35][topic_index] + a * [-0.2, 0.1, 0.15][topic_index]
                    y = int(rng.random() < probability)
                    writer.writerow([pid, "dev", (i // 3) % 3, scheme, seed, a, y, e])
    if handoff:
        prompt_table = pd.read_csv(folder / "prompts.csv").rename(columns={"prompt_text": "prompt"})
        # Add an embedding-only row, mirroring the nonbinary benchmarks in the real handoff.
        extra = pd.DataFrame([{"prompt_id": "SYN-extra", "prompt": "Synthetic embedding only", "benchmark": "extra"}])
        table = pd.concat([prompt_table.assign(kept=True), extra.assign(kept=False)], ignore_index=True)
        table.to_parquet(folder / "prompts_for_rep.parquet", index=False)
        manifest = pd.read_csv(folder / "manifest.csv")
        manifest["fold"] = manifest.fold.fillna(-1).astype(int)
        manifest[["prompt_id", "split", "fold"]].drop_duplicates().to_csv(folder / "folds.csv", index=False)
        masked = manifest.loc[manifest.split.eq("dev")].rename(columns={"assignment_scheme": "setting", "A": "T", "e": "pi"})
        masked[["prompt_id", "fold", "setting", "seed", "T", "Y", "pi"]].to_parquet(folder / "masked.parquet", index=False)


def generate_routerbench(folder):
    """Exercise the production audit without real RouterBench prompts or scores."""
    rng = np.random.default_rng(260)
    rows = []
    for benchmark, p0, p1 in [("algebra", 0.7, 0.4), ("logic", 0.5, 0.5), ("reading", 0.4, 0.7)]:
        for i in range(80):
            text = f"Synthetic {benchmark} prompt {i // 2 if i < 4 else i}"
            rows.append([f"SYN-{benchmark}-{i:03d}", text, benchmark,
                         int(rng.random() < p0), int(rng.random() < p1)])
    for i in range(10):
        rows.append([f"SYN-fractional-{i:03d}", f"Synthetic fractional exercise {i}", "fractional", 0.5, 1])
    folder.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=["sample_id", "prompt", "eval_name", "claude-v1", "claude-v2"]
                 ).to_parquet(folder / "synthetic_routerbench.parquet", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--handoff", action="store_true")
    mode.add_argument("--routerbench", action="store_true")
    args = parser.parse_args()
    if args.routerbench:
        generate_routerbench(args.folder)
    else:
        generate(args.folder, args.handoff)
