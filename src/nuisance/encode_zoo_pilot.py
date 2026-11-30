"""Encode a fixed development-only sample of 50 HellaSwag prompts in each fold."""

from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from .encoding import transformer_batcher
from .io import read_prompts

def main():
    root = Path('runs/real/zoo_0d03c1b')
    work = root / 'bge_hellaswag_pilot'
    work.mkdir(exist_ok=True)
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    prompts = read_prompts(root / 'inputs/prompts_for_rep.parquet')
    folds = pd.read_csv(root / 'inputs/folds.csv', dtype={'prompt_id':str})
    group = prompts.loc[prompts.benchmark.eq('hellaswag')].merge(folds.loc[folds.split.eq('dev')], on='prompt_id', validate='one_to_one')
    rng = np.random.default_rng(260)
    sample = pd.concat([p.iloc[rng.choice(len(p), size=50, replace=False)] for _, p in group.groupby('fold')], ignore_index=True)
    assert sample.prompt_id.is_unique and sample.groupby('fold').size().eq(50).all()
    sample = sample.assign(chars=sample.prompt_text.str.len()).sort_values(['chars','prompt_id']).reset_index(drop=True)
    sample[['prompt_id','fold']].to_csv(work/'cohort.csv',index=False)
    revision='5617a9f61b028005a4858fdac845db406aefb181'
    b = transformer_batcher('BAAI/bge-m3',revision,512,'cpu','cls')
    for lo in range(0, len(sample), 12):
        end = min(lo+12, len(sample))
        chunk = sample.iloc[lo:end]
        path = work/f'batch_{lo:04}.npz'
        if path.exists():
            with np.load(path,allow_pickle=False) as a:
                assert a['ids'].tolist()==chunk.prompt_id.tolist()
            print(f'Reused {end}/{len(sample)}',flush=True)
            continue
        started=perf_counter()
        vectors,lengths=b(chunk.prompt_text.tolist())
        assert vectors.shape==(len(chunk),1024) and np.isfinite(vectors).all()
        temp=path.with_suffix('.partial.npz')
        np.savez(temp,ids=chunk.prompt_id.to_numpy(dtype=str),vectors=vectors,lengths=lengths)
        temp.replace(path)
        print(f'Encoded {end}/{len(sample)} in {perf_counter()-started:.1f}s (batch)',flush=True)


if __name__ == "__main__":
    main()
