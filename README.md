# llm-update-hte
Heterogeneous effects of LLM version updates (Claude v1 -> v2) on RouterBench, comparing frozen vs. CATE-trained text representations

## Reproducibility

```bash
conda env create -f environment.yml
conda activate stat260proj
python src/audit.py
```

pip/venv users can use `pip install -r requirements.txt` (Python 3.11) instead.

- All randomness uses seed 260.
- Data files other than `data/prompts_for_rep.parquet` and `data/folds.csv` are not in git; `python src/audit.py` regenerates them from RouterBench.
- GPU note: environment.yml installs CPU torch. For GPU training, install the CUDA build of the same torch version from pytorch.org.
