# Two-laptop exhaustive training

Use a **private** Git repository because the source contains message/email data.
Git is for the shared source code and `datasetn.csv`; generated models and result
folders are intentionally excluded by `.gitignore`.

## Prepare both laptops

On each laptop, pull the same Git commit and open the project in VS Code. Then run:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements-training.txt
python clean_dataset.py
```

The cleaner uses the same seed and produces identical splits on both laptops.

## Laptop 1 — 8 GB RAM

```powershell
python exhaustive_model_search.py --worker 1 --worker-weights 1,2
```

Its output is `exhaustive_results_worker1`.

## Laptop 2 — 16 GB RAM

```powershell
python exhaustive_model_search.py --worker 2 --worker-weights 1,2
```

Its output is `exhaustive_results_worker2`.

The assignment is based on estimated training work, not only candidate count. The
16 GB laptop receives approximately twice the work. Both scripts train one model at
a time and checkpoint after every candidate. Re-run the same command to resume.

## Bring the results together

After both show `WORKER SHARD FINISHED`, copy the complete
`exhaustive_results_worker2` folder to laptop 1 using a local-network transfer, USB
drive, or another private file-transfer method. Do not commit model outputs to Git.

Laptop 1 must now contain both folders beside the scripts. Activate `.venv`, then run:

```powershell
python merge_exhaustive_results.py --shards exhaustive_results_worker1 exhaustive_results_worker2
```

The merge refuses to continue unless all 932 unique candidates are present. It then:

1. Creates `exhaustive_results_merged\ALL_MODEL_COMPARISON.csv`.
2. Copies the globally best linear and fastText models.
3. Tunes separate Expense and Income thresholds.
4. Evaluates the untouched test set once.
5. Creates `exhaustive_results_merged\FINAL_EXHAUSTIVE_COMPARISON.json`.

Send `FINAL_EXHAUSTIVE_COMPARISON.json` after the merge finishes.
