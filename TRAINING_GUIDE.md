# Budget Mentors model training — simple guide

The original `datasetn.csv` is never modified. New files are created inside
`cleaned_data` and `training_results`.

## 1. Install Python 3.11

Your current Python is 3.14. The fastText Windows package is more reliable with
Python 3.11, so install Python 3.11 from [python.org](https://www.python.org/downloads/)
and enable **Add Python to PATH** during installation.

In VS Code, open this folder:

`D:\Projects\MessageModelsAPI\TraningSetup`

Then open **Terminal > New Terminal** and check that the Python launcher sees 3.11:

```powershell
py -0p
```

## 2. Create an isolated training environment

Run these commands one at a time:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements-training.txt
```

If PowerShell blocks activation, run this once in the same terminal and activate again:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

When the environment is active, the terminal line starts with `(.venv)`.

## 3. Clean and split the dataset

```powershell
python clean_dataset.py
```

The important generated files are:

- `cleaned_data\cleaned_dataset.csv` — cleaned, unique messages.
- `cleaned_data\train.csv` — data used to teach the linear model.
- `cleaned_data\validation.csv` — data used to choose settings and confidence.
- `cleaned_data\test.csv` — untouched data used for the final score.
- `cleaned_data\*.txt` — the same splits in fastText format.
- `cleaned_data\conflicting_labels.csv` — ambiguous rows removed from training.
- `cleaned_data\cleaning_summary.json` — counts and safety checks.

The three overlap values in `cleaning_summary.json` must all be `0`.

## 4. Run a quick comparison first

```powershell
python train_and_compare.py --search quick
```

Quick mode tries three TF-IDF configurations and three fastText configurations.
Training time depends on your computer. Leave the VS Code terminal open until it
prints `FINAL TEST COMPARISON`.

## 5. Read the result

Open:

`training_results\FINAL_COMPARISON.json`

The most useful numbers are:

- `macro_f1`: balanced quality across Ignore, Expense, and Income. Higher is better.
- `transaction_precision`: when the model says Expense/Income, how often it is correct.
- `transaction_recall`: how many real transactions the model finds.
- `safety_score`: the selection score used by this project. It gives extra importance
  to avoiding wrong automatic imports.

The file also says `recommended_family`, but keep both models until they are tested
inside the Flutter app.

Detailed settings are in `training_results\validation_comparison.csv`. Confusion
matrices show exactly which classes were confused.

## 6. Run the fuller search

After quick mode completes successfully:

```powershell
python train_and_compare.py --search full --output-dir training_results_full
```

Full mode tries eight configurations for each model family. Compare
`training_results_full\FINAL_COMPARISON.json` with the quick result.

## 7. Generated models

- `best_linear_tfidf.joblib` is the best desktop TF-IDF model. It is not yet a
  Flutter asset; its features/weights will need a small Dart or TFLite export step.
- `best_fasttext.bin` is the complete fastText model.
- `best_fasttext.ftz`, when created, is the smaller quantized fastText model intended
  for mobile deployment.

Do not add either model to Flutter until the final scores and model sizes have been
compared. The next step is to integrate only the selected model, reproduce the exact
cleaning logic in Dart, and keep the existing amount/date/merchant parser as a safety
check.

## Running again after changing labels

Edit only a copy of the source dataset or correct `datasetn.csv`, then run cleaning
and training again. Never manually combine the old clean files with new ones.

```powershell
python clean_dataset.py
python train_and_compare.py --search quick
```
