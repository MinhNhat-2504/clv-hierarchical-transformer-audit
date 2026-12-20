# Temporal revenue benchmark and pipeline audit

The [manuscript](paper.pdf) compares a hierarchical Transformer with historical spending, BG/NBD with Gamma–Gamma, RFM models and sequence models. The original pipeline audit and the rolling-origin benchmark are separate analyses.

## Setup

Use Python 3.11 and Git Bash on Windows. Run the commands below from `V4/`. Install the dependencies in the Python environment selected by `py -3.11`. The analysis can use CUDA when supported by the installed PyTorch build. The PDF exporter requires Microsoft Word on Windows.

```bash
mkdir -p logs
py -3.11 -m pip install numpy pandas scipy pyreadr scikit-learn torch optuna lightgbm xgboost lifetimes matplotlib python-docx lxml pywin32
```

## Prepare the public data

Follow the [download instructions](../README.md#public-inputs). To convert the extracted UK workbook from the repository root, install `openpyxl` and run

```bash
py -3.11 -m pip install openpyxl
py -3.11 - <<'PY'
from pathlib import Path
import pandas as pd

dest = Path('../Customer_Lifetime_Value_Prediction/data/raw/online_retail_II.csv')
dest.parent.mkdir(parents=True, exist_ok=True)
sheets = pd.read_excel('../online_retail_II.xlsx', sheet_name=None)
pd.concat(sheets.values(), ignore_index=True).to_csv(dest, index=False)
PY
```

Keep the workbook outside version control. Place the full CJ file at `../V2/transactions.rds`. The loader prefers a cached `../V2/journey_raw.csv` when present. Check that any cache corresponds to the same download.

```bash
py -3.11 data.py
```

This creates `cohorts/{UK,CJ}.csv` and aligned sequence tensors. The test sets contain 14,703 UK customer forecasts and 11,567 CJ household forecasts. To rebuild the paper from the included results, skip directly to the manuscript section after preparing the cohorts.

## Temporal benchmark

```bash
./retry.sh logs/run_UK2.log py -3.11 -W ignore run.py UK
./retry.sh logs/run_CJ.log py -3.11 -W ignore run.py CJ
py -3.11 -W ignore evaluate.py UK CJ
```

- `models.py` defines the estimators. `run.py` fits on origins k < 2 and scores 20 Optuna trials per tuned model at k = 2. It refits on k < 3 with five seeds. HT-orig retains its original training settings.
- Always launch `run.py` via `retry.sh`. The runner skips completed forecasts. Keep `preds/<site>/_parts/` and `preds/<site>/optuna.db` for recovery.
- Run `evaluate.py UK CJ` together because each call replaces the aggregate scoring files. It verifies customer and date keys and writes `metrics.csv`, `seeds.csv`, `groups.csv` and `tests.csv` in `results/`.

## Separate audit

The included `results/audit.csv` and `results/audit_rank.csv` document the original split, alternative splits and prediction dispersion. To regenerate them, request the original processed inputs. The original student code and report are excluded. Under `../Customer_Lifetime_Value_Prediction/data/` the audit expects `processed/clean_data.csv`, `processed/clv_dataset.csv` and `sequence/customer_sequences.pkl`. Only load a pickle from a trusted source.

```bash
py -3.11 audit.py
./retry.sh logs/audit_rank.log py -3.11 -W ignore audit_rank.py
```

## Manuscript

`paper.py` combines `official.docx` with the text and references in `text/`. The functions in `tables.py` use the two cohort CSVs for Table 1 and the aggregate results for Tables 2–5 and Figure 1. The commands below write `paper.docx` and `paper.pdf`.

```bash
py -3.11 paper.py
py -3.11 export_pdf.py
```
