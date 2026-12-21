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

## HT sensitivity analysis

Run the following after the primary benchmark. The expanded search uses separate studies, configurations and seed checkpoints in `preds/expanded/{UK,CJ}/`. The default benchmark commands still use the original search space.

```bash
./retry.sh logs/expanded_UK.log py -3.11 -W ignore run.py UK HT --expanded
./retry.sh logs/expanded_CJ.log py -3.11 -W ignore run.py CJ HT --expanded
py -3.11 -W ignore sensitivity.py
```

Each separate 20-trial search adds width 128 and 60 epochs to the original choices. The first trial tests both new limits together within the budget. Other hyperparameters follow the original sampling rules. Validation MAE selects the configuration before refitting with the same five seeds. This post hoc check reuses the original test periods.

`sensitivity.py` checks trial counts, selected configurations, forecast keys and checkpoint averages. It writes four aggregate files under `results/` with the prefix `sensitivity_`. The trials file includes both searches, with one selected row per model and retailer. The remaining files contain HT-ext metrics, seed scores and paired comparisons against HT, RFM-NN and LSTM. These three MAE tests form a separate Holm family within each retailer. The original result files remain unchanged.

## Separate audit

The included `results/audit.csv` and `results/audit_rank.csv` document the original split, alternative splits and prediction dispersion. To regenerate them, request the original processed inputs. The original prototype code and report are excluded. Under `../Customer_Lifetime_Value_Prediction/data/` the audit expects `processed/clean_data.csv`, `processed/clv_dataset.csv` and `sequence/customer_sequences.pkl`. Only load a pickle from a trusted source.

```bash
py -3.11 audit.py
./retry.sh logs/audit_rank.log py -3.11 -W ignore audit_rank.py
```

## JLISS robustness checks

Use the primary cohorts and saved forecasts. For a fresh replication, run these commands in order after the primary benchmark and audit. The scoring commands refuse to replace existing aggregate files. Use a separate working copy with empty destinations when reproducing published results. The original forecast CSVs are read only to match customer and date keys and compute paired errors.

### 1. Enriched summaries

```bash
./retry.sh logs/rfmplus_UK.log py -3.11 -W ignore robustness.py rfmplus UK
./retry.sh logs/rfmplus_CJ.log py -3.11 -W ignore robustness.py rfmplus CJ
./retry.sh logs/score_plus.log py -3.11 -W ignore robustness.py score-plus
```

`preds/rfmplus/<site>/features.csv` stores every customer-origin summary computed strictly before the forecast date. The 12 inputs are window recency, purchase days and spend, full-history tenure, purchase days and spend, window age, sample coefficient of variation of purchase-day gaps (zero with fewer than two gaps), value and lines per invoice, distinct products and second-half spend divided by window spend plus one. The additional diagnostic column `gap_mean` equals `(age - r) / (freq - 1)` for repeat buyers and `age` otherwise. Its identity is checked before training. It adds no independent field to the 12 inputs.

RF+, LightGBM+ and XGBoost+ use raw features. RFM-NN+ and HT+ use signed log1p and scaling fitted only on the training rows. HT+ retains the primary sequence tensors. All five models use the primary search spaces, 20 trials and five refits. Each retailer has an independent SQLite study store and per-seed checkpoints. The four files in `results/` are

- `rfmplus_metrics.csv` and `rfmplus_seeds.csv` for ensemble and individual scores.
- `rfmplus_trials.csv` for completed validation trials and selected configurations.
- `rfmplus_tests.csv` for HT minus each enhanced model, with Holm adjustment over five MAE tests per retailer. The last columns give the enhanced model minus its own original version and a customer bootstrap interval for MAE.

### 2. Full-history BG/NBD with Gamma–Gamma

```bash
./retry.sh logs/bgfull.log py -3.11 -W ignore robustness.py bgfull
```

At each test date the fit uses all available earlier purchases by the original cohort only. The ledger starts in December 2009 for UK and January 2017 for CJ. Forecasts go to `preds/bgfull/<site>/`. The files `results/bgfull_metrics.csv` and `results/bgfull_tests.csv` report performance and the paired contrasts HT minus BG/NBD-full and BG/NBD-full minus windowed BG/NBD+GG. Both MAE tests share a Holm adjustment per retailer. Both experiments use 5,000 customer bootstrap samples for MAE, 5,000 sign flips and 1,000 customer bootstrap samples for normalized Gini.

### 3. Prototype restarts

Use the original processed inputs described above. Run the two disjoint shards sequentially or concurrently with at most two GPU processes. Wait until both finish before combining.

```bash
./retry.sh logs/restarts_0.log py -3.11 -W ignore audit_restarts.py 0
./retry.sh logs/restarts_1.log py -3.11 -W ignore audit_restarts.py 1
py -3.11 audit_restarts.py combine
```

Each fit writes one checkpoint in `logs/audit_restarts/`. The combined `results/audit_restarts.csv` contains five splits × four variants × five training seeds (42, 7, 13, 101, 2024). Collapse means a prediction coefficient of variation below 0.01. The combine command also summarizes an existing file without training. It checks seed 42 against the original audit, pairs noncollapsed forecasts by split and seed, and reports exploratory signed-rank tests and split bootstrap intervals when estimable.

## Manuscript

`paper.py` combines the Journal of Logistics, Informatics and Service Science template (`jliss_template.docx`) with the text and references in `text/`. The functions in `tables.py` draw the study design (Figure 1), use the two cohort CSVs for Table 1 and read the aggregate results for Tables 2–6 and Figure 2. The commands below write `paper.docx`, `paper.pdf` and the anonymized Word file in `submission/`. Export that copy separately in Word as `paper_blind.pdf`.

```bash
py -3.11 paper.py
py -3.11 export_pdf.py
py -3.11 paper.py --blind
```
