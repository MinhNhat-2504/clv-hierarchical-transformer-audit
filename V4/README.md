# Temporal revenue benchmark and pipeline audit

The [manuscript](paper.pdf) compares a hierarchical Transformer with historical spending, BG/NBD with Gamma–Gamma, RFM models and sequence models. The original pipeline audit and the rolling-origin benchmark are separate analyses.

## Setup

Use Python 3.11 and Git Bash on Windows. Run the commands below from `V4/`. Install the pinned dependencies in the Python environment selected by `py -3.11`. A different Optuna version can propose other trials and select other configurations. The extra package index supplies the CUDA 12.1 build of PyTorch used for the paper. The PDF exporter requires Microsoft Word on Windows.

```bash
mkdir -p logs
py -3.11 -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu121
```

The repository contains the code, the text and the aggregate results. The folders `cohorts/`, `preds/` and `logs/` are not included. `data.py` creates `cohorts/`, the training and forecasting commands create `preds/`, and the command above creates `logs/`.

## Prepare the public data

Follow the [download instructions](../README.md#public-inputs). Put the extracted UK workbook in the repository root and run the following, still from `V4/`.

```bash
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
./retry.sh logs/run_UK.log py -3.11 -W ignore run.py UK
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
py -3.11 -W ignore robustness.py score-plus
```

Call the scoring commands directly. They stop when a result file already exists, and `retry.sh` would repeat that error 30 times.

`preds/rfmplus/<site>/features.csv` stores every customer-origin summary computed strictly before the forecast date. The 12 inputs are window recency, purchase days and spend, full-history tenure, purchase days and spend, window age, sample coefficient of variation of purchase-day gaps (zero with fewer than two gaps), value and lines per invoice, distinct products and `trend`, defined as spend in the second half of the window / (spend in the whole window + 1). The additional diagnostic column `gap_mean` equals `(age - r) / (freq - 1)` for repeat buyers and `age` otherwise. Its identity is checked before training. It adds no independent field to the 12 inputs.

RF+, LightGBM+ and XGBoost+ use raw features. RFM-NN+ and HT+ use signed log1p and scaling fitted only on the training rows. HT+ retains the primary sequence tensors. All five models use the primary search spaces, 20 trials and five refits. Each retailer has an independent SQLite study store and per-seed checkpoints. The four files in `results/` are

- `rfmplus_metrics.csv` and `rfmplus_seeds.csv` for ensemble and individual scores.
- `rfmplus_trials.csv` for completed validation trials and selected configurations.
- `rfmplus_tests.csv` for HT minus each enriched model, with Holm adjustment over five MAE tests per retailer. The last columns give the enriched model minus its own original version and a customer bootstrap interval for MAE.

### 2. Full-history BG/NBD with Gamma–Gamma

```bash
py -3.11 -W ignore robustness.py bgfull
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

### 4. Paired checks on frozen forecasts

After the primary, expanded, enriched and full-history runs, use `py -3.11 -B review_checks.py`. This CPU-only script creates `results/review_checks.json` or verifies an existing file. It compares HT+ with RFM-NN+ using the same customers and dates, reports sales ratios by forecast origin and counts the invoice lines retained after truncation. It also repeats the 38 sign-flip tests of the primary, expanded-search and robustness analyses with 500,000 draws in batches, preserving the Holm families. The paper reports these p-values. The 5,000-draw values in the `*_tests.csv` files lead to the same conclusions at the 5% level, except for HT against History on UK (.046 becomes .060).

### 5. Attention ablation

Run the following from V4 in a working copy with the enriched input files, HT+ trials, per-seed checkpoints and forecasts in `preds/rfmplus/<site>/`. No original model is retrained. Scoring requires new destinations for the five `noattn_*.csv` files. For a replication, use a separate output copy as described above.

```bash
py -3.11 -B noattn.py check
./retry.sh logs/noattn_train.log py -3.11 -B -W ignore noattn.py train UK CJ
py -3.11 -B score_noattn.py
```

Both controls use the HT+ observation tensors, all 12 standardized summaries, positional and temporal fields, gate, ZILN head, optimizer, batch size and refit seeds. Each attention sublayer is replaced by a gated projection applied independently to each token. Split the original three input projections into a, b and v. Apply the original output projection to dropout(v + SiLU(a) times b), with elementwise multiplication. The residual, normalization and feed-forward layers are unchanged. Only the masked means aggregate lines and invoices. The dropout rate is retained in the matched run, but the dropout masks act on token features in place of attention weights.

- **Matched** (`HT-pool`) reads the exact selected HT+ settings from the per-site trial CSV. Building the same model before replacing its blocks preserves initialization and parameter count. Head count is only used during initialization.
- **Retuned** (`HT-pool-tuned`) searches the same active fields with an independent 20-trial TPE study at each retailer. It omits head count. The two controls have separate forecast files and per-seed checkpoints under `preds/noattn/<site>/`. The test periods also informed the choice to run this ablation, so it is exploratory.

`results/noattn_metrics.csv` contains configurations, trainable counts, pooled scores and seed dispersion. The other four files record validation trials, seed scores, per-origin scores, and paired tests. In `noattn_tests.csv`, differences are HT+ minus the indicated control. MAE uses a 5,000-draw customer bootstrap and 5,000 sign flips, with Holm adjustment across the two controls per site. Columns `p_500k` and `p_holm_500k` repeat the sign flips with 500,000 draws. Gini intervals use 1,000 bootstrap draws and are descriptive. Multiply Gini scores and differences by 100 for the units used in the paper. These files hold the first version with five seeds. Table 7 reports the version with 20 seeds. The `check` command tests parameter and initialization matching, token independence before pooling, padding invariance and finite gradients.

The seed file includes `MAE_without_seed`, the MAE of the remaining four forecasts averaged after omitting the indicated seed. Subtract the corresponding control value from HT+ for each omitted seed. The comparisons in these files use the full five-seed ensemble.

### 6. Attention ablation with 20 seeds

Run the following after the first version of the ablation. The `check` command compares the initial weights and refits HT+ with seed 17. When the MAE of this refit is within 1% of the saved one, `train` reuses the saved forecasts of HT+ and of both controls for the five original seeds and fits the other 65 models per retailer. Otherwise it fits all 80.

```bash
py -3.11 -B ablation20.py check
./retry.sh logs/ablation20.log py -3.11 -B -W ignore ablation20.py train UK CJ
py -3.11 -B ablation20.py score
```

Each retailer has four configurations. The versions with and without attention are fitted at the settings selected for HT+ (`HT+_own`, `control_own`) and at the settings selected for the retuned control (`HT+_ctrl`, `control_ctrl`). The seeds are 17, 42, 91, 123, 2026 and 1001 to 1015. `ablation20_metrics.csv` and `ablation20_seeds.csv` hold the scores of the averaged forecasts and of each seed. `ablation20_contrasts.csv` holds three contrasts per retailer, always with attention minus without. Contrast A uses the settings selected for HT+, B uses those selected for the control, and C compares each version at its own settings. The intervals resample customers and seeds together, 5,000 times for MAE and 1,000 times for Gini. Each draw takes the same seeds for both versions. These files supply Table 7.

### 7. Longer invoice sequences

```bash
./retry.sh logs/longhist.log py -3.11 -B -W ignore longhist.py train UK CJ
py -3.11 -B longhist.py score
```

HT+ is refitted at its selected settings with up to 16 invoices of 64 lines on UK and 48 invoices of 32 lines on CJ. Training does not start when less than 4 GB of GPU memory is free. The script first writes the longer tensors to `cohorts/<site>_long.npz`. `longhist_metrics.csv`, `longhist_seeds.csv` and `longhist_contrasts.csv` compare the result with HT+ and RFM-NN+. In the contrasts, each draw takes seeds separately for the two models. The columns `fixed_low` and `fixed_high` hold the MAE interval with the averaged forecasts held fixed, as in Table 6. The metrics file also holds the share of invoice lines read and the share of test histories that stay truncated. In the `ablation20_*` and `longhist_*` files, Gini values are fractions, as in the other CSV files, while `period_error`, `top_tenth`, `lines_read` and `histories_cut` are percentages. In `results/extra_checks.json`, Gini is also a percentage.

### 8. Changes, equal-sales scores and period errors

```bash
py -3.11 -B extra_checks.py
```

This CPU-only script takes about two minutes. It needs all saved forecasts of the primary, expanded, enriched, full-history and five-seed ablation runs. It writes `results/extra_checks.json` and `results/selected_settings.json` and stops when one of them exists. The second file lists the settings that each 20-trial search selected and their validation MAE. Dropout has no effect in RFM-NN, RFM-NN+ and LSTM, which have no dropout layer. The first file supplies the columns `Period sales error` and `MAE at equal sales` of Table 4, both change columns and `MAE at equal sales` of Table 6, and the intervals in Sections 4.3, 4.4 and 4.5 that no earlier file holds. Its blocks are

- `models` with the scores of 19 forecasts.
- `contrasts` with paired differences over the five test dates, as plain MAE, as MAE at equal sales and as normalized Gini. An interval that an earlier result file already holds is copied. The fields `mae_source` and `gini_source` name that file.
- `views` with the same MAE differences on fewer test dates or with the training seeds resampled together with the customers.
- `corrected` with HT+ after dividing by its own sales ratio in the last closed window, `rmse` with RMSE differences, and `coverage`, `outcome` and `origin_differences`. The block `coverage` also holds the share of sales in the test windows that came from customers outside the cohorts.

Move both files away and run the script again whenever the forecasts change, because Tables 4, 6 and 8 combine it with the other result files.

### 9. Stronger simple benchmarks

```bash
py -3.11 -B -W ignore simple_checks.py train UK CJ
py -3.11 -B simple_checks.py score
```

The first command takes about a minute on the CPU and the second a few minutes. The first reads the summaries of step 1, the second the same saved forecasts as step 8. Neither overwrites a file. `results/simple_checks.json` holds for each dataset

- `constant` and `Scaled History`: History times one constant, chosen in steps of 0.01 for the lowest MAE over the development origins.
- `LightGBM-2S` and `LightGBM-TW`, with and without the 12 summaries (+): LightGBM with the two-stage and the Tweedie loss. Inputs, search space, trials and refit seeds are those of LightGBM and LightGBM+. The Tweedie search also covers the variance power. Trials and forecasts are in `preds/losses/<site>/`.
- `same_season` (UK only): the outcome sales of the cohort formed 364 days earlier, divided by realized sales, with the error for other lags and window lengths. CJ covers one year.
- `contrasts` in the format of step 8.

### 10. Updating the models at each test date

```bash
py -3.11 -B -W ignore updates.py check
./retry.sh logs/updates.log py -3.11 -B -W ignore updates.py train UK CJ
py -3.11 -B updates.py score
```

The primary evaluation freezes the learned models after the development origins, while BG/NBD+GG is estimated again at every origin. With the settings of steps 8 and 9, this step trains each learned model except HT-seq, HT-orig and HT-ext again at origins 4, 4.5 and 5 on all earlier origins whose outcome windows have closed. Settings and seeds stay the same, and origins 3 and 3.5 keep the stored forecasts. `check` repeats one stored fit per network. Each fit has a checkpoint in `preds/updates/<site>/_parts/`. `results/updates.json` holds the scores (`models`) and the paired differences (`contrasts`) over all five origins and over the three origins with new fits, and the differences for customers with six or more invoices in the window (`long_histories`).

## Manuscript

`paper.py` combines the Journal of Logistics, Informatics and Service Science template (`jliss_template.docx`) with the text and references in `text/`. The functions in `tables.py` draw the study design (Figure 1), use the two cohort CSVs for Table 1 and for the R² of the zero forecast in Table 4, list the models in Table 2 and read the aggregate results for Tables 3–8 and Figure 2. The commands below write `paper.docx` and `paper.pdf` and the anonymized files `paper_blind.docx` and `paper_blind.pdf` in `submission/`.

```bash
py -3.11 paper.py
py -3.11 paper.py --blind
py -3.11 export_pdf.py paper.docx submission/paper_blind.docx
```
