# Does a hierarchical Transformer outperform RFM and BG/NBD for customer revenue forecasting? An audit under temporal evaluation

Read the [paper](V4/paper.pdf) or [Word manuscript](V4/paper.docx). The [V4 directory](V4/README.md) contains the Python analysis, manuscript sources in `text/` and aggregate results in `results/`. The manuscript can be rebuilt from those results and locally prepared cohorts without fitting models. The folders `V4/cohorts/`, `V4/preds/` and `V4/logs/` are not in the repository. The commands in the V4 README create them.

## Public inputs

Create the following paths relative to the repository root.

- **UK** — Download [Online Retail II from UCI](https://archive.ics.uci.edu/dataset/502/online+retail+ii). Extract `online_retail_II.xlsx`, concatenate both worksheets in workbook order with a single header and save as `Customer_Lifetime_Value_Prediction/data/raw/online_retail_II.csv`. Preserve the column names and use ISO timestamps.
- **CJ** — Save the [full transactions file](https://raw.githubusercontent.com/bradleyboehmke/completejourney/master/data/transactions.rds) from [completejourney](https://bradleyboehmke.github.io/completejourney/reference/get_transactions.html) as `V2/transactions.rds`.

## Reproduction

Follow the [environment and audit instructions](V4/README.md). To rebuild the paper from the included results without fitting a model, run the following from the root in Git Bash.

```bash
cd V4
mkdir -p logs
py -3.11 data.py
py -3.11 paper.py
py -3.11 export_pdf.py
```

To repeat the temporal benchmark, run the following from the root.

```bash
cd V4
mkdir -p logs
py -3.11 data.py
./retry.sh logs/run_UK.log py -3.11 -W ignore run.py UK
./retry.sh logs/run_CJ.log py -3.11 -W ignore run.py CJ
py -3.11 -W ignore evaluate.py UK CJ
./retry.sh logs/expanded_UK.log py -3.11 -W ignore run.py UK HT --expanded
./retry.sh logs/expanded_CJ.log py -3.11 -W ignore run.py CJ HT --expanded
py -3.11 -W ignore sensitivity.py
```

These commands replace the benchmark files in `results/`. Table 5 also reads `results/review_checks.json`. Tables 4, 6 and 8 read `results/extra_checks.json`, which covers the robustness and ablation runs as well. Table 8 also reads `results/simple_checks.json` and `results/updates.json`. After retraining any model, repeat those runs, `review_checks.py`, `extra_checks.py`, `simple_checks.py` and `updates.py` as described in the V4 README before building the paper. Otherwise `paper.py` can stop or combine old and new results. The numbers in `text/` are fixed and do not follow the results.

The separate audit scripts, including `audit.py`, require processed files from the original pipeline, available only on request. The original prototype code and report are excluded from this repository. The public benchmark uses neither. The supplied audit results are sufficient for the paper build.
