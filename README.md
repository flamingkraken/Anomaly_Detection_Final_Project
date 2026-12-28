# Anomaly Detection in Music Streaming Behaviour (KKBox)

Final project: Statistical Monitoring & Anomaly Detection.

**Research question:** can we find KKBox subscribers whose listening and payment behaviour is unusual, without any label
that says who is unusual? Which detector should we trust, and what kinds of unusual users are there? Churn is only a
secondary check at the end.

Data: [WSDM — KKBox's Churn Prediction Challenge](https://www.kaggle.com/c/kkbox-churn-prediction-challenge), v2 files.

## Project layout
The submitted ZIP holds the report (`report.pdf`), the two executed notebooks with the stored robustness results, `src/`,
the data scripts, the scripts of the later checks, the rules that were fixed before the final run (`PLAN.md`) and the setup
files. Everything else below belongs to the full project folder and is not in the ZIP.

```
notebooks/anomaly_detection.ipynb   main notebook (all tasks, in report order)
src/features.py                     DuckDB feature engineering: one row per user
src/eda.py                          EDA summary tables (aggregates only)
src/preprocess.py                   imputation, log1p, RobustScaler, one-hot, feature groups, train/val/test split
src/detectors.py                    robust z-score, kNN distance, LOF, DBSCAN, Isolation Forest, GMM, One-Class SVM,
                                    PCA (SPE + T²): one fit/score interface
src/labelfree.py                    choosing and judging detectors without labels (stability rule, removal test, ranking)
src/analysis.py                     planted anomalies, agreement, kinds of anomaly, bootstrap, run times
src/robustness.py                   the decision with one choice changed at a time (from the robustness runs)
src/export.py                       writes the result tables of a run as JSON for the report
src/deep.py                         PyTorch autoencoder and Deep SVDD
src/evaluation.py                   shared metrics and plots (ROC/PR, precision@k, confusion matrix, silhouette)
notebooks/robustness.ipynb          the decision repeated with other choices, and the users PCA flags among the
                                    well-observed ones and why; read from notebooks/robustness/*.json
kaggle/robustness/                  Kaggle kernel of those robustness runs
kaggle/lof_check/                   Kaggle kernel of the check of larger k for LOF
kaggle/unsupervised/                Kaggle kernel that runs the notebook on the real data (data never leaves Kaggle)
tests/                              pytest suite on synthetic data (`pytest`, `pytest -m slow` runs the notebook)
scripts/download_data.py            downloads + extracts the v2 files from Kaggle into data/raw/
scripts/make_sample_data.py         small SYNTHETIC dataset with the same columns, for testing only
data/                               not included (too large): raw/, processed/, sample/
figures/                            saved plots for the report
report/                             final report: `report.pdf`, its Typst source, and the scripts that build it
```

## Setup
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt      # = pip install -e ".[methods,data,report,dev]"
```

## Getting the data
The data is **not** included (the files are several GB, and the competition rules forbid sharing it).

**Main route: run on Kaggle (nothing is downloaded).** The real-data results come from Kaggle kernels in `kaggle/`,
which attach the competition data (`competition_sources`), fetch a fixed version of this code and execute the
notebook there. Only aggregate tables, figures and the executed notebook are written as outputs.

1. On Kaggle, open the [competition rules](https://www.kaggle.com/c/kkbox-churn-prediction-challenge/rules) and accept them.
2. Kaggle → Settings → API → create a token (`KAGGLE_API_TOKEN` environment variable or `kaggle.json`; keep it private).
3. `kaggle kernels push -p kaggle/unsupervised` (change the `id` in `kernel-metadata.json` to your user name first), wait
   for it to finish (two to three hours on a Kaggle CPU), then download its output. The kernel executes the **whole**
   notebook and writes the executed notebook, the figures and `numbers.json` (every result table, full precision).
   `kaggle/part1`–`part4` belong to earlier versions of the notebook, whose settings were tuned on churn.

Reproducibility: fixed seeds everywhere. The two neural networks run single-threaded in float64 and are averaged over
three seeds, but can still differ slightly between processors.

**Local route (optional, needs ~35 GB of disk).** `python scripts/download_data.py` downloads and extracts
`train_v2.csv`, `user_logs_v2.csv`, `transactions_v2.csv`, `transactions.csv` (the transaction history to 2017-02-28,
needed for the leak-free feature window) and `members_v3.csv` into `data/raw/`.

**Data-use terms.** The competition rules (Section 7) allow use for academic research and education, but the data
must not be shared with anyone who hasn't accepted the rules. So: each partner downloads it with their own Kaggle
account, the data is never stored with the code, it is not attached to the submission, and the notebook shows
only aggregated results and derived features, never raw records or user IDs (`msno`).

To try the pipeline without the real data: `python scripts/make_sample_data.py`, then run the notebook with
`KKBOX_RAW_DIR=data/sample` (this is what `pytest -m slow` does).

## Running
Open `notebooks/anomaly_detection.ipynb` and run all cells. The environment variables `KKBOX_RAW_DIR` (default
`data/raw`) and `KKBOX_SAMPLE_USERS` (default 200,000 train users; `0` = all) control the input. The per-user feature table is cached in `data/processed/` after the first run.

## Evaluation protocol
Labels choose nothing. The rules are in `PLAN.md` and were fixed before the final run:
* **relative** (which setting): one label-free rule per method, such as BIC or stability on two halves of the data;
* **internal** (which method): removal test, detection power on planted anomalies (OC curves), stability; best mean rank;
* **external** (does it match outside knowledge): churn, once, at the end.

`is_churn` is otherwise used only to check the data and to give the splits equal shares of churners. Features use only
information from before the outcome (see the notebook, section 2.1, and `src/features.py`).

## Building the report
The report never contains a result typed by hand: its text looks every number up in `report/numbers.json`, which is built
from the output of the Kaggle run. `tests/test_report.py` checks that the statements in the text (rankings, chosen
settings, "best", "lowest", ...) agree with these numbers.
```bash
python report/update_numbers.py <folder with the run's output>   # only after a new Kaggle run
python report/update_robust.py                                   # notebooks/robustness/*.json -> robust.json
python report/make_graphs.py                                     # numbers.json, robust.json -> graphs
python report/build_report.py                                    # report.typ -> report.pdf
```

## Status
The report is `report/report.pdf`. `python scripts/build_submission.py <run folder> <output.zip>`
builds the ZIP to submit.
