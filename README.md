# Anomaly Detection in Music Streaming Behaviour (KKBox)

Final project: Statistical Monitoring & Anomaly Detection.

**Research question:** can we automatically find KKBox subscribers whose listening and payment behaviour is unusual,
characterise the kinds of anomalies that exist (suspected bots, heavy skippers, payment irregularities, super-fans,
data errors), and how well do these anomalies line up with churn?

Data: [WSDM — KKBox's Churn Prediction Challenge](https://www.kaggle.com/c/kkbox-churn-prediction-challenge), v2 files.

## Repository layout
The submitted ZIP holds the report (`report.pdf`), the executed notebook, `src/`, the two data scripts and the setup
files. Everything else below is only in the [repository](https://github.com/flamingkraken/Anomaly_Detection_Final_Project).

```
notebooks/anomaly_detection.ipynb   main notebook (all tasks, in report order)
src/features.py                     DuckDB feature engineering: one row per user
src/eda.py                          EDA summary tables (aggregates only)
src/preprocess.py                   imputation, log1p, RobustScaler, one-hot, feature groups, train/val/test split
src/detectors.py                    robust z-score, LOF, DBSCAN, Isolation Forest, GMM, One-Class SVM, PCA (SPE/T²),
                                    one fit/score interface + grid search on validation
src/deep.py                         PyTorch autoencoder and Deep SVDD
src/evaluation.py                   shared metrics and plots (ROC/PR, precision@k, confusion matrix, silhouette)
kaggle/partN/                       Kaggle kernels that run the notebook on the real data (data never leaves Kaggle)
tests/                              pytest suite on synthetic data (`pytest`, `pytest -m slow` runs the notebook)
scripts/download_data.py            downloads + extracts the v2 files from Kaggle into data/raw/
scripts/make_sample_data.py         small SYNTHETIC dataset with the same columns, for testing only
data/                               not in git (too large): raw/, processed/, sample/
figures/                            saved plots for the report
report/                             final report: `report.pdf`, its Typst source, and the scripts that build it
```

## Setup
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt      # = pip install -e ".[methods,data,report,dev]"
```

## Getting the data
The data is **not** in the repo (the files are several GB, and the competition rules forbid sharing it).

**Main route: run on Kaggle (nothing is downloaded).** The real-data results come from Kaggle kernels in `kaggle/`,
which attach the competition data (`competition_sources`), clone this repository at a fixed branch and execute the
notebook there. Only aggregate tables, figures and the executed notebook are written as outputs.

1. On Kaggle, open the [competition rules](https://www.kaggle.com/c/kkbox-churn-prediction-challenge/rules) and accept them.
2. Kaggle → Settings → API → create a token (`KAGGLE_API_TOKEN` environment variable or `kaggle.json`; never commit it).
3. `kaggle kernels push -p kaggle/part4` (change the `id` in `kernel-metadata.json` to your user name first), wait
   for it to finish (about 2 hours on a Kaggle CPU), then `kaggle kernels output <user>/kkbox-anomaly-part4 -p <folder>`.
   This kernel executes the **whole** notebook (sections 1–14) and writes the executed notebook, the figures and
   `part4_stats.md` (every table the Markdown takeaways quote). `kaggle/part1`–`part3` are the earlier, partial runs.

Reproducibility: features, split and all non-deep methods give identical numbers on every Kaggle run. The neural
networks (autoencoder, Deep SVDD) run single-threaded in float64 with fixed seeds and are reported as three-seed
ensembles, but still differ between Kaggle machines (different CPUs take different floating-point code
paths; the autoencoder can even pick a different architecture); pinning MKL's compatible mode and PyTorch's generic kernels did not remove this and made them 1.6–2.5× slower,
so it is not used. The notebook quotes the results of both networks from two runs.

**Local route (optional, needs ~35 GB of disk).** `python scripts/download_data.py` downloads and extracts
`train_v2.csv`, `user_logs_v2.csv`, `transactions_v2.csv`, `transactions.csv` (the transaction history to 2017-02-28,
needed for the leak-free feature window) and `members_v3.csv` into `data/raw/`.

**Data-use terms.** The competition rules (Section 7) allow use for academic research and education, but the data
must not be shared with anyone who hasn't accepted the rules. So: each partner downloads it with their own Kaggle
account, the data never goes into git (see `.gitignore`), it is not attached to the submission, and the notebook shows
only aggregated results and derived features, never raw records or user IDs (`msno`).

To try the pipeline without the real data: `python scripts/make_sample_data.py`, then run the notebook with
`KKBOX_RAW_DIR=data/sample` (this is what `pytest -m slow` does).

## Running
Open `notebooks/anomaly_detection.ipynb` and run all cells. The environment variables `KKBOX_RAW_DIR` (default
`data/raw`) and `KKBOX_SAMPLE_USERS` (default 200,000 train users; `0` = all) control the input. The per-user feature table is cached in `data/processed/` after the first run.

## Evaluation protocol
Unsupervised models are fit on the train split **without labels**. Churn (`is_churn`) is used only to choose
hyperparameters on the validation split and to report results on the test split (60/20/20, stratified).
Features use only information from before the outcome: payments dated before 1 March 2017 and listening before the
expiry of each user's current membership (see the notebook, section 2.1, and `src/features.py`).
Main metrics: PR-AUC and precision@k, because churners are a minority and retention teams act on the top-k users.

## Building the report
The report never contains a result typed by hand: its text looks every number up in `report/numbers.json`, which is built
from the outputs of the Kaggle runs. `tests/test_report.py` checks that the statements in the text (rankings, chosen
settings, "best", "lowest", ...) agree with these numbers.
```bash
python report/extract_numbers.py <final run> <repeat run> <run before the scaling fix>   # only after a new Kaggle run
python report/make_graphs.py                                                             # numbers.json -> summary graphs
python report/build_report.py                                                            # report.typ -> report.pdf
```
Each argument of the first script is a folder with the outputs of the `kaggle/part4` kernel.

## Status
See `PLAN.md` for the staged plan. Parts 1–4 (EDA and preprocessing, nine detectors, comparison, characterisation of the
anomalies, synthetic anomalies, scalability) are merged, and the report is in `report/report.pdf`. The final
Kaggle run (`fcc63a3`) is done. `python scripts/build_submission.py <run folder> <output.zip>` builds the ZIP to submit.
