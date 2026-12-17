# Anomaly Detection in Music Streaming Behaviour (KKBox)

Final project: Statistical Monitoring & Anomaly Detection.

**Research question:** can we automatically find KKBox subscribers whose listening and payment behaviour is unusual,
characterise the kinds of anomalies that exist (suspected bots, heavy skippers, payment irregularities, super-fans,
data errors), and how well do these anomalies line up with churn?

Data: [WSDM — KKBox's Churn Prediction Challenge](https://www.kaggle.com/c/kkbox-churn-prediction-challenge), v2 files.

## Repository layout
```
notebooks/anomaly_detection.ipynb   main notebook (all tasks, in report order)
src/features.py                     DuckDB feature engineering: one row per user
src/evaluation.py                   shared metrics and plots (ROC/PR, precision@k, confusion matrix)
scripts/download_data.py            downloads + extracts the v2 files from Kaggle into data/raw/
scripts/make_sample_data.py         small SYNTHETIC dataset with the same columns, for testing only
data/                               not in git (too large): raw/, processed/, sample/
figures/                            saved plots for the report
report/                             final report
```

## Setup
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Getting the data
The data is **not** in the repo (the files are several GB; GitHub's limit is 100 MB per file). Each partner downloads it:

1. On Kaggle, open the [competition rules](https://www.kaggle.com/c/kkbox-churn-prediction-challenge/rules) and accept them.
2. Kaggle → Settings → API → *Create New Token* → put `kaggle.json` in `~/.kaggle/`
   (Windows: `C:\Users\<you>\.kaggle\`). Never commit this file.
3. `python scripts/download_data.py`

You should end up with `train_v2.csv`, `user_logs_v2.csv`, `transactions_v2.csv`, `members_v3.csv` in `data/raw/`.
If the Kaggle CLI fails, download those four files manually from the competition's *Data* tab, extract them, and put
the CSVs in `data/raw/`.

**Data-use terms.** The competition rules (Section 7) allow use for academic research and education, but the data
must not be shared with anyone who hasn't accepted the rules. So: each partner downloads it with their own Kaggle
account, the data never goes into git (see `.gitignore`), it is not attached to the submission, and the notebook shows
only aggregated results and derived features, never raw records or user IDs (`msno`).

To try the pipeline before the download finishes: `python scripts/make_sample_data.py`, then set
`RAW_DIR = ROOT / "data" / "sample"` in the notebook's setup cell.

## Running
Open `notebooks/anomaly_detection.ipynb` and run all cells. `SAMPLE_USERS` (setup cell) controls how many users are
used (default 200k). The per-user feature table is cached in `data/processed/` after the first run.

## Evaluation protocol
Unsupervised models are fit on the train split **without labels**. Churn (`is_churn`) is used only to choose
hyperparameters on the validation split and to report results on the test split (60/20/20, stratified).
Main metrics: PR-AUC and precision@k, because churners are a minority and retention teams act on the top-k users.

## Status
| Section | Status |
|---|---|
| Data loading, data-quality checks, feature engineering | done |
| EDA, preprocessing, train/val/test split | done (write-up text to add) |
| Traditional: robust z-score (MAD) | done; LOF / DBSCAN TODO |
| Model-based: Isolation Forest (+ grid search) | done; GMM / OC-SVM TODO |
| PCA, Autoencoder | TODO |
| Additional advanced method | TODO |
| Comparison table, ROC/PR, confusion matrices, method agreement | done (fills in automatically) |
| Anomaly characterisation, scalability | TODO |
