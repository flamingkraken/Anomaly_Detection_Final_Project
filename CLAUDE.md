# CLAUDE.md: Anomaly Detection Final Project (KKBox)

Course project for *Statistical Monitoring & Anomaly Detection* (TAU, 2026–27). Team: Inbar (`InbarKedem`),
Ohz (`flamingkraken`, repo owner) and Eylon (`EylonCh`). Due **18.1.2027 23:59**; 10% of the grade, up to +5% bonus.
The course guidelines are summarised in `PLAN.md`; read it first and **do only the part the user names**.

## Rules
- **Git:** never commit on `main`. One branch per part (`part1-eda-preprocessing`, `part2-...`), branched from an
  up-to-date `main`. At the end of a part: run the tests, run the notebook top to bottom, commit, push, open a PR into
  `main`, and stop. Merge only after the team approves. No CI.
- **Data never goes into git** (multi-GB, and the Kaggle rules forbid sharing it). It lives in `data/raw/` (gitignored).
  `kaggle.json` / tokens are never committed or pasted anywhere.
- **No user IDs in outputs.** The notebook shows aggregated results and derived features only, never `msno`.
- **Code lives in `src/`; the notebook calls it.** Every function has type hints and a short docstring. New logic gets a
  pytest test on the synthetic sample (`scripts/make_sample_data.py`), never on the real data.
- **No leakage:** anything that learns a statistic (imputer, scaler, encoder, detector) is fitted on the TRAIN split only.
  `is_churn` is never a model input; it is used only to tune on validation and to report on test.
- **Notebook:** imports in the first code cell; atomic cells; no `inplace=True`; a Markdown cell before every section and
  a short *Takeaway* after every plot; every assumption (imputation, clipping, dropping) stated in Markdown. Failed
  experiments stay, under "Unsuccessful attempts", with one line on why.
- **Numbers in the report come from the executed notebook**, never typed by hand. Seed is `42`.
- **Language:** code, notebook and report in English.
- Figures go to `figures/` (via `savefig`), the report to `report/`.

## Running
```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -e ".[methods,dev]"                        # methods = torch, pyod, shap
python scripts/make_sample_data.py                    # synthetic data for tests
pytest                                                # fast tests (~seconds)
pytest -m slow                                        # executes the whole notebook on the synthetic sample
ruff check . && ruff format --check .
python report/build_report.py                         # report PDF (needs the `report` extra)
```
The notebook reads `KKBOX_RAW_DIR` (default `data/raw`) and `KKBOX_SAMPLE_USERS` (default `200000`; `0` = all users)
from the environment, so the same notebook runs on the real data and on the synthetic sample.

Tested with Python 3.13, duckdb 2.0, pandas 3.1, numpy 2.5, scikit-learn 1.10, torch 2.16 (CPU).
Real-data runs: `kaggle kernels push -p kaggle/partN` (competition data attached; outputs are tables and figures only).
