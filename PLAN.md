# Plan

Requirements from the course guidelines (file "הנחיות פרויקט זיהוי אנומליות" on Moodle, plus forum updates of 16.12
and 19.12): groups of three; report + code notebook **in English**; ≥1000 rows, ≥8 features, anomalies labelled or
indicated; ≥3 methods, one from each category (traditional / model-based / dimensionality reduction or deep learning)
plus one more advanced method **not shown in the tutorial code** (the tutorials already cover z-score, IQR, K-means,
agglomerative, DBSCAN, GMM, LOF, One-Class SVM, Isolation Forest, PCA, t-SNE, autoencoder); hyperparameter search for
each; confusion matrix, Accuracy/Precision/Recall and ROC when labels exist; internal metrics (silhouette) and a 2-D
projection otherwise; at least one visualisation per method; conclusions. **Everything that is graded must be written
in the report.** About 10 groups will be picked at random for a 10-minute Zoom interview on their project.

Grading: understanding and correct application 30%, code quality 20%, visualisations and explanations 20%,
depth of analysis and comparison 20%, clarity and academic writing 10%, bonus up to +5%.

## Workflow for every stage
1. New branch from an up-to-date `main` (`partN-...`).
2. Code in `src/` with pytest tests on the synthetic sample; the notebook only calls it.
3. `pytest`, `pytest -m slow` (whole notebook on synthetic data) and `ruff` pass.
4. Run on the real data in a Kaggle kernel (`kaggle/partN`); the data never leaves Kaggle, outputs are tables and plots only.
5. Write the text from the run's numbers: theory, hyperparameter rationale, a takeaway after every plot.
6. PR into `main`; the team reviews before merging.

**Done when:** tests pass, the notebook runs on Kaggle without errors, no user IDs in outputs, every number in the
text comes from the run, and the guideline items the stage covers are ticked in the table below.

## Stages

| Stage | Dates | Scope | Status |
|---|---|---|---|
| 1. EDA & preprocessing | 20–23.12 | data description, data-quality checks, missing values, scaling, first plots, train/val/test split | done (Kaggle run `312a12e`), in PR #1 |
| 2. Traditional & model-based | 27–31.12 | `src/detectors.py` with one `fit`/`score` interface: MAD z-score, LOF, DBSCAN (eps from k-distance, core/border/noise map), Isolation Forest, GMM (BIC), One-Class SVM (subsample, runtime); grid search on validation; theory + plot + takeaway for each; main feature set = all features (chosen on validation), every method also refitted on listening + profile only | done on branch `part1-eda-preprocessing` (final numbers from Kaggle run `97c4d18`), in PR #1 |
| 3. Dim. reduction, DL & 4th method | 3–8.1 | PCA reconstruction error (share of variance tuned: 80/90/95/99%), autoencoder (bottleneck/layers/epochs, loss curve), **Deep SVDD** as the additional method not in the tutorial code, explained in depth; Kaggle CPU (one thread, float64, seed ensembles). HW10 due 4.1 | done (Kaggle run `97c4d18`, CPU, float64, seed ensembles), in PR #1 |
| 4. Comparison, characterisation, bonus | 8–11.1 | summary table (ROC-AUC, PR-AUC, precision@k, Accuracy, Precision, Recall, F1, Silhouette, runtime), ROC/PR, confusion matrices, method agreement, t-SNE with anomalies; K-means on the top 1% to name anomaly types and their churn rate; bonus: injected synthetic anomalies with ground truth, scalability (log-log runtime), feature-group ablation | done on branch `part4-comparison-characterisation` (Kaggle run `878b26b`, whole notebook, plus a repeat run), PR into `main` |
| 5. Report | 11–15.1 | English, structured as the guidelines (background, data, EDA & preprocessing, methods, results & comparison, conclusions); every explanation in the report; figures from `figures/`, numbers from the executed notebook | |
| 6. Review & submission | 15–17.1 | read-only reviewers (leakage, statistics, code, report vs guidelines and grading table), fixes, final clean Kaggle run that executes the WHOLE notebook (all sections, not cut at a part), submit ZIP (report + executed notebook) on 17.1 | |
| After | | prepare for the possible 10-minute Zoom interview: every team member must understand the whole project | |

**Key finding from stage 1 that shapes the rest:** the v2 files (`transactions_v2`, `user_logs_v2`, to 31 March) contain
the outcome: 99% of renewers vs 59% of churners have a March transaction. All features therefore use a leak-free
window: payments before 1 March 2017 (v1 history + v2), listening before each user's anchor (expiry of the last
pre-March transaction). Even then churn is mainly a payment phenomenon (auto-renew on for 33% of churners vs 90% of
renewers before March), while listening behaviour is almost the same for both. Churn is therefore a weak proxy for
behavioural anomalies; the evaluation must not rely on churn alone.

**Key findings from stages 2–3** (Kaggle run `97c4d18`, confirmed by the whole-notebook run `878b26b`; leak-free window, test PR-AUC on all features, random = 0.090):
autoencoder 0.283, PCA-SPE 0.270, Isolation Forest 0.233, GMM 0.198, One-Class SVM 0.192, robust z-score 0.189,
Deep SVDD ≈ 0.16–0.19 (varies between runs), DBSCAN 0.164, LOF 0.132. On the leaky whole-v2 window the Isolation Forest had 0.47–0.53, so the
leak roughly doubled the payment-driven methods. On listening + profile features only, every method is near random
(PR-AUC 0.10–0.13). DBSCAN finds a single cluster. GMM: BIC picks full covariance with K = 25, validation picks a
diagonal K = 4. Deep SVDD's representation almost collapses onto its centre and it is below the One-Class SVM.
Reproducibility: features, split and all non-deep methods are identical across Kaggle runs (rows sorted by user
before the split); the Isolation Forest and the networks are tuned on 3-seed means and reported as 3-seed ensembles;
the networks still vary across Kaggle machines (autoencoder 0.282–0.284, Deep SVDD 0.16–0.19 test PR-AUC); pinning MKL
and PyTorch to generic float code paths did not remove this and made them 1.6–2.5× slower, so it is not used.

**Key findings from stage 4** (Kaggle run `878b26b`, test split): the methods rank users alike (Spearman up to 0.91
between robust z-score, Isolation Forest and GMM; LOF the odd one out) but their top-1% sets overlap little (median
Jaccard 0.14). The consensus of the nine (mean percentile rank) reaches PR-AUC 0.260, below the autoencoder and PCA,
but agreement is a confidence signal: churn rises from 6% (flagged by no method) to 38–47% (six or more).
Users whose anchor is after March (11% of test, follow-up F1) do not drive the results: removing them changes PR-AUC
by at most 0.007. The consensus top 1% splits into two K-means groups (silhouette 0.55), both churning at ~41% vs
8.7%: a large group with auto-renew off, few transactions and low activity, and a small older group with long plans;
readable signs with the highest lift are days with > 24 h logged (×48), > 20 h days, long plans and impossible ages.
Injected synthetic anomalies (bonus): mean ROC-AUC 0.87–0.97; per-feature methods (robust z-score, GMM) miss bots,
DBSCAN misses data errors, the Isolation Forest is weakest, so "unusual" and churn rank the methods differently.
Scalability (bonus): robust z-score, PCA, IF and GMM fit in about a second on 85,737 users; LOF, DBSCAN and the
One-Class SVM are kept flat by their subsample caps; one autoencoder takes about a minute.
