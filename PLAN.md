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
| 4. Comparison, characterisation, bonus | 8–11.1 | summary table (ROC-AUC, PR-AUC, precision@k, Accuracy, Precision, Recall, F1, Silhouette, runtime), ROC/PR, confusion matrices, method agreement, t-SNE with anomalies; K-means on the top 1% to name anomaly types and their churn rate; bonus: injected synthetic anomalies with ground truth, scalability (log-log runtime), feature-group ablation | done on branch `part4-comparison-characterisation` (Kaggle run `277131b`, whole notebook, plus a repeat run; review fixes in), PR #2 into `main` |
| 5. Report | 11–15.1 | English, structured as the guidelines (background, data, EDA & preprocessing, methods, results & comparison, conclusions); every explanation in the report; figures from `figures/`, numbers from the executed notebook | |
| 6. Review & submission | 15–17.1 | read-only reviewers (leakage, statistics, code, report vs guidelines and grading table), fixes, final clean Kaggle run that executes the WHOLE notebook (all sections, not cut at a part), submit ZIP (report + executed notebook) on 17.1 | |
| After | | prepare for the possible 10-minute Zoom interview: every team member must understand the whole project | |

**Key finding from stage 1 that shapes the rest:** the v2 files (`transactions_v2`, `user_logs_v2`, to 31 March) contain
the outcome: 99% of renewers vs 59% of churners have a March transaction. All features therefore use a leak-free
window: payments before 1 March 2017 (v1 history + v2), listening before each user's anchor (expiry of the last
pre-March transaction). Even then churn is mainly a payment phenomenon (auto-renew on for 33% of churners vs 90% of
renewers before March), while listening behaviour is almost the same for both. Churn is therefore a weak proxy for
behavioural anomalies; the evaluation must not rely on churn alone.

**Key findings from stages 2–3** (whole-notebook Kaggle run `277131b`, after the review fix "scale, then impute"; leak-free
window, test PR-AUC on all features, random = 0.090): PCA-SPE 0.272, GMM 0.263, autoencoder ≈ 0.23–0.25, Isolation
Forest 0.233, One-Class SVM 0.200, robust z-score 0.189, Deep SVDD ≈ 0.17–0.19, DBSCAN 0.159, LOF 0.149 (the networks
vary between Kaggle machines). The first version imputed `age` (51% missing) before `RobustScaler`, so its IQR was 0
and age stayed in years: it dominated PC1 (71% of the variance) and every distance; the fix changed the distance-based
results by −0.05 to +0.07 and the ranking (the autoencoder had led with 0.283). On the leaky whole-v2 window the
Isolation Forest had 0.47, so the leak roughly doubled the payment-driven methods. On listening + profile features only,
every method is near random (PR-AUC 0.09–0.13). DBSCAN's best setting is one cluster (three at the knee). GMM: BIC picks
full covariance with K = 30, validation a diagonal K = 16, whose result depends on its seed (validation 0.19–0.24).
Deep SVDD's representation almost collapses onto its centre and it is below the One-Class SVM.
Reproducibility: features, split and all non-deep methods are identical across Kaggle runs (rows sorted by user
before the split); the Isolation Forest and the networks are tuned on 3-seed means and reported as 3-seed ensembles;
the networks still vary across Kaggle machines (in the repeat run the autoencoder chose hidden layers 64 → 32 instead of
32 and reached 0.250); pinning MKL and PyTorch to generic float code paths did not remove this and made them 1.6–2.5×
slower, so it is not used.

**Key findings from stage 4** (Kaggle run `277131b`, test split): PCA-SPE and the GMM share first place (bootstrap 95%
intervals overlap); the autoencoder is significantly below PCA-SPE (paired bootstrap −0.037, interval −0.049 to −0.026).
A single label-informed rule, "auto-renew off", beats every detector on PR-AUC (0.287) but not on precision@1%. The
methods rank users alike (Spearman up to 0.91; LOF the odd one out) but their top-1% sets overlap little (median Jaccard
0.14). The consensus of the nine reaches PR-AUC 0.263, close to the best, and agreement is a confidence signal: churn
rises from 6% (flagged by no method) to 36% (five), then flat within noise. Users whose anchor is after March (11% of
test, follow-up F1) do not drive the results (PR-AUC changes by at most 0.011, and within them the behaviour-only scores
are near random). The consensus top 1% (1,429 users) splits best into two K-means groups (silhouette 0.41); a finer
split (k = 4) and per-sign counts name four kinds: contract anomalies (long one-off plans, auto-renew off; churn 64%),
extreme listeners with > 20 h or > 24 h days (40%), barely active users (44%) and one-day skippers (22%); only 0.6% of
the flagged users show none of the readable signs. Injected synthetic anomalies (bonus, consistent by construction, five
seeds): mean ROC-AUC 0.88–0.99; the autoencoder, robust z-score and GMM miss heavy skippers, DBSCAN misses data errors
(its 10 components keep 1% of their variance), the Isolation Forest is weakest, so "unusual" and churn rank the
methods differently. Scalability (bonus, median of 3, slopes below the subsample caps): robust z-score, PCA, Isolation
Forest and GMM fit in under 3 s on 85,737 users; the One-Class SVM (slope 2.9) and DBSCAN (2.0) are kept affordable by
their caps; one autoencoder takes about 43 s.
