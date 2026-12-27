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

## Rebuild: unsupervised first, churn second (rules fixed on 26.12, before the run)

**Why.** Churn is a weak proxy for "unusual": earlier versions tuned every method on validation churn, so the label decided
settings, the ranking of the methods and, indirectly, who was flagged. The rebuilt project answers the main question
without the label and looks at churn once, at the end. The structure follows the three kinds of quality measures of
tutorial 9: **relative** (which setting), **internal** (which method, from the data alone), **external** (churn).

**Disclosure.** We had already seen how the earlier versions scored on churn, on the same users. The rules below are
textbook rules, or one shared rule, precisely so that this knowledge cannot steer them. No setting is changed after the run.

**1. Relative: one label-free rule per method** (fitted on train; "validation" users are used without their label)

| Method | Rule |
|---|---|
| GMM | lowest BIC |
| DBSCAN | MinPts = 2 x dimensions (20 for 10 components), eps at the knee of the k-distance curve |
| PCA | components for 90% of the variance; score = SPE + T2, each divided by its training median (both charts, as in process monitoring) |
| Autoencoder | smallest bottleneck that explains at least 90% of the variance of held-out users (the best one if none does) |
| z-score, kNN, LOF, Isolation Forest, One-Class SVM, Deep SVDD | **stability rule**: fit on two disjoint halves of train and compare the top 5% of the same held-out users (Jaccard, mean over repeated splits). Settings are listed from most local / cheapest to most global / most expensive; take the first within 0.05 of the best stability |

The tolerance is there because stability alone rewards the smoothest setting. nu = 5% (One-Class SVM and Deep SVDD's soft
boundary) is not tuned: it is the alarm rate.

**2. Internal: three label-free tests on the test users**
1. *Removal test* (lecture 9): remove the top 5% of a method, repeat K-means, and measure how much Silhouette,
   Davies-Bouldin, Calinski-Harabasz and Dunn improve over removing 5% at random. Criterion: mean rank over the four.
   Dunn uses the distance between cluster centres, because the minimum distance between two of 28,000 users is noise.
2. *Detection power* (OC curves, lesson 5): synthetic anomalies of five kinds at five strengths, from subtle to
   extreme; the share missed at a 5% alarm rate (first written "false-alarm rate", corrected after the run: without labels
   the share of false alarms is unknown). Criterion: mean share caught over kinds and strengths.
3. *Stability*: top-5% Jaccard between final models fitted on disjoint halves of train.

**Winner:** lowest mean of the three ranks; a tie goes to the faster method. Agreement between methods is reported but not
scored.

**3. External: churn, once.** ROC-AUC, PR-AUC, confusion matrix, accuracy, precision, recall, F1. It changes nothing above.

**Other changes.** kNN distance added (taught in lecture 9 and tutorial 9); the inputs `age_missing` (duplicate of the
imputer's indicator) and `has_txn` (constant) dropped; Deep SVDD stays the method outside the tutorial code (tutorials 8-10
and the code of 9-11 checked: it does not appear).

**Result (Kaggle run `a09b21f`, 26.12).** LOF wins (mean rank 2.3; kNN distance and GMM 4.0) and stays first when any one
test is left out. Deep SVDD is powerful but unstable (stability 0.36). Four kinds: heavy listeners, barely active users,
skippers, one-day visitors. On churn PCA is best (PR-AUC 0.249) and LOF eighth of ten (0.153): two different questions.
**Check after the run.** LOF's k was the edge of the grid. With k = 3,200 LOF stays first; with 6,400 the stability rule
would have chosen it, LOF would be ninth and kNN distance first. The chosen k stays 1,600; the report states this.
**Robustness runs (27.12, `kaggle/robustness`, commit `76f74eb`).** They change no choice. LOF stays first at alarm rates
1–10%, in 10 of 10 subsamples, with the Manhattan distance, for every k of kNN and without the profile inputs. It does not
with k below 1,600 or at 6,400, with a Mahalanobis-type distance, or when users with fewer than five active days are left out
(PCA then wins clearly). The report says this in 6.5: LOF is the rule's choice for one
list over all users; for users with five or more active days PCA decides, and with fewer days KKBox should wait.
**Whom we would check (27.12, `kaggle/robustness`, commit `f892d87`).** The limit of five days hardly matters: PCA is also clearly
first with 3, 7 and 10 days. Its list (top 5% of the users with at least five active days) holds irregular payers, long prepaid plans,
heavy listeners and skippers; two thirds fall into the two payment groups. The PCA score splits into one part per input, which gives the
reasons of every alarm; a third of the score comes from the profile, so the reasons must be read before acting (report, section 7).
The stages and findings below describe the earlier, churn-tuned version (run `fcc63a3`).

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
| 1. EDA & preprocessing | 20–23.12 | data description, data-quality checks, missing values, scaling, first plots, train/val/test split | done (Kaggle run `312a12e`), PR #1 merged |
| 2. Traditional & model-based | 27–31.12 | `src/detectors.py` with one `fit`/`score` interface: MAD z-score, LOF, DBSCAN (eps from k-distance, core/border/noise map), Isolation Forest, GMM (BIC), One-Class SVM (subsample, runtime); grid search on validation; theory + plot + takeaway for each; main feature set = all features (chosen on validation), every method also refitted on listening + profile only | done (Kaggle run `97c4d18`), PR #1 merged |
| 3. Dim. reduction, DL & 4th method | 3–8.1 | PCA reconstruction error (share of variance tuned: 80/90/95/99%), autoencoder (bottleneck/layers/epochs, loss curve), **Deep SVDD** as the additional method not in the tutorial code, explained in depth; Kaggle CPU (one thread, float64, seed ensembles). HW10 due 4.1 | done (Kaggle run `97c4d18`, CPU, float64, seed ensembles), PR #1 merged |
| 4. Comparison, characterisation, bonus | 8–11.1 | summary table (ROC-AUC, PR-AUC, precision@k, Accuracy, Precision, Recall, F1, Silhouette, runtime), ROC/PR, confusion matrices, method agreement, t-SNE with anomalies; K-means on the top 1% to name anomaly types and their churn rate; bonus: injected synthetic anomalies with ground truth, scalability (log-log runtime), feature-group ablation | done (Kaggle run `25dc965`, whole notebook, plus a repeat run; two review rounds fixed), PR #2 merged |
| 5. Report | 11–15.1 | English, structured as the guidelines (background, data, EDA & preprocessing, methods, results & comparison, conclusions); every explanation in the report; figures from `figures/`, numbers from the executed notebook | `report/report.pdf` written (20 pages, all numbers from run `fcc63a3`), built by `report/build_report.py`; PR #4 merged; moved to the final run in the follow-up PR |
| 6. Review & submission | 15–17.1 | read-only reviewers (leakage, statistics, code, report vs guidelines and grading table), fixes, final clean Kaggle run that executes the WHOLE notebook (all sections, not cut at a part), submit ZIP (report + executed notebook) on 17.1 | final run `fcc63a3` done; ZIP built by `scripts/build_submission.py`; submission open |
| After | | prepare for the possible 10-minute Zoom interview: every team member must understand the whole project | |

**Key finding from stage 1 that shapes the rest:** the v2 files (`transactions_v2`, `user_logs_v2`, to 31 March) contain
the outcome: 99% of renewers vs 59% of churners have a March transaction. All features therefore use a leak-free
window: payments before 1 March 2017 (v1 history + v2), listening before each user's anchor (expiry of the last
pre-March transaction). Even then churn is mainly a payment phenomenon (auto-renew on for 33% of churners vs 90% of
renewers before March), while listening behaviour is almost the same for both. Churn is therefore a weak proxy for
behavioural anomalies; the evaluation must not rely on churn alone.

**Key findings from stages 2–3** (final whole-notebook Kaggle run `fcc63a3`, plus the earlier run `25dc965` as repeat; leak-free
window, test PR-AUC on all features, random = 0.090): PCA-SPE 0.272, autoencoder 0.236, Isolation Forest 0.233, GMM
0.223, One-Class SVM 0.200, robust z-score 0.189, Deep SVDD 0.177, DBSCAN 0.159, LOF 0.149. The first version imputed
`age` (51% missing) before `RobustScaler`, so its IQR was 0 and age stayed in years: it dominated PC1 (71% of the
variance) and every distance; the fix changed the distance-based results by −0.05 to +0.03 and the ranking (the
autoencoder had led with 0.283). On the leaky whole-v2 window the Isolation Forest had 0.49, so the leak roughly
doubled the payment-driven methods. On listening + profile features only, every method is near random (PR-AUC
0.09–0.12). DBSCAN's best setting is one cluster (three at the knee). LOF's best k = 1600 lies inside the widened grid.
GMM: validation (three-seed means) picks a diagonal K = 4, tied with K = 16; BIC picks full covariance with K = 30
(test 0.210). Deep SVDD's representation almost collapses onto its centre and it ranks 7th of nine (6th in the repeat run).
Reproducibility: features, split and all non-network methods are identical across Kaggle runs (rows sorted by user
before the split); the Isolation Forest, the GMM and the networks are tuned on 3-seed means and reported as 3-seed
ensembles; the networks still vary slightly across Kaggle machines (autoencoder 0.236 in both, Deep SVDD 0.177 vs
0.191); pinning MKL and PyTorch to generic float code paths did not remove this and made them 1.6–2.5× slower, so it
is not used.

**Key findings from stage 4** (Kaggle run `fcc63a3`, test split): PCA-SPE is alone at the top (its bootstrap 95%
interval lies above every other method's); the autoencoder, the Isolation Forest and the GMM share second place; the
autoencoder is significantly below PCA-SPE (paired bootstrap −0.036, interval −0.047 to −0.024). A single label-informed
rule, "auto-renew off", beats every detector on PR-AUC (0.287); its expected precision@1% (0.39, all its users are tied) is
close to the best detectors (0.41 and 0.42). The methods rank users alike
(Spearman up to 0.92; LOF the odd one out) but their top-1% sets overlap little (median Jaccard 0.14). The consensus of
the nine reaches PR-AUC 0.268, close to the best, and agreement is a confidence signal: churn rises from 6% (flagged
by no method) to 53% (eight methods). Users whose anchor is after March (11% of test, follow-up F1) do not drive the
results (PR-AUC changes by at most 0.012; within them the behaviour-only scores are at best near random). The consensus
top 1% (1,429 users) splits best into two K-means groups (silhouette 0.42); a finer split (k = 4) and per-sign counts
name four kinds: contract anomalies (long one-off plans, auto-renew off; churn 64%), extreme listeners with days
above 20 h or 24 h (36%, but only 15% of those with a day above 20 h), barely active users (43%) and one-day skippers (19%); 99.6% of the flagged users show a readable
sign (59% of the others too). Injected synthetic anomalies (bonus, consistent by construction, five seeds): mean
ROC-AUC 0.90–0.99; LOF is best, the Isolation Forest weakest (data errors and super-fans), the autoencoder, robust
z-score and GMM miss heavy skippers, so "unusual" and churn rank the methods differently. Scalability (bonus, median of
3, slopes below the subsample caps): robust z-score, PCA, Isolation Forest and GMM fit in under 1 s on 85,737 users;
the One-Class SVM (slope 2.9) and DBSCAN (2.1) are kept affordable by their caps; one autoencoder takes about 53 s.