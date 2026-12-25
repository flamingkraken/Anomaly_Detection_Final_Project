// Final report. Every result below is looked up in numbers.json (see lib.typ and extract_numbers.py), never typed.
// Build with: python report/build_report.py
#import "lib.typ": *

#let title = "Anomaly Detection in Music-Streaming Behaviour"
#set document(title: title, author: ("Inbar Kedem", "Ohz Daniel Levi", "Eylon Chodnik"))
#set page(paper: "a4", margin: (x: 2.1cm, top: 2.1cm, bottom: 2cm), numbering: "1", number-align: center)
#set text(font: "Libertinus Serif", size: 10.4pt, lang: "en")
#set par(justify: true, leading: 0.6em, spacing: 0.85em)
#set heading(numbering: "1.1")
#show heading: set text(fill: accent)
#show heading.where(level: 1): set text(size: 14pt)
#show heading.where(level: 1): set block(above: 1.5em, below: 0.75em)
#show heading.where(level: 2): set text(size: 11.6pt)
#show heading.where(level: 2): set block(above: 1.2em, below: 0.65em)
#show heading.where(level: 3): set text(size: 10.4pt)
#show heading.where(level: 3): set block(above: 1em, below: 0.55em)
#set list(indent: 0.4em, spacing: 0.6em)
#set enum(indent: 0.4em, spacing: 0.6em)
#show figure.caption: set text(size: 8.9pt)
#show figure.caption: set par(justify: true, leading: 0.5em)
#show figure.where(kind: table): set figure.caption(position: top)
#set figure(gap: 0.7em, placement: auto)
#show figure: set block(above: 1.2em, below: 1.2em)
#show link: set text(fill: accent)
#show raw: set text(size: 9pt)
#set math.equation(numbering: none)

#align(center)[
  #text(size: 19pt, weight: "bold", fill: accent)[#title]
  #v(-0.4em)
  #text(size: 12.5pt)[Finding and explaining unusual KKBox subscribers, and testing how far they line up with churn]
  #v(0.1em)
  Inbar Kedem · Ohz Daniel Levi · Eylon Chodnik #h(0.6em) (project group 009)\
  #text(size: 9.4pt)[Statistical Monitoring and Anomaly Detection, Tel Aviv University, 2026–27]
]

#let dq(k) = val(st("Data-quality report"), k, "value")
#let no-logs = dq("train: users") - dq("train users with logs before their anchor")
#let leak(k, c) = val(st("Leakage report (by churn class)"), k, c)
#let lbl(k, c) = val(N.eda.by_label, k, c)
#let consensus = st("Consensus (test)").rows.at(0)
#let rule = st("Reference rule (test)").rows.at(0)
#let votes(k, c: "churn_rate") = val(st("Churn rate by number of methods flagging (top 5%)"), str(k), c)
#let kind(k, c) = val(st("Finer cluster profile"), k, "cluster " + str(c))
#let kindsign(k, c) = val(st("Finer clusters: signs"), k, "cluster " + str(c))
#let sign(k, c) = val(st("Sign kinds (flagged)"), k, c)
#let p1ci(m) = {
  let r = val.with(st("Bootstrap 95% intervals (test)"), methods.at(m))
  [#f(r("precision@1% 2.5%"), d: 2)–#f(r("precision@1% 97.5%"), d: 2)]
}
#let slope(k) = f(val(st("Scalability slopes"), k, "slope (below the cap)"), d: 2)
#let fit(k, d: 1) = f(val(st("Scalability slopes"), k, "seconds at 85,737"), d: d)
#let lk(m, c) = f(val(st("Leak-free vs leaky (test)"), methods.at(m), c))
#let sd(m) = f(val(st("Seed stability (validation)"), methods.at(m), "('val PR-AUC', 'std')"))
#let rep(m, c) = f(val(N.repeat.main, methods.at(m), c))
#let spe(k, c) = val(N.eda.spe, k, c)
#let cm(m) = N.confusion.at(methods.at(m))

#block(inset: (x: 1.1em, y: 0.8em), fill: rgb("#f4f6f9"), width: 100%)[
  *Abstract.* We search for unusual users among #int(S.users) subscribers of the music-streaming service KKBox, described by
  their listening, payment and profile data, with nine unsupervised detectors: a robust z-score, LOF and DBSCAN
  (traditional), Isolation Forest, a Gaussian mixture and a One-Class SVM (model-based), PCA and an autoencoder
  (dimensionality reduction and deep learning), and Deep SVDD as an additional method studied in more depth. Customer
  churn is used only to tune and to test, never to train. After removing a temporal leak that had doubled some results, PCA
  reconstruction error is the best single detector of churn (PR-AUC #pr("pca") against #f(base) for a random ranking); the
  deep networks do not beat it. The more methods agree on a user, the higher the churn rate: from #pc(votes(0)) when none
  flags the user to #pc(votes(8)) when eight do. Still, churn is mainly a payment phenomenon, so it is only a
  partial yardstick. On synthetic anomalies of five known kinds every method reaches a mean ROC-AUC of at least
  #f(calc.min(..st("Injected: ROC-AUC").rows.map(r => r.mean)), d: 2), and the ranking of the methods changes. The flagged users fall into four
  readable kinds: contract anomalies, extreme listeners and corrupt logs, barely active users, and one-day skippers.
]

= Background and goal

*The problem.* A subscription service sees millions of users, and most of them behave in a similar way: they listen
for an hour or two on the days they are active, and renew every month automatically. A few do not. An account that plays hundreds of songs a day around the
clock may be a bot or a shared account; a day with more than 24 hours of listening is a logging fault; a user who suddenly
pays through a third payment method, or holds a one-off half-year plan, has an unusual contract; and a user who listens 20 hours a day
may simply be a super-fan. These cases call for different actions (block, repair, contact, reward), so the
service first has to _find_ them and then _explain_ them.

*Why anomaly detection.* No list of such users exists, and new kinds can appear at any time, so a classifier cannot
be trained for them. Unsupervised anomaly detection learns what is normal and flags what is not. As in statistical
process monitoring, it must balance detection against false alarms: every flag costs someone's attention.

*Goal.* We ask three questions:
+ Can unusual KKBox subscribers be found automatically, and which detection method does it best?
+ What kinds of anomalies are there?
+ How well do the anomalies line up with *churn*, the business outcome that the data records?

*Approach.* We build one row per user, fit every detector on a training split without labels, tune it on a validation
split and evaluate it on a separate test split. We then look at what the methods flag together, and check them
on synthetic anomalies whose type we know.

= Data

== Source and size

The data comes from the _WSDM – KKBox's Churn Prediction Challenge_ on Kaggle @kkbox. KKBox is a
music-streaming service based in Taiwan. We use five files, joined by an anonymous user ID (@tab-files). DuckDB queries
the CSV files directly, so the largest files never have to fit in memory.

#tbl(
  columns: (auto, auto, 1fr), label: <tab-files>,
  caption: [The raw files. The unit of analysis is the user; all files are aggregated to one row per user.],
  head[File][Size][Content],
  [`train_v2`], [#int(dq("train: users")) users], [Label `is_churn`: #pc(dq("train: churn rate"), d: 1) churners. A user churns if no new valid subscription starts within 30 days after the membership that expires in March 2017.],
  [`user_logs_v2`], [#int(dq("logs: rows")) rows], [One row per user and day, March 2017: number of songs by the share that was played (from under 25% to over 98.5%), number of different songs, total seconds.],
  [`transactions`], [#int(dq("txn history (v1): rows")) rows], [Payment history up to 28 February 2017: plan length, list price, amount paid, payment method, auto-renewal, cancellation, dates.],
  [`transactions_v2`], [#int(dq("txn: rows")) rows], [The same columns, up to 31 March 2017.],
  [`members_v3`], [#int(dq("members: rows")) rows], [City, age, gender, registration channel and registration date.],
)

*Sample.* We draw a uniform random sample of 200,000 labelled users, by a seeded hash of the user ID, and keep the
#int(S.users) who have at least one listening day in the period that may be used (@sec-leak). Their churn rate equals that
of all such users to within 0.02 percentage points.

== Variables

@tab-features lists the features. They are numeric except for three categorical profile variables. Ratios are computed
over all of a user's plays; "CV" is the coefficient of variation (standard deviation divided by mean).

#tbl(
  columns: (auto, 1fr), label: <tab-features>,
  caption: [The per-user features. After one-hot encoding and missing-value indicators the detectors see 52 inputs.],
  head[Group][Features],
  [Listening], [active ratio (active days / observed days); mean, standard deviation and maximum of daily seconds; mean and maximum of daily plays; CV of daily plays (regularity); skip ratio (songs stopped before 25%); completion ratio; unique-song ratio (low = looping); seconds per play; days above 20 hours; days with corrupt seconds (above 24 hours)],
  [Payment], [number of transactions, cancellations and free transactions; mean paid-to-list-price ratio; number of payment methods; transactions whose membership expires before the transaction date; length of the last plan; auto-renewal in the last transaction],
  [Profile], [age, flags for missing and invalid age, tenure (days since registration); city, registration channel and gender (categorical)],
)

== What counts as an anomaly

The data has *no label that says "anomalous"*. We define an anomaly as a user whose combination of listening, payment and
profile values is improbable compared with the bulk of users. We expected several kinds: suspected bots, heavy skippers,
payment irregularities, super-fans and data errors. Some are harmful, some are neutral, and super-fans are positive.

Two indications make the search testable. First, *churn* is a minority outcome (9%) that a service would
like to predict, and unusual users may churn more. It is a _proxy_, not the truth: a user can be unusual and stay, or leave
after perfectly ordinary behaviour. Second, some records are impossible (days above 24 hours,
memberships that expire before they are paid), so anomalies certainly exist. Because churn is only a proxy, we add
label-free measures and synthetic anomalies with a known type (@sec-injected).

== A temporal leak, and how it was removed <sec-leak>

The `v2` files run to 31 March, the same month in which the labelled memberships expire. They therefore contain the
outcome itself: #pc(leak("any transaction in March", "0"), d: 1) of the users who renewed have a transaction in March, but only
#pc(leak("any transaction in March", "1"), d: 1) of the churners. A detector that sees these rows sees the renewal. We found this only after
the first full results looked too good: on payment features alone an Isolation Forest reached a validation ROC-AUC of
#f(st("Leak ablation (payment only)").rows.at(0).at("whole v2 window (leaky)"), d: 2).

*Fix.* For every user we define the _anchor_: the expiry date of the last transaction before 1 March, which is the
membership the label is about. Payment features use only transactions before 1 March; listening features use only days
before the user's anchor. The median user is then observed for #f(S.observed_days, d: 0) days. The same payment-only check falls to
#f(st("Leak ablation (payment only)").rows.at(0).at("leak-free window")). @tab-leak shows how much the leak inflated the test
results. All results outside that table use the leak-free features.

#tbl(
  columns: (auto,) + (1fr,) * 9, align: (left,) + (center,) * 9, size: 7.7pt, inset: (x: 3pt, y: 3.2pt), label: <tab-leak>,
  caption: [Test PR-AUC with the leak-free features and with the whole March window, for the same users, split and tuned methods. The leak inflates most the methods that react to single payment features.],
  head([], [z-score], [LOF], [DBSCAN], [Isol. Forest], [GMM], [OC-SVM], [PCA], [Autoenc.], [Deep SVDD]),
  [Leak-free], ..methods.keys().map(m => [#pr(m)]),
  [Whole window (leaky)], ..methods.keys().map(m => [#lk(m, "leaky PR-AUC")]),
)

= Exploratory analysis and preprocessing

== Data quality and missing values

We do not delete corrupt records. An impossible value is itself an anomaly, so it is clipped or set to missing _and
counted_, and the detectors can still see it (@tab-quality).

#tbl(
  columns: (1.15fr, 0.95fr, 1.9fr), label: <tab-quality>,
  caption: [Data-quality problems and their treatment.],
  head[Issue][Size][Treatment and assumption],
  [Days with more than 24 h of listening], [#int(dq("logs: total_secs > 86400")) of #f(dq("logs: rows") / 1e6, d: 1) M daily rows], [Clipped to 24 h, and counted per user as corrupt days.],
  [Age given as 0], [#pc(dq("members: bd = 0 (age not provided)") / dq("members: rows")) of members], [Means "not provided": set to missing, with an indicator.],
  [Age outside 10–90], [#int(dq("members: bd invalid (non-zero, outside (10, 90))")) members], [A typing or system error: set to missing, with a separate "invalid" flag.],
  [Gender missing], [#pc(dq("members: gender missing") / dq("members: rows")) of members], [Kept as its own category.],
  [Membership expires before its transaction], [#int(dq("txn: expire < transaction")) rows (v2)], [Kept, and counted per user.],
  [Several transactions on a user's last date], [#int(dq("txn: users with >1 transaction on their last date")) users (v2)], [The "last" one is defined by a full ordering key (date, expiry, cancellation, …), so every run picks the same row.],
  [Users with no listening day before their anchor (@sec-leak)], [#int(no-logs) users (#pc(no-logs / dq("train: users")))], [Excluded, since there is no behaviour to analyse. The churn rate of those kept (#pc(dq("churn rate: users with logs before their anchor"), d: 2)) is close to that of all users (#pc(dq("train: churn rate"), d: 2)), so this does not bias the label.],
)

In the final sample, age is missing for #pc(val(N.eda.missing, "age", "missing share")) of users and gender for
#pc(val(N.eda.missing, "gender", "missing share")). These gaps are structural, not random: they mark users who
never filled in their profile. All other features are practically complete.

== Distributions

#figure(
  kind: image,
  box(width: 60%, part("eda_hist_log", r: 0.5)),
  caption: [Mean daily seconds and plays per user, raw (top) and after $log(1+x)$ (bottom). On the raw scale a few extreme listeners squeeze everyone else against the axis.],
) <fig-hist>

Listening volume is heavy-tailed (@fig-hist): the median user plays
#f(val(N.eda.describe, "mean_daily_plays", "50%"), d: 0) songs a day, and the most extreme single day has #int(val(N.eda.describe, "max_daily_plays", "max")).
Rare-event counts are more skewed still. On such a scale any distance is dominated by a handful of users. We therefore take
$log(1+x)$ of counts and durations, which makes the bulk roughly symmetric. The ratios are bounded in [0, 1] and stay as they are.

== Relations between features

#figure(
  kind: image,
  stack(
    spacing: 10pt,
    box(width: 78%, part("eda_corr")),
    [
      #set text(size: 8.2pt)
      #set par(justify: false)
      #table(
        columns: (1fr, auto, auto), align: (left, right, right), inset: (x: 4pt, y: 3.4pt), stroke: (x, y) => (bottom: 0.4pt + luma(200)),
        head[Feature][Renew][Churn],
        ..for (name, key, col, d) in (
          ("Skip ratio, median", "skip_ratio", "median", 3), ("Unique-song ratio, median", "unique_ratio", "median", 3),
          ("Active ratio, median", "active_ratio", "median", 2), ("Daily plays, median", "mean_daily_plays", "median", 1),
          ("Transactions, median", "n_transactions", "median", 0), ("Last plan (days), mean", "last_plan_days", "mean", 0),
          ("Payment methods, mean", "n_payment_methods", "mean", 2),
        ) { (name, f(lbl(key, col + " (churn=0)"), d: d), f(lbl(key, col + " (churn=1)"), d: d)) },
        [*Auto-renewal on, share*], [*#pc(lbl("last_auto_renew", "mean (churn=0)"))*], [*#pc(lbl("last_auto_renew", "mean (churn=1)"))*],
      )
    ],
  ),
  caption: [Top: Spearman correlations of the numeric features (red positive, blue negative). Bottom: renewing and churning users compared. Listening is nearly identical (upper rows); payments are not (lower rows).],
) <fig-corr>

@fig-corr shows two facts that shape everything that follows.

*Redundancy.* The listening-volume features form one block (Spearman correlations of about 0.75–0.95), and skip ratio, completion ratio
and seconds per play are three views of one behaviour (about 0.87–0.91 in absolute value). Such blocks count one behaviour several times in any
distance, and they are a reason to try PCA.

*Churn is a payment phenomenon.* Churners and renewers listen almost identically (@fig-box). They differ in their contracts:
before March, auto-renewal was on for #pc(lbl("last_auto_renew", "mean (churn=0)")) of renewers and #pc(lbl("last_auto_renew", "mean (churn=1)")) of churners.
So we must expect that a detector of unusual _listening_ says little about churn, and we evaluate with and without payment features.

#figure(
  kind: image,
  part("eda_box_by_churn", r: 0.748),
  caption: [Three listening features by churn class (outliers hidden). Medians and boxes are almost the same in both classes.],
) <fig-box>

== Where anomalies already show up <sec-first>

#let ds(k, c) = val(N.eda.describe, k, c)
#let extreme(name, key, note, unit: x => int(x)) = (name, unit(ds(key, "50%")), unit(ds(key, "75%")), unit(ds(key, "max")), note)
#let hours(x) = [#f(x / 3600, d: 1) h]
#tbl(
  columns: (1.25fr, auto, auto, auto, 1.5fr), align: (left, center, center, center, left), label: <tab-extreme>,
  caption: [Typical and extreme users, one feature at a time.],
  head[Feature][Median][75%][Maximum][What the extreme suggests],
  ..extreme([Songs per active day], "mean_daily_plays", [a bot, or music left playing]),
  ..extreme([Listening per active day], "mean_daily_secs", unit: hours, [a logging fault (24 h is where we clip)]),
  ..extreme([Days above 20 hours], "n_heavy_days", [a shared account or an automatic player]),
  ..extreme([Days above 24 hours], "n_bad_secs_days", [a logging fault]),
  ..extreme([Free transactions], "n_free_txn", [abuse of promotions, or a test account]),
  ..extreme([Payment methods], "n_payment_methods", [an unstable or shared account]),
  ..extreme([Length of last plan (days)], "last_plan_days", [a one-off contract]),
)

#figure(kind: image, part("eda_outliers"), caption: [Left: box plots _with_ outliers; every point lies more than 1.5 IQR from the box. Right: the share of users with each rare event or value.]) <fig-outliers>

Before any model, single features already show anomalies (@tab-extreme, @fig-outliers). The typical user is easy to describe: at least 75% of users have a last plan of at most 30 days, one payment method, no free transaction and no day
above 20 hours. The extremes lie far from this, in listening as well as in payments. But this view takes one feature at a time. It misses a user whose values are each ordinary but odd together,
and it does not say how to weigh a long plan against a night of non-stop music. For that we need the detectors. They later confirm several of these signs: a day above 20 hours occurs for
#pc(val(st("Finer clusters: signs"), "heavy day (> 20 h)", "flagged")) of the users they flag and #pc(val(st("Finer clusters: signs"), "heavy day (> 20 h)", "not flagged"), d: 1) of the others, and a last plan of more than 30 days for #pc(val(st("Finer clusters: signs"), "long last plan (> 30 days)", "flagged")) and #pc(val(st("Finer clusters: signs"), "long last plan (> 30 days)", "not flagged")) (@sec-kinds).

== Preprocessing <sec-prep>

#let oldnew = st("Old vs new preprocessing (inputs)").rows
All steps are fitted on the training split only:
+ *Transformation.* $log(1+x)$ for counts and durations.
+ *Scaling.* Each numeric feature is centred by its median and divided by its interquartile range (IQR). Unlike the mean and
  standard deviation, these are hardly moved by the very anomalies we look for. Ten rare-event, flag or near-constant features
  (such as cancellations, free transactions, last plan length and auto-renewal) have equal quartiles and thus an IQR of 0. They are only centred and keep their unit. This is
  acceptable, because after the logarithm, or as a flag, a ratio or a small count, their values are already small.
+ *Imputation.* Missing values get the median (0 after scaling) and an indicator column, so "missing" stays visible.
+ *Encoding.* City, registration channel and gender become one-hot columns; categories below 1% are grouped.
+ *Removal.* Active days are replaced by the active ratio, since users are observed for different periods, and a constant
  membership flag is dropped. The user ID and the churn label are never inputs.

The order of steps 2 and 3 matters. Our first version imputed before scaling. Age is missing for half of the users, so half of the column
then sat exactly at the median, the IQR became 0, and age stayed in years, which are not small. Its standard deviation was
#f(oldnew.at(0).at("sd of the age input"), d: 1) against a median of #f(oldnew.at(0).at("median sd of all inputs")) over all inputs, and one principal component, essentially age, held
#pc(oldnew.at(0).at("PC1 share of variance")) of the variance. After the fix the first component is listening volume, with
#pc(oldnew.at(1).at("PC1 share of variance")). The effect on the results is given in @tab-attempts.

*Distance.* LOF, DBSCAN, K-means and the kernel of the One-Class SVM all use the Euclidean distance, so the preprocessing decides what "near" means. After the logarithm and the scaling, a typical
difference in most numeric inputs has the same order of magnitude as a changed category, so no unit dominates. We did not test other distances. With correlated features, the Mahalanobis distance would be a natural alternative; the GMM and the $T^2$ statistic of PCA use distances of this kind.

*Split.* 60% training, 20% validation, 20% test (#int(val(N.eda.splits, "train", "users")) / #int(val(N.eda.splits, "validation", "users")) / #int(val(N.eda.splits, "test", "users")) users),
stratified by churn, which is #pc(val(N.eda.splits, "test", "churn rate"), d: 1) in each part.

#let grid-sizes = N.stats.pairs().filter(((k, v)) => k.starts-with("search_")).map(((k, v)) => v.rows.len())
= Evaluation protocol <sec-protocol>

*One rule for every method.* A detector is fitted on the training split without labels and returns a score, where higher
means more anomalous. Each hyperparameter setting is scored on the validation split, and the setting with the highest
validation PR-AUC is kept. No setting is chosen on the test split. It is not untouched, however: earlier versions of the pipeline were scored on the same users (@sec-limits). Methods whose
result depends noticeably on the random seed (Isolation Forest, GMM and both neural networks) are tuned on the mean of three seeds, and
the final model averages the scores of three seeds (an _ensemble_).

*Search.* We try every setting of a fixed grid. The grids are small (#calc.min(..grid-sizes) to #calc.max(..grid-sizes) settings), so a Bayesian search would save little, and a full grid also shows how sensitive each method is (Appendix B).

*What this makes of the word "unsupervised".* The models never see a label, but the choice between settings does. The results are
therefore those of unsupervised detectors with label-based tuning. Where a label-free criterion exists (the k-distance knee, BIC) we report it too.

*Main metrics.* We focus on two:
- *PR-AUC* (average precision): the precision averaged over all recall levels. A random ranking scores the churn
  rate, #f(base). It is the suitable summary when the positive class is rare, because it ignores the many easy true
  negatives that make ROC curves look good @saito.
- *Precision\@1%*: the share of churners among the 1% most anomalous users. A retention team can contact only a short list, so the purity of the
  top is what it would notice.

*Supporting metrics.* ROC-AUC (the probability that a random churner scores above a random renewer), and accuracy, precision,
recall, F1 and the confusion matrix when the top 5% of users are flagged. The 5% threshold plays the role of a control limit:
it fixes the alarm rate, and recall is the detection power.

*A label-free metric.* The silhouette @silhouette compares how close a point is to its own group with how
close it is to the other group, from −1 to 1. We apply it to the two groups "flagged" (top 5%) and "not flagged". High values mean that the flagged users are far
from the rest, whatever their churn.

= Methods

== Which features should the detectors see?

#let abl(k, c) = f(val(st("Feature-group ablation (IF defaults, validation)"), k, "val " + c))
Before tuning, an Isolation Forest with default settings was run on each feature group (@tab-ablation). Payments carry
most of the churn signal, the profile carries some and listening none. On PR-AUC, payments alone even beat all features (#abl("payment", "PR-AUC") against #abl("all features", "PR-AUC")). We still use *all features* as the main input, because the research question is about
unusual behaviour _and_ payments, and the full set has the purest top of the list. Every tuned method is also refitted without the payment features
("behaviour only") to show what remains.

#tbl(
  columns: (1fr, auto, auto, auto, auto), align: (left, center, center, center, center), label: <tab-ablation>,
  caption: [Feature-group ablation on the validation split (random: PR-AUC #f(base), ROC-AUC 0.5).],
  head[Features][Inputs][ROC-AUC][PR-AUC][Precision\@1%],
  ..for r in st("Feature-group ablation (IF defaults, validation)").rows {
    (r.features, str(r.n_columns), f(r.at("val ROC-AUC")), f(r.at("val PR-AUC")), f(r.at("val precision@1%")))
  },
)

@tab-hyper gives an overview of all methods; the subsections explain each one. The complete grids are in Appendix B.

#tbl(
  columns: (auto, 1.3fr, 1.1fr, auto, auto), align: (left, left, left, center, center), size: 8pt, label: <tab-hyper>,
  caption: [Hyperparameter search. PR-AUC on validation: the range over the grid and the chosen setting. #sym.dagger: mean of three seeds.],
  head[Method][Searched][Chosen][Grid range][Best],
  [Robust z-score], [aggregation: maximum, mean, mean of top 3], [mean], [#grid-range("search_mad")], [#grid-pr("search_mad", agg: "mean")],
  [LOF], [$k$ = 10 … 6,400 (10 values)], [$k$ = 1,600], [#grid-range("search_lof")], [#grid-pr("search_lof", n_neighbors: 1600)],
  [DBSCAN], [$epsilon$ = 0.5–6 × knee; MinPts = 10, 25], [$epsilon$ = 5.46, MinPts = 10], [#grid-range("search_db")], [#grid-pr("search_db", eps: 5.46)],
  [Isolation Forest#super[#sym.dagger]], [trees 100, 300, 1,000; subsample 256, 1,024, 4,096; features 50%, 100%], [100 trees, 256 users, 50% of the features], [#grid-range("search_if")], [#grid-pr("search_if", n_estimators: 100, max_samples: 256, max_features: 0.5)],
  [GMM#super[#sym.dagger]], [$K$ = 1, 2, 4, 8, 16, 30; full or diagonal covariance], [$K$ = 4, diagonal], [#grid-range("search_gmm")], [#grid-pr("search_gmm", n_components: 4, covariance_type: "diag")],
  [One-Class SVM], [$nu$ = 0.01, 0.05, 0.1; $gamma$ = 0.1–100 × default], [$nu$ = 0.05, $gamma$ = 30 × default], [#grid-range("search_svm")], [#grid-pr("search_svm", nu: 0.05, gamma_scale: 30)],
  [PCA], [variance kept 80, 90, 95, 99%; SPE, $T^2$ or both], [90% ($k$ = #f(S.pca_k, d: 0)), SPE], [#grid-range("search_pca")], [#grid-pr("search_pca", n_components: 0.9, score_type: "spe")],
  [Autoencoder#super[#sym.dagger]], [bottleneck 2, 3, 4, 8; hidden layers 32 or 64–32], [bottleneck 3, hidden 32], [#grid-range("search_ae")], [#grid-pr("search_ae", bottleneck: 3, hidden: "(32,)")],
  [Deep SVDD#super[#sym.dagger]], [output size 8, 16, 32; learning rate $10^(-3)$, $10^(-4)$; with or without pretraining], [32, $10^(-3)$, pretrained], [#grid-range("search_svdd")], [#grid-pr("search_svdd", rep_dim: 32, lr: 0.001, pretrain_epochs: 20)],
)

*How to read the score plots.* For most methods we show the distribution of the test scores as _percentile ranks_, separately for
renewers and churners. A useless detector gives two flat histograms. The more the churners pile up at the right end, the better the detector.

== Traditional methods

=== Robust z-score

#block(breakable: false)[*Idea.* The classical outlier rule measures how many standard deviations a value lies from the mean, but outliers inflate
both. The robust version uses the median and the median absolute deviation (MAD) @iglewicz:
$ z_j = abs(x_j - "median"_j) / (1.4826 dot "MAD"_j). $]
The factor 1.4826 makes the MAD estimate the standard deviation when the data is normal. If a column's MAD is 0, as for most
one-hot columns, the mean absolute deviation is used instead. The scores of all features are combined into one per user.

*Hyperparameter.* The mean over features beats the maximum (validation PR-AUC #grid-pr("search_mad", agg: "mean") against #grid-pr("search_mad", agg: "max")), because with the
maximum any single odd value is enough to reach the top.

#let madf(k) = val(st("MAD: feature with largest |z| among flagged (test)"), k, "count")
*Result.* Test PR-AUC #pr("mad"), #lift("mad") times random. @fig-mad shows its weakness: for #pc(madf("city") / (cm("mad").TP + cm("mad").FP)) of the flagged users the most extreme "feature" is a rare
city. A rule that looks at one feature at a time treats a rare category as extreme, although it says little about behaviour.

#figure(kind: image, part("m1_mad"), caption: [Robust z-score. Left: test scores by class. Right: the feature with the largest $z$ for each flagged user.]) <fig-mad>

=== Local Outlier Factor (LOF)

*Idea.* LOF @lof compares the density around a point with the density around its $k$ nearest neighbours. With the reachability distance
$"reach"_k (p, o) = max{k"-dist"(o), d(p, o)}$, the local reachability density $"lrd"_k (p)$ is the inverse of the mean reachability distance from $p$ to its
neighbours $N_k (p)$, and
$ "LOF"_k (p) = 1 / abs(N_k (p)) sum_(o in N_k (p)) ("lrd"_k (o)) / ("lrd"_k (p)). $
A value near 1 means "as dense as its neighbourhood"; a value well above 1 marks a point in a sparse spot beside a denser region. Being
local, LOF can find outliers that a single global threshold misses. Neighbour search is expensive, so it is fitted on 30,000 training users.

*Hyperparameter.* We widened the grid until the best $k$ lay inside it (@fig-lofdb, top left). Validation PR-AUC peaks at $k$ = 1,600, or 5% of
the fitted users. A large $k$ makes LOF less local, and that is what helps here: churn-related anomalies are not small holes beside dense groups.

*Result.* Test PR-AUC #pr("lof"), the lowest of the nine. We will see in @sec-injected that LOF is nevertheless the best detector of
the synthetic anomalies.

=== DBSCAN <sec-dbscan>

*Idea.* DBSCAN @dbscan grows clusters from _core_ points, which have at least MinPts neighbours within distance $epsilon$. Points within $epsilon$ of a
core point are _border_ points, and the rest is _noise_: the anomalies. It needs no number of clusters and
allows any shape, but one $epsilon$ must suit all regions.

*Our use.* We cluster 20,000 training users in the space of the first 10 principal components, which keep #pc(S.pca10_variance) of the variance, because distances lose
contrast in many dimensions. DBSCAN cannot label new points, so we turn its definition of noise into a score: the
_distance to the nearest core point_, where a value above $epsilon$ means noise.

#let knee(k) = val(st("DBSCAN at knee vs chosen eps"), k, "knee eps = 1.82")
*Hyperparameters.* $epsilon$ is searched around the knee of the k-distance curve (@fig-lofdb, top right), the point where the distance to the 10th neighbour starts to rise sharply.
At the knee, $epsilon$ = #f(S.knee10, d: 2), DBSCAN finds #f(knee("clusters"), d: 0) clusters, with #pc(knee("core"), d: 1) core, #pc(knee("border"), d: 1) border and
#pc(knee("noise"), d: 1) noise points (@fig-lofdb, bottom left). Validation prefers three times that value, where one cluster absorbs everybody.
The choice hardly matters, though: all 16 settings lie in the range #grid-range("search_db").

*Result.* Test PR-AUC #pr("db"). Users do not form well-separated groups. The map shows two dense areas joined by
sparse points, which merge into one cluster at the chosen $epsilon$, so the yes/no noise label is of little use and only the continuous
distance ranks users.

#figure(
  kind: image,
  grid(
    columns: (1fr, 1fr), column-gutter: 12pt, row-gutter: 8pt, align: bottom,
    part("m1_lof_k"), part("m1_dbscan_kdist"), part("m1_dbscan_knee"), part("m1_dbscan", l: 0.507),
  ),
  caption: [LOF and DBSCAN. Top left: LOF, validation PR-AUC against $k$. Top right: k-distance curves for DBSCAN, with the knees as dotted lines. Bottom left: DBSCAN at the knee on the first two principal components, with core (blue), border (orange) and noise points (red). Bottom right: DBSCAN test scores by class, at the chosen setting.],
) <fig-lofdb>

== Model-based methods

=== Isolation Forest

*Idea.* An isolation tree splits the data at random values of random features until every point is alone. Anomalies are few and
different, so they are isolated after few splits @iforest. With $E[h(x)]$ the mean path length of $x$ over the trees, and $c(n)$ the mean path length
expected for $n$ points, the score is $ s(x) = 2^(-E[h(x)] \/ c(n)). $
Each tree sees only a small random subsample. This keeps the method fast and prevents dense groups of anomalies from hiding one another.

*Hyperparameters.* The forest is robust: the whole grid lies in the range #grid-range("search_if") (@fig-if). Small subsamples (256) do better than large ones (4,096), as the method's authors
intended. A single forest varies by a standard deviation of #sd("iforest") between seeds, about as much as the grid itself, which is why we average three.

*Result.* Test PR-AUC #pr("iforest") (#lift("iforest") times random) and precision\@1% of #p1("iforest"), in #secs("iforest") seconds.

#figure(kind: image, part("m2_iforest"), caption: [Isolation Forest. Left: validation PR-AUC of all 18 settings ($T$ trees, $psi$ users per tree, $f$ share of features; dashed: random). Right: test scores by class.]) <fig-if>

=== Gaussian mixture model (GMM)

*Idea.* A GMM describes the data as a mixture of $K$ normal distributions, one for each "type" of normal user:
$ p(x) = sum_(k=1)^K pi_k cal(N)(x | mu_k, Sigma_k). $
It is fitted by the EM algorithm. The anomaly score is $-log p(x)$: how improbable the user is under every type.

*Hyperparameters.* The label-free criterion $"BIC" = -2 log L + p log n$ @bic trades fit against the number of parameters $p$. It chooses the richest
model, $K$ = 30 with full covariances (@fig-gmm, left). This is the edge of our grid, so BIC might prefer an even larger $K$. Validation prefers a much simpler one, $K$ = 4 with diagonal covariances.
A plausible reason is that a rich mixture spends components on small unusual groups, which then no longer look improbable. EM also depends
on its starting point: a single fit varies by a standard deviation of #sd("gmm") between seeds.

*Result.* Test PR-AUC #pr("gmm"). The BIC choice would have given #f(S.bic_test_pr), so the label-free choice costs little.

#figure(
  kind: image,
  grid(columns: (1fr, 1fr), gutter: 10pt, part("m2_gmm_bic"), part("m2_gmm_scores")),
  caption: [GMM. Left: BIC against the number of components. The curves are not smooth because EM stops in different local optima. Right: test scores by class.],
) <fig-gmm>

=== One-Class SVM

*Idea.* The One-Class SVM @ocsvm maps the users into the feature space of the kernel $k(x, x') = exp(-gamma norm(x - x')^2)$ and finds the hyperplane that
separates them from the origin with the largest margin. The parameter $nu$ bounds from above the share of training points left
outside, and $gamma$ sets how local the boundary is. The score is the signed distance outside the boundary.

#let rt = st("OC-SVM runtime").rows
#let best-svm = st("search_svm").rows.at(0)
*Hyperparameters.* $gamma$ decides the result and $nu$ hardly matters (@fig-svm, left): $nu$ shifts the boundary but barely changes the _order_ of the users. The best $gamma$ is 30 times
the default; the width of the kernel goes with $1\/sqrt(gamma)$, so it is about #f(calc.sqrt(best-svm.gamma_scale), d: 1) times narrower. Training cost is the limit: 8 times more users take #f(rt.at(3).at("fit seconds") / rt.at(0).at("fit seconds"), d: 0) times longer (right), so the model is fitted on 10,000 users.

*Result.* Test PR-AUC #pr("svm"), precision\@1% of #p1("svm").

#figure(kind: image, part("m2_ocsvm"), caption: [One-Class SVM. Left: validation PR-AUC over the grid. Right: training time against the number of users (log-log).]) <fig-svm>

== Dimensionality reduction and deep learning

=== PCA: SPE and Hotelling's $T^2$

#block(breakable: false)[*Idea.* PCA finds the orthogonal directions of largest variance. If the first $k$ of them ($P_k$) describe normal variation, a user $x$ (centred) splits into scores
inside the subspace, $t = P_k^top x$, and a residual outside it. This gives the two statistics of multivariate process monitoring @jackson:
$ "SPE" = norm(x - P_k P_k^top x)^2, quad quad T^2 = sum_(j=1)^k t_j^2 / lambda_j, $]
with $lambda_j$ the variance of component $j$. $T^2$ is large for a user who is extreme _along_ the usual directions, for example one who listens very
much. SPE is large for a user who _breaks the usual correlations_, and also for one with a rare value in a feature that the kept components barely represent.

*Hyperparameters.* SPE with 90% of the variance ($k$ = #f(S.pca_k, d: 0) of 52) is best. At that $k$, SPE beats $T^2$ clearly (#grid-pr("search_pca", n_components: 0.9, score_type: "spe") against #grid-pr("search_pca", n_components: 0.9, score_type: "t2")). The number of components
matters. When more are kept, the signal moves from the residual into the subspace: at 95% and 99% of the variance SPE falls to #grid-pr("search_pca", n_components: 0.95, score_type: "spe") and #grid-pr("search_pca", n_components: 0.99, score_type: "spe"), while $T^2$ rises to
#grid-pr("search_pca", n_components: 0.95, score_type: "t2") and #grid-pr("search_pca", n_components: 0.99, score_type: "t2") and becomes the better score. This sensitivity is PCA's main weakness, and without labels it would be hard to notice.

*Result.* Test PR-AUC *#pr("pca")* (#lift("pca") times random) and precision\@1% of #p1("pca") in #secs("pca") seconds: the best single method. In @fig-pca the churners sit high on the SPE axis but not far to the
right on the $T^2$ axis. They are unusual in what the main components do _not_ describe; @sec-results discusses why.

#figure(kind: image, part("m3_pca"), caption: [PCA. Left: cumulative explained variance, with the chosen $k$. Right: 10,000 test users by $T^2$ and SPE. Churners (orange) concentrate at high SPE.]) <fig-pca>

=== Autoencoder

*Idea.* An autoencoder @hinton is a neural network trained to reproduce its input through a narrow bottleneck. An encoder $f$ compresses the $d$ inputs to a few numbers, a decoder $g$ expands
them again, and the score is the reconstruction error $1/d norm(x - g(f(x)))^2$. The network can only learn the structure that most users share, so
unusual users are reconstructed badly. With linear layers it would learn the same subspace as PCA; its non-linear layers can follow curved structure.

*Training.* Adam, learning rate $10^(-3)$, batches of 256, and early stopping on 10% held-out _training_ users, without labels. The training and held-out losses fall together
(@fig-ae, left), so there is no overfitting.

*Hyperparameters.* A narrow bottleneck of 3 is best. With 8 units PR-AUC drops to #grid-pr("search_ae", bottleneck: 8, hidden: "(32,)"), because a wide bottleneck lets the network copy unusual users too.

*Result.* Test PR-AUC #pr("ae") and the highest precision\@1% of a single method, #p1("ae"). It needs #secs("ae") seconds for its three networks.

#figure(kind: image, part("m3_autoencoder"), caption: [Autoencoder. Left: training and held-out loss of one network. Right: test scores by class.]) <fig-ae>

== Additional method: Deep SVDD <sec-svdd>

*Why this method.* Among the course methods, two ideas looked promising: the One-Class SVM describes "normal" by a boundary but with a fixed kernel and
only 10,000 users, and the autoencoder learns its own representation but is trained to reconstruct, not to detect. Deep Support Vector
Data Description @deepsvdd combines the two: it _learns_ the representation in which normal users fit into a small sphere. It was not part of the tutorial code.

#block(breakable: false)[*From SVDD to Deep SVDD.* Classical SVDD @svdd looks for the smallest sphere, with centre $c$ and radius $R$, that contains most of the data in a kernel feature space $phi.alt_k$:
$ min_(R, c, xi) R^2 + 1/(nu n) sum_i xi_i quad "subject to" quad norm(phi.alt_k (x_i) - c)^2 <= R^2 + xi_i, quad xi_i >= 0. $]
The slack variables $xi_i$ allow some points outside, and $nu$ controls how many. With an RBF kernel this is equivalent to the One-Class SVM. The kernel is fixed in advance and the cost grows at least quadratically with $n$.
Deep SVDD replaces $phi.alt_k$ by a neural network $phi.alt(dot.c; W)$ and learns its weights $W$. Its one-class objective is
$ min_W 1/n sum_(i=1)^n norm(phi.alt(x_i; W) - c)^2 + lambda/2 norm(W)_F^2. $
The first term pulls all training users towards the centre, and the second is weight decay. Since most users are normal, the network must find what normal users have in common to
bring them close to $c$; a user without these common factors lands farther away. The anomaly score is that distance,
$ s(x) = norm(phi.alt(x; W) - c)^2. $
Training uses mini-batches, so the cost is linear in $n$ and all #int(val(N.eda.splits, "train", "users")) training users can be used.

*Hypersphere collapse.* The objective has a useless perfect solution: a network that maps _every_ user to $c$. The authors show which design
choices make this solution easy to reach, and we follow their rules:
- *The centre is fixed* before training, as the mean of the initial representations (with coordinates near 0 moved to ±0.1). If $c$ were learned, all weights could become 0.
- *No bias terms.* A bias in the last layer could output $c$ while ignoring the input.
- *Unbounded activations* (leaky ReLU). A bounded one could saturate to a constant.

*Implementation.* The network has layers 52 → 64 → 32 → output. As in the paper, it is first trained for 20 epochs as the encoder of an autoencoder, so that
$c$ is the mean of meaningful representations. Training stops when the held-out distance no longer falls by at least 1% within five epochs.

#let svrep(epochs) = f(N.repeat.search_svdd.rows.find(r => r.rep_dim == 32 and r.lr == 0.001 and r.pretrain_epochs == epochs).at("val PR-AUC"))
*Hyperparameters.* Pretraining helped in both of our runs: with the same network, validation PR-AUC is #grid-pr("search_svdd", rep_dim: 32, lr: 0.001, pretrain_epochs: 20) with it and
#grid-pr("search_svdd", rep_dim: 32, lr: 0.001, pretrain_epochs: 0) without (repeat run: #svrep(20) and #svrep(0)). The largest output size, 32, is best. But the seed matters too: the standard deviation of the chosen setting over three seeds is #sd("svdd") here and #f(val(N.repeat.at("Seed stability (validation)"), methods.svdd, "('val PR-AUC', 'std')")) in the repeat run, so differences between the settings are not reliable.

#let col = st("SVDD collapse stats (test)").rows
#figure(
  kind: image,
  grid(
    columns: (1fr, 1fr), gutter: 10pt, align: horizon,
    part("m4_deep_svdd", l: 0, r: 0.33), part("m4_deep_svdd", l: 0.67, r: 1),
    part("m4_deep_svdd", l: 0.328, r: 0.665),
    {
      set text(size: 8.2pt)
      table(
        columns: (1fr, auto, auto, auto), align: (left, center, center, center), inset: (x: 4pt, y: 4pt), stroke: (x, y) => (bottom: 0.4pt + luma(200)),
        head[Network (seed)][42][7][2027],
        [Norm of the centre, $norm(c)$], ..col.map(r => f(r.at("norm of c"), d: 1)),
        [Mean distance $norm(phi.alt(x) - c)$], ..col.map(r => f(r.at("mean distance to c"), d: 4)),
        [Distance relative to $norm(c)$], ..col.map(r => pc(r.at("distance / norm of c"), d: 2)),
      )
    },
  ),
  caption: [Deep SVDD. Top left: the loss, i.e. the mean squared distance to the centre. Top right: test scores by class. Bottom left: learned representation of 10,000 test users (first two principal components); the red cross is the centre. Bottom right: the collapse check on the test users.],
) <fig-svdd>

*Result.* Test PR-AUC #pr("svdd"), rank seven of nine: below its shallow relative, the One-Class SVM (#pr("svm")), and well below PCA and the autoencoder. In the repeat run it reached #rep("svdd", "PR-AUC"), rank six.

*Why it disappoints.* @fig-svdd shows the reason. The loss falls by several orders of magnitude, and at the end the average test user lies within #pc(calc.max(..col.map(r => r.at("distance / norm of c"))), d: 2) of the centre's norm.
The safeguards rule out the exact collapse, but the representation shrinks almost to a point. The remaining tiny distances still carry
signal, since churners pile up at the right end, but much of the information is gone. The objective rewards mapping _everyone_ to the centre, whereas a reconstruction
error must keep whatever is needed to describe a user. That is an advantage here.

*What we tried, and what is next.* Pretraining, a smaller learning rate and earlier stopping did not prevent the shrinking. The next step would be the paper's _soft-boundary_ objective, which penalises only
users outside a learned radius and therefore stops pulling on those already inside.

== Stability across random seeds

#let stab(m, c) = f(val(st("Seed stability (validation)"), methods.at(m), "('val PR-AUC', '" + c + "')"))
#let stab2(m, c) = f(val(N.repeat.at("Seed stability (validation)"), methods.at(m), "('val PR-AUC', '" + c + "')"))
Three single fits with different seeds give a validation PR-AUC of #stab("iforest", "min")–#stab("iforest", "max") for the Isolation Forest,
#stab("gmm", "min")–#stab("gmm", "max") for the GMM and #stab("svdd", "min")–#stab("svdd", "max") for Deep SVDD (#stab2("svdd", "min")–#stab2("svdd", "max") in the repeat run). LOF, DBSCAN, the One-Class SVM and the autoencoder vary by a standard deviation of at most
#f(calc.max(..("lof", "db", "svm", "ae").map(m => val(st("Seed stability (validation)"), methods.at(m), "('val PR-AUC', 'std')")))), and the z-score and PCA do not depend on the seed at all. A difference of a few hundredths between two single fits therefore means nothing, which is why we use ensembles for the unstable methods.

= Results and comparison <sec-results>

== Summary

#let r2(k) = val(st("R2 in DBSCAN's 10 components"), k, "R² in DBSCAN's 10 components")
#let best(col) = calc.max(..methods.values().map(m => val(N.main, m, col)))
#let cell(m, col, d) = { let v = val(N.main, m, col); if v == best(col) [*#f(v, d: d)*] else [#f(v, d: d)] }
// The rule's top 5% is a random draw from its tied users: expected counts.
#let flag5 = cm("pca").TP + cm("pca").FP
#let rule-tp = S.rule_precision * flag5
#let ranked = methods.keys().sorted(key: m => -main(m, "PR-AUC"))
#tbl(
  columns: (1fr,) + (auto,) * 10, align: (left,) + (center,) * 10, size: 7.8pt, inset: (x: 3.6pt, y: 3.4pt), label: <tab-main>,
  caption: [Test results of the nine tuned methods on all features, sorted by PR-AUC; best value of each column in bold (for the time, lower is better). P, R: precision and recall. Accuracy, P, R and F1 are for flagging the top 5%. Time is fitting plus scoring, for all three seeds where an ensemble is used. The rule gives all the users it flags the same score, so its top 1% and 5% are expected values over random tie-breaking.],
  head([Method], [PR-AUC], [95% interval], [ROC-AUC], [P\@1%], [P\@5%], [R\@5%], [F1], [Accur.], [Silh.], [Time (s)]),
  ..for m in ranked {
    let n = methods.at(m)
    (n, cell(n, "PR-AUC", 3), ci(m), cell(n, "ROC-AUC", 3), cell(n, "precision@1%", 2), cell(n, "precision@5%", 2), cell(n, "recall@5%", 2),
     cell(n, "F1 (top 5%)", 2), cell(n, "accuracy (top 5%)", 3), cell(n, "silhouette (flagged vs normal)", 2),
     if m == "mad" [*#secs(m)*] else [#secs(m)])
  },
  table.hline(stroke: 0.8pt + accent),
  [_Consensus of the nine_ (@sec-agree)], f(consensus.at("PR-AUC")), [–], f(consensus.at("ROC-AUC")), f(consensus.at("precision@1%"), d: 2), f(consensus.at("precision@5%"), d: 2),
  f(consensus.at("recall@5%"), d: 2), f(consensus.at("F1 (top 5%)"), d: 2), f(consensus.at("accuracy (top 5%)")), [–], [–],
  [_Rule: auto-renewal off_ (@sec-rule)], f(rule.at("PR-AUC")), [–], f(rule.at("ROC-AUC")), f(S.rule_precision, d: 2), f(S.rule_precision, d: 2),
  f(rule-tp / S.test_churners, d: 2), f(2 * rule-tp / (flag5 + S.test_churners), d: 2), f(1 - (flag5 + S.test_churners - 2 * rule-tp) / S.test_users), [–], [–],
  [_Random ranking_], f(base), [–], [0.500], f(base, d: 2), f(base, d: 2), [0.05], f(val(st("Main (test)"), "Baseline: random ranking (expected)", "F1 (top 5%)"), d: 2),
  f(val(st("Main (test)"), "Baseline: random ranking (expected)", "accuracy (top 5%)")), [–], [–],
  [_Predict "no churn" for all_], [–], [–], [–], [–], [–], [–], [–], f(1 - base), [–], [–],
)

#let spe-skip = ("completion_ratio", "secs_per_play", "skip_ratio").map(k => spe(k, "share of SPE (flagged)")).sum()
*PCA-SPE is the best single detector* (@tab-main). The intervals are 95% bootstrap intervals from 1,000 resamples of the test users (@fig-boot). PCA's interval lies above every other method's. In the
paired comparison, on the same resamples, the autoencoder's PR-AUC is lower by #f(-S.diff) (95% interval #f(-S.diff_high) to #f(-S.diff_low)).
The autoencoder, the Isolation Forest and the GMM overlap and share second place. The One-Class SVM and the z-score overlap as
well and form a third group. Deep SVDD overlaps the z-score but lies just below the One-Class SVM. DBSCAN and LOF come last.

#figure(
  kind: image,
  grid(columns: (0.9fr, 1.1fr), gutter: 14pt, align: horizon,
    part("cmp_bootstrap"),
    align(left)[
      #set text(size: 9.6pt)
      #takeaway[
        *Why does PCA win on churn?* The SPE is a sum over the features, so we split it for the top 1% of the test users. #pc(spe-skip) of it comes from three views of skipping (completion ratio, seconds per play, skip ratio), which the components
        normally explain well: these users break the usual pattern. Another #pc(spe("last_plan_days", "share of SPE (flagged)") + spe("n_free_txn", "share of SPE (flagged)")) comes from plan length and free transactions, which the components barely represent (about a quarter of the variance).
        The contract part is the likely link to churn: flagged users with a long plan churn far more often (#pc(sign("long last plan (> 30 days)", "churn rate"))) than heavy skippers (#pc(sign("heavy skipper (skip ratio > 0.5)", "churn rate"))).
      ]
    ],
  ),
  caption: [Test PR-AUC with 95% bootstrap intervals. The dashed line is a random ranking.],
) <fig-boot>

== ROC and precision-recall curves

#figure(kind: image, part("cmp_roc_pr"), caption: [ROC (left) and precision-recall curves (right) on the test split. AP is the PR-AUC.]) <fig-roc>

The ROC curves lie close together (@fig-roc): the six best methods have a ROC-AUC between #roc("mad") and #roc("pca"). The precision-recall curves separate the methods, and they do so at the
_top_ of the ranking. PCA's precision climbs to about 0.5 at 10–20% recall, whereas the z-score, LOF and DBSCAN stay at about 0.25 or below. Deep SVDD starts higher but falls to about 0.2 after the first few percent of recall. Beyond 40% recall the better methods merge. A user of the system would notice
only the top, which is why PR-AUC and precision\@1% are our main metrics.

== Confusion matrices and the trade-off between metrics

#let mini(m) = {
  let c = cm(m)
  let g(v, hi) = table.cell(fill: shade(calc.min(1, v / hi)), text(fill: ink(v / hi), int(v)))
  set text(size: 7.6pt)
  align(center, stack(
    spacing: 4pt, text(weight: "bold", methods.at(m)),
    table(
      columns: (auto, 1fr, 1fr), align: center + horizon, inset: 3.6pt, stroke: 0.4pt + luma(210),
      [], [not fl.], [flagged],
      [renew], g(c.TN, 26010), g(c.FP, 2600), [churn], g(c.FN, 26010), g(c.TP, 900),
    ),
  ))
}
#figure(
  kind: image,
  grid(columns: (1fr,) * 3, gutter: 10pt, row-gutter: 11pt, ..ranked.map(mini)),
  caption: [Confusion matrices on the test split when each method flags its top 5% (#int(cm("pca").TP + cm("pca").FP) users). Rows: true class; columns: decision. Each column has its own colour scale.],
) <fig-conf>

PCA catches #cm("pca").TP of the #int(S.test_churners) churners with #cm("pca").FP renewers flagged, and the z-score catches #cm("mad").TP with #int(cm("mad").FP) (@fig-conf). In terms of a control
chart, PCA has a power of #pc(cm("pca").TP / S.test_churners, d: 1) at a false-alarm rate of #pc(cm("pca").FP / (S.test_users - S.test_churners), d: 1), where "false" refers to churn only: a flagged renewer may still be truly unusual. The metrics pull in different directions:

- *Accuracy is misleading.* Every method scores below the #f(1 - base) of the trivial rule "nobody churns", because most flagged users renew. When the class of interest is rare, a rule that never flags anyone looks good on accuracy.
- *Precision against recall.* Flagging 5% leaves most churners undetected (recall at most #f(best("recall@5%"), d: 2)). Flagging more would raise recall and lower precision. The right point depends on the cost of
  contacting a user compared with the cost of losing one.
- *ROC-AUC against PR-AUC.* By ROC-AUC, PCA (#roc("pca")) and the Isolation Forest (#roc("iforest")) are nearly tied. PR-AUC separates them (#pr("pca") and #pr("iforest")), because only it depends on how pure the top is.
- *Churn against separation.* The silhouette is highest for the Isolation Forest (#sil("iforest")) and LOF (#sil("lof")), which flag remote groups, and only #sil("pca") for PCA. Being far from the bulk and being a churner are different things.
- *Precision depends on the base rate.* #let tpr = cm("pca").TP / S.test_churners
  #let fpr = cm("pca").FP / (S.test_users - S.test_churners)
  With #pc(base) churners, PCA's precision at 5% is #pc(cm("pca").TP / (cm("pca").TP + cm("pca").FP)). If only 1% of the users churned and PCA kept the same power and false-alarm rate, Bayes' rule would give a precision of about #pc(tpr * 0.01 / (tpr * 0.01 + fpr * 0.99)): more than nine of ten alarms would be false. This is the base-rate fallacy, and it is why a rarer target needs a much lower false-alarm rate.
- *Quality against cost.* PCA takes #secs("pca") seconds and the autoencoder #secs("ae").

== What payments contribute, and a simple rule <sec-rule>

#let bt = N.behaviour
*Without payment features little of the churn signal is left*: PR-AUC #span(bt, "PR-AUC") and ROC-AUC #span(bt, "ROC-AUC", d: 2). What is left comes mainly from the profile, since listening alone ranks churners at random (@tab-ablation). The detectors do find behavioural anomalies, but these say little about churn, as the exploratory analysis suggested.

*A one-line rule is hard to beat.* "Auto-renewal is off" flags #pc(S.rule_flags, d: 1) of the test users, of whom #pc(S.rule_precision, d: 1) churn, and reaches a PR-AUC of #f(rule.at("PR-AUC")), above every detector. The rule uses what the
labels taught us in the exploratory analysis, while the detectors never see a label in training. At the top of the list the rule is strong too: the users it flags are tied, and #pc(S.rule_precision) of any random part of them churn on average. The autoencoder (precision\@1% #p1("ae"), 95% interval #p1ci("ae")) and PCA (#p1("pca"), #p1ci("pca")) are not
clearly better. The Isolation Forest is lower (#p1("iforest")), but its interval (#p1ci("iforest")) just reaches the rule's value; the other six methods are worse. Only the consensus of all nine (@sec-agree) has a clearly purer top 1% (#f(consensus.at("precision@1%"), d: 2)). So anomaly detection does not replace a churn model. We use it for the anomalies that have nothing to do with churn.

== Do the methods agree? <sec-agree>

#let sp = st("Spearman of test scores")
#let ja = st("Jaccard overlap of top 1%")
#let short = ("z-score", "LOF", "DBSCAN", "Isol. F.", "GMM", "OC-SVM", "PCA", "Autoenc.", "D. SVDD")
#figure(
  kind: image,
  {
    set text(size: 7.8pt)
    table(
      columns: (auto,) + (1fr,) * 9, align: center + horizon, inset: (x: 2pt, y: 4pt), stroke: 0.4pt + white,
      [], ..short.map(s => [*#s*]),
      ..for (i, a) in methods.values().enumerate() {
        (
          table.cell(align: left)[*#short.at(i)*],
          ..for (j, b) in methods.values().enumerate() {
            if i == j { (table.cell(fill: luma(235))[],) } else if j > i { (heat(val(sp, a, b), 0.2, 1, d: 3),) } else { (heat(val(ja, a, b), 0, 0.6, d: 3),) }
          },
        )
      },
    )
  },
  caption: [Agreement of the methods on the test split. Above the diagonal: Spearman correlation of the scores. Below: Jaccard overlap $abs(A inter B) \/ abs(A union B)$ of the top-1% sets.],
) <fig-agree>

The methods order users alike but disagree on the extremes (@fig-agree). The median Spearman correlation is #f(N.pairs.spearman.median, d: 2), with a maximum of #f(N.pairs.spearman.max, d: 2) between the z-score and the GMM. Yet the median overlap of the
top-1% sets is only #f(N.pairs.jaccard.median, d: 2). LOF ranks all users most differently, because it divides by the density of the user's own neighbours: even with a large $k$, a user in an evenly sparse region is not flagged. Among the top 1%, however, it overlaps with PCA more than any other method (#f(val(ja, methods.lof, methods.pca), d: 2)).

#let rep-nine = N.repeat.at("Churn rate by number of methods flagging (top 5%)").rows.at(9)
This disagreement is useful. The *consensus score*, the mean percentile rank over the nine methods, reaches a PR-AUC of #f(consensus.at("PR-AUC")), close to PCA, and the highest precision\@1%, #f(consensus.at("precision@1%"), d: 2). It does so without anyone having to know in advance which method is best.
Agreement is also a measure of confidence (@tab-votes): the churn rate climbs from #pc(votes(0), d: 1) when no method flags a user to #pc(votes(5), d: 1) with five and #pc(votes(8), d: 1) with eight. It is lower for the
#str(calc.round(votes(9, c: "users"))) users flagged by all nine (#pc(votes(9)), 95% interval #pc(votes(9, c: "95% low")) to #pc(votes(9, c: "95% high"))). This group is small. The repeat run (#pc(rep-nine.churn_rate) of #calc.round(rep-nine.users)) scores the same test users with seven identical detectors, so it is not independent evidence, and we draw no conclusion from the drop.

#let vt = st("Churn rate by number of methods flagging (top 5%)").rows
#tbl(
  columns: (auto,) + (1fr,) * 10, align: (left,) + (center,) * 10, size: 8pt, inset: (x: 3pt, y: 3.4pt), label: <tab-votes>,
  caption: [Churn rate of the test users by the number of methods that flag them (top 5% each), with 95% Wilson intervals.],
  head([Methods], ..vt.map(r => r.at("flagged by"))),
  [Users], ..vt.map(r => int(r.users)),
  [Churn rate], ..vt.map(r => heat(r.churn_rate, 0, 0.6)),
  [95% interval], ..vt.map(r => [#f(r.at("95% low"), d: 2)–#f(r.at("95% high"), d: 2)]),
)

== Robustness checks

#let sens = st("Anchor-after-March sensitivity").rows
#let long = st("Short-history sensitivity")
*Memberships that run beyond March.* For #pc(S.late_share) of the test users the anchor lies after March, so all their March logs are used, and they churn more (#pc(S.late_churn, d: 1) against #pc(S.other_churn, d: 1)). Could this be a remaining leak?
Without these users no method's PR-AUC changes by more than #f(calc.max(..sens.map(r => calc.abs(r.at("PR-AUC (without them)") - r.at("PR-AUC (all test users)"))))). Within the group, the behaviour-only scores, which contain the March logs, rank churners no better than chance
(ROC-AUC #span(st("Within-group ROC-AUC (late anchor)"), "behaviour-only: within late-anchor", d: 2)). A leak would produce the opposite, so this group does not drive the results.

*Short histories.* Users with fewer than five active days are hardly observed. On the #pc(S.long_test, d: 1) of test users with at least five, every method's PR-AUC is _higher_; PCA reaches #f(val(long, methods.pca, "PR-AUC (>= 5 active days)")) against a random #f(val(long, methods.pca, "random (>= 5 active days)")). The results do not rest on short histories.

*Repetition.* An earlier run of the same detectors on another Kaggle machine gave exactly the same results for seven methods. The two neural networks differ: there the autoencoder has a PR-AUC of #rep("ae", "PR-AUC") (here #pr("ae")) and Deep SVDD one of #rep("svdd", "PR-AUC") (here #pr("svdd")). Deep SVDD changes places with the z-score; the order of the other methods and our conclusions stay the same.

#let n-flagged = range(4).map(c => kind("users", c)).sum()
= Who are the anomalies? <sec-kinds>

*Procedure.* Each fitted detector scores all #int(S.users) users. The 1% with the highest consensus score, #int(n-flagged) users, are our anomalies. We group them with K-means, which assigns each user to the nearest of $k$
centres and moves the centres to the mean of their users until nothing changes. Groups are described with the original features and with fixed, readable _signs_, such as "a day with more than 24 h logged". Churn plays no part in forming the groups.

// Flagged users with a day above 20 h: all in kind 1, so the rest of that kind follows by subtraction.
#let heavy = sign("heavy day (> 20 h)", "flagged users")
#let heavy-churn = sign("heavy day (> 20 h)", "churn rate")
#assert(calc.abs(kindsign("heavy day (> 20 h)", 1) * kind("users", 1) - heavy) < 1)
#let rest = kind("users", 1) - heavy
#let rest-churn = (kind("churn rate", 1) * kind("users", 1) - heavy-churn * heavy) / rest
// The same split in the repeat run.
#let rep-kind(key) = val(N.repeat.at("Finer cluster profile"), key, "cluster 1")
#let rep-heavy(c) = val(N.repeat.at("Sign kinds (flagged)"), "heavy day (> 20 h)", c)
#let rep-rest-churn = (rep-kind("churn rate") * rep-kind("users") - rep-heavy("churn rate") * rep-heavy("flagged users")) / (rep-kind("users") - rep-heavy("flagged users"))
#let km = st("K-means silhouette on flagged users").rows
*Grouping.* The silhouette prefers two groups (#f(km.at(0).silhouette, d: 2)): a large one, and a smaller one of barely active users. Because the large group mixes contract and listening anomalies, we also split more finely. We searched $k$ = 4 to 8 for small kinds and took the best of these, $k$ = 4. Its silhouette is low (#f(km.at(2).silhouette, d: 2), against #f(km.at(1).silhouette, d: 2) for $k$ = 3), so @tab-kinds should be read as a description of overlapping types, not as sharp clusters.

#tbl(
  columns: (1.5fr, 1fr, 1fr, 1fr, 1fr, 1fr), align: (left,) + (center,) * 5, label: <tab-kinds>,
  caption: [The four kinds of anomaly in the consensus top 1%, compared with all other users. Medians, unless a share is given.],
  head[][Contract anomalies][Extreme listeners, corrupt logs][Barely active users][One-day skippers][Not flagged],
  ..{
    let prof = st("Finer cluster profile")
    let cols = ("cluster 0", "cluster 1", "cluster 2", "cluster 3", "not flagged")
    let line(name, key, show_) = (name, ..cols.map(c => show_(val(prof, key, c))))
    let signs = st("Finer clusters: signs")
    let share(name, key) = (name, ..cols.map(c => { let x = val(signs, key, c); pc(x, d: if x > 0 and x < 0.01 { 1 } else { 0 }) }))
    let nonflag = S.users - n-flagged
    ([Users], ..range(4).map(c => int(kind("users", c))), int(nonflag))
    line([*Churn rate*], "churn rate", x => [*#pc(x)*])
    line([Active days], "days_active", x => f(x, d: 0))
    line([Listening per active day], "mean_daily_secs", x => if x < 60 [#f(x, d: 0) s] else if x < 3600 [#f(x / 60, d: 0) min] else [#f(x / 3600, d: 1) h])
    line([Songs per active day], "mean_daily_plays", x => f(x, d: if calc.fract(x) == 0 or x > 20 { 0 } else { 1 }))
    line([Skip ratio], "skip_ratio", x => f(x, d: 2))
    line([Transactions], "n_transactions", x => f(x, d: if calc.fract(x) == 0 or x > 20 { 0 } else { 1 }))
    line([Length of last plan (days)], "last_plan_days", x => f(x, d: 0))
    share([Share: last plan > 30 days], "long last plan (> 30 days)")
    share([Share: auto-renewal off], "auto-renew off")
    share([Share: ≥ 3 payment methods], ">= 3 payment methods")
    share([Share: a day above 20 h], "heavy day (> 20 h)")
    share([Share: a day above 24 h], "corrupt day (> 24 h logged)")
    share([Share: replays few songs], "looping (unique-song ratio < 0.3)")
  },
)

+ *Contract anomalies* hold long one-off plans without auto-renewal, often with several payment methods. They listen somewhat less than the users who are not flagged, and as a group they churn most.
+ *Extreme listeners and corrupt logs* listen for more than eight hours on a median day. More than half have days above 20 hours, #pc(kindsign("corrupt day (> 24 h logged)", 1)) have impossible days, and #pc(kindsign("looping (unique-song ratio < 0.3)", 1)) replay few songs: bots, shared accounts,
  devices left playing, or logger faults. *This group mixes two populations.* All #int(heavy) flagged users with a day above 20 hours are in it, and only #pc(heavy-churn) of them churn. The other #int(rest) churn at about #pc(rest-churn),
  about as much as the contract anomalies (repeat run: #pc(rep-heavy("churn rate")) and #pc(rep-rest-churn)). Since #pc(kindsign("long last plan (> 30 days)", 1)) of the group have a last plan of more than 30 days and #pc(kindsign("auto-renew off", 1)) have auto-renewal off, contracts are the likely reason here too. The truly extreme listeners mostly stay.
+ *Barely active users* appear on one or two days and listen for a few minutes.
+ *One-day skippers* open the application once, skip every song and leave. Most of them renew all the same.

#figure(kind: image, part("char_tsne"), caption: [t-SNE map of the #int(n-flagged) flagged users and 4,000 others. Left: the two K-means groups, the large one in blue and the barely active users in orange; users who are not flagged in grey. Right: the same map with churners in orange.]) <fig-tsne>

*The map.* t-SNE @tsne places users in two dimensions so that neighbours stay neighbours; distances between far-apart groups have no meaning. In @fig-tsne a dense group of flagged users at the bottom consists almost only of churners, most likely the contract anomalies.
The flagged group at the right edge mostly renews. Churners also appear all over the grey area of unflagged users: many people who leave are not unusual at all, and this limits what any detector can reach on churn.

*Signs explain, but do not replace, the detectors.* #pc(S.sign_flagged, d: 1) of the flagged users show at least one sign, so nearly every flag can be explained in words. But #pc(S.sign_others) of the other users show one too, so the signs alone would flag most of the population.
Among the flagged users, churn differs strongly between signs: #pc(sign("long last plan (> 30 days)", "churn rate")) with a long last plan and #pc(sign("auto-renew off", "churn rate")) with auto-renewal off, but only #pc(sign("corrupt day (> 24 h logged)", "churn rate")) with corrupt days.

*Caution.* #pc(S.short_flagged) of the flagged users have fewer than five active days, against #pc(S.short_others) of the others, so part of "unusual" means "hardly observed". In the repeat run the four kinds and their order by size were the same, but the churn rate of the
extreme listeners moved from #pc(kind("churn rate", 1)) to #pc(val(N.repeat.at("Finer cluster profile"), "churn rate", "cluster 1")). Its exact value should not be relied on.

= Beyond the requirements

== Synthetic anomalies with a known type <sec-injected>

Churn cannot tell us whether a detector finds _behavioural_ anomalies. We therefore create some. We copy random test users and change only what defines one kind of anomaly (@tab-kindsdef). All dependent features are recomputed, so that no injected user contradicts itself
(#f(S.violations, d: 0) violations of our consistency rules). There are #f(S.n_injected, d: 0) users per kind, and everything is repeated with five seeds. The detectors are those already fitted; nothing is tuned on the injected users.

#tbl(
  columns: (auto, 1fr), label: <tab-kindsdef>, caption: [Definition of the injected anomalies. All other features keep the values of a real user.],
  head[Kind][What is changed],
  [Bot], [400–800 plays a day, at most 5% different songs, active every day with almost no variation],
  [Heavy skipper], [90–100% of songs skipped, almost none completed, 5–20 seconds per play],
  [Payment irregular], [at least half of the transactions free, at most 30% of the list price paid, 4–6 payment methods, 3–8 expiries before the transaction date],
  [Data error], [3–9 days with more than 24 hours logged],
  [Super-fan], [18–22 hours of ordinary listening every day],
)

#let ij = st("Injected: ROC-AUC")
#let ic = st("Injected: caught")
#let kinds = ("bot", "heavy skipper", "payment irregular", "data error", "super-fan", "mean")
#let by-inj = methods.keys().sorted(key: m => -val(ij, methods.at(m), "mean"))
#figure(
  kind: image,
  {
    set text(size: 7.9pt)
    table(
      columns: (auto,) + (1fr,) * 12, align: center + horizon, inset: (x: 2pt, y: 3.8pt), stroke: 0.4pt + white,
      [], table.cell(colspan: 6)[*ROC-AUC, injected against real users*], table.cell(colspan: 6)[*Share caught at the top-5% threshold*],
      [], ..(kinds + kinds).map(k => text(size: 7pt, if k == "mean" [*mean*] else { k })),
      ..for m in by-inj {
        let n = methods.at(m)
        (table.cell(align: left)[#n], ..kinds.map(k => heat(val(ij, n, k), 0.75, 1, d: 3)), ..kinds.map(k => heat(val(ic, n, k), 0, 1, d: 3)))
      },
    )
  },
  caption: [Detection of the injected anomalies (mean of five seeds), sorted by mean ROC-AUC. Light cells are blind spots.],
) <fig-inj>

*Every method separates the injected users well on average*, with a mean ROC-AUC of #span(ij, "mean", d: 2) (@fig-inj). But each has a blind spot, and the ranking differs from the one on churn:
- *LOF, last on churn, is first here*, and it catches #caught("lof", "mean") of the injected users.
- *The Isolation Forest, third on churn, is the weakest.* At its threshold it catches only #caught("iforest", "data error") of data errors and #caught("iforest", "super-fan") of super-fans. A likely reason is that these differ from normal in a few features only, which a tree that splits on random features rarely picks.
- *Heavy skippers* escape the z-score, the autoencoder and partly the Isolation Forest and the GMM. Real one-day skippers exist in the training data (@sec-kinds), so such values are not new to these models.
- *PCA* does well on both tasks: first on churn, and here close to the best (#inj("pca", "mean") against #inj("lof", "mean")).

A detector that is good at predicting churn is thus not necessarily good at finding unusual users. Had we evaluated on churn alone, we would have discarded LOF.

== Scalability

A monitoring system must rescore millions of users. We timed the fit of each tuned method on 5,000 to #int(val(N.eda.splits, "train", "users")) users (median of three fits; @fig-scale). On log-log axes a slope $b$ means that time grows as $n^b$.

#figure(
  kind: image,
  grid(columns: (1.45fr, 1fr), gutter: 8pt, align: horizon,
    part("bonus_scalability"),
    {
      set text(size: 8pt)
      table(
        columns: (1fr, auto, auto), align: (left, center, center), inset: (x: 4pt, y: 3.4pt), stroke: (x, y) => (bottom: 0.4pt + luma(200)),
        head[Method][Slope][Fit, all users (s)],
        ..for r in st("Scalability slopes").rows { (r.row, f(r.at("slope (below the cap)"), d: 2), f(r.at("seconds at 85,737"), d: 1)) },
      )
    },
  ),
  caption: [Fit time against the number of training users. Hollow markers: sizes above the cap at which a method uses a random subsample (LOF and GMM 30,000, DBSCAN 20,000, One-Class SVM 10,000 users). Slopes are fitted below the cap. Ensemble methods are timed for one member.],
) <fig-scale>

The cost of the One-Class SVM (slope #slope("One-Class SVM")) and DBSCAN (#slope("DBSCAN")) grows fastest, and only their caps keep them affordable. The z-score, PCA, GMM and Isolation Forest fit in under a second. The slope of the networks is below 1 because early stopping changes the number of epochs.
The best churn detector, PCA, is also among the fastest: about #f(val(st("Scalability slopes"), "Autoencoder (1 network)", "seconds at 85,737") / val(st("Scalability slopes"), "PCA (SPE)", "seconds at 85,737"), d: 0) times faster than one autoencoder.

= Discussion and conclusions

== Answers to the three questions

*1. Can unusual subscribers be found, and which method is best?* Yes. Anomalies of a known type are separated from real users with a mean ROC-AUC of #span(ij, "mean", d: 2). We choose *PCA with the SPE statistic* as the best single method, for four reasons: it has the highest PR-AUC on churn, and its
interval lies above all others; it is close to the best on the injected anomalies (mean ROC-AUC #inj("pca", "mean") against #inj("lof", "mean") for LOF); it is deterministic, whereas the networks and mixtures depend on the seed; and it fits in under a second. Its weakness is that it is sensitive to the number of components. More
complex models did not help on churn: neither the autoencoder nor Deep SVDD beat it. On the injected anomalies Deep SVDD is slightly ahead of it (#f(val(ij, methods.svdd, "mean")) against #f(val(ij, methods.pca, "mean"))).

*2. What kinds of anomalies are there?* Contract anomalies, extreme listeners and corrupt logs, barely active users, and one-day skippers (@sec-kinds).

*3. Do they line up with churn?* Partly. The best detector is #lift("pca") times better than chance, and agreement between methods raises the churn rate from #pc(votes(0)) to about half. But the signal comes from payments. Unusual _listening_ hardly predicts churn.

== Practical recommendations for KKBox

- *Run a small team of detectors, not one.* Use PCA-SPE as the main detector; add LOF, which is best on the injected kinds, heavy skippers included; and add the GMM, which is fast, catches bots, payment irregulars and data errors, and shares little of PCA's top 1% (Jaccard #f(val(ja, methods.gmm, methods.pca), d: 2)).
- *Use agreement as the alarm level.* A user flagged by many methods deserves attention first.
- *Send each kind to the right team.* Any flagged user with an unusual contract goes to retention, ideally before the long plan ends; corrupt days go to engineering; users with days above 20 hours, who mostly stay, go to fraud detection or, if genuine, to a loyalty programme; barely active users get help with their first steps.
- *For churn itself, start from auto-renewal.* One rule on this field beats every detector on PR-AUC. Encouraging users to switch it on is a natural intervention to test, but our data shows an association, not that it would cause fewer users to leave.

== Unsuccessful attempts

Most of the work went into getting the data right. @tab-attempts lists what failed and what we learned from it.

#let leak-max = calc.max(..st("Leak-free vs leaky (test)").rows.map(r => r.at("leaky PR-AUC") - r.at("leak-free PR-AUC")))
#let first(m) = f(val(N.first.at("Main (test)"), methods.at(m), "PR-AUC"))
#tbl(
  columns: (1fr, 1.5fr, 1.35fr), label: <tab-attempts>, caption: [Attempts that failed or were replaced.],
  head[Attempt][What went wrong][What we did],
  [Features from the whole March window], [They contained the renewal itself. The Isolation Forest's PR-AUC was #lk("iforest", "leaky PR-AUC") instead of #pr("iforest").], [Leak-free window per user (@sec-leak).],
  [Imputing before scaling], [Age stayed in years and dominated all distances. The autoencoder led with #first("ae"), and PCA had #first("pca").], [Scale first, then impute. The autoencoder fell to #pr("ae") and PCA (#pr("pca")) took the lead.],
  [Sampling with the database's reservoir sampler], [It favoured the start of the file, where churners are listed: 25% churn instead of 9%.], [Sampling by a hash of the user ID, with an automatic check of the churn rate.],
  [Splitting by row position], [The database returned rows in a different order on each run, so the splits differed.], [Rows are sorted by user before splitting.],
  [Deep SVDD without pretraining], [Validation PR-AUC #grid-pr("search_svdd", rep_dim: 32, lr: 0.001, pretrain_epochs: 0) against #grid-pr("search_svdd", rep_dim: 32, lr: 0.001, pretrain_epochs: 20) with it.], [Pretraining as an autoencoder.],
  [Single-seed tuning], [Seed noise was as large as the differences between settings.], [Means and ensembles of three seeds.],
)

#let half = st("Bootstrap 95% intervals (test)").rows.map(r => (r.at("PR-AUC 97.5%") - r.at("PR-AUC 2.5%")) / 2)
== Limitations <sec-limits>

- *Churn is a proxy.* It measures only one consequence of being unusual. The injected anomalies are independent of it, but they reflect our own idea of what an anomaly looks like.
- *Tuning used labels.* The settings, including PCA's number of components, were chosen by validation PR-AUC. In a deployment without labels the results would probably be somewhat lower.
- *The test split is not untouched.* Earlier versions of the pipeline (@tab-attempts) were scored on the same test users, although no setting was chosen on them.
- *A short window.* Listening is observed for a median of #f(S.observed_days, d: 0) days in a single month, so seasonal effects and slow changes are invisible.
- *Subsamples.* LOF, DBSCAN, the GMM and the One-Class SVM are fitted on part of the training data.
- *Redundant inputs.* A missing age is marked by two almost identical columns, our own flag and the imputer's indicator, so it counts about twice in the distances. The flag "has a transaction" is 1 for every user and carries no information. We did not test how much removing them would change the results.
- *Uncertainty.* A PR-AUC on the test split is uncertain by about ±#f(calc.min(..half))–#f(calc.max(..half)), and precision\@1% rests on 286 users, so neighbours in the ranking should not be separated.

== What we learned

- *Ask when each value was known.* Our first results were good because the features contained the outcome. High scores raised the suspicion, but only the dates of the transactions proved it.
- *Look at the numbers that enter the model, not only at the code.* The scaling mistake was easy to see in the spread of the inputs (@sec-prep), once we looked.
- *Repeat before believing.* Single fits of Deep SVDD range from #stab("svdd", "min") to #stab("svdd", "max") on validation in one run and from #stab2("svdd", "min") to #stab2("svdd", "max") in the other. One lucky fit would have put it level with PCA.
- *Compare with a simple rule.* "Auto-renewal is off" beats all nine detectors on churn. Without this comparison we would have overrated them.
- *Do not judge on one yardstick.* On churn alone we would have dropped LOF, which is the best method on the injected anomalies.

== Conclusion

Unusual subscribers can be found, explained in plain words and sorted by confidence without any label for training. A simple linear method, long used to monitor industrial processes, lines up with churn better than deep networks on our data. But the largest change in our results
came not from the choice of model but from a data error: the leak moved the PR-AUC by up to #f(leak-max, d: 2), while the best and the worst model differ by #f(main("pca", "PR-AUC") - main("lof", "PR-AUC"), d: 2). A scaling mistake
had smaller effects, yet it changed which method came first.

#heading(numbering: none)[References]
#set text(size: 8.8pt)
#set par(leading: 0.5em, spacing: 0.65em)
#bibliography("references.yml", title: none, style: "ieee")
#set text(size: 10.4pt)
#set par(leading: 0.6em, spacing: 0.85em)

#pagebreak(weak: true)
#counter(heading).update(0)
#set heading(numbering: "A.1", supplement: [Appendix])
= Reproducibility

The code is in the accompanying notebook, `anomaly_detection.ipynb`, and in the Python package `src/`, at #link("https://github.com/flamingkraken/Anomaly_Detection_Final_Project"). All results here come from one run of the whole notebook on Kaggle (commit #raw(N.run), seed 42), on the
original competition data. The figures are the images of that run, some of them cropped to the panels discussed. The numbers in the text and tables are read by a script from the outputs of that run. The only exceptions are approximate values read off a chart ("about") and the churn rate of the discarded database sample, which comes from an earlier run. In line with the competition rules, neither the data nor any user ID is included.

*Remaining differences between machines.* The "repeat run" is an earlier run of the same detectors and settings (commit `25dc965`). The features, the split and the results of seven of the nine methods are identical in both. The two neural networks run on one thread in double precision with fixed seeds, but still differ slightly between processors.

= Complete hyperparameter grids

All values are PR-AUC on the validation split (random: #f(base)); the chosen setting is in bold. Values of the Isolation Forest, the GMM, the autoencoder and Deep SVDD are means of three seeds.

#let gridtable(title, cols, rows) = block(breakable: false, width: 100%)[
  #set text(size: 7.9pt)
  #set par(justify: false)
  *#title*
  #v(-0.4em)
  #table(columns: cols, inset: (x: 4pt, y: 2.8pt), align: (left,) + (center,) * 12, stroke: (x, y) => (bottom: 0.4pt + luma(200)), ..rows)
]
#let g(name, ..p) = {
  let s = setting(name, p.named())
  let v = f(s.at("val PR-AUC"))
  if s == st(name).rows.at(0) [*#v*] else { v }
}
#columns(2, gutter: 14pt)[
  #gridtable("Robust z-score", (1fr, auto, auto, auto), (
    head[Aggregation][mean][top 3][max], [PR-AUC], ..("mean", "top3", "max").map(a => g("search_mad", agg: a)),
  ))
  #let ks = (10, 20, 50, 100, 200, 400, 800, 1600, 3200, 6400)
  #gridtable("LOF", (1fr,) + (auto,) * 5, (
    head([$k$], ..ks.slice(0, 5).map(k => [#int(k)])), [PR-AUC], ..ks.slice(0, 5).map(k => g("search_lof", n_neighbors: k)),
    ..([$k$], ..ks.slice(5).map(k => [#int(k)])).map(c => table.cell(fill: accent, text(fill: white, weight: "bold", c))), [PR-AUC], ..ks.slice(5).map(k => g("search_lof", n_neighbors: k)),
  ))
  #let fac = (0.5, 0.75, 1, 1.5, 2, 3, 4, 6)
  #let eps(kn, a) = calc.round(kn * a, digits: 3)
  #gridtable([DBSCAN ($epsilon$ as a multiple of the knee)], (1fr, auto, auto), (
    head[$epsilon$ / knee][MinPts = 10][MinPts = 25],
    ..for a in fac { ([#a], ..((10, S.knee10), (25, S.knee25)).map(((ms, kn)) => {
      let hit = st("search_db").rows.filter(r => r.min_samples == ms and calc.abs(r.eps - eps(kn, a)) < 0.002)
      assert(hit.len() == 1)
      if hit.at(0) == st("search_db").rows.at(0) [*#f(hit.at(0).at("val PR-AUC"))*] else { f(hit.at(0).at("val PR-AUC")) }
    })) },
  ))
  #gridtable("Isolation Forest (trees × share of features)", (1fr,) + (auto,) * 3, (
    head[Subsample][256][1,024][4,096],
    ..for t in (100, 300, 1000) { for mf in (0.5, 1) {
      ([#int(t) × #pc(mf)], ..(256, 1024, 4096).map(ms => g("search_if", n_estimators: t, max_samples: ms, max_features: mf)))
    } },
  ))
  #colbreak()
  #gridtable("GMM", (1fr, auto, auto), (
    head[$K$][Diagonal][Full],
    ..for k in (1, 2, 4, 8, 16, 30) { ([#k], g("search_gmm", n_components: k, covariance_type: "diag"), g("search_gmm", n_components: k, covariance_type: "full")) },
  ))
  #gridtable([One-Class SVM ($gamma$ as a multiple of the default)], (1fr,) + (auto,) * 5, (
    head[$nu$][0.1][1][10][30][100],
    ..for nu in (0.01, 0.05, 0.1) { ([#nu], ..(0.1, 1, 10, 30, 100).map(s => g("search_svm", nu: nu, gamma_scale: s))) },
  ))
  #gridtable("PCA (share of variance kept)", (1fr,) + (auto,) * 4, (
    head[Score][80%][90%][95%][99%],
    ..for (n, t) in (([SPE], "spe"), ([$T^2$], "t2"), ([both], "both")) { (n, ..(0.8, 0.9, 0.95, 0.99).map(v => g("search_pca", score_type: t, n_components: v))) },
  ))
  #gridtable("Autoencoder (bottleneck)", (1fr,) + (auto,) * 4, (
    head[Hidden layers][2][3][4][8],
    ..for (n, h) in (([32], "(32,)"), ([64–32], "(64, 32)")) { (n, ..(2, 3, 4, 8).map(b => g("search_ae", hidden: h, bottleneck: b))) },
  ))
  #gridtable("Deep SVDD (output size)", (1fr,) + (auto,) * 3, (
    head[Learning rate, pretraining][8][16][32],
    ..for (n, lr) in (([$10^(-3)$, yes], 0.001), ([$10^(-4)$, yes], 0.0001)) { (n, ..(8, 16, 32).map(d => g("search_svdd", rep_dim: d, lr: lr, pretrain_epochs: 20))) },
    [$10^(-3)$, no], [–], [–], g("search_svdd", rep_dim: 32, lr: 0.001, pretrain_epochs: 0),
  ))
]
