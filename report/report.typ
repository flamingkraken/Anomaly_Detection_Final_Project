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

#let ij = st("Injected: ROC-AUC")
#let ic = st("Injected: caught")
#let kinds = ("bot", "heavy skipper", "payment irregular", "data error", "super-fan", "mean")
#let graph(name, width: 100%) = align(center, image("/figures/" + name + ".svg", width: width))
#block(inset: (x: 1.1em, y: 0.8em), fill: rgb("#f4f6f9"), width: 100%)[
  *Abstract.* Which subscribers of a music-streaming service behave unlike everyone else, and does it matter? We search #int(S.users) KKBox users with
  nine unsupervised detectors, from a robust z-score to Deep SVDD. Churn is used only to choose settings and to test, never to train. Three results
  stand out. *(1)* Our first scores were too good to be true: the data contained the outcome. Removing that leak more than halved the Isolation Forest's score.
  *(2)* On churn, a linear method wins: PCA reconstruction error reaches a PR-AUC of #pr("pca") (chance: #f(base)), ahead of both neural networks.
  On synthetic anomalies the order changes, and LOF, last on churn, comes first. *(3)* The flagged users fall into four readable kinds: contract anomalies, extreme
  listeners and corrupt logs, barely active users, and one-day skippers. When eight methods agree on a user, #pc(votes(8)) churn; when none does, #pc(votes(0)).
]

= Background and goal

Most subscribers are alike: they listen for an hour or two on the days they are active, and renew every month without thinking about it. A few are not. One account plays hundreds
of songs a day around the clock. Another logs more than 24 hours of music in a day. A third holds a one-off half-year plan. These could be a bot, a broken logger, an unusual contract, or simply a fan
who loves music. Each calls for a different action: block, repair, contact, or reward.

No list of such users exists, and new kinds can appear at any time, so a classifier cannot be trained for them. *Unsupervised anomaly detection* learns what
is normal and flags the rest. As in process monitoring, every flag costs someone's attention, so detection must be weighed against false alarms. We ask:

+ Can unusual subscribers be found automatically, and which method does it best?
+ What kinds of anomalies are there, good ones included?
+ How well do they line up with *churn*, the business outcome in the data?

#let stage(title, body) = box(width: 100%, inset: 6pt, radius: 3pt, fill: rgb("#eef3f8"), stroke: 0.6pt + accent, height: 5.9em)[
  #set text(size: 8pt)
  #set par(justify: false, leading: 0.45em, spacing: 0.5em)
  #align(center + horizon)[*#text(fill: accent, title)* \ #body]
]
#let arrow = align(center + horizon, text(fill: accent, size: 12pt, sym.arrow.r))
#figure(
  kind: image, placement: none,
  grid(
    columns: (1fr, auto, 1fr, auto, 1.1fr, auto, 1.1fr, auto, 1fr), gutter: 3pt, align: horizon,
    stage([Raw files], [logs, payments, members]), arrow, stage([One row per user], [only facts known before the outcome]), arrow,
    stage([Nine detectors], [fitted without labels, tuned on validation]), arrow, stage([Two yardsticks], [churn, and synthetic anomalies]), arrow,
    stage([Four kinds], [who they are, and what to do]),
  ),
  caption: [The project at a glance.],
) <fig-flow>

= Data

== Source and variables

We use the data of the _WSDM – KKBox's Churn Prediction Challenge_ on Kaggle @kkbox (@tab-files), aggregated to *one row per user*. From a uniform random sample of 200,000 labelled users, drawn by a seeded hash of the user ID, we keep the
#int(S.users) with at least one usable listening day. @tab-features lists the features.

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

#tbl(
  columns: (auto, 1fr), label: <tab-features>,
  caption: [The per-user features. After one-hot encoding and missing-value indicators the detectors see 52 inputs.],
  head[Group][Features],
  [Listening], [active ratio (active days / observed days); mean, standard deviation and maximum of daily seconds; mean and maximum of daily plays; CV of daily plays (regularity); skip ratio (songs stopped before 25%); completion ratio; unique-song ratio (low = looping); seconds per play; days above 20 hours; days with corrupt seconds (above 24 hours)],
  [Payment], [number of transactions, cancellations and free transactions; mean paid-to-list-price ratio; number of payment methods; transactions whose membership expires before the transaction date; length of the last plan; auto-renewal in the last transaction],
  [Profile], [age, flags for missing and invalid age, tenure (days since registration); city, registration channel and gender (categorical)],
)

== What counts as an anomaly

The data has *no label that says "anomalous"*. We call a user anomalous when the combination of listening, payment and profile values is improbable compared with the bulk of users. Such users can be harmful (bots),
neutral (logging errors) or *positive* (super-fans). Two things make the search testable. *Churn* is a minority outcome (9%) that unusual users may share; it is a _proxy_, not the truth. And some records are
simply impossible, such as days above 24 hours, so anomalies certainly exist. Because churn is only a proxy, we add a second yardstick: synthetic anomalies of a known type (@sec-injected).

== The leak: when results are too good <sec-leak>

An early Isolation Forest, given payment features only, reached a ROC-AUC of #f(st("Leak ablation (payment only)").rows.at(0).at("whole v2 window (leaky)"), d: 2). That was suspicious, and the dates explained it. The `v2` files run to 31 March, the month in which the labelled
memberships expire: #pc(leak("any transaction in March", "0"), d: 1) of the users who renewed have a transaction in March, but only #pc(leak("any transaction in March", "1"), d: 1) of the churners. The detector was not predicting the renewal. It was looking at it.

*Fix.* We keep only what was known in time: payments before 1 March, and listening before each user's _anchor_, the expiry date of the last transaction before 1 March. The same check then falls to
#f(st("Leak ablation (payment only)").rows.at(0).at("leak-free window")). @fig-leak shows what the leak was worth. Everything else in this report is leak-free.

#figure(kind: image, graph("report_leak", width: 88%), caption: [Test PR-AUC for the same users, split and tuned methods, with and without the March data.]) <fig-leak>

= Exploratory analysis and preprocessing

== Data quality

An impossible value is itself an anomaly. So we never delete it: we clip it or set it to missing, _and count it_, and the detectors can still see it (@tab-quality).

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

In the final sample, age is missing for #pc(val(N.eda.missing, "age", "missing share")) of users and gender for #pc(val(N.eda.missing, "gender", "missing share")). These gaps are not random: they mark people who never filled in their profile.

== Distributions and correlations

#figure(
  kind: image,
  grid(columns: (0.92fr, 1fr), gutter: 10pt, align: horizon, part("eda_hist_log", r: 0.5), part("eda_corr")),
  caption: [Left: mean daily seconds and plays, raw (top) and after $log(1+x)$ (bottom). Right: Spearman correlations of the numeric features (red positive, blue negative).],
) <fig-hist>

*A few users stretch every scale.* The median user plays #f(val(N.eda.describe, "mean_daily_plays", "50%"), d: 0) songs a day; the busiest single day has #int(val(N.eda.describe, "max_daily_plays", "max")). On the raw scale such users squeeze everyone else against the axis (@fig-hist, left), so counts and durations enter as $log(1+x)$.

*Many features say the same thing.* The listening-volume features form one block (correlations of about 0.75–0.95), and skip ratio, completion ratio and seconds per play are three views of one habit (@fig-hist, right). Any distance counts such habits several times, which is a reason to try PCA.

== Listening says little about churn, payments a lot

#figure(kind: image, graph("report_signal"), caption: [Left: how well one feature alone separates churners, on the training split. Right: an Isolation Forest with default settings on each feature group, on the validation split (dashed: chance).]) <fig-signal>

Churners and renewers listen almost identically: the median skip ratio is #f(lbl("skip_ratio", "median (churn=0)"), d: 2) in both groups. Their contracts differ. Before March, auto-renewal was on for #pc(lbl("last_auto_renew", "mean (churn=0)")) of renewers and only #pc(lbl("last_auto_renew", "mean (churn=1)")) of churners.
@fig-signal shows the consequence: *payments carry the churn signal, and listening alone is no better than chance.* A detector of unusual listening can therefore be right about the user and still look useless on churn.

#let abl(k, c) = f(val(st("Feature-group ablation (IF defaults, validation)"), k, "val " + c))
Payments alone even beat all features on PR-AUC (#abl("payment", "PR-AUC") against #abl("all features", "PR-AUC")). We still use *all features*, because our question is about unusual behaviour _and_ payments, and because they give the purest top 1% (#abl("all features", "precision@1%") against #abl("payment", "precision@1%")).

== Where anomalies already show up <sec-first>

#let ds(k, c) = val(N.eda.describe, k, c)
#figure(kind: image, part("eda_outliers"), caption: [Left: box plots _with_ outliers; every point lies more than 1.5 IQR from the box. Right: the share of users with each rare event or value.]) <fig-outliers>

Single features already tell stories (@fig-outliers). At least 75% of users have a last plan of at most 30 days, one payment method and no day above 20 hours. The extremes include a user averaging #int(ds("mean_daily_plays", "max")) songs per active day, one with #int(ds("n_free_txn", "max")) free transactions and one with
a #int(ds("last_plan_days", "max"))-day plan. But this view takes one feature at a time. It misses users whose values are each ordinary but odd _together_. For those we need the detectors.

== Preprocessing <sec-prep>

#let oldnew = st("Old vs new preprocessing (inputs)").rows
All steps are fitted on the training split only:
+ *Transform:* $log(1+x)$ for counts and durations.
+ *Scale:* subtract the median and divide by the interquartile range (IQR), which the anomalies themselves hardly move. Ten rare-event or flag features have an IQR of 0; they are only centred, which is acceptable because their values are already small.
+ *Impute:* missing values get the median, plus an indicator column, so "missing" stays visible.
+ *Encode:* city, registration channel and gender become one-hot columns; categories below 1% are grouped.
+ *Remove:* active days (the active ratio is comparable between users) and a constant flag. The user ID and churn are never inputs.

*The order of steps 2 and 3 matters.* We first imputed before scaling. With half of all ages missing, the IQR became 0 and age stayed in years. It then drowned everything else: one principal component, essentially age, held
#pc(oldnew.at(0).at("PC1 share of variance")) of the variance. After the fix the first component is listening volume, with #pc(oldnew.at(1).at("PC1 share of variance")). @sec-attempts shows the effect on the results.

*Distance.* LOF, DBSCAN, K-means and the One-Class SVM use the Euclidean distance. After steps 1 and 2, a typical difference in most numeric inputs is about as large as a changed category, so no unit dominates. The Mahalanobis distance would suit correlated features; the GMM and $T^2$ use distances of that kind.

*Split.* 60% training, 20% validation, 20% test (#int(val(N.eda.splits, "train", "users")) / #int(val(N.eda.splits, "validation", "users")) / #int(val(N.eda.splits, "test", "users")) users),
stratified by churn, which is #pc(val(N.eda.splits, "test", "churn rate"), d: 1) in each part.

#let grid-sizes = N.stats.pairs().filter(((k, v)) => k.starts-with("search_")).map(((k, v)) => v.rows.len())
= Evaluation protocol <sec-protocol>

*One rule for every method.* A detector is fitted on the training split without labels and returns a score; higher means more anomalous. We try every setting of a fixed grid (#calc.min(..grid-sizes) to #calc.max(..grid-sizes) settings, Appendix B) and keep the one with the best validation PR-AUC.
The Isolation Forest, the GMM and both neural networks depend on the random seed, so they are tuned on the mean of three seeds and reported as an average of three models. No setting is chosen on the test split. It is not untouched, however: earlier versions of the pipeline were scored on the same users (@sec-limits).

*How unsupervised is this?* The models never see a label, but the choice between settings does. These are unsupervised detectors with label-based tuning. Where a label-free criterion exists (the k-distance knee, BIC), we report it too.

*Main metrics.*
- *PR-AUC* (average precision): precision averaged over all recall levels. Chance is the churn rate, #f(base). It suits a rare class, because it ignores the many easy true negatives that flatter a ROC curve @saito.
- *Precision\@1%*: the share of churners among the 1% most anomalous users. A retention team can contact only a short list, so the top of the list is what counts.

*Supporting metrics.* ROC-AUC, and accuracy, precision, recall, F1 and the confusion matrix when the top 5% are flagged. The 5% works like a control limit: it fixes the alarm rate. The label-free silhouette @silhouette (−1 to 1) measures how far the flagged users lie from the rest.

= Methods

@tab-hyper summarises the search. In the score plots below, scores are shown as _percentile ranks_: a useless detector gives two flat histograms, and a good one piles the churners up at the right.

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

== Traditional methods

=== Robust z-score

The classical rule counts standard deviations from the mean, but outliers inflate both. The robust version uses the median and the median absolute deviation (MAD) @iglewicz:
$ z_j = abs(x_j - "median"_j) / (1.4826 dot "MAD"_j). $
The factor 1.4826 makes the MAD estimate the standard deviation of normal data; where the MAD is 0, the mean absolute deviation replaces it. *Tuning:* averaging $z$ over the features beats taking the maximum (validation PR-AUC #grid-pr("search_mad", agg: "mean") against #grid-pr("search_mad", agg: "max")), where a single odd value is enough to reach the top.

#let madf(k) = val(st("MAD: feature with largest |z| among flagged (test)"), k, "count")
*Result:* test PR-AUC #pr("mad"). For #pc(madf("city") / (cm("mad").TP + cm("mad").FP)) of the flagged users the most extreme "feature" is just a rare city (@fig-mad). Looking at one feature at a time, the rule mistakes _rare_ for _strange_.

#figure(kind: image, part("m1_mad"), caption: [Robust z-score. Left: test scores by class. Right: the feature with the largest $z$ for each flagged user.]) <fig-mad>

=== Local Outlier Factor (LOF)

LOF @lof asks whether a point is lonelier than its neighbours. With the reachability distance $"reach"_k (p, o) = max{k"-dist"(o), d(p, o)}$, the local reachability density $"lrd"_k (p)$ is the inverse of the mean reachability distance from $p$ to its $k$ nearest neighbours $N_k (p)$, and
$ "LOF"_k (p) = 1 / abs(N_k (p)) sum_(o in N_k (p)) ("lrd"_k (o)) / ("lrd"_k (p)). $
A value near 1 means "as dense as its neighbourhood"; well above 1 means a sparse spot beside a denser region. *Tuning:* we widened the grid until the best $k$ lay inside it: 1,600, or 5% of the 30,000 fitted users (@fig-lofdb, top left). So a less local LOF is better on churn.

*Result:* test PR-AUC #pr("lof"), the _lowest_ of the nine. On churn alone we would have thrown LOF away. That would have been a mistake: on synthetic anomalies (@sec-injected) it catches at least #pc(calc.min(..kinds.slice(0, 5).map(k => val(ic, methods.lof, k)))) of every kind, while four of the other eight methods miss more than a third of one kind (@fig-lof).

#figure(kind: image, graph("report_lof", width: 88%), caption: [What LOF finds: synthetic anomalies caught by LOF (blue, with its percentage) and by each of the other methods (grey). Mean of five seeds.]) <fig-lof>

=== DBSCAN <sec-dbscan>

DBSCAN @dbscan grows clusters from _core_ points, which have at least MinPts neighbours within $epsilon$. Points within $epsilon$ of a core point are _border_ points; the rest is _noise_, the anomalies. We run it on 20,000 training users and the first 10 principal components (#pc(S.pca10_variance) of the variance),
because distances lose contrast in many dimensions. It cannot label new users, so our score is the _distance to the nearest core point_; above $epsilon$ means noise.

#let knee(k) = val(st("DBSCAN at knee vs chosen eps"), k, "knee eps = 1.82")
*Tuning:* we searched $epsilon$ around the knee of the k-distance curve (@fig-lofdb, top right). At the knee ($epsilon$ = #f(S.knee10, d: 2)) DBSCAN finds #f(knee("clusters"), d: 0) clusters: #pc(knee("core"), d: 1) core, #pc(knee("border"), d: 1) border and #pc(knee("noise"), d: 1) noise points. Validation prefers three times that value, where one cluster swallows everybody, but all 16 settings lie within #grid-range("search_db").

*Result:* test PR-AUC #pr("db"). Users form no well-separated groups, so the yes/no noise label is of little use here; only the distance ranks them.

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

Split the data at random until every point is alone: anomalies, being few and different, are alone sooner @iforest. With $E[h(x)]$ the mean path length of $x$ over the trees and $c(n)$ the length expected for $n$ points, the score is $ s(x) = 2^(-E[h(x)] \/ c(n)). $
Each tree sees a small random subsample, which is fast and stops dense groups of anomalies from hiding one another. *Tuning:* the whole grid lies within #grid-range("search_if") (@fig-if), and small subsamples (256) beat large ones (4,096), as the authors intended. The seed matters about as much as the settings (standard deviation #sd("iforest")).

*Result:* test PR-AUC #pr("iforest"), precision\@1% #p1("iforest"), in #secs("iforest") seconds.

#figure(kind: image, part("m2_iforest"), caption: [Isolation Forest. Left: validation PR-AUC of all 18 settings ($T$ trees, $psi$ users per tree, $f$ share of features; dashed: random). Right: test scores by class.]) <fig-if>

=== Gaussian mixture model (GMM)

A GMM describes normal users as a mixture of $K$ "types", each a normal distribution, fitted by EM:
$ p(x) = sum_(k=1)^K pi_k cal(N)(x | mu_k, Sigma_k). $
The score is $-log p(x)$: how improbable the user is under every type. *Tuning:* the label-free $"BIC" = -2 log L + p log n$ @bic, with $p$ parameters, picks the richest model, $K$ = 30 with full covariances, at the edge of our grid (@fig-gmm). Validation prefers $K$ = 4 with diagonal covariances. A plausible reason: a rich mixture spends components on small unusual groups,
which then no longer look improbable.

*Result:* test PR-AUC #pr("gmm")\; the BIC choice would have given #f(S.bic_test_pr), so tuning without labels costs little here.

#figure(
  kind: image,
  grid(columns: (1fr, 1fr), gutter: 10pt, part("m2_gmm_bic"), part("m2_gmm_scores")),
  caption: [GMM. Left: BIC against the number of components. The curves are not smooth because EM stops in different local optima. Right: test scores by class.],
) <fig-gmm>

=== One-Class SVM

The One-Class SVM @ocsvm maps users into the feature space of the kernel $k(x, x') = exp(-gamma norm(x - x')^2)$ and separates them from the origin with the largest margin. $nu$ bounds the share of training points left outside, $gamma$ sets how local the boundary is, and the score is the signed distance outside it.

#let rt = st("OC-SVM runtime").rows
#let best-svm = st("search_svm").rows.at(0)
*Tuning:* $gamma$ decides everything and $nu$ almost nothing, because $nu$ shifts the boundary but barely changes the _order_ of the users (@fig-svm). Cost is the limit: 8 times more users take #f(rt.at(3).at("fit seconds") / rt.at(0).at("fit seconds"), d: 0) times longer, so we fit on 10,000. *Result:* test PR-AUC #pr("svm"), precision\@1% #p1("svm").

#figure(kind: image, part("m2_ocsvm"), caption: [One-Class SVM. Left: validation PR-AUC over the grid. Right: training time against the number of users (log-log).]) <fig-svm>

== Dimensionality reduction and deep learning

=== PCA: SPE and Hotelling's $T^2$

#block(breakable: false)[PCA finds the orthogonal directions of largest variance. If the first $k$ of them ($P_k$) describe normal variation, a centred user $x$ splits into scores inside that subspace, $t = P_k^top x$, and a residual outside it. This gives the two statistics of multivariate process monitoring @jackson:
$ "SPE" = norm(x - P_k P_k^top x)^2, quad quad T^2 = sum_(j=1)^k t_j^2 / lambda_j, $]
with $lambda_j$ the variance of component $j$. $T^2$ is large for a user who is extreme _along_ the usual directions, such as a very heavy listener. SPE is large for a user who _breaks the usual pattern_, or has a rare value that the kept components barely represent.

*Tuning:* SPE with 90% of the variance ($k$ = #f(S.pca_k, d: 0) of 52) is best, far ahead of $T^2$ (#grid-pr("search_pca", n_components: 0.9, score_type: "spe") against #grid-pr("search_pca", n_components: 0.9, score_type: "t2")). PCA's weakness is this choice: at 99% of the variance SPE falls to #grid-pr("search_pca", n_components: 0.99, score_type: "spe"), and without labels that would be hard to notice.

*Result:* test PR-AUC *#pr("pca")* and precision\@1% #p1("pca"), in #secs("pca") seconds: the best single method. In @fig-pca the churners sit high on the SPE axis, not far right on the $T^2$ axis. They are unusual in what the main components do _not_ describe.

#figure(kind: image, part("m3_pca"), caption: [PCA. Left: cumulative explained variance, with the chosen $k$. Right: 10,000 test users by $T^2$ and SPE. Churners (orange) concentrate at high SPE.]) <fig-pca>

=== Autoencoder

An autoencoder @hinton squeezes its input through a narrow bottleneck and tries to rebuild it. The score is the reconstruction error $1/d norm(x - g(f(x)))^2$, with encoder $f$ and decoder $g$: the network learns only what most users share, so unusual users are rebuilt badly. With linear layers it would learn the same subspace as PCA; non-linear layers can follow curves.

*Tuning:* Adam (learning rate $10^(-3)$, batches of 256) with early stopping on 10% held-out _training_ users; both losses fall together, so there is no overfitting (@fig-ae). A bottleneck of 3 is best. With 8 units validation PR-AUC drops to #grid-pr("search_ae", bottleneck: 8, hidden: "(32,)"): a wide bottleneck lets the network copy unusual users too.
*Result:* test PR-AUC #pr("ae") and the highest precision\@1% of a single method, #p1("ae"), in #secs("ae") seconds.

#figure(kind: image, part("m3_autoencoder"), caption: [Autoencoder. Left: training and held-out loss of one network. Right: test scores by class.]) <fig-ae>

== Additional method: Deep SVDD <sec-svdd>

*Why this method?* Two course methods looked promising. The One-Class SVM draws a boundary, but with a fixed kernel and only 10,000 users. The autoencoder learns its own representation, but is trained to rebuild, not to detect. Deep Support Vector Data Description @deepsvdd combines them: it _learns_ the space in which normal users fit into a small sphere. It was not part of the tutorial code.

#block(breakable: false)[*From SVDD to Deep SVDD.* Classical SVDD @svdd looks for the smallest sphere, with centre $c$ and radius $R$, that contains most of the data in a kernel feature space $phi.alt_k$:
$ min_(R, c, xi) R^2 + 1/(nu n) sum_i xi_i quad "subject to" quad norm(phi.alt_k (x_i) - c)^2 <= R^2 + xi_i, quad xi_i >= 0. $]
The slack variables $xi_i$ allow some points outside, and $nu$ controls how many. With an RBF kernel this is equivalent to the One-Class SVM. The kernel is fixed in advance and the cost grows at least quadratically with $n$.
Deep SVDD replaces $phi.alt_k$ by a neural network $phi.alt(dot.c; W)$ and learns its weights $W$. Its one-class objective is
$ min_W 1/n sum_(i=1)^n norm(phi.alt(x_i; W) - c)^2 + lambda/2 norm(W)_F^2. $
The first term pulls all training users towards the centre; the second is weight decay. Since most users are normal, the network must find what they have in common to bring them close to $c$. A user without these common factors lands farther away, and that distance is the score:
$ s(x) = norm(phi.alt(x; W) - c)^2. $
Training uses mini-batches, so the cost is linear in $n$ and all #int(val(N.eda.splits, "train", "users")) training users can be used.

*The trap: hypersphere collapse.* The objective has a perfect but useless solution: map _every_ user to $c$. We follow the authors' three safeguards:
- *The centre is fixed* before training, as the mean of the initial representations (with coordinates near 0 moved to ±0.1). If $c$ were learned, all weights could become 0.
- *No bias terms.* A bias in the last layer could output $c$ while ignoring the input.
- *Unbounded activations* (leaky ReLU). A bounded one could saturate to a constant.

*Implementation.* Layers 52 → 64 → 32 → output, first trained for 20 epochs as the encoder of an autoencoder, so that $c$ is the mean of meaningful representations. Training stops when the held-out distance no longer falls by at least 1% within five epochs.

#let svrep(epochs) = f(N.repeat.search_svdd.rows.find(r => r.rep_dim == 32 and r.lr == 0.001 and r.pretrain_epochs == epochs).at("val PR-AUC"))
*Tuning:* pretraining helped in both of our runs (validation PR-AUC #grid-pr("search_svdd", rep_dim: 32, lr: 0.001, pretrain_epochs: 20) with it and #grid-pr("search_svdd", rep_dim: 32, lr: 0.001, pretrain_epochs: 0) without; repeat run: #svrep(20) and #svrep(0)), and the largest output size, 32, is best. The seed matters so much, however (@fig-seeds), that small differences between settings mean nothing.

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

*Result: a useful disappointment.* Test PR-AUC #pr("svdd"), seventh of nine (sixth in the repeat run, with #rep("svdd", "PR-AUC")). @fig-svdd shows why. The loss falls by several orders of magnitude, and at the end the average test user lies within #pc(calc.max(..col.map(r => r.at("distance / norm of c"))), d: 2) of the centre's norm.
The safeguards rule out exact collapse, but the representation still shrinks almost to a point. The tiny distances left over carry some signal, since churners pile up at the right end, but much of the information is gone. The objective rewards mapping _everyone_ to the centre; a reconstruction error must keep whatever is needed to describe a user, and that is an advantage here.

*What next?* A smaller learning rate and earlier stopping did not help. The natural next step is the paper's _soft-boundary_ objective: it penalises only users outside a learned radius, so it stops pulling on those already inside.

== Luck: how much does the seed matter? <sec-seeds>

#let stab(m, c) = f(val(st("Seed stability (validation)"), methods.at(m), "('val PR-AUC', '" + c + "')"))
#let stab2(m, c) = f(val(N.repeat.at("Seed stability (validation)"), methods.at(m), "('val PR-AUC', '" + c + "')"))
#figure(kind: image, graph("report_seeds", width: 88%), caption: [Validation PR-AUC of three single fits per method, in two runs on different Kaggle machines. The z-score and PCA do not depend on the seed.]) <fig-seeds>

One lucky seed can rewrite a ranking. In the repeat run, a single Deep SVDD ranged from #stab2("svdd", "min") to #stab2("svdd", "max"): from near the bottom to level with PCA (@fig-seeds). That is why the unstable methods are averaged over three seeds, and why we do not interpret small differences.

= Results and comparison <sec-results>

== PCA leads the detectors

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
#figure(kind: image, graph("report_ranking", width: 92%), caption: [Test PR-AUC with 95% intervals from 1,000 bootstrap resamples of the test users.]) <fig-boot>

PCA's interval lies above every other method's (@fig-boot, @tab-main), and on the same resamples the autoencoder is lower by #f(-S.diff) (95% interval #f(-S.diff_high) to #f(-S.diff_low)). The autoencoder, the Isolation Forest and the GMM share second place. More complex did not mean better.

*Why PCA?* The SPE is a sum over the features, so we can take it apart (@fig-spe). #pc(spe-skip) of the error of the top 1% comes from skipping behaviour: these users break a pattern that the components normally explain well. Another #pc(spe("last_plan_days", "share of SPE (flagged)") + spe("n_free_txn", "share of SPE (flagged)")) comes from plan length and free transactions, which the components barely represent.
The contract part is the likely link to churn: flagged users with a long plan churn far more often (#pc(sign("long last plan (> 30 days)", "churn rate"))) than heavy skippers (#pc(sign("heavy skipper (skip ratio > 0.5)", "churn rate"))).

#figure(kind: image, graph("report_spe", width: 86%), caption: [Main sources of the PCA error: the 1% of test users with the largest error against all others.]) <fig-spe>

== Curves, confusion matrices and trade-offs

#figure(kind: image, part("cmp_roc_pr"), caption: [ROC (left) and precision-recall curves (right) on the test split. AP is the PR-AUC.]) <fig-roc>

The ROC curves lie close together: the six best methods range only from #roc("mad") to #roc("pca"). The precision-recall curves separate them, and they do so at the _top_ of the list (@fig-roc). PCA's precision climbs to about 0.5 at 10–20% recall, whereas the z-score, LOF and DBSCAN stay at about 0.25 or below.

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

- *Accuracy misleads.* Every method scores below the #f(1 - base) of the trivial rule "nobody churns" (@fig-conf).
- *Precision against recall.* PCA catches #cm("pca").TP of #int(S.test_churners) churners and flags #cm("pca").FP renewers. As a control chart it has a power of #pc(cm("pca").TP / S.test_churners, d: 1) at a false-alarm rate of #pc(cm("pca").FP / (S.test_users - S.test_churners), d: 1). Flagging more users would raise recall and lower precision; the right point depends on the cost of contacting a user against that of losing one.
- *Being remote is not being a churner.* The silhouette is highest for the Isolation Forest (#sil("iforest")) and LOF (#sil("lof")), and only #sil("pca") for PCA.
- *Precision depends on the base rate.* #let tpr = cm("pca").TP / S.test_churners
  #let fpr = cm("pca").FP / (S.test_users - S.test_churners)
  With #pc(base) churners, PCA's precision at 5% is #pc(cm("pca").TP / (cm("pca").TP + cm("pca").FP)). If only 1% of the users churned and PCA kept the same power and false-alarm rate, Bayes' rule would give a precision of about #pc(tpr * 0.01 / (tpr * 0.01 + fpr * 0.99)): more than nine of ten alarms would be false. This is the base-rate fallacy, and it is why a rarer target needs a much lower false-alarm rate.
- *Quality against cost.* PCA takes #secs("pca") seconds, the autoencoder #secs("ae").

== A one-line rule is hard to beat <sec-rule>

#let bt = N.behaviour
"Auto-renewal is off" flags #pc(S.rule_flags, d: 1) of the test users; #pc(S.rule_precision, d: 1) of them churn. Its PR-AUC of #f(rule.at("PR-AUC")) is higher than that of every detector, although PCA's interval just reaches it. In the top 1%, the autoencoder (#p1("ae"), 95% interval #p1ci("ae")) and PCA (#p1("pca"), #p1ci("pca")) are not clearly better than the rule's #f(S.rule_precision, d: 2). The Isolation Forest is lower (#p1("iforest")), but its interval (#p1ci("iforest")) just reaches that value; the other six methods are worse.

*So why detect anomalies at all?* The rule knows only what we already learned from the labels, and it can say nothing about bots, broken logs or super-fans. The detectors find those without being told what to look for. And without payment features, little churn signal is left for anyone (PR-AUC #span(bt, "PR-AUC")). For churn, use a churn model. For everything else that is strange, use detectors.

== Agreement is a confidence signal <sec-agree>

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

The methods order users alike (median Spearman correlation #f(N.pairs.spearman.median, d: 2)) but disagree on the extremes: the median overlap of the top-1% sets is only #f(N.pairs.jaccard.median, d: 2) (@fig-agree). LOF ranks users most differently, because it judges each user against the local neighbourhood.

#let rep-nine = N.repeat.at("Churn rate by number of methods flagging (top 5%)").rows.at(9)
#figure(kind: image, graph("report_votes", width: 92%), caption: [Churn rate of the test users by how many methods flag them (top 5% each), with 95% Wilson intervals.]) <fig-votes>

That disagreement is useful. *The more methods flag a user, the more likely the user is to leave* (@fig-votes): from #pc(votes(0)) to #pc(votes(8)). The bar for nine methods is lower, but it rests on #str(calc.round(votes(9, c: "users"))) users, and we draw no conclusion from it.
The *consensus score*, the mean percentile rank over the nine methods, reaches a PR-AUC of #f(consensus.at("PR-AUC")), close to PCA, and the best precision\@1% of all, #f(consensus.at("precision@1%"), d: 2), without anyone having to know in advance which method is best.

== Do the results hold up?

#let sens = st("Anchor-after-March sensitivity").rows
#let long = st("Short-history sensitivity")
- *Is there a leak left?* For #pc(S.late_share) of the test users the anchor lies after March, so all their March logs are used. Without them no method's PR-AUC changes by more than #f(calc.max(..sens.map(r => calc.abs(r.at("PR-AUC (without them)") - r.at("PR-AUC (all test users)"))))), and within the group the behaviour-only scores rank churners no better than chance (ROC-AUC #span(st("Within-group ROC-AUC (late anchor)"), "behaviour-only: within late-anchor", d: 2)). A leak would do the opposite.
- *Do short histories drive the results?* No. Among users with at least five active days every method's PR-AUC is _higher_; PCA reaches #f(val(long, methods.pca, "PR-AUC (>= 5 active days)")) (chance: #f(val(long, methods.pca, "random (>= 5 active days)"))).
- *Can we repeat it?* On another Kaggle machine seven of the nine methods gave exactly the same results. The autoencoder again had #rep("ae", "PR-AUC")\; Deep SVDD had #rep("svdd", "PR-AUC") instead of #pr("svdd").

#let n-flagged = range(4).map(c => kind("users", c)).sum()
= Who are the anomalies? <sec-kinds>

Each fitted detector scores all #int(S.users) users, and the 1% with the highest consensus score, #int(n-flagged) users, are our anomalies. K-means assigns each to the nearest of $k$ centres and moves the centres until nothing changes. Churn is not an input to this grouping. It does have an indirect influence, because it chose the detectors' settings, and so helped to decide who is flagged.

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
The silhouette prefers two groups (#f(km.at(0).silhouette, d: 2)), but the larger one mixes contracts and listening. We therefore searched $k$ = 4 to 8 for finer kinds, and $k$ = 4 was the best of these. Its silhouette is low (#f(km.at(2).silhouette, d: 2)), so read @tab-kinds as overlapping types, not as sharp clusters.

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

#figure(kind: image, graph("report_kinds"), caption: [Churn rate by kind of anomaly. Right: the extreme listeners split into the #int(heavy) users with a day above 20 hours and the other #int(rest).]) <fig-kinds>

+ *Contract anomalies* hold long one-off plans without auto-renewal, often with several payment methods. They churn most.
+ *Extreme listeners and corrupt logs* listen for more than eight hours on a median day. #pc(kindsign("corrupt day (> 24 h logged)", 1)) have impossible days and #pc(kindsign("looping (unique-song ratio < 0.3)", 1)) replay few songs: bots, shared accounts, devices left playing, or logger faults.
+ *Barely active users* appear on one or two days and listen for a few minutes.
+ *One-day skippers* open the application once, skip every song and leave. Most renew all the same.

== The good anomalies

Not every anomaly is a problem. *All #int(heavy) flagged users with a day above 20 hours are among the extreme listeners, and #pc(1 - heavy-churn) of them stayed* (@fig-kinds, right). Their churn, #pc(heavy-churn), is above the #pc(val(st("Finer cluster profile"), "churn rate", "not flagged")) of unflagged users but below that of all four kinds. The rest of that kind churns at about #pc(rest-churn), like the contract anomalies,
and #pc(kindsign("auto-renew off", 1)) of the whole kind have auto-renewal off, so contracts are the likely reason. The repeat run shows the same split (#pc(rep-heavy("churn rate")) and #pc(rep-rest-churn)).

For KKBox this is an opportunity: a heavy listener who is a real person is a candidate for a loyalty programme or a family plan, and a source of ideas about what keeps people listening. The data cannot tell a fan from a bot or a device left on, so someone has to check first.

== The map

#figure(kind: image, part("char_tsne"), caption: [t-SNE map of the #int(n-flagged) flagged users and 4,000 others. Left: the two K-means groups, the large one in blue and the barely active users in orange; users who are not flagged in grey. Right: the same map with churners in orange.]) <fig-tsne>

t-SNE @tsne (perplexity 40, started from PCA) places users in two dimensions so that neighbours stay neighbours; distances between far-apart groups mean nothing. In @fig-tsne a dense group of flagged users at the bottom consists almost only of churners, most likely the contract anomalies, while the group at the right edge mostly renews.
Churners also appear all over the grey area: *many people who leave are not unusual at all*, and that limits what any detector can reach on churn.

*Every flag can be explained, almost.* #pc(S.sign_flagged, d: 1) of the flagged users show at least one readable sign, such as a long plan or a day above 20 hours. But so do #pc(S.sign_others) of the others, so the signs explain the detectors and do not replace them. *A caution:* #pc(S.short_flagged) of the flagged users have fewer than five active days (others: #pc(S.short_others)), so "unusual" partly means "hardly observed".

= Beyond the requirements

== Synthetic anomalies: a second yardstick <sec-injected>

Churn cannot tell us whether a detector finds _behavioural_ anomalies, so we made some (@tab-kindsdef). We copy random test users, change only what defines one kind, and recompute all dependent features, so that no injected user contradicts itself. There are #f(S.n_injected, d: 0) users per kind, repeated with five seeds, and nothing is tuned on them.

#tbl(
  columns: (auto, 1fr), label: <tab-kindsdef>, caption: [Definition of the injected anomalies. All other features keep the values of a real user.],
  head[Kind][What is changed],
  [Bot], [400–800 plays a day, at most 5% different songs, active every day with almost no variation],
  [Heavy skipper], [90–100% of songs skipped, almost none completed, 5–20 seconds per play],
  [Payment irregular], [at least half of the transactions free, at most 30% of the list price paid, 4–6 payment methods, 3–8 expiries before the transaction date],
  [Data error], [3–9 days with more than 24 hours logged],
  [Super-fan], [18–22 hours of ordinary listening every day],
)

#let by-inj = methods.keys().sorted(key: m => -val(ij, methods.at(m), "mean"))
#figure(kind: image, graph("report_yardsticks", width: 88%), caption: [The nine methods on both yardsticks. Orange: the three methods whose place changes most.]) <fig-yard>

*The two yardsticks disagree* (@fig-yard). LOF goes from last to first. The autoencoder drops from second to eighth, and the Isolation Forest from third to last: it catches only #caught("iforest", "data error") of the data errors and #caught("iforest", "super-fan") of the super-fans, probably because these differ in a few features only, which random splits rarely pick. PCA does well on both.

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

Every method separates the injected users well on average (mean ROC-AUC #span(ij, "mean", d: 2)), but four of them have a clear blind spot (@fig-inj). Heavy skippers escape the z-score and the autoencoder, and partly the Isolation Forest and the GMM. Real one-day skippers exist in the training data, so such values are not new to these models.

== Scalability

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

A monitoring system must rescore millions of users. On the log-log axes of @fig-scale a slope $b$ means that time grows as $n^b$. The One-Class SVM (slope #slope("One-Class SVM")) and DBSCAN (#slope("DBSCAN")) grow fastest, and only their caps keep them affordable. PCA, the best churn detector, is also among the fastest: about #f(val(st("Scalability slopes"), "Autoencoder (1 network)", "seconds at 85,737") / val(st("Scalability slopes"), "PCA (SPE)", "seconds at 85,737"), d: 0) times faster than one autoencoder.

= Discussion and conclusions

== Answers to the three questions

*1. Can unusual subscribers be found, and which method is best?* Yes. We choose *PCA with the SPE statistic*: it has the highest PR-AUC of the detectors, it is close to the best on the synthetic anomalies (#inj("pca", "mean") against #inj("lof", "mean") for LOF), it does not depend on a seed, and it fits in under a second. Its weakness is its sensitivity to the number of components.

*2. What kinds are there?* Contract anomalies, extreme listeners and corrupt logs, barely active users, and one-day skippers (@sec-kinds). Among the extreme listeners there may be fans worth rewarding.

*3. Do they line up with churn?* Partly. The best detector is #lift("pca") times better than chance, but the signal comes from payments. Unusual _listening_ hardly predicts churn.

== What KKBox should do

- *Run a small team, not one detector.* PCA as the main detector, LOF for the kinds the others miss, and the GMM, which is fast and shares little of PCA's top 1% (Jaccard #f(val(ja, methods.gmm, methods.pca), d: 2)).
- *Use agreement as the alarm level.* A user flagged by many methods comes first.
- *Send each kind to the right team.* Unusual contracts go to retention, ideally before the long plan ends. Corrupt days go to engineering. Days above 20 hours go to fraud detection or, if genuine, to a loyalty programme. Barely active users get help with their first steps.
- *For churn itself, start from auto-renewal.* Encouraging users to switch it on is a natural experiment to run; our data shows an association, not that it would keep them.

== What went wrong, and what we learned <sec-attempts>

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

#figure(kind: image, graph("report_scaling", width: 86%), caption: [Effect of scaling before imputing, with every method re-tuned. The GMM's change also includes the later switch to a three-seed average, and the two networks also vary between machines.]) <fig-scaling>

- *Ask when each value was known.* High scores raised the suspicion; only the dates of the transactions proved it.
- *Look at the numbers that enter the model, not only at the code.* The scaling mistake was easy to see once we looked, and fixing it changed the winner (@fig-scaling).
- *Repeat before believing, and compare with a simple rule.* One lucky seed or a missing baseline would have led us to overrate our models.

#let half = st("Bootstrap 95% intervals (test)").rows.map(r => (r.at("PR-AUC 97.5%") - r.at("PR-AUC 2.5%")) / 2)
== Limitations <sec-limits>

- *Churn is a proxy*, and the synthetic anomalies reflect our own idea of what an anomaly looks like.
- *Tuning used labels.* Without them the results would probably be somewhat lower.
- *The test split is not untouched.* Earlier versions of the pipeline (@tab-attempts) were scored on the same test users, although no setting was chosen on them.
- *A short window.* Listening is observed for a median of #f(S.observed_days, d: 0) days in a single month, so seasonal effects and slow changes are invisible.
- *Subsamples.* LOF, DBSCAN, the GMM and the One-Class SVM are fitted on part of the training data.
- *Redundant inputs.* A missing age is marked by two almost identical columns, our own flag and the imputer's indicator, so it counts about twice in the distances. The flag "has a transaction" is 1 for every user and carries no information. We did not test how much removing them would change the results.
- *Uncertainty.* A PR-AUC on the test split is uncertain by about ±#f(calc.min(..half))–#f(calc.max(..half)), and precision\@1% rests on 286 users, so neighbours in the ranking should not be separated.

== Conclusion

Unusual subscribers can be found, explained in plain words and sorted by confidence, without any label for training. A simple linear method, long used to monitor industrial processes, matched churn better than two neural networks. But the largest change in our results came not from a model but from the data: the leak moved the PR-AUC by up to #f(leak-max, d: 2), while the best and the worst model differ by #f(main("pca", "PR-AUC") - main("lof", "PR-AUC"), d: 2).
*Choosing the right data mattered more than choosing the right algorithm.*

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
original competition data. The figures are the images of that run, some of them cropped to the panels discussed, or are drawn from its result tables. The numbers in the text and tables are read by a script from the outputs of that run. The only exceptions are approximate values read off a chart ("about") and the churn rate of the discarded database sample, which comes from an earlier run. In line with the competition rules, neither the data nor any user ID is included.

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

