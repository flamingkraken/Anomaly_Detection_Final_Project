// Final report. Every result below is looked up in numbers.json (see lib.typ and update_numbers.py), never typed.
// Build with: python report/make_graphs.py && python report/build_report.py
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
#set figure(gap: 0.7em, placement: none)  // a figure stays where the text talks about it
#show figure: set block(above: 1.2em, below: 1.2em)
#show link: set text(fill: accent)
#show raw: set text(size: 9pt)
#set math.equation(numbering: none)


#align(center)[
  #text(size: 19pt, weight: "bold", fill: accent)[#title]
  #v(-0.4em)
  #text(size: 12.5pt)[Finding unusual KKBox subscribers, and deciding which detector to trust, without labels]
  #v(0.1em)
  Inbar Kedem · Ohz Daniel Levi · Eylon Chodnik #h(0.6em) (project group 009)\
  #text(size: 9.4pt)[Statistical Monitoring and Anomaly Detection, Tel Aviv University, 2026–27]
]

#let dq(k) = val("quality", k, "value")
#let no-logs = dq("train: users") - dq("train users with logs before their anchor")
#let leak(k, c) = val("leak", k, c)
#let kind(k, c) = val("profile_fine", k, "cluster " + str(c))
#let ksign(k, c) = val("lift_fine", k, "cluster " + str(c))
#let lift(k, c) = val("lift", k, c)
#let csign(k) = val("churn_sign", k, "churn rate")
#let ckind(k) = val("churn_kind", k, "churn rate")
#let votes(k) = val("by_votes", k, "churn_rate")
#let cm(m, c) = val("confusion", methods.at(m), c)
#let rule = st("rule").at(0)
#let best(m) = val("decision", methods.at(m), "mean rank")
#assert(S.best == "LOF")
#let R = json("robust.json")

#block(inset: (x: 1.1em, y: 0.8em), fill: rgb("#f4f6f9"), width: 100%)[
  *Abstract.* Which subscribers of a music-streaming service behave unlike everyone else? Nobody has a list of them, so we search #int(S.users) KKBox users with ten
  unsupervised detectors and also _judge_ the detectors without labels. *(1)* Every setting follows a label-free rule, and three label-free tests choose the detector: do the
  clusters get cleaner without the flagged users, are planted anomalies caught, and would other data flag the same people? *Our rule chooses LOF.* It stays first when we change the alarm rate or drop the profile inputs, but not with a much smaller or larger neighbourhood, and not among users with at least five active days, where PCA is better.
  Deep SVDD, our additional method, is unstable. *(2)* Among the users we have observed well, PCA's list is mostly about unusual _payment_: irregular payers and long prepaid plans, then heavy listeners and skippers. Every flag can be split into its reasons. *(3)* Churn, our only outside yardstick, comes last. Unusual users do leave more often, #pc(votes(8)) of those flagged by eight methods against #pc(votes(0)) of those flagged by none, but the detector that matches churn best (PCA) is
  not the one that the label-free tests choose.
]

= Background and goal

Most subscribers are alike: they listen for an hour or two on the days they are active, and renew every month without thinking about it. A few are not. One account plays hundreds
of songs a day around the clock. Another logs more than 24 hours of music in a day. A third skips every song and never returns. These could be a bot, a broken logger, a disappointed customer, or simply a fan
who loves music. Each calls for a different action: block, repair, help, or reward.

No list of such users exists, and new kinds can appear at any time, so a classifier cannot be trained for them. *Unsupervised anomaly detection* learns what is normal and flags the rest.
That leaves a harder problem: *without labels, how do we know that a detector is any good?* We ask:

+ Which detector can we trust, judged by the data alone?
+ What kinds of unusual users are there, good ones included?
+ Do they match something outside the data, namely _churn_?

#let stage(title, body) = box(width: 100%, inset: 6pt, radius: 3pt, fill: rgb("#eef3f8"), stroke: 0.6pt + accent, height: 5.9em)[
  #set text(size: 8pt)
  #set par(justify: false, leading: 0.45em, spacing: 0.5em)
  #align(center + horizon)[*#text(fill: accent, title)* \ #body]
]
#let arrow = align(center + horizon, text(fill: accent, size: 12pt, sym.arrow.r))
#figure(
  kind: image, placement: none,
  grid(
    columns: (1fr, auto, 1.1fr, auto, 1.15fr, auto, 1fr, auto, 1fr), gutter: 3pt, align: horizon,
    stage([One row per user], [only facts known in time]), arrow,
    stage([Ten detectors], [settings by label-free rules]), arrow,
    stage([Three tests], [clean clusters, planted anomalies, stability]), arrow,
    stage([Four kinds], [who are they?]), arrow,
    stage([Churn], [a check from outside, at the end]),
  ),
  caption: [The project at a glance. Labels play no part in any choice before the last box.],
) <fig-flow>

= Data

== Source and variables

We use the data of the _WSDM – KKBox's Churn Prediction Challenge_ on Kaggle @kkbox, five files aggregated to *one row per user*: the user list (#int(dq("train: users")) users), daily listening in March 2017 (#f(dq("logs: rows") / 1e6, d: 1) million rows),
payments (#f(dq("txn history (v1): rows") / 1e6, d: 1) million rows up to February and #f(dq("txn: rows") / 1e6, d: 1) million more up to March) and profiles. From a random sample of 200,000 users, drawn by a seeded hash of the user ID, we keep the
#int(S.users) with at least one usable listening day. @tab-features lists the features.

*Dates.* We use payments up to 28 February and listening in March until the day before the membership expires. Later data could already show whether the user renewed, which would spoil our outside check (@sec-leak).

#tbl(
  columns: (auto, 1fr), label: <tab-features>,
  caption: [The per-user features. After one-hot encoding and missing-value indicators the detectors see #S.inputs inputs.],
  head[Group][Features],
  [Listening], [active ratio (active days / observed days); mean, standard deviation and maximum of daily seconds; mean and maximum of daily plays; CV of daily plays (regularity); skip ratio (songs stopped before 25%); completion ratio; unique-song ratio (low = looping); seconds per play; days above 20 hours; days with corrupt seconds (above 24 hours)],
  [Payment], [number of transactions, cancellations and free transactions; mean paid-to-list-price ratio; number of payment methods; transactions whose membership expires before the transaction date; length of the last plan; auto-renewal in the last transaction],
  [Profile], [age, flags for missing and invalid age, tenure (days since registration); city, registration channel and gender (categorical)],
)

== What counts as an anomaly

*No column says "anomalous".* We call a user anomalous when the combination of listening, payment and profile values is improbable compared with the bulk of users. Such users can be harmful (bots),
neutral (logging errors) or *positive* (super-fans). Some anomalies certainly exist: days above 24 hours are simply impossible.

The data does label *churn*: a user churns if no new subscription starts within 30 days after the membership that expires in March 2017 (#pc(dq("train: churn rate"), d: 1) of users). Churn is not the same as being unusual, so it chooses nothing in this project.
Apart from checking the data and giving the splits equal shares of churners, we use it only at the end, as an outside check (@sec-churn).

= Exploratory analysis and preprocessing

== Data quality

An impossible value is itself an anomaly. So we never delete it: we clip it or set it to missing, _and count it_, so the detectors can still see it (@tab-quality). In the ozone-hole story from the course, automatic deletion of odd readings hid a real discovery.

#tbl(
  columns: (1.15fr, 0.95fr, 1.9fr), label: <tab-quality>,
  caption: [Data-quality problems and their treatment.],
  head[Issue][Size][Treatment and assumption],
  [Days with more than 24 h of listening], [#int(dq("logs: total_secs > 86400")) of #f(dq("logs: rows") / 1e6, d: 1) M daily rows], [Clipped to 24 h, and counted per user as corrupt days.],
  [Age given as 0], [#pc(dq("members: bd = 0 (age not provided)") / dq("members: rows")) of members], [Means "not provided": set to missing, with an indicator.],
  [Age outside 10–90], [#int(dq("members: bd invalid (non-zero, outside (10, 90))")) members], [A typing or system error: set to missing, with a separate "invalid" flag.],
  [Gender missing], [#pc(dq("members: gender missing") / dq("members: rows")) of members], [Kept as its own category.],
  [Membership expires before its transaction], [#int(dq("txn: expire < transaction")) rows], [Kept, and counted per user.],
  [Users with no listening day before their expiry date], [#int(no-logs) users (#pc(no-logs / dq("train: users")))], [Excluded: there is no behaviour to analyse.],
)

== What the data looks like

*A few users stretch every scale.* The median user plays #f(val("describe", "mean_daily_plays", "50%"), d: 0) songs a day; the busiest single day has #int(val("describe", "max_daily_plays", "max")). On the raw scale such users squeeze everyone else against the axis (@fig-hist, left), so counts and durations enter as $log(1+x)$.

*Many features say the same thing.* Listening volume forms one block, and skip ratio, completion ratio and seconds per play are three views of one habit (@fig-hist, right). Any distance counts such habits several times, which is a reason to try PCA.

#figure(
  kind: image,
  grid(columns: (0.92fr, 1fr), gutter: 10pt, align: horizon, part("eda_hist_log", r: 0.5), part("eda_corr")),
  caption: [Left: mean daily seconds and plays, raw (top) and after $log(1+x)$ (bottom). Right: Spearman correlations of the numeric features (red positive, blue negative).],
) <fig-hist>

*Single features already show oddities* (@fig-outliers): one user averages #int(val("describe", "mean_daily_plays", "max")) songs per active day, and one has a #int(val("describe", "last_plan_days", "max"))-day plan. But this view takes one feature at a time. It misses users whose values are each ordinary but odd _together_. For those we need the detectors.

#figure(kind: image, part("eda_outliers"), caption: [Left: box plots _with_ outliers; every point lies more than 1.5 IQR from the box. Right: the share of users with each rare event or value.]) <fig-outliers>

== Preprocessing <sec-prep>

All steps are fitted on the training users only:
+ *Transform:* $log(1+x)$ for counts and durations.
+ *Scale:* subtract the median and divide by the interquartile range (IQR). The usual mean and standard deviation would be stretched by the very users we look for. Ten inputs, rare events and flags such as free transactions, cancellations, heavy days or the plan length, have an IQR of 0 and are only centred. Their values are small already, so they weigh little in every distance. That may be one reason why distance methods see payment irregularities badly.
+ *Impute:* missing values get the median, plus an indicator column, so "missing" stays visible.
+ *Encode:* city, registration channel and gender become one-hot columns; categories below 1% are grouped.
+ *Remove:* constant or duplicate columns. The user ID and churn are never inputs.

*The order of steps 2 and 3 matters.* We first imputed before scaling. With half of all ages missing, the IQR became 0 and age stayed in years: one component, essentially age, held #pc(st("scaling").at(0).at("PC1 share of variance")) of the variance. After the fix the first component is listening volume (#pc(st("scaling").at(1).at("PC1 share of variance"))).

*Split.* #int(val("splits", "train", "users")) training users fit the models, #int(val("splits", "validation", "users")) validation users help to choose settings (their features only), and the methods are compared on #int(val("splits", "test", "users")) test users.

= Deciding without labels <sec-protocol>

The course distinguishes three ways to judge a clustering. We use the same three for detectors (@tab-three).

#tbl(
  columns: (auto, 1.1fr, 1.5fr, auto), label: <tab-three>, caption: [How the project makes its choices.],
  head[Check][Question][How][Where],
  [*Relative*], [Which setting of a method?], [One label-free rule per method], [@sec-methods],
  [*Internal*], [Which method?], [Three tests that use only the data], [@sec-trust],
  [*External*], [Does it match outside knowledge?], [Churn, once, at the end], [@sec-churn],
)

*Every method flags its top 5%.* This fixed alarm rate works like a control limit, and it makes the methods comparable. The number itself is a choice, not a finding: about 1,400 test users are enough to compare lists reliably and still a small minority. @sec-robust repeats the decision at 1%, 2% and 10%.

*Distance.* LOF, kNN distance, DBSCAN, K-means and the kernel of the One-Class SVM use the Euclidean distance. It is only meaningful when the inputs share a scale, which is what the log and the scaling in @sec-prep are for: afterwards a typical difference in most numeric inputs is about as large as a changed category. Its weakness here is that correlated features count several times. @sec-robust therefore also tries the Manhattan and the Mahalanobis distance.

*The stability rule.* Some methods come with their own label-free criterion, such as BIC. For the others we ask: _would another sample of users have led to the same verdict?_ We fit the method on two separate halves of the training users and let both models flag the top 5% of the same 10,000 validation users.
The overlap of the two lists, $abs(A inter B) \/ abs(A union B)$ (Jaccard), averaged over repeated splits, is the *stability*; two random lists would score about 0.03. Maximising it alone would always favour the smoothest model, which reacts to nothing. So we order the settings from most local (or cheapest) to most global, and take the *first within 0.05 of the best*.

*What we knew beforehand.* Earlier versions of this project were tuned on churn, and we had seen those results. To keep that knowledge out, all rules were written down and published in our repository before the final run, and no rule or setting was changed after it.
One trace of it remained. The churn-tuned version had searched LOF's $k$ up to 6,400, and churn had preferred 1,600. The new search stopped at 1,600, and we noticed only afterwards that this matters. @sec-decision shows by how much.

= Methods <sec-methods>

@tab-methods lists the ten detectors and their rules, @fig-settings the search by stability, and @fig-maps whom each method flags.

#let bicbest = st("bic").sorted(key: r => r.BIC).at(0)
#let aebest = chosen("search_ae")
#let EV = "explained variance (held-out)"
#tbl(
  columns: (auto, 1.35fr, 1.35fr, 1.05fr), size: 8pt, label: <tab-methods>,
  caption: [The ten detectors, their search and the setting that the label-free rule chose. Full tables: Appendix B.],
  head[Method][Searched][Rule][Chosen],
  [Robust z-score], [maximum, mean of top 3, mean], [stability], [top 3],
  [kNN distance], [$k$ = 5 … 400 (7 values)], [stability], [$k$ = #chosen("search_knn").n_neighbors],
  [LOF], [$k$ = 10 … 1,600 (8 values)], [stability], [$k$ = #int(chosen("search_lof").n_neighbors)],
  [DBSCAN], [$epsilon$ = 0.5–2 × knee], [MinPts = 2 × dimensions; $epsilon$ at the knee of the k-distance curve], [$epsilon$ = #f(S.knee), MinPts = 20],
  [Isolation Forest], [100, 300, 1,000 trees; 256 or 1,024 users per tree], [stability], [#int(chosen("search_if").n_estimators) trees, #chosen("search_if").max_samples users],
  [GMM], [$K$ = 1 … 100; full or diagonal], [lowest BIC], [$K$ = #S.gmm_k, #S.gmm_cov],
  [One-Class SVM], [$gamma$ = 0.1–30 × default; $nu$ = 5%, our alarm rate], [stability], [$gamma$ = #chosen("search_svm").gamma_scale × default],
  [PCA], [80, 90, 95, 99% of the variance], [90%, a common choice], [#S.pca_k components],
  [Autoencoder], [bottleneck 2 … 16; one or two hidden layers], [smallest that explains 90% of the variance of held-out users], [bottleneck #aebest.bottleneck, hidden 64–32],
  [*Deep SVDD*], [two objectives; output size 8, 16, 32], [stability], [#chosen("search_svdd").objective, #chosen("search_svdd").rep_dim],
)

#figure(kind: image, graph("report_settings"), caption: [Choosing settings by stability. Settings run from most local or cheapest (left) to most global or most expensive (right). Orange: the chosen one, the first above the dotted line (best − 0.05). For the forest: number of trees / users per tree. For Deep SVDD: one-class or soft-boundary objective / output size.]) <fig-settings>

#figure(kind: image, image("/figures/report_maps.png", width: 97%), caption: [Whom does each method flag? 10,000 test users on the first two principal components; red: the method's top 5%. The large cloud holds regular listeners, the small one (top left) users who were hardly active. DBSCAN is shown in @fig-dbscan.]) <fig-maps>

== Traditional methods

*Robust z-score.* The classical rule counts standard deviations from the mean, but outliers inflate both and can hide one another. The robust version uses the median and the median absolute deviation (MAD) @iglewicz:
$ z_j = abs(x_j - "median"_j) / (1.4826 dot "MAD"_j). $
A user's score is the mean of the three largest $z_j$. Watching many features one by one has a price known from control charts: with #S.inputs independent normal charts at ±3$sigma$, #pc(1 - calc.pow(0.9973, S.inputs)) of perfectly normal users would raise an alarm somewhere.
*Result:* for #int(val("mad_features", "city", "count")) of the #int(cm("mad", "TP") + cm("mad", "FP")) flagged users the most extreme "feature" is just a rare city. The rule mistakes _rare_ for _strange_.

*kNN distance* @knn is the plainest distance method: a user is unusual if the nearest others are far away. The score is the mean distance to the $k$ nearest of 30,000 training users.

*Local Outlier Factor (LOF)* @lof asks whether a user is lonelier than his or her neighbours are. With the reachability distance $"reach"_k (p, o) = max{k"-dist"(o), d(p, o)}$, the local reachability density $"lrd"_k (p)$ is the inverse of the mean reachability distance from $p$ to its $k$ nearest neighbours $N_k (p)$, and
$ "LOF"_k (p) = 1 / abs(N_k (p)) sum_(o in N_k (p)) ("lrd"_k (o)) / ("lrd"_k (p)). $
About 1 means "as dense as the neighbourhood"; well above 1 means a sparse spot beside a denser region. *Tuning:* small neighbourhoods are unstable. At $k$ = 10 the two halves agree on fewer than half of the flagged users (Jaccard #f(st("search_lof").at(0).stability)). The rule takes $k$ = #int(chosen("search_lof").n_neighbors), about 5% of the 30,000 fitted users and the largest value in our search; @sec-decision tests larger ones.
*Result:* the map shows what makes LOF different. It flags few users in the middle of the small cloud, because they have many neighbours like themselves, and more _between_ and _around_ the clouds. It still flags many hardly active users (@sec-robust).

*DBSCAN* @dbscan grows clusters from _core_ points, which have at least MinPts neighbours within $epsilon$. Points within $epsilon$ of a core point are _border_ points; the rest is _noise_. We run it on 10 principal components (#pc(S.pca10_variance) of the variance), because distances lose contrast in many dimensions.
New users are scored by their distance to the nearest core point.
#let knee = st("search_db").find(r => r.chosen)
*Result:* at the knee DBSCAN finds a single cluster with #pc(knee.noise, d: 1) noise (@fig-dbscan). The two clouds are joined by scattered users, so there are no separate groups to find.

#figure(kind: image, part("m1_dbscan", r: 0.667), caption: [DBSCAN. Left: the k-distance curve; its knee gives $epsilon$. Right: core (blue), border (orange) and noise points (red) on the first two principal components.]) <fig-dbscan>

== Model-based methods

*Isolation Forest* @iforest splits the data at random until every point is alone: anomalies, being few and different, are alone sooner. With $E[h(x)]$ the mean path length of $x$ over the trees and $c(n)$ the length expected for $n$ points, the score is $s(x) = 2^(-E[h(x)] \/ c(n))$.
*Tuning:* the forest needs many trees. With 100 trees the two halves agree only to #f(st("search_if").at(0).stability)\; with 1,000 to #f(chosen("search_if").stability). With few trees, luck decides which borderline users are flagged.

*Gaussian mixture model (GMM).* Normal users are a mixture of $K$ "types", each a normal distribution, fitted by EM: $p(x) = sum_(k=1)^K pi_k cal(N)(x | mu_k, Sigma_k)$. The score is $-log p(x)$: how improbable the user is under every type. *Tuning:* $"BIC" = -2 log L + p log n$ @bic weighs fit against the number of parameters $p$. It is lowest at $K$ = #S.gmm_k with full covariances (@fig-gmm).
#let gmmp = S.gmm_k * (S.inputs + S.inputs * (S.inputs + 1) / 2) + S.gmm_k - 1
This is a very flexible model: #int(gmmp) parameters for 30,000 users. BIC still accepts it, probably because many inputs are 0/1 columns that hardly vary inside a component, which makes the likelihood very high. It may also explain the GMM's modest stability (@fig-stab).

*One-Class SVM* @ocsvm maps users into the feature space of the kernel $k(x, x') = exp(-gamma norm(x - x')^2)$ and separates them from the origin with the largest margin. The score is the signed distance outside the boundary. Training cost grows about as $n^#f(val("slopes", methods.svm, "slope"), d: 0)$ in our timings, so we use 10,000 users. *Tuning:* a tight, wiggly boundary is unstable (#f(st("search_svm").at(0).stability)); a smooth one is chosen.

#figure(kind: image, part("m2_gmm", r: 0.667), caption: [GMM. Left: BIC against the number of components; the curves are not smooth because EM stops in different local optima. Right: test scores with the top-5% limit.]) <fig-gmm>

== Dimensionality reduction and deep learning

*PCA: two control charts in one.* PCA finds the orthogonal directions of largest variance. If the first $k$ ($P_k$) describe normal variation, a centred user $x$ splits into scores inside that subspace, $t = P_k^top x$, and a residual outside it. This gives the two statistics of multivariate process monitoring @jackson:
$ "SPE" = norm(x - P_k P_k^top x)^2, quad quad T^2 = sum_(j=1)^k t_j^2 / lambda_j, $
with $lambda_j$ the variance of component $j$. $T^2$ is large for a user who is extreme _along_ the usual directions; SPE for a user whom the kept components describe badly: one who _breaks_ the usual pattern, or simply has a rare value. As in process monitoring, we use both: the score is their sum, each divided by its training median.
*Result:* the charts complement each other (@fig-pca). #pc(st("spe_t2").at(0).values().at(1)) of the flagged users would also be flagged by SPE alone and #pc(st("spe_t2").at(1).values().at(1)) by $T^2$ alone. The largest single part of the flagged users' SPE is the length of the last plan (#pc(val("spe_share", "last_plan_days", "share of SPE (flagged)"))), a rare value.

#figure(kind: image, part("m3_pca", r: 0.667), caption: [PCA. Left: #S.pca_k components keep 90% of the variance. Right: the two statistics of 10,000 test users; red: the top 5% of their sum.]) <fig-pca>

*Autoencoder.* An autoencoder @hinton squeezes its input through a narrow bottleneck and rebuilds it; the score is the reconstruction error $1/d norm(x - g(f(x)))^2$. It learns what most users share, so unusual users are rebuilt badly. In the tutorial it was trained on accounts known to be real. We have no such list, so it learns from everybody.
*Tuning:* a wide bottleneck simply copies its input, unusual users included, so we take the smallest that explains 90% of the variance of held-out users: #aebest.bottleneck units (#pc(aebest.at(EV))). PCA with #aebest.bottleneck components explains #pc(S.cumvar8), so the network does find curved structure that PCA cannot (@fig-ae).

#figure(kind: image, part("m3_autoencoder", r: 0.667), caption: [Autoencoder. Left: explained variance against bottleneck size. Right: loss of one network; training and held-out users stay together, so there is no overfitting.]) <fig-ae>

== Additional method: Deep SVDD <sec-svdd>

*Why this method?* The One-Class SVM draws a boundary, but with a fixed kernel and only 10,000 users. The autoencoder learns its own representation, but is trained to rebuild, not to detect. Deep Support Vector Data Description @deepsvdd combines them: it _learns_ the space in which normal users fit into a small sphere. It is not part of the tutorial material.

#block(breakable: false)[*From SVDD to Deep SVDD.* Classical SVDD @svdd looks for the smallest sphere, with centre $c$ and radius $R$, that contains most of the data in a kernel feature space $phi.alt_k$:
$ min_(R, c, xi) R^2 + 1/(nu n) sum_i xi_i quad "subject to" quad norm(phi.alt_k (x_i) - c)^2 <= R^2 + xi_i, quad xi_i >= 0. $]
The slack variables $xi_i$ allow some points outside, and $nu$ controls how many. With an RBF kernel this is equivalent to the One-Class SVM. The kernel is fixed in advance and the cost grows at least quadratically with $n$.
Deep SVDD replaces $phi.alt_k$ by a neural network $phi.alt(dot.c; W)$ and learns its weights $W$. Its one-class objective is
$ min_W 1/n sum_(i=1)^n norm(phi.alt(x_i; W) - c)^2 + lambda/2 norm(W)_F^2. $
The first term pulls all training users towards the centre; the second is weight decay. Since most users are normal, the network must find what they have in common to bring them close to $c$. A user without these common factors lands farther away, and that distance is the score:
$ s(x) = norm(phi.alt(x; W) - c)^2. $
Training uses mini-batches, so the cost is linear in $n$ and all #int(val("splits", "train", "users")) training users can be used.

*The trap: hypersphere collapse.* The objective has a perfect but useless solution: map _every_ user to $c$. We follow the authors' three safeguards:
- *The centre is fixed* before training, as the mean of the initial representations (with coordinates near 0 moved to ±0.1). If $c$ were learned, all weights could become 0.
- *No bias terms.* A bias in the last layer could output $c$ while ignoring the input.
- *Unbounded activations* (leaky ReLU). A bounded one could saturate to a constant.

*A second objective.* The authors also propose a _soft boundary_, which learns the radius $R$ and pulls in only the users outside the sphere:
$ min_(R, W) R^2 + 1/(nu n) sum_(i=1)^n max{0, norm(phi.alt(x_i; W) - c)^2 - R^2} + lambda/2 norm(W)_F^2. $
Since users inside are left alone, it could stop the shrinking. We tried both, with $nu$ = 5%.

*Implementation.* Layers #S.inputs → 64 → 32 → output, first trained for 20 epochs as the encoder of an autoencoder, so that $c$ is the mean of meaningful representations. The one-class objective stops when the held-out distance no longer falls by at least 1% within five epochs; the soft boundary runs for 50 epochs. The final model averages three networks.

#let col = st("collapse")
#figure(
  kind: image,
  grid(
    columns: (0.9fr, 1.05fr, 1fr), gutter: 8pt, align: horizon,
    part("m4_deep_svdd", l: 0.245, r: 0.487), part("m4_deep_svdd", l: 0.49, r: 0.745),
    {
      set text(size: 7.8pt)
      table(
        columns: (1fr, auto, auto, auto), align: (left, center, center, center), inset: (x: 3pt, y: 4pt), stroke: (x, y) => (bottom: 0.4pt + luma(200)),
        head[Network (seed)][42][7][2027],
        [Norm of the centre], ..col.map(r => f(r.at("||c||"), d: 1)),
        [Mean distance to it], ..col.map(r => f(r.at("mean ||phi(x) - c||"), d: 3)),
        [Distance / norm], ..col.map(r => pc(r.at("distance / ||c||"), d: 2)),
      )
    },
  ),
  caption: [Deep SVDD shrinks. Left: the mean squared distance to the centre falls by more than two orders of magnitude. Middle: the learned representation of 10,000 test users. Right: how close the test users end up to the centre.],
) <fig-svdd>

*Result: unreliable.* Even its best setting has a stability of only #f(chosen("search_svdd").stability), far below every other method in @fig-settings, and the soft boundary does not help. @fig-svdd shows why. The safeguards prevent the exact collapse, but the average user still lies within #pc(calc.max(..col.map(r => r.at("distance / ||c||"))), d: 2) of the centre's norm.
What little spread is left depends on the seed and the sample. The objective rewards mapping _everyone_ to the centre, while a reconstruction error must keep whatever is needed to describe a user.

= Which detector can we trust? <sec-trust>

Three label-free tests, each with its own weakness, so none decides alone. The rule, fixed in advance: *the best mean rank over the three tests wins*.

== Test 1: do the clusters get cleaner?

If the flagged users really are anomalies, removing them should make the natural clusters clearer. This is the removal test from the course. We cluster the test users with K-means ($k$ = #S.k_users, by silhouette), remove a method's top users, and cluster again. Removing users _at random_ is the baseline.
Four indices judge the result: Silhouette @silhouette, Davies–Bouldin @dbi, Calinski–Harabasz @chi and Dunn (generalised @gendunn: distances between cluster centres, because the closest pair among #int(S.test_users) users is just one arbitrary pair).

#figure(kind: image, graph("report_removal"), caption: [The removal test. ↑: higher is better; ↓: lower is better. The decision uses the values at 5%.]) <fig-removal>

*LOF is first* (@fig-removal). It improves all four indices more than random removal does, and it leads on Silhouette and Calinski–Harabasz. The margin on the Silhouette is small (gain over random #f(val("gain", "LOF", "Silhouette"), d: 3), GMM #f(val("gain", "GMM", "Silhouette"), d: 3)). Most other methods raise some indices and lower others. The gains are gradual, not the sharp jump of a textbook example, because the two clusters are not cleanly separated.
_Weakness:_ the test favours users who are far away in Euclidean distance.

== Test 2: are planted anomalies caught? <sec-injected>

We plant anomalies whose kind we know: copies of real test users, changed step by step towards five extremes (@tab-kindsdef). *Why step by step?* Extremes are easy, and a test that everyone passes says nothing. So a planted user moves only 10%, 25%, 50%, 75% or all of the way. All dependent features are recomputed, so every planted user is a possible user.
There are #S.n_injected users per kind and strength, repeated with five seeds.

#tbl(
  columns: (auto, 1fr), label: <tab-kindsdef>, caption: [The planted anomalies at full strength. All other features keep the values of a real user.],
  head[Kind][What is changed],
  [Bot], [400–800 plays a day, at most 5% different songs, active every day with almost no variation],
  [Heavy skipper], [90–100% of songs skipped, almost none completed, 5–20 seconds per play],
  [Payment irregular], [at least half of the transactions free, at most 30% of the list price paid, 4–6 payment methods, 3–8 expiries before the transaction date],
  [Data error], [3–9 days with more than 24 hours logged (fewer days at lower strength)],
  [Super-fan], [18–22 hours of ordinary listening every day],
)

The result is the *operating characteristic (OC) curve* of quality control: the probability $beta$ of _missing_ a change, against the size of the change, at a fixed alarm rate (@fig-oc). Each method's limit is set so that it flags 5% of the _real_ users. This is an alarm rate, not a false-alarm rate: some of those 5% may be true anomalies, and without labels we cannot know how many.

#figure(kind: image, graph("report_oc"), caption: [OC curves: share of planted anomalies missed at a 5% alarm rate. The lower the curve, the better the detector. Strength 0 is an ordinary user.]) <fig-oc>

- *Size decides.* At full strength LOF misses #pc(1 - oc("lof", "1.0")) of the anomalies, at half strength #pc(1 - oc("lof", "0.5")). At 10% nearly everything except data errors is missed, by every method.
- *The GMM has the highest power* (#pc(power("gmm")) caught on average), then Deep SVDD (#pc(power("svdd")), but see @sec-robust) and LOF (#pc(power("lof"))). The Isolation Forest is last (#pc(power("iforest"))); it catches only #pc(caught("iforest", "data error")) of the data errors, probably because they differ in few features, which random splits rarely pick.
#let ock(m, k, s) = st("oc_kind").find(r => r.method == methods.at(m) and r.kind == k).at(s)
- *More extreme can be harder.* The autoencoder catches #pc(ock("ae", "heavy skipper", "0.5")) of the half-strength skippers but only #pc(ock("ae", "heavy skipper", "1.0")) of the full ones. Real one-day users who skip everything exist, so the network has probably learned to rebuild them.

_Weakness:_ the planted kinds are our own idea of an anomaly.

== Test 3: would other data flag the same users?

The z-score, PCA and LOF would flag almost the same people if they had been trained on others (@fig-stab, left). Deep SVDD would replace about half of its list, although it averages three networks. _Weakness:_ a method can be stably wrong, as the z-score and its rare cities show.

#figure(
  kind: image,
  grid(columns: (1fr, 1fr), gutter: 16pt, align: bottom, graph("report_stability"), graph("report_votes")),
  caption: [Left: overlap of the top 5% of two models fitted on separate halves of the training users (dashed: two random lists). Right: how many methods flag a test user; #int(st("votes").at(0).count) users are flagged by none.],
) <fig-stab>

*Agreement between methods* is not a test, since similar methods agree whether or not they are right. But it is informative: only #st("votes").at(10).count of #int(S.test_users) test users are flagged by all ten methods (@fig-stab, right). No single method tells the whole story.

== The decision <sec-decision>

#key[*We choose LOF.* It is first on the removal test and third on the other two, with a mean rank of #f(best("lof"), d: 1) against #f(best("knn"), d: 1) for kNN distance and the GMM (@fig-decision). It also stays first when any one of the three tests is left out.]

#figure(kind: image, graph("report_decision", width: 88%), caption: [Rank of every method on the three tests (1 = best), sorted by the mean rank. Equal results share a rank.]) <fig-decision>

#let lofk = N.lof_check
*How much does this depend on $k$?* The rule had picked the largest $k$ in our search, so after the final run we tested two larger values with the same seeds. Doubling $k$ to 3,200 changes little. *At 6,400 LOF falls to place #lofk.at(2).place.* It is then no longer local: it agrees with itself very well (stability #f(lofk.at(2).at("search stability")) in the search), but it catches only #pc(lofk.at(2).power) of the planted anomalies, and removing its users makes the clusters _worse_.
And our own rule would have fallen for it: with 6,400 in the search, 1,600 would have missed the 0.05 tolerance by #f(lofk.at(2).at("search stability") - 0.05 - lofk.at(0).at("search stability"), d: 4). *Stability alone is a poor guide, because a detector can be stably wrong.* Our choice stays 1,600, as fixed in advance.

*More complex did not mean better.* The two neural networks come seventh and ninth. The autoencoder has average power and low stability; Deep SVDD's power is second here, but its verdicts change with the sample.

*A warning about alarms.* Our true false-alarm rate is unknown, but an example shows the danger. Suppose 1% of all users were anomalous, LOF caught #pc(power("lof")) of them, its average on the planted ones, and it also flagged 5% of the ordinary users. Bayes' rule then gives a precision of only #pc(0.01 * power("lof") / (0.01 * power("lof") + 0.99 * 0.05)): about nine of ten alarms would be false.
This is the *base-rate fallacy* @axelsson. A short list, agreement between methods, and a readable reason for every flag are ways to live with it.

== How robust is the decision? <sec-robust>

The decision rests on choices that could have been made differently. After the final run we therefore repeated it on Kaggle, changing one choice at a time and keeping all settings as chosen (@fig-robust). The networks are trained again and the random halves differ, so the mean ranks move a little. *Deep SVDD moves a lot:* with the same settings it catches #pc(R.svdd.power) of the planted anomalies instead of #pc(power("svdd")), place #R.svdd.at("power place") instead of second. Its power is as unreliable as its list. These runs change nothing above\; they show how far the result carries.

#figure(kind: image, graph("report_robust"), caption: [The decision repeated with other choices. Left: LOF at other values of $k$, against the best of the other nine methods. Right: mean ranks of all ten methods. Above the dotted line LOF stays first; below it, it does not.]) <fig-robust>

#let rk(c, m) = f(R.choices.at(c).at("mean rank").at(methods.at(m)), d: 1)
*What does not change the winner.* LOF is first at alarm rates of 1%, 2%, 5% and 10%, when only a random 80% of the test users are scored (#R.at("resamples won") of 10 draws\; a weak check, since the draws overlap and no model is fitted again), with the Manhattan distance, for every $k$ of kNN distance from 10 to 3,200, and without the profile inputs. The last point matters because #(R.inputs.all - R.inputs.behaviour) of our #R.inputs.all inputs describe the profile (city, channel, age, gender, tenure), not behaviour.

#let big = R.lof.find(r => r.k == 6400)
#let ordinal(place) = ("first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth", "tenth").at(place - 1)
*What does change it:*
- *A neighbourhood that is too small or too large.* Below $k$ = 800 kNN distance wins, at 800 the two are level, and at 6,400 LOF falls far behind: #ordinal(big.place) here, #ordinal(lofk.at(2).place) in @sec-decision, because these are separate runs. It wins at 1,600 and 3,200, that is 5–11% of the fitted users.
- *A Mahalanobis-type distance:* the Euclidean distance on the whitened principal components that keep 90% of the variance, which removes the correlations between the inputs. If both LOF and kNN distance use it, LOF drops to place #R.choices.mahalanobis.at("LOF place"), closely behind the GMM, the One-Class SVM and PCA. If only LOF uses it, LOF is #(("fifth", "sixth").at(R.choices.at("mahalanobis, LOF only").at("LOF place") - 5)) and kNN distance first. (With Manhattan, LOF stays first either way.) Who is flagged depends on the distance too: LOF's Euclidean list overlaps with its Mahalanobis list by only #f(R.at("overlap with LOF").mahalanobis), and with its Manhattan list by #f(R.at("overlap with LOF").manhattan).
- *Leaving out the barely observed users.* If only users with at least five active days are kept (#int(R.at("active test users").at("5")) test users), *PCA is clearly first* (mean rank #rk("active5", "pca"), LOF #rk("active5", "lof")). The limit itself hardly matters: with 3, 7 or 10 days PCA is first as well (#rk("active3", "pca"), #rk("active7", "pca") and #rk("active10", "pca")\; LOF #rk("active3", "lof"), #rk("active7", "lof") and #rk("active10", "lof")). So removing the #pc(1 - R.at("active test users").at("3") / S.test_users) of users with one or two active days is enough. On the users they share, PCA's lists for 3 and for 10 days still overlap by #f(R.pca.overlap.at("3-10")). The detectors were also _fitted_ on such users only, so the advantage is that of PCA trained on well-observed users.

#let few(m) = pc(R.groups.at(m).at("0.05").at("under 5 active days"))
*Why does the last change matter so much? We do not know.* Barely observed users alone do not explain it: #few("LOF") of LOF's flagged users have fewer than five active days, but so have #few(methods.pca) of PCA's.

#key[LOF is the choice of our rule for the question fixed in advance: one detector for _all_ users. For the #pc(R.at("active test users").at("5") / S.test_users) of users with at least five active days, the evidence favours PCA.]

= Who are the unusual users? <sec-kinds>

#let P = R.pca
#let G = P.kinds.groups
#let sign(i, k) = pc(G.at(i).signs.at(k))
#let PL = P.limits.at("5")
#let profile = ("city", "age", "registered_via", "gender", "tenure_days").map(k => P.at("share of the score, flagged").at(k)).sum()
#let hours(x) = if x < 60 [#f(x, d: 0) s] else if x < 7200 [#f(x / 60, d: 0) min] else [#f(x / 3600, d: 1) h]

== The users we would check first <sec-pcalist>

Following @sec-robust, we take the users with at least five active days and let PCA, fitted on such users only, flag the top 5%: #int(PL.users) of #int(PL.test) test users. With 4 to 8 groups allowed, as before, K-means and the silhouette pick four (@tab-pcakinds). But the silhouette is low and almost flat (#f(P.kinds.silhouette.at("4"))), so the groups are a description, not a discovery.

#tbl(
  columns: (1.5fr, 1fr, 1fr, 1fr, 1fr, 1fr), align: (left,) + (center,) * 5, label: <tab-pcakinds>,
  caption: [The users PCA flags among those with at least five active days: medians, and shares of users with a sign (from a later run, as @sec-robust).],
  head[][Irregular payers][Long prepaid plans][Heavy listeners][Skippers][Not flagged],
  ..{
    let line(name, show_, last) = (name, ..G.map(show_), last)
    let med(name, key, show_) = line(name, g => show_(g.median.at(key)), show_(PL.at("median, others").at(key)))
    let has(name, key) = line(name, g => pc(g.signs.at(key)), pc(PL.at("signs, others").at(key)))
    line([Users], g => int(g.users), int(PL.test - PL.users))
    med([Active days], "days_active", x => f(x, d: 0))
    med([Listening per active day], "mean_daily_secs", hours)
    med([Share of songs skipped], "skip_ratio", pc)
    med([Length of the last plan (days)], "last_plan_days", x => f(x, d: 0))
    has([Auto-renewal off], "auto-renew off")
    has([3 or more payment methods], ">= 3 payment methods")
    has([A day above 20 hours], "heavy day (> 20 h)")
  },
)

+ *Irregular payers* listen like everyone else, but #sign(0, ">= 3 payment methods") have used three or more payment methods, #sign(0, "cancellation") have cancelled before, and #sign(0, "free transaction") had a free transaction.
+ *Long prepaid plans:* the median plan lasts #f(G.at(1).median.last_plan_days, d: 0) days, without auto-renewal. Their listening is ordinary, too.
+ *Heavy listeners* play music for #f(G.at(2).median.mean_daily_secs / 3600, d: 0) hours a day. #sign(2, "corrupt day (> 24 h logged)") have an impossible day above 24 hours, and #sign(2, "looping (unique-song ratio < 0.3)") replay few songs: fans, shared accounts, bots or faulty loggers.
+ *Skippers* give up on most of their songs. Perhaps they do not find what they like.

#key[Two thirds of this list (#pc((G.at(0).users + G.at(1).users) / PL.users)) fall into the two groups that stand out by how they _pay_, with ordinary listening.]

== Why was this user flagged? <sec-example>

#let ex = G.at(1).example
#let profile-inputs = ("city", "age", "registered_via", "gender", "tenure_days")
#let profile-of(user) = profile-inputs.map(k => user.contributions.at(k)).sum() / user.score
A PCA score can be split exactly into one part per input, so every alarm comes with its reasons. @fig-example shows one user. It is the user closest to the centre of the long prepaid plans. We chose this group because its reasons are the clearest; the examples of the other three are in `robustness.ipynb`.

#figure(kind: image, grid(columns: (1.35fr, 1fr), gutter: 10pt, align: horizon,
  graph("report_example"),
  {
    set text(size: 7.8pt)
    let row(name, key, show_) = (name, show_(ex.values.at(key)), show_(P.at("median, all").at(key)))
    let n(x) = f(x, d: 0)
    table(columns: (1fr, auto, auto), align: (left, center, center), inset: (x: 4pt, y: 3.2pt), stroke: (x, y) => (bottom: 0.4pt + luma(200)),
      head[][This user][Median],
      ..row([Last plan (days)], "last_plan_days", n), ..row([Transactions], "n_transactions", n),
      ..row([Auto-renewal], "last_auto_renew", x => if x == 1 [on] else [off]),
      ..row([Active days], "days_active", n), ..row([Listening per active day], "mean_daily_secs", x => [#f(x / 3600, d: 1) h]),
      ..row([Share of songs skipped], "skip_ratio", pc))
  }), caption: [One flagged user. Left: the parts of the PCA score, from the largest to the smallest; the two orange ones make up most of it. Right: some of the user's values (rounded) next to the median of all test users with at least five active days.]) <fig-example>

One payment for #f(ex.values.last_plan_days, d: 0) days instead of a monthly renewal gives #pc((ex.contributions.last_plan_days + ex.contributions.n_transactions) / ex.score) of the score. The listening is ordinary. This looks less like fraud than like a customer to contact before the plan runs out.

*Read the reasons before acting.* Over the whole list, #pc(profile) of the score comes from the profile (#pc(P.at("share of the score, flagged").city) from the city alone). For the central user of the irregular payers, the largest group, it is even #pc(profile-of(G.at(0).example)). A rare city is no reason to check anybody, so such an alarm should be skipped.

== All users: the consensus of ten methods <sec-consensus>

Which kinds appear if nobody is left out? Here we take the *#int(S.flagged) users (1%) on whom the ten methods agree most*, by mean percentile rank over all #int(S.users) users. Two groups are clearest (silhouette #f(st("ks").at(0).silhouette)), but too coarse to be useful; the best finer split has four (#f(st("ks").at(2).silhouette)). Read them as overlapping types, not sharp clusters.

#tbl(
  columns: (1.4fr, 1fr, 1fr, 1fr, 1fr, 1fr), align: (left,) + (center,) * 5, label: <tab-kinds>,
  caption: [The four kinds of unusual users (medians), compared with all others.],
  head[][Heavy listeners][Barely active][Skippers][One-day visitors][Not flagged],
  ..{
    let cols = ("cluster 0", "cluster 1", "cluster 2", "cluster 3", "not flagged")
    let line(name, key, show_) = (name, ..cols.map(c => show_(val("profile_fine", key, c))))
    line([Users], "users", int)
    line([Active days], "days_active", x => f(x, d: 0))
    line([Listening per active day], "mean_daily_secs", x => if x < 60 [#f(x, d: 0) s] else if x < 7200 [#f(x / 60, d: 0) min] else [#f(x / 3600, d: 1) h])
    line([Share of songs skipped], "skip_ratio", pc)
    line([Transactions], "n_transactions", x => f(x, d: if calc.fract(x) == 0 { 0 } else { 1 }))
  },
)

*Heavy listeners and skippers return* (@tab-kinds). New are the *barely active users*, seen on two days for a quarter of an hour, and the *one-day visitors*, who open the application once, skip everything and leave within a minute. On the map (@fig-tsne) they occupy different regions. Unusual contracts are no group of their own here, but run through the first three: #pc(lift("long last plan (> 30 days)", "flagged")) of the flagged users have a plan of more than 30 days (others: #pc(lift("long last plan (> 30 days)", "not flagged"))).

#figure(kind: image, box(width: 35%, part("char_tsne", l: 0.5)), caption: [t-SNE map @tsne (perplexity 40) of the flagged users and 4,000 others (grey). Group 0: heavy listeners, 1: barely active, 2: skippers, 3: one-day visitors. Neighbours on the map are similar users; distances between far-apart groups mean nothing.]) <fig-tsne>

*Two cautions.* #pc(S.sign_flagged) of the flagged users show at least one readable sign, but so do #pc(S.sign_others) of the others: signs explain a flag, they do not replace the detector. And #pc(S.short_flagged) of the flagged users have fewer than five active days (others: #pc(S.short_others)), so "unusual" partly means "hardly observed".

*The choice of the detector also decides who is flagged.* LOF's own list overlaps with the consensus list of the same length by only #f(R.at("overlap consensus").at("0.05")). It, too, holds barely active users, skippers and one-day visitors, but no separate group of heavy listeners (`robustness.ipynb`).

= A look from outside: churn <sec-churn>

Only now do we open the churn label, on the test users. It is a *secondary and imperfect* yardstick: most people leave for ordinary reasons, and a super-fan is unusual but stays. Nothing above was changed because of it.

== Do unusual users leave more often?

#let gc(i) = {
  let (low, high) = G.at(i).at("churn 95%")
  [#pc(G.at(i).churn), #f(100 * low, d: 0)–#f(100 * high, d: 0)%]
}
*Many do.* Churn rises from #pc(votes(0)) of the users flagged by no method to #pc(votes(8)) at eight; beyond that the groups are too small to say more (@fig-churngroups). *Contracts stand out most.* On PCA's list the users with long prepaid plans leave most often (#gc(1)\; all with 95% intervals). Irregular payers (#gc(0)), heavy listeners (#gc(2)) and skippers (#gc(3)) leave less often, but still more than users who are not flagged (#pc(PL.at("churn, others"))). Heavy listeners and skippers also have auto-renewal off more often (#sign(2, "auto-renew off") and #sign(3, "auto-renew off"), against #pc(PL.at("signs, others").at("auto-renew off"))), so we cannot say how much is due to the listening.

#figure(kind: image, graph("report_churn_groups", width: 76%), caption: [Churn rates. Left: test users by the number of methods that flag them, with 95% Wilson intervals. Middle: the four kinds. Right: flagged users with a contract sign (orange) or an extreme day (blue).]) <fig-churngroups>

== Which detector matches churn best?

We use the PR-AUC as the main measure, because churners are a minority and it ignores the many easy negatives that flatter a ROC curve @saito. *PCA matches churn best* (#pr("pca"), 95% bootstrap interval #f(val("boot", methods.pca, "PR-AUC 2.5%"), d: 3)–#f(val("boot", methods.pca, "PR-AUC 97.5%"), d: 3)). LOF, the choice of our rule, is eighth (#pr("lof")), and the Isolation Forest, last on the label-free tests, is second (@tab-churn, @fig-roc). *Finding unusual users and predicting who leaves are different tasks.*

#let ranked = methods.keys().sorted(key: m => -main(m, "PR-AUC"))
#tbl(
  columns: (1.5fr,) + (auto,) * 11, align: (left,) + (center,) * 11, size: 7.8pt, inset: (x: 3.6pt, y: 3pt), label: <tab-churn>,
  caption: [Churn on the test split. Precision, recall, F1, accuracy and the confusion matrix (TP, FP, FN, TN) hold when each method flags its top 5% (#int(cm("pca", "TP") + cm("pca", "FP")) users).],
  head([Method], [PR-AUC], [ROC-AUC], [P\@1%], [Precis.], [Recall], [F1], [Accur.], [TP], [FP], [FN], [TN]),
  ..for m in ranked {
    (nice(methods.at(m)), f(main(m, "PR-AUC"), d: 3), f(main(m, "ROC-AUC"), d: 3), f(main(m, "precision@1%")), f(main(m, "precision@5%")), f(main(m, "recall@5%")),
      f(main(m, "F1 (top 5%)")), f(main(m, "accuracy (top 5%)"), d: 3), int(cm(m, "TP")), int(cm(m, "FP")), int(cm(m, "FN")), int(cm(m, "TN")))
  },
  table.hline(stroke: 0.8pt + accent),
  [_Random ranking_], f(base, d: 3), [0.500], f(base), f(base), [0.05], f(st("baselines").at(0).at("F1 (top 5%)")), f(st("baselines").at(0).at("accuracy (top 5%)"), d: 3), [–], [–], [–], [–],
  [_"Nobody churns"_], [–], [–], [–], [–], [0.00], [–], f(1 - base, d: 3), [0], [0], int(S.test_churners), int(S.test_users - S.test_churners),
)

#figure(kind: image, box(width: 90%, part("churn_roc_pr")), caption: [ROC curves (left) and precision-recall curves (right) for churn on the test users. AP is the PR-AUC.]) <fig-roc>

#figure(kind: image, graph("report_confusion", width: 62%), caption: [Confusion matrices for churn: LOF, our choice, and PCA, the best match. In brackets: share of the row.]) <fig-confusion>

*Reading the matrices* (@fig-confusion). Of the #int(S.test_churners) churners PCA flags #int(cm("pca", "TP")) and LOF #int(cm("lof", "TP"))\; a random list of the same length would catch about #int(0.05 * S.test_churners). *Accuracy misleads:* every method scores below the #f(1 - base, d: 3) of predicting that nobody churns.

*Why is churn a weak yardstick? The signal is in the payments.* An Isolation Forest on the listening features alone is at chance (ROC-AUC #f(val("groups", "listening", "ROC-AUC"))), on the payment features it reaches #f(val("groups", "payment", "ROC-AUC")). The single rule "auto-renewal is off" has a PR-AUC of #f(rule.at("PR-AUC"), d: 3), more than any detector. For churn, use a churn model.

#let sens = st("late")
== Why we left out the March payments <sec-leak>

*A payment in March can be the answer itself.* Churn asks whether a user whose membership runs out in March 2017 renews it, and most renewals are paid in March. Our first features used every payment up to 31 March: #pc(leak("any transaction in March", "0")) of the users who stayed have a transaction in March, but only #pc(leak("any transaction in March", "1")) of those who left.
An Isolation Forest that saw nothing but payments then reached a ROC-AUC of #f(S.leak_pay) on churn. That was too good to be true: it was looking at the renewal, not predicting it. This is called a *leak*.

*The fix* is to use only what was known before the user had to decide (@fig-time). The same check then gives #f(S.clean_pay). For finding unusual users alone, the March payments would have been fair data; we gave them up so that this comparison with churn means something. @fig-leak shows how much every method would have been flattered.

#let slot(title, body, fill, stroke) = box(width: 100%, inset: (x: 6pt, y: 6pt), fill: fill, stroke: 0.6pt + stroke, {
  set align(center)
  set text(size: 8.4pt)
  [*#title*\ #body]
})
#figure(
  kind: image,
  grid(
    columns: (1.1fr, 1.25fr, 1.25fr), gutter: 4pt,
    ..([Up to 28 February], [1 March to the expiry date], [From the expiry date on]).map(t => align(center, text(size: 8.4pt, fill: accent, weight: "bold", t))),
    slot([Payments: used], [plan, price, auto-renewal], rgb("#e3eef9"), accent), slot([Payments: not used], [may be the renewal itself], rgb("#fbe6da"), rgb("#c8571b")), slot([Payments: not used], [the renewal itself], rgb("#fbe6da"), rgb("#c8571b")),
    slot([Listening: not in our data], [the file we use starts on 1 March], luma(245), luma(170)), slot([Listening: used], [songs, hours, skips], rgb("#e3eef9"), accent), slot([Listening: not used], [the decision is already made], rgb("#fbe6da"), rgb("#c8571b")),
  ),
  caption: [What the features may contain. The expiry date is taken from the user's last payment before 1 March. _Example:_ if it is 20 March, we use payments up to 28 February and listening from 1 to 19 March.],
) <fig-time>

#figure(kind: image, graph("report_leak", width: 54%), caption: [What the leak was worth: PR-AUC on churn for the same users and settings, with and without the March data.]) <fig-leak>

*Is a leak left?* For #pc(S.late_share) of the test users the expiry date lies after March, so all their March logs are used. Without them no PR-AUC changes by more than #f(calc.max(..sens.map(r => calc.abs(r.at("PR-AUC (without them)") - r.at("PR-AUC (all)")))), d: 3), and every ROC-AUC rises. A leak would do the opposite.

*Did leaving out users distort churn?* No. We excluded users without a usable listening day; the share of churners is #pc(dq("churn rate: users with logs before their anchor"), d: 2) among those kept and #pc(dq("train: churn rate"), d: 2) overall.

= Beyond the requirements: scalability

A monitoring system must rescore many users. On the log-log axes of @fig-scale a slope $b$ means that time grows as $n^b$. LOF takes #f(main("lof", "runtime_s"), d: 0) seconds to fit and to score all test users, which is fine for a daily run; PCA needs less than one. The networks are the slowest, without a gain in quality. kNN only stores the users when it is fitted; its cost lies in scoring.

#figure(
  kind: image,
  grid(columns: (1fr, 1.05fr), gutter: 8pt, align: horizon,
    part("bonus_scalability"),
    {
      set text(size: 7.8pt)
      table(
        columns: (1fr, auto, auto, auto), align: (left, center, center, center), inset: (x: 3.5pt, y: 3.2pt), stroke: (x, y) => (bottom: 0.4pt + luma(200)),
        head[Method][Slope][Fit (s)][Fit + score (s)],
        ..for r in st("slopes") { (nice(r.row), f(r.slope, d: 1), f(r.at("seconds, all users"), d: 1), f(val("main", r.row, "runtime_s"), d: 1)) },
      )
    },
  ),
  caption: [Left: fit time against the number of training users (log-log). Hollow markers: sizes above the cap at which a method uses a random subsample (kNN, LOF and GMM 30,000, DBSCAN 20,000, One-Class SVM 10,000 users). Right: slope below the cap, seconds to fit one model on all users, and seconds to fit the final model and score the test users.],
) <fig-scale>

= Discussion and conclusions

== Answers to the three questions

*1. Which detector can we trust?* *LOF for one list over all users, PCA for users we have observed well.* Our rule chose LOF, and @sec-robust shows how far that choice carries. LOF's weak spot is payment irregularities: it catches #pc(caught("lof", "payment irregular")) of the planted ones, the GMM #pc(caught("gmm", "payment irregular")).

*2. What kinds of unusual users are there?* Among the users we know well: irregular payers, long prepaid plans, heavy listeners and skippers. Among all users also the barely active and one-day visitors, whom we have hardly seen. The heavy listeners may include fans worth rewarding.

*3. Do they match churn?* Partly. Unusual users leave more often, above all those with unusual contracts. How much unusual _listening_ adds we did not separate; a detector that sees only listening ranks churners no better than chance.

== Trade-offs

No method and no measure was best at everything (@tab-tradeoffs).

#let p1(m) = main(m, "precision@1%")
#let r1(m) = p1(m) * calc.floor(0.01 * S.test_users + 1) / S.test_churners
#tbl(
  columns: (0.85fr, 2.1fr, 1.35fr), label: <tab-tradeoffs>, caption: [Trade-offs between criteria.],
  head[Trade-off][What we saw][What we chose],
  [*Power against stability*], [The GMM catches most planted anomalies (#pc(power("gmm"))), but two halves of the data agree on its list only to #stab("gmm"). The z-score is the most stable (#stab("mad")) and catches #pc(power("mad")).], [LOF, third on both (#pc(power("lof")), #stab("lof")): no low rank on any of the three tests.],
  [*Local against global*], [A small $k$ sees fine detail and reacts to chance; a very large one is stable and misses more.], [A moderate $k$; stability alone would not have shown the upper limit.],
  [*Precision against recall*], [A longer list finds more of what we look for, at the price of more checks. On churn the autoencoder's precision falls from #pc(p1("ae")) in its top 1% to #pc(main("ae", "precision@5%")) in its top 5%, while recall rises from #pc(r1("ae")) to #pc(main("ae", "recall@5%")). It is not a law: for half of the methods, PCA and LOF among them, precision rises too.], [5% to compare methods. In practice, as many alarms as the team can check.],
  [*ROC-AUC against PR-AUC*], [They disagree about the winner on churn: the Isolation Forest leads on ROC-AUC (#f(main("iforest", "ROC-AUC"), d: 3)\; PCA #f(main("pca", "ROC-AUC"), d: 3)), PCA on PR-AUC (#pr("pca")\; forest #pr("iforest")).], [PR-AUC, because only the top of the list is ever checked.],
  [*Quality against cost and clarity*], [LOF needs #f(main("lof", "runtime_s"), d: 0) s and gives only a score. PCA needs less than a second, and its residuals point to the features that broke the pattern.], [PCA where it is also the better detector.],
)

== What KKBox should do

- *Split the users by how much we have seen of them.* With at least five active days, *PCA control charts, fitted on these users only, decide* who is checked, with the GMM as a second opinion for payment irregularities.
- *With fewer days, do not judge the individual user yet.* A single odd day is a reason to collect more data. These users are #few("LOF") of LOF's list, so LOF over all users is an overview of what is unusual, not a work list.
- *Within the list, start with the users on whom many methods agree.*
- *Send each kind to the right team.* Long prepaid plans go to retention, before the plan ends. Irregular payers go to billing. Heavy listeners get a human check: a faulty logger, fraud, or a fan for the loyalty programme. Skippers are a hint for the recommendations.
- *Show the reasons with every alarm* (@sec-example), and skip those that rest on the profile.
- *Read the barely active users and one-day visitors as a group, not one by one.* Most were seen too briefly to judge a single user, but many of them together are a hint about the first days in the application.

== What went wrong, and what we learned <sec-attempts>

@tab-attempts lists what failed.

#tbl(
  columns: (1fr, 1.5fr, 1.35fr), label: <tab-attempts>, caption: [Attempts that failed or were replaced.],
  head[Attempt][What went wrong][What we did],
  [Tuning every method on churn], [The project answered "who will leave?" instead of "who is unusual?", and the label decided which method looked best.], [Label-free rules and tests, fixed before the final run.],
  [Features from the whole of March], [They contained the renewal itself. The Isolation Forest's PR-AUC on churn would be #f(val("leaky", methods.iforest, "leaky PR-AUC")) instead of #f(main("iforest", "PR-AUC")).], [Only facts known in time (@sec-leak).],
  [Imputing before scaling], [Age stayed in years and dominated all distances.], [Scale first, then impute (@sec-prep).],
  [Planting only extreme anomalies], [Every method did well, so the test hardly told them apart.], [Five strengths and OC curves.],
  [Soft-boundary Deep SVDD], [It was meant to stop the shrinking; stability stayed low (#f(calc.min(..st("search_svdd").slice(3).map(r => r.stability)))–#f(calc.max(..st("search_svdd").slice(3).map(r => r.stability)))).], [Kept in the search; the rule chose the simpler objective.],
  [Settings tuned on churn, PCA with SPE only], [It matched churn better (PR-AUC #f(N.earlier.at("PR-AUC").at("PCA (SPE)"), d: 3) against #pr("pca")), but answered the other question.], [Not used.],
  [The database's own random sample], [It contained 25% churners instead of 9%.], [Sampling by a hash of the user ID, with an automatic check.],
)

#block(sticky: true)[*What we learned:*]
- *A label that is available is not automatically the right one.* Our earlier versions were tuned on churn because it was there. It measures who leaves, which is a different question.
- *Check when each value became known.* The high scores made us suspicious, but only the transaction dates showed that the renewal was inside the features.
- *A setting at the end of its search range needs a second look.* So does a test that every method passes: our first planted anomalies were too extreme to separate the methods.
- *Look at who is flagged before believing a score.* The z-score is the most stable method, and most of its alarms are rare cities.

== Limitations <sec-limits>

- *There is no true list of anomalies.* The three tests are indirect evidence, and each has a bias (@sec-trust).
- *We knew the earlier churn results* when we wrote the rules, on the same users. The rules are standard or shared by several methods, but they were not written blind.
- *LOF's first place has conditions.* It depends on where our search for $k$ ended (@sec-decision), on the Euclidean or Manhattan distance, and on having barely observed users in the data (@sec-robust). We found this after the final run, and the limit of five active days was set then, too. A better rule for $k$ would also check the power on planted anomalies, and a better design would analyse barely observed users separately from the start.
- *A short window.* Listening is observed for a median of #f(S.observed_days, d: 0) days in one month; seasonal effects and slow changes are invisible.
- *Subsamples.* kNN, LOF, DBSCAN, the GMM and the One-Class SVM are fitted on part of the training users.

== Conclusion

Unusual subscribers can be found, described in plain words and checked without a label. Tuning on churn, the label that was easiest to use, would have answered a different question.
What we would keep for the next project is the procedure: fix the rules first, judge the detectors by several tests with different weaknesses, and then change the main choices one at a time to see whether the answer survives. We did not vary all of them, for example the two clusters of the removal test or the planted kinds.

#heading(numbering: none)[References]
#set text(size: 8pt)
#set par(leading: 0.42em, spacing: 0.5em)
#bibliography("references.yml", title: none, style: "ieee")
#set text(size: 10.4pt)
#set par(leading: 0.6em, spacing: 0.85em)

#counter(heading).update(0)
#set heading(numbering: "A.1", supplement: [Appendix])
= Reproducibility

The code is in the accompanying notebook, `anomaly_detection.ipynb`, and in the Python package `src/`, at #link("https://github.com/flamingkraken/Anomaly_Detection_Final_Project"). All results come from one run of the whole notebook on Kaggle (commit #raw(S.run), seed 42) on the
original competition data. The rules were committed earlier the same day, before that run (`PLAN.md`, commit `77fff3e`). The figures are images of that run, some of them cropped, or are drawn from its result tables; the numbers in the text and tables are read by a script from its outputs. The exceptions are the churn-tuned PR-AUC quoted in @tab-attempts (an earlier run, commit #raw(N.earlier.run)), the check of larger $k$ in @sec-decision (a later run, `kaggle/lof_check` in the repository), @fig-robust, @tab-pcakinds, @fig-example and the numbers quoted with them (later runs of `kaggle/robustness`, commits `76f74eb` and `f892d87`, read in `robustness.ipynb`) and the churn rate of the discarded database sample.
In line with the competition rules, neither the data nor any user ID is included.

*Random seeds.* The Isolation Forest, the GMM and both networks depend on the seed; their final models average three. The networks run on one thread in double precision, but can still differ slightly between processors.

= Complete search tables

#let gridtable(title, cols, rows) = block(breakable: false, width: 100%)[
  #set text(size: 7pt)
  #set par(justify: false)
  *#title*
  #v(-0.4em)
  #table(columns: cols, inset: (x: 2.5pt, y: 1.7pt), align: (left,) + (center,) * 12, stroke: (x, y) => (bottom: 0.4pt + luma(200)), ..rows)
]
#let b(r, x) = if r.chosen [*#x*] else [#x]
#let stabtable(title, tab, name) = gridtable(title, (1fr, auto, auto), (
  head[Setting][Stability (sd)][Spearman], ..for r in st(tab) { (b(r, name(r)), b(r, [#f(r.stability) (#f(r.at("stability sd")))]), f(r.Spearman)) },
))
Chosen settings in bold. Stability is the mean Jaccard overlap of the top 5% of two models fitted on separate halves (three splits; two for Deep SVDD).
#columns(2, gutter: 14pt)[
  #stabtable("Robust z-score", "search_mad", r => r.agg.replace("top3", "mean of top 3").replace("max", "maximum"))
  #stabtable("kNN distance (k)", "search_knn", r => str(r.n_neighbors))
  #stabtable("LOF (k)", "search_lof", r => int(r.n_neighbors))
  #stabtable("Isolation Forest (trees / users per tree)", "search_if", r => int(r.n_estimators) + " / " + int(r.max_samples))
  #stabtable([One-Class SVM ($gamma$ × default, $nu$ = 5%)], "search_svm", r => str(r.gamma_scale))
  #stabtable("Deep SVDD (objective, output size)", "search_svdd", r => r.objective + ", " + str(r.rep_dim))
  #stabtable("PCA (variance kept; fixed rule: 90%)", "search_pca", r => pc(r.n_components))
  #gridtable("DBSCAN (MinPts = 20)", (1fr,) + (auto,) * 4, (
    head[$epsilon$ / knee][Clusters][Core][Border][Noise], ..for r in st("search_db") { (b(r, f(r.at("eps / knee"))), b(r, r.clusters), pc(r.core, d: 1), pc(r.border, d: 1), pc(r.noise, d: 1)) },
  ))
  #gridtable("Autoencoder (explained variance, held-out)", (1fr, auto, auto), (
    head[Bottleneck][hidden 32][hidden 64–32],
    ..for k in (2, 3, 4, 6, 8, 12, 16) { ([#k], ..("(32,)", "(64, 32)").map(h => { let r = st("search_ae").find(r => r.bottleneck == k and r.hidden == h); b(r, pc(r.at(EV), d: 1)) })) },
  ))
  #gridtable([GMM (BIC, in millions; lower is better)], (1fr, auto, auto), (
    head[$K$][full][diagonal],
    ..for k in st("bic").filter(r => r.covariance_type == "full").map(r => r.n_components) { ([#k], ..("full", "diag").map(h => { let r = st("bic").find(r => r.n_components == k and r.covariance_type == h); if r == bicbest [*#f(r.BIC / 1e6, d: 3)*] else { f(r.BIC / 1e6, d: 3) } })) },
  ))
]
