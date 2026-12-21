"""Part 4: comparing the detectors, characterising what they flag, and the two bonus experiments.

Everything here works on scores that the tuned detectors already produced (or on fresh fits for the runtime curve).
Labels are used only where a function says so (churn rates per cluster, ROC-AUC on injected anomalies).
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterable, Mapping

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.cluster import KMeans
from sklearn.metrics import average_precision_score, roc_auc_score, silhouette_score

# ----------------------------------------------------------------------------------------------------------------------
# Agreement between methods (no labels)
# ----------------------------------------------------------------------------------------------------------------------


def percentile_ranks(scores: pd.DataFrame) -> pd.DataFrame:
    """Each column's scores as percentile ranks in (0, 1]; ties share their average rank.

    Raw scores live on incomparable scales (a z-score, a log-likelihood, a distance), so methods are compared and
    combined through their ranks.
    """
    return scores.apply(lambda c: pd.Series(rankdata(c.to_numpy(), method="average") / len(c), index=c.index))


def top_sets(scores: pd.DataFrame, frac: float) -> dict[str, np.ndarray]:
    """Row positions of the top ``frac`` most anomalous rows of every method (ties broken by position, stable)."""
    k = max(1, int(round(frac * len(scores))))
    return {m: np.sort(np.argsort(-scores[m].to_numpy(), kind="stable")[:k]) for m in scores.columns}


def top_overlap(scores: pd.DataFrame, frac: float) -> pd.DataFrame:
    """Jaccard overlap |A ∩ B| / |A ∪ B| of the top-``frac`` sets of every pair of methods (1 on the diagonal)."""
    sets = {m: set(v.tolist()) for m, v in top_sets(scores, frac).items()}
    names = list(sets)
    out = pd.DataFrame(index=names, columns=names, dtype=float)
    for a in names:
        for b in names:
            out.loc[a, b] = len(sets[a] & sets[b]) / len(sets[a] | sets[b])
    return out


def consensus_score(scores: pd.DataFrame, methods: Iterable[str] | None = None) -> pd.Series:
    """Mean percentile rank over ``methods`` (all columns by default): high when many methods agree a row is unusual."""
    cols = list(methods) if methods is not None else list(scores.columns)
    return percentile_ranks(scores[cols]).mean(axis=1).rename("consensus")


def flag_counts(scores: pd.DataFrame, frac: float) -> pd.Series:
    """For every row, in how many methods' top ``frac`` it appears (0 .. number of methods)."""
    counts = np.zeros(len(scores), dtype=int)
    for pos in top_sets(scores, frac).values():
        counts[pos] += 1
    return pd.Series(counts, index=scores.index, name="flagged by")


# ----------------------------------------------------------------------------------------------------------------------
# Characterising the flagged users (K-means on the anomalies only)
# ----------------------------------------------------------------------------------------------------------------------


def kmeans_silhouette(X: np.ndarray, ks: Iterable[int], seed: int = 42) -> pd.DataFrame:
    """K-means for every k in ``ks`` with its silhouette and inertia (the k is then chosen by silhouette)."""
    rows = []
    for k in ks:
        km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(X)
        rows.append({"k": k, "silhouette": silhouette_score(X, km.labels_), "inertia": km.inertia_})
    return pd.DataFrame(rows)


def relabel_by_size(labels: np.ndarray) -> np.ndarray:
    """Renumber cluster labels so that cluster 0 is the largest, 1 the next, and so on (ties by original label).

    K-means numbers its clusters arbitrarily, and the numbering can change between runs even when the clusters do
    not; ordering by size gives every run the same names for the same groups.
    """
    labels = np.asarray(labels)
    ids, counts = np.unique(labels, return_counts=True)
    order = ids[np.lexsort((ids, -counts))]
    mapping = {old: new for new, old in enumerate(order)}
    return np.array([mapping[v] for v in labels], dtype=int)


def cluster_profile(
    raw: pd.DataFrame,
    flagged: np.ndarray,
    clusters: np.ndarray,
    cols: list[str],
    label: str | None = None,
) -> pd.DataFrame:
    """Median of every feature in ``cols`` per cluster of flagged users, next to the non-flagged users.

    ``raw`` holds the interpretable (unscaled) features, ``flagged`` is a boolean mask over its rows and ``clusters``
    the cluster id of each flagged row. Adds the size, the share of all users and, if ``label`` is given, the churn
    rate of every group (the label is only described here, never used to form the groups).
    """
    flagged = np.asarray(flagged, dtype=bool)
    if len(clusters) != flagged.sum():
        raise ValueError("clusters must have one entry per flagged row")
    groups = {"not flagged": raw.loc[~flagged]}
    sub = raw.loc[flagged]
    for c in np.unique(clusters):
        groups[f"cluster {c}"] = sub.loc[np.asarray(clusters) == c]
    out = pd.DataFrame({g: d[cols].median(numeric_only=True) for g, d in groups.items()}).T
    out.insert(0, "users", [len(d) for d in groups.values()])
    out.insert(1, "share of users", out["users"] / len(raw))
    if label is not None:
        out.insert(2, "churn rate", [d[label].mean() for d in groups.values()])
    return out


def distinctive_features(
    raw: pd.DataFrame,
    flagged: np.ndarray,
    clusters: np.ndarray,
    cols: list[str],
    top: int = 4,
) -> pd.DataFrame:
    """The ``top`` features that set each cluster apart from the non-flagged users.

    Distance = (cluster mean - normal median) / normal IQR, a robust effect size; for features whose IQR is 0 (rare
    events such as free transactions) the normal standard deviation is used instead.
    """
    flagged = np.asarray(flagged, dtype=bool)
    normal = raw.loc[~flagged, cols].astype(float)
    med = normal.median()
    q1, q3 = normal.quantile(0.25), normal.quantile(0.75)
    scale = (q3 - q1).where(q3 > q1, normal.std()).replace(0, np.nan)
    sub = raw.loc[flagged, cols].astype(float)
    rows = []
    for c in np.unique(clusters):
        d = ((sub.loc[np.asarray(clusters) == c].mean() - med) / scale).dropna()
        for feat in d.abs().sort_values(ascending=False).index[:top]:
            rows.append(
                {
                    "cluster": c,
                    "feature": feat,
                    "effect size": d[feat],
                    "cluster mean": sub.loc[np.asarray(clusters) == c, feat].mean(),
                    "normal median": med[feat],
                }
            )
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------------------------------------------
# Bonus 1: synthetic anomalies with ground truth
# ----------------------------------------------------------------------------------------------------------------------

SECONDS_PER_DAY = 86_400

# Each kind copies real users and changes only the features that define the anomaly, keeping the rest consistent.
INJECTION_KINDS: tuple[str, ...] = ("bot", "heavy skipper", "payment irregular", "data error", "super-fan")


def _inject_one(d: pd.DataFrame, kind: str, rng: np.random.Generator) -> pd.DataFrame:
    """Turn the copied rows ``d`` into anomalies of one ``kind`` (see INJECTION_KINDS)."""
    n = len(d)
    if kind == "bot":  # plays all day, every day, the same few songs, perfectly regularly
        plays = rng.uniform(400, 800, n)
        d["mean_daily_plays"], d["max_daily_plays"] = plays, plays * 1.05
        d["cv_daily_plays"] = rng.uniform(0.0, 0.05, n)
        d["unique_ratio"] = rng.uniform(0.01, 0.05, n)
        d["active_ratio"] = 1.0
        d["mean_daily_secs"] = np.minimum(plays * d["secs_per_play"].clip(150, 250), SECONDS_PER_DAY * 0.9)
        d["max_daily_secs"] = np.minimum(d["mean_daily_secs"] * 1.05, SECONDS_PER_DAY)
        d["std_daily_secs"] = d["mean_daily_secs"] * 0.03
    elif kind == "heavy skipper":  # starts songs and abandons almost all of them within seconds
        d["skip_ratio"] = rng.uniform(0.9, 1.0, n)
        d["completion_ratio"] = rng.uniform(0.0, 0.03, n)
        d["secs_per_play"] = rng.uniform(5, 20, n)
        d["mean_daily_secs"] = d["mean_daily_plays"] * d["secs_per_play"]
        d["max_daily_secs"] = d["max_daily_plays"] * d["secs_per_play"]
        d["std_daily_secs"] = d["mean_daily_secs"] * 0.5
    elif kind == "payment irregular":  # many free or discounted renewals through many payment methods
        d["n_free_txn"] = np.ceil(d["n_transactions"] * rng.uniform(0.5, 1.0, n))
        d["mean_paid_ratio"] = rng.uniform(0.0, 0.3, n)
        d["n_payment_methods"] = rng.integers(4, 7, n)
        d["n_expire_before_txn"] = rng.integers(3, 9, n)
    elif kind == "data error":  # a broken logger: several days above 24 h, clipped to exactly one day
        d["n_bad_secs_days"] = rng.integers(3, 10, n)
        d["max_daily_secs"] = float(SECONDS_PER_DAY)
        d["n_heavy_days"] = np.maximum(d["n_heavy_days"], d["n_bad_secs_days"])
    elif kind == "super-fan":  # listens 18-22 h a day, every day, but to normal music in a normal way
        d["mean_daily_secs"] = rng.uniform(18, 22, n) * 3600
        d["max_daily_secs"] = np.minimum(d["mean_daily_secs"] * 1.1, SECONDS_PER_DAY)
        d["std_daily_secs"] = d["mean_daily_secs"] * 0.1
        d["mean_daily_plays"] = d["mean_daily_secs"] / d["secs_per_play"].clip(150, 250)
        d["max_daily_plays"] = d["mean_daily_plays"] * 1.1
        d["active_ratio"] = 1.0
        d["n_heavy_days"] = np.ceil(d["observed_days"] * 0.6)
    else:
        raise ValueError(f"unknown kind {kind!r}; choose from {INJECTION_KINDS}")
    if "days_active" in d and "observed_days" in d:
        d["days_active"] = np.round(d["active_ratio"] * d["observed_days"]).clip(lower=1)
    return d


def inject_anomalies(
    df: pd.DataFrame,
    n_per_kind: int,
    kinds: Iterable[str] = INJECTION_KINDS,
    seed: int = 42,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Copies of random rows of ``df`` turned into synthetic anomalies with a known type.

    Returns the injected rows (a fresh 0..n index, ``msno`` replaced by "injected_<i>") and the kind of each row.
    They are meant to be scored next to real users with detectors that never saw them, which gives a ground truth that
    churn cannot provide.
    """
    rng = np.random.default_rng(seed)
    parts, kind_of = [], []
    for kind in kinds:
        d = df.iloc[rng.choice(len(df), n_per_kind, replace=n_per_kind > len(df))].copy()
        parts.append(_inject_one(d, kind, rng))
        kind_of += [kind] * n_per_kind
    out = pd.concat(parts, ignore_index=True)
    if "msno" in out:
        out["msno"] = [f"injected_{i}" for i in range(len(out))]
    return out, np.array(kind_of)


def detection_by_kind(
    real_scores: Mapping[str, np.ndarray],
    injected_scores: Mapping[str, np.ndarray],
    kinds: np.ndarray,
    flag_frac: float = 0.05,
) -> pd.DataFrame:
    """Per method and injected kind: ROC-AUC of injected vs real users and the share caught in the top ``flag_frac``.

    The threshold is the (1 - flag_frac) quantile of the method's scores on the REAL users only, i.e. the cut-off the
    method would use in practice; the injected rows do not move it.
    """
    rows = []
    for m, real in real_scores.items():
        inj = np.asarray(injected_scores[m])
        thr = np.quantile(real, 1 - flag_frac)
        for kind in pd.unique(kinds):
            s = inj[kinds == kind]
            y = np.r_[np.zeros(len(real)), np.ones(len(s))]
            rows.append(
                {
                    "method": m,
                    "kind": kind,
                    "ROC-AUC": roc_auc_score(y, np.r_[real, s]),
                    f"caught (top {flag_frac:.0%})": float(np.mean(s > thr)),
                }
            )
    return pd.DataFrame(rows)


def detection_summary(table: pd.DataFrame, value: str = "ROC-AUC") -> pd.DataFrame:
    """Methods x kinds pivot of ``detection_by_kind``, with the mean over kinds as the last column."""
    piv = table.pivot(index="method", columns="kind", values=value)
    piv = piv[list(pd.unique(table["kind"]))].reindex(pd.unique(table["method"]))
    piv["mean"] = piv.mean(axis=1)
    return piv


def pr_auc_injected(real: np.ndarray, injected: np.ndarray) -> float:
    """PR-AUC of the injected rows among real + injected rows (random = injected share)."""
    y = np.r_[np.zeros(len(real)), np.ones(len(injected))]
    return float(average_precision_score(y, np.r_[real, injected]))


# ----------------------------------------------------------------------------------------------------------------------
# Bonus 2: scalability
# ----------------------------------------------------------------------------------------------------------------------


def fit_time_curve(
    make: Callable[[], object],
    X: np.ndarray,
    sizes: Iterable[int],
    seed: int = 42,
) -> pd.DataFrame:
    """Seconds to fit a fresh ``make()`` detector on seeded random subsets of ``X`` of each size.

    Sizes larger than ``X`` are capped at ``len(X)`` (and duplicates dropped). Also returns the log-log slope between
    consecutive sizes, the empirical exponent b in time ~ n^b.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for n in sorted({min(int(s), len(X)) for s in sizes}):
        Xn = X[np.sort(rng.choice(len(X), n, replace=False))]
        t0 = time.perf_counter()
        make().fit(Xn)
        rows.append({"training users": n, "fit seconds": time.perf_counter() - t0})
    out = pd.DataFrame(rows)
    out["log-log slope"] = np.r_[np.nan, np.diff(np.log(out["fit seconds"])) / np.diff(np.log(out["training users"]))]
    return out


def loglog_slope(sizes: np.ndarray, seconds: np.ndarray) -> float:
    """Least-squares slope of log(seconds) on log(size): the exponent b in time ~ n^b over the whole range."""
    return float(np.polyfit(np.log(np.asarray(sizes, float)), np.log(np.asarray(seconds, float)), 1)[0])


# ----------------------------------------------------------------------------------------------------------------------
# Interpretable "anomaly signs": fixed, readable rules on the raw features, used only to DESCRIBE flagged users
# ----------------------------------------------------------------------------------------------------------------------

SIGNS: dict[str, Callable[[pd.DataFrame], pd.Series]] = {
    "corrupt day (> 24 h logged)": lambda d: d["n_bad_secs_days"] > 0,
    "heavy day (> 20 h)": lambda d: d["n_heavy_days"] > 0,
    "very low activity (< 10 min a day)": lambda d: d["mean_daily_secs"] < 600,
    "very regular (CV of daily plays < 0.2, >= 5 days)": lambda d: (
        (d["cv_daily_plays"] < 0.2) & (d["days_active"] >= 5)
    ),
    "heavy skipper (skip ratio > 0.5)": lambda d: d["skip_ratio"] > 0.5,
    "looping (unique-song ratio < 0.3)": lambda d: d["unique_ratio"] < 0.3,
    "few transactions (<= 3)": lambda d: d["n_transactions"] <= 3,
    "long last plan (> 30 days)": lambda d: d["last_plan_days"] > 30,
    "auto-renew off": lambda d: d["last_auto_renew"] == 0,
    "cancellation": lambda d: d["n_cancels"] > 0,
    "free transaction": lambda d: d["n_free_txn"] > 0,
    "paid below list price": lambda d: d["mean_paid_ratio"] < 1,
    ">= 3 payment methods": lambda d: d["n_payment_methods"] >= 3,
    "expiry before transaction": lambda d: d["n_expire_before_txn"] > 0,
    "invalid age": lambda d: d["age_invalid"] == 1,
}


def anomaly_signs(raw: pd.DataFrame) -> pd.DataFrame:
    """One boolean column per rule in ``SIGNS`` (missing values count as False)."""
    return pd.DataFrame({name: rule(raw).fillna(False).astype(bool) for name, rule in SIGNS.items()}, index=raw.index)


def sign_lift(signs: pd.DataFrame, flagged: np.ndarray, clusters: np.ndarray | None = None) -> pd.DataFrame:
    """Share of users showing each sign among non-flagged and flagged users (and per cluster), and the lift.

    lift = share among flagged / share among non-flagged; rows are sorted by lift. A sign with a high lift is what the
    detectors picked up; it is a description of the flagged group, not a rule they used.
    """
    flagged = np.asarray(flagged, dtype=bool)
    out = pd.DataFrame({"not flagged": signs.loc[~flagged].mean(), "flagged": signs.loc[flagged].mean()})
    if clusters is not None:
        sub = signs.loc[flagged]
        for c in np.unique(clusters):
            out[f"cluster {c}"] = sub.loc[np.asarray(clusters) == c].mean()
    out["lift"] = out["flagged"] / out["not flagged"].replace(0, np.nan)
    return out.sort_values("lift", ascending=False)
