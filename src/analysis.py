"""Part 4: comparing the detectors, characterising what they flag, and the two bonus experiments.

Everything here works on scores that the tuned detectors already produced (or on fresh fits for the runtime curve).
Labels are used only where a function says so (churn rates per cluster, ROC-AUC on injected anomalies).
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterable, Mapping

import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata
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
    top_rare: int = 2,
) -> pd.DataFrame:
    """The features that set each cluster apart from the non-flagged users, with the unit of the effect size.

    Effect size = (cluster mean - normal median) / normal IQR, a robust effect size (unit "IQR"). For features whose
    IQR among normal users is 0 (rare events such as free transactions or days above 24 h) it is divided by the normal
    standard deviation instead (unit "sd"). The two units are not comparable (a rare event has a tiny sd, so even a
    small mean gives a large value), so each cluster lists its ``top`` IQR-unit features and, separately, its
    ``top_rare`` sd-unit features.
    """
    flagged = np.asarray(flagged, dtype=bool)
    normal = raw.loc[~flagged, cols].astype(float)
    med = normal.median()
    q1, q3 = normal.quantile(0.25), normal.quantile(0.75)
    iqr_unit = q3 > q1
    scale = (q3 - q1).where(iqr_unit, normal.std()).replace(0, np.nan)
    sub = raw.loc[flagged, cols].astype(float)
    rows = []
    for c in np.unique(clusters):
        in_c = np.asarray(clusters) == c
        d = ((sub.loc[in_c].mean() - med) / scale).dropna()
        for unit, n in (("IQR", top), ("sd", top_rare)):
            part = d[iqr_unit[d.index] == (unit == "IQR")]
            for feat in part.abs().sort_values(ascending=False).index[:n]:
                rows.append(
                    {
                        "cluster": c,
                        "feature": feat,
                        "unit": unit,
                        "effect size": d[feat],
                        "cluster mean": sub.loc[in_c, feat].mean(),
                        "normal median": med[feat],
                    }
                )
    return pd.DataFrame(rows)


def sign_kinds(signs: pd.DataFrame, flagged: np.ndarray, y: np.ndarray | None = None) -> pd.DataFrame:
    """Flagged users counted by anomaly sign (a user can show several signs), with the churn rate of each group.

    Answers "which kinds of anomaly are there" in readable terms, next to the K-means clusters. ``y`` (churn) is only
    described, never used to form the groups.
    """
    flagged = np.asarray(flagged, dtype=bool)
    sub = signs.loc[flagged]
    out = pd.DataFrame({"flagged users": sub.sum(), "share of flagged": sub.mean()})
    if y is not None:
        yf = np.asarray(y)[flagged]
        out["churn rate"] = [yf[sub[c].to_numpy()].mean() if sub[c].any() else np.nan for c in sub.columns]
    out.loc["none of the signs"] = [int((~sub.any(axis=1)).sum()), float((~sub.any(axis=1)).mean())] + (
        [yf[~sub.any(axis=1).to_numpy()].mean()] if y is not None else []
    )
    return out.sort_values("flagged users", ascending=False)


# ----------------------------------------------------------------------------------------------------------------------
# Uncertainty: bootstrap over test users, Wilson intervals for rates
# ----------------------------------------------------------------------------------------------------------------------


def bootstrap_metrics(
    y: np.ndarray,
    scores: Mapping[str, np.ndarray],
    n_boot: int = 1_000,
    k_frac: float = 0.01,
    seed: int = 42,
) -> pd.DataFrame:
    """PR-AUC and precision@``k_frac`` of every method with 95% percentile intervals over bootstrap resamples of users.

    The same resampled users are used for every method, so the intervals are comparable; see ``bootstrap_diff`` for a
    paired comparison of two methods.
    """
    y = np.asarray(y)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(y), size=(n_boot, len(y)))
    rows = []
    for m, s in scores.items():
        s = np.asarray(s)
        pr = np.array([average_precision_score(y[i], s[i]) for i in idx])
        pk = np.array([_precision_at(y[i], s[i], k_frac) for i in idx])
        rows.append(
            {
                "method": m,
                "PR-AUC": average_precision_score(y, s),
                "PR-AUC 2.5%": np.quantile(pr, 0.025),
                "PR-AUC 97.5%": np.quantile(pr, 0.975),
                f"precision@{k_frac:.0%}": _precision_at(y, s, k_frac),
                f"precision@{k_frac:.0%} 2.5%": np.quantile(pk, 0.025),
                f"precision@{k_frac:.0%} 97.5%": np.quantile(pk, 0.975),
            }
        )
    return pd.DataFrame(rows).set_index("method")


def bootstrap_diff(
    y: np.ndarray, a: np.ndarray, b: np.ndarray, n_boot: int = 1_000, seed: int = 42
) -> tuple[float, float, float]:
    """PR-AUC(a) - PR-AUC(b) with a paired 95% bootstrap interval (both scored on the same resampled users)."""
    y, a, b = np.asarray(y), np.asarray(a), np.asarray(b)
    rng = np.random.default_rng(seed)
    d = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        d.append(average_precision_score(y[i], a[i]) - average_precision_score(y[i], b[i]))
    full = average_precision_score(y, a) - average_precision_score(y, b)
    return float(full), float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))


def _precision_at(y: np.ndarray, s: np.ndarray, k_frac: float) -> float:
    k = max(1, int(round(k_frac * len(y))))
    return float(y[np.argsort(-s, kind="stable")[:k]].mean())


def wilson_interval(k: np.ndarray, n: np.ndarray, z: float = 1.96) -> tuple[np.ndarray, np.ndarray]:
    """95% Wilson score interval for a rate k / n (works for small n and for rates near 0 or 1)."""
    k, n = np.asarray(k, float), np.asarray(n, float)
    p = k / n
    centre = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return centre - half, centre + half


# ----------------------------------------------------------------------------------------------------------------------
# Bonus 1: synthetic anomalies with ground truth
# ----------------------------------------------------------------------------------------------------------------------

SECONDS_PER_DAY = 86_400

# Each kind copies real users and changes only the features that define the anomaly, keeping the rest consistent.
INJECTION_KINDS: tuple[str, ...] = ("bot", "heavy skipper", "payment irregular", "data error", "super-fan")


HEAVY_DAY_SECS = 20 * 3_600  # same threshold as ``features.HEAVY_DAY_SECS``


def _inject_one(d: pd.DataFrame, kind: str, rng: np.random.Generator, strength: float = 1.0) -> pd.DataFrame:
    """Turn the copied rows ``d`` into anomalies of one ``kind`` (see INJECTION_KINDS).

    ``strength`` in (0, 1] sets how far each user moves from normal to the full anomaly (``_weaken``). A data error is
    weakened through its number of broken days instead, because one broken day already reads 24 h.

    Only the features that define the kind are drawn; every feature that depends on them is then re-derived
    (``_make_consistent``), so an injected user is a possible user, not a contradiction a detector could exploit.
    """
    n, before = len(d), d.copy()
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
        d["completion_ratio"] = rng.uniform(0.0, 1.0, n) * np.minimum(0.03, 1 - d["skip_ratio"])
        spp = rng.uniform(5, 20, n)
        d["mean_daily_secs"] = d["mean_daily_plays"] * spp
        d["max_daily_secs"] = d["max_daily_plays"] * spp
        d["std_daily_secs"] = d["mean_daily_secs"] * 0.5
    elif kind == "payment irregular":  # many free or discounted renewals through many payment methods
        d["n_payment_methods"] = rng.integers(4, 7, n)
        d["n_expire_before_txn"] = rng.integers(3, 9, n)
        d["n_transactions"] = np.maximum.reduce([d["n_transactions"], d["n_payment_methods"], d["n_expire_before_txn"]])
        d["n_free_txn"] = np.ceil(d["n_transactions"] * rng.uniform(0.5, 1.0, n))
        d["mean_paid_ratio"] = rng.uniform(0.0, 0.3, n)
    elif kind == "data error":  # a broken logger: several days above 24 h, clipped to exactly one day
        k = np.maximum(1, np.round(strength * rng.integers(3, 10, n)))
        d["n_bad_secs_days"] = k
        d["max_daily_secs"] = float(SECONDS_PER_DAY)
        if "days_active" in d:  # the broken days are listening days: make room for them in the active days
            d["days_active"] = np.maximum(d["days_active"], k)
            if "observed_days" in d:
                d["observed_days"] = np.maximum(d["observed_days"], d["days_active"])
                d["active_ratio"] = d["days_active"] / d["observed_days"]
            # k of the active days now read exactly 24 h; the other a days keep the user's mean and spread.
            # Mix the two groups into the daily mean and sample sd, as the feature query would compute them.
            active, m0, s0 = d["days_active"], d["mean_daily_secs"], d["std_daily_secs"]
            a = active - k
            mean = (a * m0 + k * SECONDS_PER_DAY) / active
            ss = np.maximum(a - 1, 0) * s0**2 + a * (m0 - mean) ** 2 + k * (SECONDS_PER_DAY - mean) ** 2
            d["mean_daily_secs"] = mean
            d["std_daily_secs"] = np.sqrt(ss / np.maximum(active - 1, 1))
            normal_heavy = np.minimum(d["n_heavy_days"], np.floor(a * m0 / HEAVY_DAY_SECS))
            d["n_heavy_days"] = normal_heavy + k  # the clipped days are also > 20 h
    elif kind == "super-fan":  # listens 18-22 h a day, every day, but to normal music in a normal way
        d["mean_daily_secs"] = rng.uniform(18, 22, n) * 3600
        d["max_daily_secs"] = np.minimum(d["mean_daily_secs"] * 1.1, SECONDS_PER_DAY)
        d["std_daily_secs"] = d["mean_daily_secs"] * 0.1
        d["mean_daily_plays"] = d["mean_daily_secs"] / d["secs_per_play"].clip(150, 250)
        d["max_daily_plays"] = d["mean_daily_plays"] * 1.1
        d["active_ratio"] = 1.0
    else:
        raise ValueError(f"unknown kind {kind!r}; choose from {INJECTION_KINDS}")
    if strength < 1 and kind != "data error":
        d = _weaken(before, d, strength)
    return _make_consistent(d, kind, rng)


# Volumes and counts are weakened on the log scale (the scale the detectors see), ratios on their own scale.
_LOG_WEAKENED = (
    "mean_daily_plays max_daily_plays mean_daily_secs max_daily_secs std_daily_secs n_transactions n_free_txn "
    "n_payment_methods n_expire_before_txn"
).split()
_LINEAR_WEAKENED = "cv_daily_plays unique_ratio active_ratio skip_ratio completion_ratio mean_paid_ratio".split()
_COUNTS = {"n_transactions", "n_free_txn", "n_payment_methods", "n_expire_before_txn"}


def _weaken(before: pd.DataFrame, full: pd.DataFrame, strength: float) -> pd.DataFrame:
    """The user a share ``strength`` of the way from ``before`` (the real user) to ``full`` (the full anomaly)."""
    out = full.copy()
    for c in (c for c in [*_LOG_WEAKENED, *_LINEAR_WEAKENED] if c in full):
        a = before[c].astype(float).fillna(full[c])
        b = full[c].astype(float)
        if c in _LOG_WEAKENED:
            v = np.expm1((1 - strength) * np.log1p(a) + strength * np.log1p(b))
        else:
            v = (1 - strength) * a + strength * b
        out[c] = np.round(v) if c in _COUNTS else v
    return out


def _make_consistent(d: pd.DataFrame, kind: str, rng: np.random.Generator) -> pd.DataFrame:
    """Re-derive the features that depend on the ones an injection changed (see ``consistency_violations``)."""
    if kind != "data error" and "days_active" in d and "observed_days" in d:
        d["days_active"] = np.round(d["active_ratio"] * d["observed_days"]).clip(lower=1)
    if kind in ("bot", "heavy skipper", "super-fan"):
        d["n_bad_secs_days"] = 0  # the listening time was redrawn, so the copied user's broken days are gone
    if "days_active" in d:
        active = d["days_active"]
        one = active == 1  # a single listening day has no spread, and its maximum is its mean
        d.loc[one, "std_daily_secs"] = 0.0
        d.loc[one, "max_daily_secs"] = d.loc[one, "mean_daily_secs"]
        d.loc[one, "max_daily_plays"] = d.loc[one, "mean_daily_plays"]
        d.loc[one, "cv_daily_plays"] = 0.0
        if kind in ("bot", "super-fan"):  # how many listening days pass 20 h, given the mean and spread of a day
            share = 1 - norm.cdf((HEAVY_DAY_SECS - d["mean_daily_secs"]) / d["std_daily_secs"].clip(lower=1))
            d["n_heavy_days"] = np.round(active * share)
        if kind != "data error":
            # a day above 20 h exists exactly when the maximum is above 20 h, and the heavy days fit in the total time
            heavy_max = d["max_daily_secs"] > HEAVY_DAY_SECS
            d["n_heavy_days"] = np.where(heavy_max, np.maximum(d["n_heavy_days"], 1), 0)
            fit = np.floor(d["mean_daily_secs"] * active / HEAVY_DAY_SECS)
            d["n_heavy_days"] = np.where(heavy_max, np.clip(d["n_heavy_days"], 1, fit.clip(lower=1)), 0)
        d["n_bad_secs_days"] = np.minimum(d["n_bad_secs_days"], active)
        d["n_heavy_days"] = np.minimum(d["n_heavy_days"], active)
    if kind in ("bot", "heavy skipper", "super-fan", "data error"):
        d["secs_per_play"] = d["mean_daily_secs"] / d["mean_daily_plays"]
    return d


def consistency_violations(d: pd.DataFrame, tol: float = 1e-6, bad_days_are_clipped: bool = False) -> pd.Series:
    """Number of rows breaking each logical constraint between the per-user features.

    Days above 20 h and "bad" days <= active days; heavy days fit in the total listening time and exist exactly when
    the maximum day is above 20 h; one active day has sd 0 and maximum = mean; max >= mean; skip + completion <= 1;
    secs_per_play = mean secs / mean plays; payment counts (free, payment methods, expiry before transaction) <=
    transactions. A real feature row satisfies all of them, and so must an injected anomaly.

    With ``bad_days_are_clipped`` (injected rows) every bad day is a day clipped to 24 h, so the total listening time
    must also hold the bad days. In real data a bad day can be a negative one, clipped to 0, so this check is off.
    """
    spp = d["mean_daily_secs"] / d["mean_daily_plays"].replace(0, np.nan)
    total = d["mean_daily_secs"] * d["days_active"]
    one = d["days_active"] == 1
    slack = 1 + tol
    checks = {
        "heavy days x 20 h > total time": d["n_heavy_days"] * HEAVY_DAY_SECS > total * slack,
        "heavy days > 0 != max > 20 h": (d["n_heavy_days"] > 0) != (d["max_daily_secs"] > HEAVY_DAY_SECS),
        "one active day with sd > 0 or max != mean": one
        & ((d["std_daily_secs"] > tol) | ((d["max_daily_secs"] - d["mean_daily_secs"]).abs() > tol * slack * 1e3)),
        "max < mean": d["max_daily_secs"] * slack < d["mean_daily_secs"],
        "skip + completion > 1": d["skip_ratio"] + d["completion_ratio"] > 1 + tol,
        "n_bad_secs_days > days_active": d["n_bad_secs_days"] > d["days_active"],
        "n_heavy_days > days_active": d["n_heavy_days"] > d["days_active"],
        "secs_per_play != mean secs / mean plays": (spp.notna() & ((d["secs_per_play"] - spp).abs() > tol * spp)),
        "n_free_txn > n_transactions": d["n_free_txn"] > d["n_transactions"],
        "n_payment_methods > n_transactions": d["n_payment_methods"] > d["n_transactions"],
        "n_expire_before_txn > n_transactions": d["n_expire_before_txn"] > d["n_transactions"],
    }
    if bad_days_are_clipped:
        checks["bad days x 24 h > total time"] = d["n_bad_secs_days"] * SECONDS_PER_DAY > total * slack
    return pd.Series({k: int(v.sum()) for k, v in checks.items()})


def inject_anomalies(
    df: pd.DataFrame,
    n_per_kind: int,
    kinds: Iterable[str] = INJECTION_KINDS,
    seed: int = 42,
    strength: float = 1.0,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Copies of random rows of ``df`` turned into synthetic anomalies with a known type and ``strength`` in (0, 1].

    With one ``seed`` every strength changes the same users towards the same target, so strengths are comparable.

    Returns the injected rows (a fresh 0..n index, ``msno`` replaced by "injected_<i>") and the kind of each row.
    They are meant to be scored next to real users with detectors that never saw them, which gives a ground truth that
    churn cannot provide.
    """
    if not 0 < strength <= 1:
        raise ValueError(f"strength must be in (0, 1], got {strength}")
    rng = np.random.default_rng(seed)
    parts, kind_of = [], []
    for kind in kinds:
        d = df.iloc[rng.choice(len(df), n_per_kind, replace=n_per_kind > len(df))].copy()
        parts.append(_inject_one(d, kind, rng, strength))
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


def summary_over_seeds(table: pd.DataFrame, value: str = "ROC-AUC") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Mean and standard deviation over injection seeds of the ``detection_summary`` pivot.

    ``table`` is ``detection_by_kind`` output for several seeds stacked, with a ``seed`` column.
    """
    piv = [detection_summary(g.drop(columns="seed"), value) for _, g in table.groupby("seed", sort=False)]
    stack = np.stack([p.to_numpy() for p in piv])
    mean = pd.DataFrame(stack.mean(axis=0), index=piv[0].index, columns=piv[0].columns)
    sd = pd.DataFrame(stack.std(axis=0, ddof=1), index=piv[0].index, columns=piv[0].columns)
    return mean, sd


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
    repeats: int = 3,
) -> pd.DataFrame:
    """Median seconds over ``repeats`` fits of a fresh ``make()`` detector on seeded random subsets of each size.

    Sizes larger than ``X`` are capped at ``len(X)`` (and duplicates dropped). The median of a few timings damps the
    noise of a shared CPU. Also returns the log-log slope between consecutive sizes, the empirical exponent b in
    time ~ n^b.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for n in sorted({min(int(s), len(X)) for s in sizes}):
        Xn = X[np.sort(rng.choice(len(X), n, replace=False))]
        times = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            make().fit(Xn)
            times.append(time.perf_counter() - t0)
        rows.append({"training users": n, "fit seconds": float(np.median(times))})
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
    "short history (<= 2 active days)": lambda d: d["days_active"] <= 2,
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


def spe_by_feature(residual: np.ndarray, X: np.ndarray, sources: list[str], flagged: np.ndarray) -> pd.DataFrame:
    """Which features drive the squared prediction error of a PCA, among the flagged users and among the others.

    ``residual`` is x - x_hat for the rows of ``X``; ``sources`` names the feature behind each input column, so that the
    one-hot columns of a category are summed. ``explained`` is the share of the feature's variance the components keep.
    """
    squared = pd.DataFrame(np.asarray(residual) ** 2).T.groupby(np.asarray(sources)).sum().T
    total = pd.DataFrame((X - X.mean(axis=0)) ** 2).T.groupby(np.asarray(sources)).sum().T.sum()
    out = pd.DataFrame(
        {
            "share of SPE (flagged)": squared[flagged].sum() / squared[flagged].to_numpy().sum(),
            "share of SPE (others)": squared[~flagged].sum() / squared[~flagged].to_numpy().sum(),
            "explained": 1 - squared.sum() / total.where(total > 0),
        }
    )
    return out.rename_axis("feature").sort_values("share of SPE (flagged)", ascending=False)
