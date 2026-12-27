"""Choosing and judging detectors without labels: the relative and internal criteria of the project.

* relative: ``stability_search`` picks a setting by how well two models fitted on disjoint data agree;
* internal: ``removal_test`` measures how much cleaner the clusters become without the flagged users, and
  ``rank_methods`` combines the label-free criteria into one ranking.

No function here takes a churn label.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterable, Mapping
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.cluster import KMeans
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score

from src.detectors import Detector, SeedEnsemble
from src.evaluation import threshold_top_frac

INDICES = {"Silhouette": 1, "Davies-Bouldin": -1, "Calinski-Harabasz": 1, "Dunn": 1}  # +1: higher is better


# ---- relative: stability on disjoint halves -------------------------------------------------------------------------


def jaccard(a: np.ndarray, b: np.ndarray) -> float:
    """|A and B| / |A or B| of two boolean masks."""
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    return float((a & b).sum() / max(1, (a | b).sum()))


def _reseeded(det: Detector, shift: int) -> Detector:
    """A copy of ``det`` with other random seeds, so that two halves differ in data and in randomness."""
    det = det.clone()
    if isinstance(det, SeedEnsemble):
        det.seeds = tuple(s + shift for s in det.seeds)
    elif hasattr(det, "random_state"):
        det.random_state += shift
    return det


def split_half_stability(
    det: Detector, X: np.ndarray, X_eval: np.ndarray, frac: float = 0.05, n_splits: int = 3, seed: int = 42
) -> dict[str, float]:
    """Agreement of ``det`` fitted on two disjoint random halves of ``X`` about the rows of ``X_eval``.

    Returns the mean and sd over ``n_splits`` of the Jaccard overlap of the two top-``frac`` sets, and the mean Spearman
    correlation of the scores. Two unrelated rankings overlap by about ``frac / (2 - frac)``.
    """
    rng = np.random.default_rng(seed)
    overlap, rho = [], []
    for i in range(n_splits):
        halves = np.array_split(rng.permutation(len(X)), 2)
        s = [_reseeded(det, 1000 * i + 100 * h).fit(X[np.sort(idx)]).score(X_eval) for h, idx in enumerate(halves)]
        overlap.append(jaccard(threshold_top_frac(s[0], frac), threshold_top_frac(s[1], frac)))
        rho.append(spearmanr(s[0], s[1]).statistic)
    sd = float(np.std(overlap, ddof=1)) if n_splits > 1 else 0.0
    return {"stability": float(np.mean(overlap)), "stability sd": sd, "Spearman": float(np.mean(rho))}


def first_within(values: Iterable[float], tol: float = 0.05) -> int:
    """Position of the first value that lies within ``tol`` of the largest one."""
    v = np.asarray(list(values), dtype=float)
    return int(np.flatnonzero(v >= v.max() - tol)[0])


def stability_search(
    make: Callable[..., Detector],
    grid: Iterable[Mapping[str, Any]],
    X: np.ndarray,
    X_eval: np.ndarray,
    frac: float = 0.05,
    n_splits: int = 3,
    seed: int = 42,
    tol: float = 0.05,
) -> pd.DataFrame:
    """Stability of every setting of ``grid``, in the given order, and which one the stability rule chooses.

    ``grid`` must be ordered from the most local (or cheapest) to the most global (or most expensive) setting. The rule
    takes the first within ``tol`` of the best stability: maximising stability alone would reward the smoothest model.
    """
    rows = []
    for params in grid:
        t0 = time.perf_counter()
        res = split_half_stability(make(**params), X, X_eval, frac, n_splits, seed)
        rows.append({**params, **res, "seconds": time.perf_counter() - t0})
    out = pd.DataFrame(rows)
    out["chosen"] = np.arange(len(out)) == first_within(out["stability"], tol)
    return out


def chosen_params(search: pd.DataFrame, keys: Iterable[str]) -> dict[str, Any]:
    """The chosen row of a search table as plain Python values."""
    row = search.index[search["chosen"]][0]
    values = {k: search.at[row, k] for k in keys}
    return {k: (v.item() if hasattr(v, "item") else v) for k, v in values.items()}


# ---- internal: does the clustering improve without the flagged users? ------------------------------------------------


def _diameter(X: np.ndarray, chunk: int = 2_000) -> float:
    """Largest Euclidean distance between two rows of ``X``."""
    X = np.asarray(X, dtype=np.float32)
    sq = (X**2).sum(axis=1)
    best = 0.0
    for i in range(0, len(X), chunk):
        d2 = sq[i : i + chunk, None] + sq[None, i:] - 2 * X[i : i + chunk] @ X[i:].T
        best = max(best, float(d2.max()))
    return float(np.sqrt(best))


def dunn_index(X: np.ndarray, labels: np.ndarray) -> float:
    """Generalised Dunn index: smallest distance between two cluster centres / largest cluster diameter.

    The original index uses the smallest distance between two members of different clusters. Among tens of thousands of
    users in touching clusters that is the distance of one arbitrary pair, so the centres are used instead.
    """
    groups = [X[labels == c] for c in np.unique(labels)]
    centres = np.stack([g.mean(axis=0) for g in groups])
    d = np.linalg.norm(centres[:, None] - centres[None], axis=2)
    return float(d[np.triu_indices(len(groups), 1)].min() / max(_diameter(g) for g in groups))


def cluster_quality(
    X: np.ndarray, centres: np.ndarray, sample: np.ndarray | None = None, seed: int = 42
) -> dict[str, float]:
    """The four clustering indices of K-means on ``X``, started from ``centres``.

    ``sample`` (a boolean mask over the rows) limits the silhouette, which needs all pairwise distances, to those rows.
    """
    labels = KMeans(n_clusters=len(centres), init=centres, n_init=1, random_state=seed).fit_predict(X)
    on = np.ones(len(X), bool) if sample is None else sample
    return {
        "Silhouette": float(silhouette_score(X[on], labels[on])),
        "Davies-Bouldin": float(davies_bouldin_score(X, labels)),
        "Calinski-Harabasz": float(calinski_harabasz_score(X, labels)),
        "Dunn": dunn_index(X, labels),
    }


def removal_test(
    X: np.ndarray,
    scores: Mapping[str, np.ndarray],
    centres: np.ndarray,
    fracs: Iterable[float],
    n_random: int = 5,
    max_silhouette: int = 8_000,
    seed: int = 42,
) -> pd.DataFrame:
    """Clustering indices after removing each method's top ``frac`` rows, for every ``frac``.

    The rows named "Random removal" are the mean over ``n_random`` random sets of the same size: the improvement that
    comes from having fewer users at all. ``frac`` = 0 (nothing removed) is the same for every method.
    """
    rng = np.random.default_rng(seed)
    in_sample = np.zeros(len(X), bool)
    in_sample[rng.choice(len(X), min(max_silhouette, len(X)), replace=False)] = True
    noise = [rng.random(len(X)) for _ in range(n_random)]

    def quality(s: np.ndarray, frac: float) -> dict[str, float]:
        keep = threshold_top_frac(s, frac) == 0
        return cluster_quality(X[keep], centres, in_sample[keep], seed)

    everyone = cluster_quality(X, centres, in_sample, seed)
    rows = [{"method": m, "removed": 0.0, **everyone} for m in [*scores, "Random removal"]]
    for frac in (f for f in fracs if f > 0):
        rows += [{"method": m, "removed": frac, **quality(np.asarray(s), frac)} for m, s in scores.items()]
        rand = pd.DataFrame([quality(s, frac) for s in noise]).mean().to_dict()
        rows.append({"method": "Random removal", "removed": frac, **rand})
    return pd.DataFrame(rows)


def improvement_over_random(table: pd.DataFrame, frac: float) -> pd.DataFrame:
    """Gain of every index over random removal at one ``frac`` (positive = better for all four indices)."""
    at = table[np.isclose(table["removed"], frac)].set_index("method")[list(INDICES)]
    return (at.drop(index="Random removal") - at.loc["Random removal"]) * pd.Series(INDICES)


# ---- the decision ----------------------------------------------------------------------------------------------------


def rank_methods(
    removal: pd.DataFrame, power: pd.Series, stability: pd.Series, seconds: pd.Series | None = None
) -> pd.DataFrame:
    """Rank the methods on the three label-free criteria (1 = best) and sort by the mean of the three ranks.

    ``removal`` holds the gain over random removal per index; its criterion is the mean rank over the indices.
    """
    out = pd.DataFrame({"removal (mean rank of 4 indices)": removal.rank(ascending=False).mean(axis=1)})
    out["power (mean share caught)"] = power
    out["stability (Jaccard)"] = stability
    out["rank: removal"] = out.iloc[:, 0].rank()
    out["rank: power"] = out.iloc[:, 1].rank(ascending=False)
    out["rank: stability"] = out.iloc[:, 2].rank(ascending=False)
    out["mean rank"] = out[["rank: removal", "rank: power", "rank: stability"]].mean(axis=1)
    out["seconds"] = np.nan if seconds is None else seconds
    return out.sort_values(["mean rank", "seconds"], kind="stable")


def rank_candidates(
    rows: Iterable[Mapping[str, Any]], methods: Iterable[str], sample: str = "all", frac: float = 0.05
) -> pd.DataFrame:
    """The decision among ``methods`` from stored test results (``kaggle/robustness``), without any new fit.

    ``rows`` holds one record per candidate, sample of test users and alarm rate, with the keys "power", "stability" and
    the gain over random removal for every index of ``INDICES``.
    """
    table = pd.DataFrame(list(rows))
    table = table[(table["sample"] == sample) & np.isclose(table["frac"], frac)].set_index("method").loc[list(methods)]
    return rank_methods(table[list(INDICES)], table["power"], table["stability"])


def explained_variance(X: np.ndarray, X_hat: np.ndarray, mean: np.ndarray) -> float:
    """Share of the variance of ``X`` around the training ``mean`` that a reconstruction ``X_hat`` explains."""
    return float(1 - ((X - X_hat) ** 2).sum() / ((X - mean) ** 2).sum())
