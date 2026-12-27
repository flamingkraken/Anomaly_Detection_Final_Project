"""Anomaly detectors behind one interface, plus a validation grid search.

Every detector follows the same contract so the notebook can tune, score and compare them identically:

* ``fit(X)`` learns from the TRAIN split only, without labels;
* ``score(X)`` returns one score per row, **higher = more anomalous**, and can score rows never seen in ``fit``
  (validation and test).

Methods that are quadratic in the number of rows (LOF, DBSCAN, One-Class SVM) take ``max_train``: they are fitted on
a seeded random subsample of the training split, and the subsample size is reported with the results.
"""

from __future__ import annotations

import copy
import itertools
import time
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable, Mapping
from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors
from sklearn.svm import OneClassSVM

MAD_TO_SD = 1.4826  # MAD * 1.4826 estimates the standard deviation of a normal distribution
MEANAD_TO_SD = 1.2533  # mean absolute deviation * sqrt(pi / 2) estimates it as well


def _subsample(X: np.ndarray, max_rows: int | None, seed: int) -> np.ndarray:
    """Seeded random subsample of at most ``max_rows`` rows (all rows if ``max_rows`` is None or large enough)."""
    if max_rows is None or len(X) <= max_rows:
        return X
    idx = np.random.default_rng(seed).choice(len(X), max_rows, replace=False)
    return X[np.sort(idx)]


class Detector(ABC):
    """Common interface: ``fit`` on unlabelled training rows, ``score`` any rows (higher = more anomalous)."""

    name: str = "detector"

    @abstractmethod
    def fit(self, X: np.ndarray) -> Detector:
        """Learn the notion of "normal" from the training rows."""

    @abstractmethod
    def score(self, X: np.ndarray) -> np.ndarray:
        """Anomaly score per row; higher means more anomalous."""

    def clone(self) -> Detector:
        """An independent copy with the same hyperparameters; fitting it leaves this detector untouched."""
        return copy.deepcopy(self)

    def fit_score(self, X_fit: np.ndarray, X_score: np.ndarray) -> tuple[np.ndarray, float]:
        """Fit on ``X_fit``, score ``X_score``; returns the scores and the elapsed seconds (fit + score)."""
        t0 = time.perf_counter()
        s = self.fit(X_fit).score(X_score)
        return s, time.perf_counter() - t0


class RobustZScore(Detector):
    """Per-feature robust z-score |x - median| / (1.4826 MAD), combined across features by ``agg``.

    Binary and one-hot columns often have MAD = 0 (more than half the users share one value), which would turn every
    rare value into an infinite z-score. For those columns the scale falls back to the mean absolute deviation
    (x 1.2533, also an estimate of the standard deviation); columns that are constant in training are ignored.

    ``agg``: ``"max"`` (most extreme single feature), ``"mean"`` (average |z|) or ``"top3"`` (mean of the 3 largest).
    """

    name = "Robust z-score (MAD)"

    def __init__(self, agg: str = "max") -> None:
        if agg not in {"max", "mean", "top3"}:
            raise ValueError(f"unknown agg {agg!r}")
        self.agg = agg

    def fit(self, X: np.ndarray) -> RobustZScore:
        self.median_ = np.median(X, axis=0)
        dev = np.abs(X - self.median_)
        scale = MAD_TO_SD * np.median(dev, axis=0)
        fallback = MEANAD_TO_SD * dev.mean(axis=0)
        scale = np.where(scale > 0, scale, fallback)
        self.used_ = scale > 0
        self.scale_ = np.where(self.used_, scale, 1.0)
        return self

    def z(self, X: np.ndarray) -> np.ndarray:
        """Absolute robust z-scores of the columns that vary in training."""
        return np.abs((X - self.median_) / self.scale_)[:, self.used_]

    def score(self, X: np.ndarray) -> np.ndarray:
        z = self.z(X)
        if self.agg == "max":
            return z.max(axis=1)
        if self.agg == "mean":
            return z.mean(axis=1)
        k = min(3, z.shape[1])
        return np.sort(z, axis=1)[:, -k:].mean(axis=1)


class KNNDistance(Detector):
    """Mean distance to the k nearest training users: a user far from everybody is anomalous (no density correction)."""

    name = "kNN distance"

    def __init__(self, n_neighbors: int = 20, max_train: int | None = 30_000, random_state: int = 42) -> None:
        self.n_neighbors = n_neighbors
        self.max_train = max_train
        self.random_state = random_state

    def fit(self, X: np.ndarray) -> KNNDistance:
        Xf = _subsample(X, self.max_train, self.random_state)
        self.nn_ = NearestNeighbors(n_neighbors=min(self.n_neighbors, len(Xf)), n_jobs=-1).fit(Xf)
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        return self.nn_.kneighbors(X, return_distance=True)[0].mean(axis=1)


class LOF(Detector):
    """Local Outlier Factor (novelty mode): how much sparser a point's neighbourhood is than its neighbours' ones."""

    name = "LOF"

    def __init__(self, n_neighbors: int = 20, max_train: int | None = 30_000, random_state: int = 42) -> None:
        self.n_neighbors = n_neighbors
        self.max_train = max_train
        self.random_state = random_state

    def fit(self, X: np.ndarray) -> LOF:
        Xf = _subsample(X, self.max_train, self.random_state)
        k = min(self.n_neighbors, len(Xf) - 1)
        self.model_ = LocalOutlierFactor(n_neighbors=k, novelty=True, n_jobs=-1).fit(Xf)
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        return -self.model_.score_samples(X)


class DBSCANDetector(Detector):
    """DBSCAN on a PCA projection; a point's score is its distance to the nearest DBSCAN *core* point.

    DBSCAN itself only labels the rows it was fitted on (core / border / noise). To score new rows we use the same
    rule that defines noise: a row within ``eps`` of a core point belongs to a cluster, so the distance to the nearest
    core point is a continuous anomaly score, and ``score > eps`` means "noise". If DBSCAN finds no core point at all,
    the distance to the training mean is used instead (every row would be noise).
    """

    name = "DBSCAN"

    def __init__(
        self,
        eps: float = 1.0,
        min_samples: int = 10,
        n_components: int | None = 10,
        max_train: int | None = 20_000,
        random_state: int = 42,
    ) -> None:
        self.eps = eps
        self.min_samples = min_samples
        self.n_components = n_components
        self.max_train = max_train
        self.random_state = random_state

    def _project(self, X: np.ndarray) -> np.ndarray:
        return X if self.pca_ is None else self.pca_.transform(X)

    def fit(self, X: np.ndarray) -> DBSCANDetector:
        Xf = _subsample(X, self.max_train, self.random_state)
        self.pca_ = None
        if self.n_components is not None and self.n_components < X.shape[1]:
            self.pca_ = PCA(self.n_components, random_state=self.random_state).fit(Xf)
        Z = self._project(Xf)
        db = DBSCAN(eps=self.eps, min_samples=self.min_samples, n_jobs=-1).fit(Z)
        self.labels_ = db.labels_
        is_core = np.zeros(len(Z), dtype=bool)
        is_core[db.core_sample_indices_] = True
        self.point_type_ = np.where(is_core, "core", np.where(db.labels_ == -1, "noise", "border"))
        self.Z_fit_ = Z
        self.center_ = Z.mean(axis=0)
        core = Z[is_core]
        self.nn_ = NearestNeighbors(n_neighbors=1).fit(core) if len(core) else None
        return self

    @property
    def n_clusters_(self) -> int:
        """Number of clusters found in the fitted subsample (noise excluded)."""
        return len(set(self.labels_) - {-1})

    def score(self, X: np.ndarray) -> np.ndarray:
        Z = self._project(X)
        if self.nn_ is None:
            return np.linalg.norm(Z - self.center_, axis=1)
        return self.nn_.kneighbors(Z, return_distance=True)[0][:, 0]


class IForest(Detector):
    """Isolation Forest: anomalies are separated from the rest by fewer random axis-parallel splits."""

    name = "Isolation Forest"

    def __init__(
        self,
        n_estimators: int = 300,
        max_samples: int | float | str = 256,
        max_features: float = 1.0,
        random_state: int = 42,
    ) -> None:
        self.n_estimators = n_estimators
        self.max_samples = max_samples
        self.max_features = max_features
        self.random_state = random_state

    def fit(self, X: np.ndarray) -> IForest:
        self.model_ = IsolationForest(
            n_estimators=self.n_estimators,
            max_samples=self.max_samples,
            max_features=self.max_features,
            random_state=self.random_state,
            n_jobs=-1,
        ).fit(X)
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        return -self.model_.score_samples(X)


class GMM(Detector):
    """Gaussian mixture density; the score is the negative log-likelihood of a row under the fitted mixture."""

    name = "GMM"

    def __init__(
        self,
        n_components: int = 5,
        covariance_type: str = "full",
        reg_covar: float = 1e-3,
        max_train: int | None = None,
        random_state: int = 42,
    ) -> None:
        self.n_components = n_components
        self.covariance_type = covariance_type
        self.reg_covar = reg_covar  # one-hot and indicator columns make some covariances singular without it
        self.max_train = max_train
        self.random_state = random_state

    def fit(self, X: np.ndarray) -> GMM:
        Xf = _subsample(X, self.max_train, self.random_state)
        self.model_ = GaussianMixture(
            n_components=self.n_components,
            covariance_type=self.covariance_type,
            reg_covar=self.reg_covar,
            n_init=1,
            random_state=self.random_state,
        ).fit(Xf)
        return self

    def bic(self, X: np.ndarray) -> float:
        """Bayesian information criterion of the fitted mixture on ``X`` (lower is better)."""
        return float(self.model_.bic(X))

    def score(self, X: np.ndarray) -> np.ndarray:
        return -self.model_.score_samples(X)


class OCSVM(Detector):
    """One-Class SVM (RBF kernel): a boundary around the bulk of the data; the score is the signed distance outside it.

    ``gamma_scale`` multiplies scikit-learn's ``gamma="scale"`` value, 1 / (n_features * Var(X)), so the grid is
    expressed relative to the data's own scale. Training is O(n^2) to O(n^3), hence ``max_train``.
    """

    name = "One-Class SVM"

    def __init__(
        self, nu: float = 0.05, gamma_scale: float = 1.0, max_train: int | None = 10_000, random_state: int = 42
    ) -> None:
        self.nu = nu
        self.gamma_scale = gamma_scale
        self.max_train = max_train
        self.random_state = random_state

    def fit(self, X: np.ndarray) -> OCSVM:
        Xf = _subsample(X, self.max_train, self.random_state)
        var = Xf.var()
        self.gamma_ = self.gamma_scale / (Xf.shape[1] * (var if var > 0 else 1.0))
        self.model_ = OneClassSVM(kernel="rbf", nu=self.nu, gamma=self.gamma_).fit(Xf)
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        return -self.model_.decision_function(X)


class PCAReconstruction(Detector):
    """PCA fitted on the training split; anomalies are badly reconstructed by the main principal components.

    ``n_components``: an int, or a float in (0, 1) = share of variance to keep. ``score_type``:

    * ``"spe"``: squared prediction error ||x - x_hat||^2 (the Q statistic of PCA process monitoring): how far a user
      lies from the principal subspace, i.e. breaks the usual correlations between features;
    * ``"t2"``: Hotelling's T^2 inside the subspace, sum_k t_k^2 / lambda_k: how extreme a user is *along* the usual
      directions of variation;
    * ``"both"``: the sum of SPE and T^2, each divided by its training median so that they are on one scale.
    """

    name = "PCA"

    def __init__(self, n_components: int | float = 0.9, score_type: str = "spe", random_state: int = 42) -> None:
        if score_type not in {"spe", "t2", "both"}:
            raise ValueError(f"unknown score_type {score_type!r}")
        self.n_components = n_components
        self.score_type = score_type
        self.random_state = random_state
        self.name = {"spe": "PCA (SPE)", "t2": "PCA (T²)", "both": "PCA (SPE + T²)"}[score_type]

    def fit(self, X: np.ndarray) -> PCAReconstruction:
        self.pca_ = PCA(self.n_components, svd_solver="full", random_state=self.random_state).fit(X)
        self.n_components_ = int(self.pca_.n_components_)
        spe, t2 = self._parts(X)
        self.spe_med_ = float(np.median(spe)) or 1.0
        self.t2_med_ = float(np.median(t2)) or 1.0
        return self

    def _parts(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        T = self.pca_.transform(X)
        spe = ((X - self.pca_.inverse_transform(T)) ** 2).sum(axis=1)
        t2 = (T**2 / self.pca_.explained_variance_).sum(axis=1)
        return spe, t2

    def score(self, X: np.ndarray) -> np.ndarray:
        spe, t2 = self._parts(X)
        if self.score_type == "spe":
            return spe
        if self.score_type == "t2":
            return t2
        return spe / self.spe_med_ + t2 / self.t2_med_

    def contributions(self, X: np.ndarray) -> np.ndarray:
        """How much every input adds to the "both" score of every user: the rows sum exactly to the score.

        SPE is a sum of squared residuals, one per input. In T^2 = sum_k t_k^2 / lambda_k we put t_k = sum_i x_i p_ik:
        input i gets the part x_i sum_k p_ik t_k / lambda_k (the usual contribution plot; it can be negative).
        """
        T = self.pca_.transform(X)
        spe = (X - self.pca_.inverse_transform(T)) ** 2
        t2 = (X - self.pca_.mean_) * ((T / self.pca_.explained_variance_) @ self.pca_.components_)
        return spe / self.spe_med_ + t2 / self.t2_med_


class SeedEnsemble(Detector):
    """Average of one detector trained with several random seeds (for methods whose result depends on the seed).

    Each member's scores are put on a common scale with the median and IQR of its own TRAINING scores, then averaged.
    Averaging removes most of the seed-to-seed (and machine-to-machine rounding) variation of a single network.
    """

    def __init__(self, base: Detector, seeds: Iterable[int] = (42, 7, 2027)) -> None:
        self.base = base
        self.seeds = tuple(seeds)
        self.name = base.name

    def fit(self, X: np.ndarray) -> SeedEnsemble:
        self.members_, self.centre_, self.scale_ = [], [], []
        for seed in self.seeds:
            m = self.base.clone()
            m.random_state = seed
            m.fit(X)
            s = m.score(X)
            q1, med, q3 = np.percentile(s, [25, 50, 75])
            self.members_.append(m)
            self.centre_.append(med)
            self.scale_.append(q3 - q1 if q3 > q1 else 1.0)
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        parts = [(m.score(X) - c) / sc for m, c, sc in zip(self.members_, self.centre_, self.scale_, strict=True)]
        return np.mean(parts, axis=0)


# ---------------------------------------------------------------------------------------------------------------------
# Tuning helpers
# ---------------------------------------------------------------------------------------------------------------------


def param_grid(**axes: Iterable[Any]) -> list[dict[str, Any]]:
    """Cartesian product of keyword axes: ``param_grid(a=[1, 2], b=[3])`` -> ``[{a: 1, b: 3}, {a: 2, b: 3}]``."""
    keys = list(axes)
    return [dict(zip(keys, values, strict=True)) for values in itertools.product(*(list(axes[k]) for k in keys))]


def grid_search(
    make: Callable[..., Detector],
    grid: Iterable[Mapping[str, Any]],
    X_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    seeds: Iterable[int] | None = None,
) -> pd.DataFrame:
    """Fit ``make(**params)`` on TRAIN for every parameter set and score VALIDATION.

    The label is used only here, to rank the settings (validation PR-AUC, the main metric); it never reaches ``fit``.
    With ``seeds``, every setting is fitted once per seed (``random_state``) and ranked by the MEAN validation PR-AUC,
    with its standard deviation in "val PR-AUC sd": for unstable methods this keeps seed noise from choosing the
    setting. Returns one row per setting with validation PR-AUC, ROC-AUC and the fit + score time, best first.
    """
    seed_list = list(seeds) if seeds is not None else [None]
    rows = []
    for params in grid:
        pr, roc, secs = [], [], 0.0
        for seed in seed_list:
            kwargs = dict(params) if seed is None else {**params, "random_state": seed}
            scores, t = make(**kwargs).fit_score(X_train, X_val)
            pr.append(average_precision_score(y_val, scores))
            roc.append(roc_auc_score(y_val, scores))
            secs += t
        row = {**params, "val PR-AUC": float(np.mean(pr)), "val ROC-AUC": float(np.mean(roc)), "seconds": secs}
        if seeds is not None:
            row["val PR-AUC sd"] = float(np.std(pr, ddof=1)) if len(pr) > 1 else 0.0
        rows.append(row)
    return pd.DataFrame(rows).sort_values("val PR-AUC", ascending=False, kind="stable").reset_index(drop=True)


def best_params(search: pd.DataFrame, keys: Iterable[str]) -> dict[str, Any]:
    """Best row of a ``grid_search`` table as plain Python values (numpy scalars converted)."""
    values = {k: search[k].iloc[0] for k in keys}  # per column, so integer columns stay integers
    return {k: (v.item() if hasattr(v, "item") else v) for k, v in values.items()}


def k_distance(X: np.ndarray, k: int) -> np.ndarray:
    """Sorted distance of every row to its k-th nearest other row (the k-distance plot used to choose DBSCAN eps)."""
    d, _ = NearestNeighbors(n_neighbors=k + 1, n_jobs=-1).fit(X).kneighbors(X)
    return np.sort(d[:, k])


def knee(y: np.ndarray) -> float:
    """Value at the knee of an increasing curve: the point farthest from the chord joining its two ends."""
    y = np.asarray(y, dtype=float)
    if len(y) < 3 or y[-1] == y[0]:
        return float(y[len(y) // 2])
    x = np.linspace(0, 1, len(y))
    yn = (y - y[0]) / (y[-1] - y[0])
    return float(y[int(np.argmax(np.abs(yn - x)))])


def gmm_bic_curve(
    X: np.ndarray,
    n_components: Iterable[int],
    covariance_types: Iterable[str] = ("full", "diag"),
    max_train: int | None = 30_000,
    random_state: int = 42,
) -> pd.DataFrame:
    """BIC of a GMM for every (covariance type, number of components), fitted on one seeded subsample of ``X``."""
    Xf = _subsample(X, max_train, random_state)
    rows = []
    for cov, k in itertools.product(list(covariance_types), list(n_components)):
        g = GMM(k, cov, random_state=random_state).fit(Xf)
        rows.append({"covariance_type": cov, "n_components": k, "BIC": g.bic(Xf)})
    return pd.DataFrame(rows)
