"""Detector contract and tuning helpers, on small synthetic data with planted outliers (never the real data)."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from src import detectors as D

N_IN, N_OUT, DIM = 600, 20, 6


@pytest.fixture(scope="module")
def planted() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Train = inliers only; test = fresh inliers + far-away outliers (label 1)."""
    rng = np.random.default_rng(0)
    X_train = rng.normal(size=(N_IN, DIM))
    X_test = np.vstack([rng.normal(size=(N_IN // 2, DIM)), rng.normal(6, 1, size=(N_OUT, DIM))])
    y_test = np.r_[np.zeros(N_IN // 2), np.ones(N_OUT)].astype(int)
    return X_train, X_test, y_test


ALL = [
    D.RobustZScore("max"),
    D.RobustZScore("mean"),
    D.RobustZScore("top3"),
    D.LOF(n_neighbors=20),
    D.DBSCANDetector(eps=2.0, min_samples=5, n_components=None),
    D.IForest(n_estimators=100),
    D.GMM(n_components=2),
    D.OCSVM(nu=0.05),
]


@pytest.mark.parametrize("det", ALL, ids=lambda d: f"{d.name}-{getattr(d, 'agg', '')}")
def test_detectors_rank_planted_outliers_first(det: D.Detector, planted):
    X_train, X_test, y_test = planted
    s = det.fit(X_train).score(X_test)
    assert s.shape == (len(X_test),)
    assert np.isfinite(s).all()
    assert roc_auc_score(y_test, s) > 0.95  # higher score = more anomalous


@pytest.mark.parametrize("det", ALL, ids=lambda d: f"{d.name}-{getattr(d, 'agg', '')}")
def test_detectors_are_deterministic(det: D.Detector, planted):
    X_train, X_test, _ = planted
    a = det.fit(X_train).score(X_test)
    b = det.fit(X_train).score(X_test)
    np.testing.assert_allclose(a, b)


def test_robust_z_handles_zero_mad_columns():
    rng = np.random.default_rng(1)
    X = np.c_[rng.normal(size=500), (rng.random(500) < 0.1).astype(float), np.ones(500)]  # rare 0/1, constant
    det = D.RobustZScore("max").fit(X)
    assert det.used_.tolist() == [True, True, False]  # constant column ignored
    s = det.score(X)
    assert np.isfinite(s).all()
    assert s.max() < 50  # a rare binary value is unusual, but not an infinite z-score


def test_robust_z_rejects_unknown_agg():
    with pytest.raises(ValueError):
        D.RobustZScore("median")


def test_max_train_subsamples(planted):
    X_train, _, _ = planted
    lof = D.LOF(n_neighbors=10, max_train=100).fit(X_train)
    assert lof.model_.n_samples_fit_ == 100
    svm = D.OCSVM(max_train=200).fit(X_train)
    assert svm.model_.fit_status_ == 0 and svm.model_.support_vectors_.shape[1] == DIM


def test_dbscan_point_types_and_noise_rule(planted):
    X_train, X_test, y_test = planted
    det = D.DBSCANDetector(eps=2.0, min_samples=5, n_components=None).fit(X_train)
    assert set(det.point_type_) <= {"core", "border", "noise"}
    assert (det.point_type_ == "core").any() and det.n_clusters_ >= 1
    s = det.score(X_test)
    assert (s[y_test == 1] > det.eps).all()  # planted outliers lie farther than eps from every core point


def test_dbscan_without_core_points_falls_back_to_centre(planted):
    X_train, X_test, y_test = planted
    det = D.DBSCANDetector(eps=1e-6, min_samples=5, n_components=None).fit(X_train)
    assert det.nn_ is None and det.n_clusters_ == 0
    assert roc_auc_score(y_test, det.score(X_test)) > 0.95


def test_dbscan_pca_projection(planted):
    X_train, X_test, _ = planted
    det = D.DBSCANDetector(eps=1.0, min_samples=5, n_components=2).fit(X_train)
    assert det.Z_fit_.shape == (N_IN, 2)
    assert det.score(X_test).shape == (len(X_test),)


def test_param_grid_is_cartesian():
    g = D.param_grid(a=[1, 2], b=["x", "y", "z"])
    assert len(g) == 6 and {"a": 2, "b": "z"} in g


def test_grid_search_sorts_by_validation_pr_auc(planted):
    X_train, X_test, y_test = planted
    grid = D.param_grid(n_neighbors=[5, 50])
    res = D.grid_search(D.LOF, grid, X_train, X_test, y_test)
    assert list(res.columns) == ["n_neighbors", "val PR-AUC", "val ROC-AUC", "seconds"]
    assert res["val PR-AUC"].is_monotonic_decreasing
    best = D.best_params(res, ["n_neighbors"])
    assert type(best["n_neighbors"]) is int


def test_k_distance_and_knee():
    rng = np.random.default_rng(2)
    X = np.vstack([rng.normal(size=(300, 2)), rng.uniform(-30, 30, size=(15, 2))])
    kd = D.k_distance(X, 5)
    assert len(kd) == len(X) and np.all(np.diff(kd) >= 0)
    eps = D.knee(kd)
    assert kd[0] <= eps <= kd[-1]
    assert eps < np.quantile(kd, 0.99)  # the knee lies before the sparse tail
    assert D.knee(np.array([1.0, 2.0])) == 2.0 and D.knee(np.ones(5)) == 1.0


def test_knee_of_a_hockey_stick():
    y = np.r_[np.linspace(0, 1, 90), np.linspace(2, 50, 10)]
    assert D.knee(y) == pytest.approx(1.0)


def test_gmm_bic_curve_prefers_true_number_of_components():
    rng = np.random.default_rng(3)
    X = np.vstack([rng.normal(-5, 1, size=(300, 2)), rng.normal(5, 1, size=(300, 2))])
    bic = D.gmm_bic_curve(X, [1, 2, 3], covariance_types=["full"])
    assert len(bic) == 3
    assert bic.loc[bic["BIC"].idxmin(), "n_components"] == 2


def test_clone_leaves_the_fitted_detector_untouched(planted):
    X_train, X_test, _ = planted
    det = D.IForest(n_estimators=50).fit(X_train)
    before = det.score(X_test)
    det.clone().fit(X_train[:, :3])  # refit a copy on other columns
    np.testing.assert_allclose(det.score(X_test), before)


def test_grid_search_averages_over_seeds(planted):
    X_train, X_test, y_test = planted
    res = D.grid_search(D.IForest, D.param_grid(n_estimators=[20]), X_train, X_test, y_test, seeds=[0, 1, 2])
    assert "val PR-AUC sd" in res.columns and len(res) == 1
    single = [
        D.grid_search(D.IForest, [{"n_estimators": 20, "random_state": s}], X_train, X_test, y_test)["val PR-AUC"][0]
        for s in [0, 1, 2]
    ]
    assert res["val PR-AUC"][0] == pytest.approx(np.mean(single))
    assert res["val PR-AUC sd"][0] == pytest.approx(np.std(single, ddof=1))


def test_seed_ensemble_averages_scaled_members(planted):
    X_train, X_test, y_test = planted
    ens = D.SeedEnsemble(D.IForest(n_estimators=30), seeds=[0, 1, 2]).fit(X_train)
    assert [m.random_state for m in ens.members_] == [0, 1, 2] and ens.name == "Isolation Forest"
    s = ens.score(X_test)
    manual = np.mean(
        [(m.score(X_test) - c) / sc for m, c, sc in zip(ens.members_, ens.centre_, ens.scale_, strict=True)], axis=0
    )
    np.testing.assert_allclose(s, manual)
    assert roc_auc_score(y_test, s) > 0.95


def test_pca_contributions_sum_to_the_score():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 3)) @ rng.normal(size=(3, 6)) + 0.1 * rng.normal(size=(300, 6))
    det = D.PCAReconstruction(3, "both").fit(X)
    odd = X[:1].copy()
    odd[0, 4] += 5  # one input breaks the pattern of the other five
    parts = det.contributions(np.vstack([X, odd]))
    assert np.allclose(parts.sum(axis=1), det.score(np.vstack([X, odd])))
    assert parts[-1].argmax() == 4
