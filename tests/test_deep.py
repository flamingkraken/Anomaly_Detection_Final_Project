"""PCA reconstruction, autoencoder and Deep SVDD on small synthetic data with planted outliers (never the real data)."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from src import deep
from src import detectors as D

DIM, LATENT = 10, 3


@pytest.fixture(scope="module")
def planted() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Inliers lie near a 3-D linear subspace of a 10-D space; outliers break that correlation structure."""
    rng = np.random.default_rng(0)
    W = rng.normal(size=(LATENT, DIM))

    def inliers(n: int) -> np.ndarray:
        return rng.normal(size=(n, LATENT)) @ W + 0.1 * rng.normal(size=(n, DIM))

    X_train = inliers(800)
    X_test = np.vstack([inliers(300), rng.normal(0, 3, size=(20, DIM))])
    y_test = np.r_[np.zeros(300), np.ones(20)].astype(int)
    return X_train, X_test, y_test


FAST = dict(epochs=40, batch_size=64, patience=5)
MODELS = [
    D.PCAReconstruction(0.9, "spe"),
    D.PCAReconstruction(LATENT, "both"),
    deep.Autoencoder(bottleneck=LATENT, hidden=(16,), **FAST),
    deep.DeepSVDD(rep_dim=8, hidden=(16,), pretrain_epochs=10, **FAST),
    deep.DeepSVDD(rep_dim=8, hidden=(16,), pretrain_epochs=0, **FAST),
]


@pytest.mark.parametrize("det", MODELS, ids=lambda d: f"{d.name}-{getattr(d, 'pretrain_epochs', '')}")
def test_rank_planted_outliers_first(det: D.Detector, planted):
    X_train, X_test, y_test = planted
    s = det.fit(X_train).score(X_test)
    assert s.shape == (len(X_test),) and np.isfinite(s).all()
    assert roc_auc_score(y_test, s) > 0.9


@pytest.mark.parametrize("det", MODELS[2:], ids=lambda d: f"{d.name}-{getattr(d, 'pretrain_epochs', '')}")
def test_deep_models_are_reproducible(det: D.Detector, planted):
    X_train, X_test, _ = planted
    np.testing.assert_allclose(det.fit(X_train).score(X_test), det.fit(X_train).score(X_test), rtol=1e-5)


def test_pca_variance_share_and_score_types(planted):
    X_train, X_test, y_test = planted
    p = D.PCAReconstruction(0.9).fit(X_train)
    assert p.n_components_ <= LATENT + 1
    t2 = D.PCAReconstruction(LATENT, "t2").fit(X_train).score(X_test)
    assert np.isfinite(t2).all() and (t2 >= 0).all()
    with pytest.raises(ValueError):
        D.PCAReconstruction(0.9, "q")


def test_pca_spe_is_zero_inside_the_subspace():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(200, 2)) @ rng.normal(size=(2, 5))  # exactly rank 2
    p = D.PCAReconstruction(2, "spe").fit(X)
    assert p.score(X).max() < 1e-8


def test_autoencoder_history_and_early_stopping(planted):
    X_train, _, _ = planted
    ae = deep.Autoencoder(bottleneck=LATENT, hidden=(16,), epochs=200, batch_size=64, patience=3).fit(X_train)
    h = ae.history_
    assert 1 <= len(h) <= 200 and {"epoch", "train_loss", "holdout_loss"} <= set(h[0])
    assert h[-1]["train_loss"] < h[0]["train_loss"]  # it learned something


def test_deep_svdd_avoids_hypersphere_collapse(planted):
    X_train, X_test, _ = planted
    m = deep.DeepSVDD(rep_dim=8, hidden=(16,), pretrain_epochs=5, **FAST).fit(X_train)
    assert all(not hasattr(layer, "bias") or layer.bias is None for layer in m.model_)  # rule 2: no bias terms
    assert (m.c_.abs() >= m.eps - 1e-9).all()  # rule 1: fixed centre, no coordinate at 0
    assert len(m.pretrain_history_) >= 1 and len(m.history_) >= 1
    emb = m.embed(X_test)
    assert emb.shape == (len(X_test), 8) and emb.std(axis=0).max() > 1e-4  # not all mapped to one point
    np.testing.assert_allclose(m.score(X_test), ((emb - m.c_.numpy()) ** 2).sum(axis=1), rtol=1e-5)


def test_training_restores_thread_setting(planted):
    import torch

    X_train, _, _ = planted
    before = torch.get_num_threads()
    deep.Autoencoder(bottleneck=LATENT, hidden=(16,), epochs=2, batch_size=64).fit(X_train)
    assert torch.get_num_threads() == before


def test_min_delta_stops_earlier_and_keeps_best_weights(planted):
    X_train, X_test, _ = planted
    strict = deep.Autoencoder(bottleneck=LATENT, hidden=(16,), epochs=60, batch_size=64, patience=3, min_delta=0.0)
    smooth = deep.Autoencoder(bottleneck=LATENT, hidden=(16,), epochs=60, batch_size=64, patience=3, min_delta=0.05)
    n_strict, n_smooth = len(strict.fit(X_train).history_), len(smooth.fit(X_train).history_)
    assert n_smooth <= n_strict
    # the kept weights are those of the epoch with the lowest held-out loss
    best = min(h["holdout_loss"] for h in smooth.history_)
    _, X_hold = deep._split_holdout(X_train, smooth.holdout, smooth.random_state)
    assert smooth.score(X_hold.numpy()).mean() == pytest.approx(best, rel=1e-9)


def test_deep_svdd_collapse_stats(planted):
    X_train, X_test, _ = planted
    m = deep.DeepSVDD(rep_dim=8, hidden=(16,), pretrain_epochs=5, **FAST).fit(X_train)
    st = m.collapse_stats(X_test)
    assert st["||c||"] >= 0.1 * np.sqrt(8) - 1e-9  # every |c_j| >= eps = 0.1
    assert st["mean ||phi(x) - c||"] > 0 and st["mean std of phi(x) per dim"] > 0
    assert st["distance / ||c||"] == pytest.approx(st["mean ||phi(x) - c||"] / st["||c||"])


def test_soft_boundary_keeps_about_nu_outside(planted):
    X_train, X_test, _ = planted
    kw = dict(rep_dim=8, hidden=(16,), pretrain_epochs=5, epochs=20, warmup=5, batch_size=64, random_state=0)
    m = deep.DeepSVDD(objective="soft-boundary", nu=0.1, **kw).fit(X_train)
    assert len(m.history_) == 20 and m.r2_ > 0
    assert m.history_[3]["r2"] == 0 < m.history_[4]["r2"]  # the radius is set when the warm-up ends
    assert 0.05 < (m.score(X_train) > 0).mean() < 0.2  # nu = share of training users outside the sphere
    np.testing.assert_allclose(m.score(X_test) + m.r2_, ((m.embed(X_test) - m.c_.numpy()) ** 2).sum(axis=1), rtol=1e-5)
    again = deep.DeepSVDD(objective="soft-boundary", nu=0.1, **kw).fit(X_train)
    np.testing.assert_array_equal(m.score(X_test), again.score(X_test))


def test_soft_boundary_rejects_bad_arguments():
    with pytest.raises(ValueError, match="objective"):
        deep.DeepSVDD(objective="hard")
    with pytest.raises(ValueError, match="nu"):
        deep.DeepSVDD(nu=0)


def test_reconstruction_error_is_the_autoencoder_score():
    X = np.random.default_rng(0).normal(size=(200, 6))
    net = deep.Autoencoder(bottleneck=2, hidden=(8,), epochs=3).fit(X)
    np.testing.assert_allclose(((net.reconstruct(X) - X) ** 2).mean(axis=1), net.score(X))
