"""Evaluation helpers on tiny hand-checked cases."""

from __future__ import annotations

import numpy as np
import pytest

from src import evaluation as E


def test_precision_and_recall_at_k():
    y = np.array([1, 0, 1, 0, 0, 0, 0, 0, 0, 1])
    s = np.arange(10)[::-1].astype(float)  # first item most anomalous
    assert E.precision_at_k(y, s, 0.2) == 0.5  # top 2 = [1, 0]
    assert E.recall_at_k(y, s, 0.3) == pytest.approx(2 / 3)


def test_threshold_flags_exactly_k():
    pred = E.threshold_top_frac(np.array([0.1, 0.9, 0.5, 0.3]), 0.5)
    assert pred.tolist() == [0, 1, 1, 0]


def test_downsample_positives_hits_rate():
    idx = np.arange(1000)
    y = (idx < 200).astype(int)
    kept = E.downsample_positives(idx, y, 0.05, seed=0)
    assert y[kept].mean() == pytest.approx(0.05, abs=0.005)
    assert set(idx[y == 0]) <= set(kept)


def test_evaluate_returns_all_metrics():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 200)
    row = E.evaluate("m", y, rng.random(200), 0.05)
    assert {"ROC-AUC", "PR-AUC", "precision@1%"} <= set(row)


def test_evaluate_accuracy_matches_flagging():
    y = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0])
    s = np.arange(10)[::-1].astype(float)  # the two churners are the two most anomalous
    row = E.evaluate("m", y, s, 0.2)
    assert row["accuracy (top 20%)"] == 1.0 and row["precision (top 20%)"] == 1.0


def test_silhouette_flagged_is_high_for_separated_outliers():
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(size=(190, 2)), rng.normal(20, 1, size=(10, 2))])
    s = np.r_[np.zeros(190), np.ones(10)]
    assert E.silhouette_flagged(X, s, 0.05) > 0.8
    assert np.isnan(E.silhouette_flagged(X, s, 0.005, max_rows=20))  # no flagged user in the subsample: undefined


def test_baseline_rows_match_a_random_ranking():
    rng = np.random.default_rng(0)
    y = (rng.random(200_000) < 0.09).astype(int)
    rand, nobody = E.baseline_rows(y, 0.05)
    emp = E.evaluate("r", y, rng.random(len(y)), 0.05)
    for k in ["ROC-AUC", "PR-AUC", "precision@5%", "recall@5%", "accuracy (top 5%)", "F1 (top 5%)"]:
        assert rand[k] == pytest.approx(emp[k], abs=0.01), k
    assert nobody["accuracy (top 5%)"] == pytest.approx(1 - y.mean())
    t = E.results_table([emp], y, 0.05)
    assert list(t.index[-2:]) == [rand["method"], nobody["method"]]
