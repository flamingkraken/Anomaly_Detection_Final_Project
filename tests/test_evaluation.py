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
