"""Shared evaluation helpers so every method is scored the same way.

Convention: a HIGHER score means MORE anomalous.
"""
from __future__ import annotations

import time
from contextlib import contextmanager

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def precision_at_k(y_true, scores, k_frac: float) -> float:
    """Share of churners among the top k_frac most anomalous users."""
    y_true = np.asarray(y_true)
    k = max(1, int(round(len(scores) * k_frac)))
    top = np.argsort(-np.asarray(scores))[:k]
    return float(y_true[top].mean())


def recall_at_k(y_true, scores, k_frac: float) -> float:
    y_true = np.asarray(y_true)
    k = max(1, int(round(len(scores) * k_frac)))
    top = np.argsort(-np.asarray(scores))[:k]
    return float(y_true[top].sum() / max(1, y_true.sum()))


def threshold_top_frac(scores, frac: float) -> np.ndarray:
    """Binary predictions: flag the top `frac` share of scores as anomalies."""
    scores = np.asarray(scores)
    k = max(1, int(round(len(scores) * frac)))
    y_pred = np.zeros(len(scores), dtype=int)
    y_pred[np.argsort(-scores)[:k]] = 1          # exactly k users flagged, ties broken by order
    return y_pred


def evaluate(name: str, y_true, scores, flag_frac: float, runtime_s: float | None = None) -> dict:
    y_pred = threshold_top_frac(scores, flag_frac)
    return {
        "method": name,
        "ROC-AUC": roc_auc_score(y_true, scores),
        "PR-AUC": average_precision_score(y_true, scores),
        "precision@1%": precision_at_k(y_true, scores, 0.01),
        "precision@5%": precision_at_k(y_true, scores, 0.05),
        "recall@5%": recall_at_k(y_true, scores, 0.05),
        f"precision (top {flag_frac:.0%})": precision_score(y_true, y_pred, zero_division=0),
        f"recall (top {flag_frac:.0%})": recall_score(y_true, y_pred, zero_division=0),
        f"F1 (top {flag_frac:.0%})": f1_score(y_true, y_pred, zero_division=0),
        "runtime_s": runtime_s,
    }


def plot_confusion(y_true, scores, flag_frac: float, title: str, ax=None):
    y_pred = threshold_top_frac(scores, flag_frac)
    cm = confusion_matrix(y_true, y_pred)
    ConfusionMatrixDisplay(cm, display_labels=["renew", "churn"]).plot(ax=ax, colorbar=False)
    (ax or plt.gca()).set_title(f"{title} (top {flag_frac:.0%} flagged)")


def plot_roc_pr(results: dict[str, np.ndarray], y_true, figsize=(12, 5)):
    """results: {method name: scores}. Draws ROC and PR curves side by side."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
    base = np.mean(y_true)
    for name, s in results.items():
        fpr, tpr, _ = roc_curve(y_true, s)
        ax1.plot(fpr, tpr, label=f"{name} (AUC={roc_auc_score(y_true, s):.3f})")
        p, r, _ = precision_recall_curve(y_true, s)
        ax2.plot(r, p, label=f"{name} (AP={average_precision_score(y_true, s):.3f})")
    ax1.plot([0, 1], [0, 1], "k--", lw=1)
    ax2.axhline(base, color="k", ls="--", lw=1, label=f"baseline ({base:.3f})")
    ax1.set(xlabel="False positive rate", ylabel="True positive rate", title="ROC")
    ax2.set(xlabel="Recall", ylabel="Precision", title="Precision-Recall")
    ax1.legend(fontsize=8); ax2.legend(fontsize=8)
    fig.tight_layout()
    return fig


@contextmanager
def timer():
    """with timer() as t: ...  then t['s'] holds elapsed seconds."""
    t = {}
    start = time.perf_counter()
    yield t
    t["s"] = time.perf_counter() - start


def downsample_positives(index, y, rate: float, seed: int = 42):
    """Keep all negatives and a random subset of positives so positives make up `rate` of the result.

    Used to make churn a genuinely rare class in the evaluation splits, as is common in anomaly-detection benchmarks.
    """
    index, y = np.asarray(index), np.asarray(y)
    pos, neg = index[y == 1], index[y == 0]
    n_pos = int(round(rate * len(neg) / (1 - rate)))
    if n_pos >= len(pos):
        return index
    keep = np.random.default_rng(seed).choice(pos, n_pos, replace=False)
    return np.sort(np.concatenate([neg, keep]))


def results_table(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(rows).set_index("method").round(4)
