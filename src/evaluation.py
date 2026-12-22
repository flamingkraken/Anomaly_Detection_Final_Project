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
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    silhouette_score,
)


def precision_at_k(y_true, scores, k_frac: float) -> float:
    """Share of churners among the top k_frac most anomalous users."""
    y_true = np.asarray(y_true)
    k = max(1, int(round(len(scores) * k_frac)))
    top = np.argsort(-np.asarray(scores))[:k]
    return float(y_true[top].mean())


def recall_at_k(y_true, scores, k_frac: float) -> float:
    """Share of all churners that are among the top k_frac most anomalous users."""
    y_true = np.asarray(y_true)
    k = max(1, int(round(len(scores) * k_frac)))
    top = np.argsort(-np.asarray(scores))[:k]
    return float(y_true[top].sum() / max(1, y_true.sum()))


def threshold_top_frac(scores, frac: float) -> np.ndarray:
    """Binary predictions: flag the top `frac` share of scores as anomalies."""
    scores = np.asarray(scores)
    k = max(1, int(round(len(scores) * frac)))
    y_pred = np.zeros(len(scores), dtype=int)
    y_pred[np.argsort(-scores)[:k]] = 1  # exactly k users flagged, ties broken by order
    return y_pred


def evaluate(name: str, y_true, scores, flag_frac: float, runtime_s: float | None = None) -> dict:
    """All metrics for one method on one split; threshold metrics flag the top ``flag_frac`` scores as anomalies."""
    y_pred = threshold_top_frac(scores, flag_frac)
    return {
        "method": name,
        "ROC-AUC": roc_auc_score(y_true, scores),
        "PR-AUC": average_precision_score(y_true, scores),
        "precision@1%": precision_at_k(y_true, scores, 0.01),
        "precision@5%": precision_at_k(y_true, scores, 0.05),
        "recall@5%": recall_at_k(y_true, scores, 0.05),
        f"accuracy (top {flag_frac:.0%})": accuracy_score(y_true, y_pred),
        f"precision (top {flag_frac:.0%})": precision_score(y_true, y_pred, zero_division=0),
        f"recall (top {flag_frac:.0%})": recall_score(y_true, y_pred, zero_division=0),
        f"F1 (top {flag_frac:.0%})": f1_score(y_true, y_pred, zero_division=0),
        "runtime_s": runtime_s,
    }


def silhouette_flagged(X, scores, flag_frac: float, max_rows: int = 5_000, seed: int = 42) -> float:
    """Silhouette of the two-group split "flagged (top ``flag_frac``) vs normal" (label-free; -1 to 1, higher = the
    flagged users are farther from the normal ones than from each other). Computed on a seeded subsample of rows."""
    X, y_pred = np.asarray(X), threshold_top_frac(scores, flag_frac)
    rng = np.random.default_rng(seed)
    idx = np.arange(len(X)) if len(X) <= max_rows else rng.choice(len(X), max_rows, replace=False)
    if len(set(y_pred[idx])) < 2:
        return float("nan")
    return float(silhouette_score(X[idx], y_pred[idx]))


def plot_score_by_label(y_true, scores, title: str, ax=None, bins: int = 60):
    """Density of the anomaly score for renewers and churners (scores ranked to [0, 1] so methods are comparable)."""
    ax = ax or plt.gca()
    r = pd.Series(np.asarray(scores)).rank(pct=True).values
    y_true = np.asarray(y_true)
    for lab, name in [(0, "renew"), (1, "churn")]:
        ax.hist(r[y_true == lab], bins=bins, density=True, alpha=0.5, label=name)
    ax.set(xlabel="anomaly score (percentile rank)", ylabel="density", title=title)
    ax.legend()
    return ax


def plot_confusion(y_true, scores, flag_frac: float, title: str, ax=None):
    """Confusion matrix when the top ``flag_frac`` scores are flagged as anomalies."""
    y_pred = threshold_top_frac(scores, flag_frac)
    cm = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(cm, display_labels=["renew", "churn"]).plot(ax=ax, colorbar=False)
    disp.ax_.grid(False)  # the seaborn style's grid lines would run through the counts
    disp.ax_.set_title(f"{title} (top {flag_frac:.0%} flagged)")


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
    ax1.legend(fontsize=8)
    ax2.legend(fontsize=8)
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


def baseline_rows(y_true, flag_frac: float) -> list[dict]:
    """Reference rows for the results tables: a random ranking (expected values) and "nobody churns".

    For a random ranking every metric has a closed form: ROC-AUC 0.5, PR-AUC, precision@k and the precision of the
    flagged set all equal the churn rate p, recall of the top fraction f equals f, and accuracy is
    f*p + (1 - f)*(1 - p). Predicting "no churn" for everyone gives accuracy 1 - p and nothing else.
    """
    y = np.asarray(y_true)
    p, f = float(y.mean()), flag_frac
    prec, rec = p, f
    random = {
        "method": "Baseline: random ranking (expected)",
        "ROC-AUC": 0.5,
        "PR-AUC": p,
        "precision@1%": p,
        "precision@5%": p,
        "recall@5%": 0.05,
        f"accuracy (top {f:.0%})": f * p + (1 - f) * (1 - p),
        f"precision (top {f:.0%})": prec,
        f"recall (top {f:.0%})": rec,
        f"F1 (top {f:.0%})": 2 * prec * rec / (prec + rec),
        "runtime_s": None,
    }
    nobody = {k: (np.nan if k not in ("method", "runtime_s") else None) for k in random}
    nobody.update({"method": "Baseline: predict 'no churn' for all", f"accuracy (top {f:.0%})": 1 - p})
    nobody[f"precision (top {f:.0%})"] = nobody[f"recall (top {f:.0%})"] = 0.0
    return [random, nobody]


def results_table(rows: list[dict], y_true=None, flag_frac: float | None = None) -> pd.DataFrame:
    """Rows from ``evaluate`` as a table indexed by method; with ``y_true`` and ``flag_frac`` the two baseline rows
    (``baseline_rows``) are appended for reference."""
    if y_true is not None and flag_frac is not None:
        rows = [*rows, *baseline_rows(y_true, flag_frac)]
    return pd.DataFrame(rows).set_index("method").round(4)
