"""The decision between the detectors, repeated with one choice changed at a time.

The runs (``kaggle/robustness``) stored the three label-free tests for every candidate; everything here is computed from
those files, without the data. "The decision" is the mean rank over the three tests, as in the main notebook.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from . import labelfree as L
from .analysis import wilson_interval

LOF, KNN, PCA = "LOF", "kNN distance", "PCA (SPE + T²)"
LOF_K, KNN_K = [100, 200, 400, 800, 1600, 3200, 6400], [10, 20, 50, 100, 200, 400, 800, 1600, 3200]


LIMITS = (3, 5, 7, 10)  # smallest number of active days a user must have, one run each
GROUPS = (LOF, f"{LOF} k=3200", f"{LOF} k=6400", KNN, PCA, "GMM", "Autoencoder", "Robust z-score (MAD)")


def churn_interval(share: float, users: int) -> list[float]:
    """95% Wilson interval of a churn rate."""
    low, high = wilson_interval(np.array([round(share * users)]), np.array([users]))
    return [float(low[0]), float(high[0])]


def pca_list(folder: Path) -> dict[str, Any]:
    """Whom PCA flags among the well-observed users (``kaggle/robustness/run_pca_list.py``), with churn intervals."""
    result = load(folder, "pca_list")
    for g in [*result["limits"].values(), *result["kinds"]["groups"]]:
        g["churn 95%"] = churn_interval(g["churn"], g["users"])
    return result


def load(folder: Path, name: str) -> dict[str, Any]:
    """The output of one robustness run."""
    return json.loads((folder / f"{name}.json").read_text(encoding="utf-8"))


def ten(run: dict[str, Any], swap: dict[str, str] | None = None) -> list[str]:
    """The ten methods, with some of them replaced by a variant (another k or another distance)."""
    names = list(dict.fromkeys(r["method"] for r in run["rows"]))[:10]
    return [(swap or {}).get(m, m) for m in names]


def variant(method: str, k: int) -> str:
    """Name of a method at another k; the final setting has the plain name."""
    return method if k == {LOF: 1600, KNN: 100}[method] else f"{method} k={k}"


def summary(d: pd.DataFrame) -> dict[str, Any]:
    """First place(s), the place of LOF, and the mean rank of every method (without the name of the distance)."""
    rank = d["mean rank"].rename(index=lambda m: m.removesuffix(" manhattan").removesuffix(" mahalanobis"))
    return {
        "first": rank.index[rank == rank.min()].tolist(),
        "LOF place": int((rank < rank[LOF]).sum()) + 1,
        "mean rank": rank.to_dict(),
    }


def sweep(run: dict[str, Any], method: str, ks: list[int]) -> list[dict[str, Any]]:
    """The decision for every k of one method, with all others at their final settings."""
    out = []
    for k in ks:
        name = variant(method, k)
        d = L.rank_candidates(run["rows"], ten(run, {method: name}))
        rank = d["mean rank"]
        out.append(
            {
                "k": k,
                "mean rank": rank[name],
                "place": int((rank < rank[name]).sum()) + 1,
                "best other": rank.drop(name).min(),
                "first": rank.index[rank == rank.min()].tolist(),
                "power": d.loc[name, "power (mean share caught)"],
                "stability": d.loc[name, "stability (Jaccard)"],
            }
        )
    return out


def group(run: dict[str, Any], method: str, frac: str) -> dict[str, float]:
    """What a method flags: the shares the report quotes."""
    g = run["groups"][method][frac]
    s = g["signs"]
    return {
        "one active day": g["one active day"],
        "skipper": s["heavy skipper (skip ratio > 0.5)"],
        "very low activity": s["very low activity (< 10 min a day)"],
        "heavy day": s["heavy day (> 20 h)"],
        "under 5 active days": g["under 5 active days"],
    }


def build(folder: Path) -> dict[str, Any]:
    """All numbers of the robustness section of the report, from the run outputs in ``folder``."""
    base, behaviour = load(folder, "baseline"), load(folder, "behaviour")
    active = {limit: load(folder, f"active{limit}") for limit in LIMITS}
    resampled = [L.rank_candidates(base["rows"], ten(base), f"r{i}").index[0] for i in range(10)]
    choices = {
        f"rate {f}": summary(L.rank_candidates(base["rows"], ten(base), frac=f)) for f in (0.01, 0.02, 0.05, 0.1)
    }
    for name in ("manhattan", "mahalanobis"):
        swap = {m: f"{m} {name}" for m in (LOF, KNN)}
        choices[name] = summary(L.rank_candidates(base["rows"], ten(base, swap)))
        alone = {LOF: swap[LOF]}  # the other distance for LOF only
        choices[f"{name}, LOF only"] = summary(L.rank_candidates(base["rows"], ten(base, alone)))
    choices["behaviour"] = summary(L.rank_candidates(behaviour["rows"], ten(behaviour)))
    for limit, run in active.items():
        choices[f"active{limit}"] = summary(L.rank_candidates(run["rows"], ten(run)))
    kinds = base["kinds"][LOF]["groups"]
    rerun = L.rank_candidates(base["rows"], ten(base))
    signs = {
        "looping": "looping (unique-song ratio < 0.3)",
        "heavy day": "heavy day (> 20 h)",
        "auto-renew off": "auto-renew off",
        "long plan": "long last plan (> 30 days)",
    }
    return {
        "inputs": {"behaviour": behaviour["inputs"], "all": base["inputs"]},
        "active test users": {str(limit): run["test"] for limit, run in active.items()},
        "choices": choices,
        "resamples won": resampled.count(LOF),
        "lof": sweep(base, LOF, LOF_K),
        "knn": sweep(base, KNN, KNN_K),
        "svdd": {
            "power": rerun.loc["Deep SVDD", "power (mean share caught)"],
            "power place": int(rerun.loc["Deep SVDD", "rank: power"]),
        },
        "overlap with LOF": {
            m: base["overlap"]["0.05"][LOF][f"{LOF} {m}"]
            for m in ("k=100", "k=3200", "k=6400", "manhattan", "mahalanobis")
        },
        "overlap consensus": {f: base["overlap"][f][LOF]["consensus"] for f in ("0.01", "0.05")},
        "groups": {m: {f: group(base, m, f) for f in ("0.01", "0.05")} for m in GROUPS},
        "lof kinds": [
            {
                "users": g["users"],
                "churn": g["churn"],
                "churn 95%": churn_interval(g["churn"], g["users"]),
                **g["median"],
                **{k: g["signs"][v] for k, v in signs.items()},
            }
            for g in kinds
        ],
        "lof kinds silhouette": base["kinds"][LOF]["silhouette"],
        "pca": pca_list(folder),
    }
