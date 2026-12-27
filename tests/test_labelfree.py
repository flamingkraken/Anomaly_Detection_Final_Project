"""Label-free criteria: stability rule, clustering indices, removal test, ranking, export, weaker injections."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from src import analysis as A
from src import detectors as D
from src import export
from src import labelfree as L
from src import preprocess as P


@pytest.fixture(scope="module")
def blobs() -> tuple[np.ndarray, np.ndarray]:
    """Two clusters of 300 rows and 30 scattered outliers (the mask marks them)."""
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(0, 1, (300, 3)), rng.normal(8, 1, (300, 3)), rng.uniform(-30, 30, (30, 3))])
    return X, np.r_[np.zeros(600, bool), np.ones(30, bool)]


def test_jaccard():
    assert L.jaccard([1, 1, 0], [1, 0, 1]) == pytest.approx(1 / 3)
    assert L.jaccard([0, 0], [0, 0]) == 0


def test_stability_is_high_for_a_real_signal_and_low_for_noise(blobs):
    class Noise(D.Detector):
        random_state = 0

        def fit(self, X):
            return self

        def score(self, X):
            return np.random.default_rng(self.random_state).random(len(X))

    X, _ = blobs
    good = L.split_half_stability(D.KNNDistance(5), X, X, 0.05)
    noise = L.split_half_stability(Noise(), X, X, 0.05)
    assert good["stability"] > 0.7 > 0.3 > noise["stability"]
    assert L.split_half_stability(D.KNNDistance(5), X, X, 0.05) == good  # reproducible


def test_halves_get_other_seeds_but_the_detector_is_untouched():
    det = D.IForest(random_state=42)
    assert L._reseeded(det, 100).random_state == 142 and det.random_state == 42
    ens = D.SeedEnsemble(det, seeds=[1, 2])
    assert L._reseeded(ens, 100).seeds == (101, 102) and ens.seeds == (1, 2)


def test_first_within_and_search(blobs):
    assert L.first_within([0.5, 0.86, 0.9, 0.88]) == 1
    X, _ = blobs
    res = L.stability_search(D.KNNDistance, D.param_grid(n_neighbors=[1, 5, 20]), X, X, n_splits=2)
    assert res["n_neighbors"].tolist() == [1, 5, 20] and res["chosen"].sum() == 1  # the order of the grid is kept
    k = L.chosen_params(res, ["n_neighbors"])["n_neighbors"]
    assert type(k) is int and k == res.loc[res["chosen"], "n_neighbors"].item()


def test_dunn_index_and_diameter():
    X = np.array([[0.0, 0], [2, 0], [10, 0], [14, 0]])
    assert L._diameter(X, chunk=2) == pytest.approx(14)
    assert L.dunn_index(X, np.array([0, 0, 1, 1])) == pytest.approx(11 / 4)  # centres 1 and 12, widest cluster 4


def test_removing_true_outliers_beats_random_removal(blobs):
    X, out = blobs
    centres = np.array([[0.0] * 3, [8.0] * 3])
    scores = {"oracle": out.astype(float), "wrong": -np.abs(X - 4).sum(axis=1)}
    table = L.removal_test(X, scores, centres, [0, 30 / 630], n_random=2)
    assert len(table) == 6
    gain = L.improvement_over_random(table, 30 / 630)
    assert (gain.loc["oracle"] > 0).all() and (gain.loc["oracle"] > gain.loc["wrong"]).all()


def test_rank_methods_uses_three_equal_criteria_and_time_for_ties():
    gain = pd.DataFrame({"a": [3.0, 2, 1], "b": [3.0, 1, 2]}, index=["x", "y", "z"])
    power, stable = pd.Series({"x": 0.1, "y": 0.9, "z": 0.5}), pd.Series({"x": 0.5, "y": 0.4, "z": 0.9})
    r = L.rank_methods(gain, power, stable, pd.Series({"x": 1.0, "y": 9.0, "z": 2.0}))
    assert r.loc["x", "mean rank"] == pytest.approx((1 + 3 + 2) / 3)
    assert r.index[0] == "z"
    tied = L.rank_methods(gain.loc[["x", "y"]], power[["x", "y"]], pd.Series({"x": 0.5, "y": 0.5}))
    assert tied["mean rank"].nunique() == 1


def test_explained_variance():
    X = np.array([[1.0], [3.0]])
    assert L.explained_variance(X, X, np.array([2.0])) == 1
    assert L.explained_variance(X, np.full_like(X, 2.0), np.array([2.0])) == 0


@pytest.mark.parametrize("kind", A.INJECTION_KINDS)
@pytest.mark.parametrize("strength", [0.1, 0.25, 0.5, 0.75])
def test_weaker_injections_are_consistent_users(features_df: pd.DataFrame, kind: str, strength: float):
    inj, _ = A.inject_anomalies(features_df, n_per_kind=300, kinds=[kind], seed=5, strength=strength)
    bad = A.consistency_violations(inj, bad_days_are_clipped=kind == "data error")
    assert bad.sum() == 0, bad[bad > 0]


def test_strength_moves_users_gradually(features_df: pd.DataFrame):
    skip = [
        A.inject_anomalies(features_df, 200, ["heavy skipper"], 1, s)[0]["skip_ratio"].mean() for s in (0.1, 0.5, 1)
    ]
    assert skip == sorted(skip) and skip[-1] > 0.9
    with pytest.raises(ValueError, match="strength"):
        A.inject_anomalies(features_df, 2, strength=0)


def test_missing_age_enters_once(features_df: pd.DataFrame):
    names = P.build_preprocessor().fit(P.clean_categoricals(features_df)).get_feature_names_out()
    assert [n for n in names if "age" in n and "missing" in n] == ["lin__missingindicator_age"]


def test_export(tmp_path):
    t = pd.DataFrame({"x": [1.5, np.nan], "h": [(32,), "a"]}, index=["m", "n"])
    export.save(tmp_path / "n.json", {"t": t, "s": pd.Series([1], name="v")}, {"k": np.int64(3)})
    got = json.loads((tmp_path / "n.json").read_text())
    assert got["scalar"] == {"k": 3} and got["tables"]["s"] == [{"v": 1}]
    assert got["tables"]["t"] == [{"row": "m", "x": 1.5, "h": "(32,)"}, {"row": "n", "x": None, "h": "a"}]
    with pytest.raises(ValueError, match="user IDs"):
        export.save(tmp_path / "n.json", {"t": pd.DataFrame({"msno": ["u"]})}, {})


def test_rank_candidates_picks_the_sample_and_alarm_rate():
    def row(method: str, power: float, sample: str = "all", frac: float = 0.05) -> dict:
        gains = dict.fromkeys(L.INDICES, power)
        return {"method": method, "sample": sample, "frac": frac, "power": power, "stability": power, **gains}

    rows = [row("a", 0.9), row("b", 0.5), row("c", 1.0), row("a", 0.1, "r0"), row("b", 0.5, "r0")]
    rows += [row("a", 0.1, frac=0.01), row("b", 0.5, frac=0.01)]
    assert L.rank_candidates(rows, ["a", "b"]).index.tolist() == ["a", "b"]  # c is not a candidate
    assert L.rank_candidates(rows, ["a", "b"], sample="r0").index[0] == "b"
    assert L.rank_candidates(rows, ["a", "b"], frac=0.01).index[0] == "b"
