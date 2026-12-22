"""Part 4 helpers: agreement, consensus, cluster profiles, injected anomalies, runtime curves."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import analysis as A
from src import detectors as D
from src import features as F
from src import preprocess as P


@pytest.fixture()
def scores() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    base = rng.normal(size=200)
    return pd.DataFrame({"a": base, "b": base * 3 + 1, "c": rng.normal(size=200)})


def test_percentile_ranks_are_scale_free(scores):
    r = A.percentile_ranks(scores)
    assert np.allclose(r["a"], r["b"])  # a monotone transform does not change the ranks
    assert r.min().min() > 0 and r.max().max() == 1


def test_top_overlap_is_one_for_identical_rankings(scores):
    ov = A.top_overlap(scores, 0.1)
    assert ov.loc["a", "b"] == 1 and ov.loc["a", "a"] == 1
    assert 0 <= ov.loc["a", "c"] < 1
    assert np.allclose(ov.values, ov.values.T)


def test_flag_counts_and_consensus(scores):
    counts = A.flag_counts(scores, 0.1)
    assert counts.max() <= 3 and counts.sum() == 3 * 20
    top_a = A.top_sets(scores, 0.1)["a"]
    assert (counts.iloc[top_a] >= 2).all()  # a and b agree on these rows
    cons = A.consensus_score(scores)
    assert cons.between(0, 1).all() and len(cons) == len(scores)


def test_cluster_profile_and_distinctive_features():
    raw = pd.DataFrame(
        {
            "x": np.r_[np.tile([-1.0, 0.0, 1.0], 30), np.full(5, 10.0), np.full(5, -10.0)],
            "y": np.r_[np.arange(90) % 3, np.ones(10)],
            "lab": np.r_[np.zeros(95), np.ones(5)],
        }
    )
    flagged = np.r_[np.zeros(90, bool), np.ones(10, bool)]
    clusters = np.r_[np.zeros(5, int), np.ones(5, int)]
    prof = A.cluster_profile(raw, flagged, clusters, ["x", "y"], label="lab")
    assert prof.loc["not flagged", "users"] == 90 and prof["users"].sum() == 100
    assert prof.loc["cluster 0", "x"] == 10 and prof.loc["cluster 1", "churn rate"] == 1
    dist = A.distinctive_features(raw, flagged, clusters, ["x", "y"], top=1)
    assert (dist["feature"] == "x").all()
    assert dist.set_index("cluster").loc[1, "effect size"] < 0
    with pytest.raises(ValueError):
        A.cluster_profile(raw, flagged, clusters[:3], ["x"])


def test_kmeans_silhouette_finds_two_blobs():
    rng = np.random.default_rng(1)
    X = np.r_[rng.normal(0, 0.1, (50, 2)), rng.normal(5, 0.1, (50, 2))]
    res = A.kmeans_silhouette(X, [2, 3, 4])
    assert res.loc[res["silhouette"].idxmax(), "k"] == 2


def test_inject_anomalies_changes_only_copies(features_df: pd.DataFrame):
    df = P.clean_categoricals(features_df)
    before = df.copy()
    inj, kinds = A.inject_anomalies(df, n_per_kind=7, seed=3)
    assert len(inj) == 7 * len(A.INJECTION_KINDS) and len(kinds) == len(inj)
    pd.testing.assert_frame_equal(df, before)  # the real users are untouched
    assert inj["msno"].str.startswith("injected_").all()
    bots, skippers = inj[kinds == "bot"], inj[kinds == "heavy skipper"]
    assert (bots["unique_ratio"] <= 0.05).all() and (bots["mean_daily_plays"] >= 400).all()
    assert (skippers["skip_ratio"] >= 0.9).all()
    assert (inj["max_daily_secs"] <= A.SECONDS_PER_DAY).all()
    assert inj[F.LISTENING_FEATURES].notna().all().all()
    with pytest.raises(ValueError):
        A.inject_anomalies(df, 2, kinds=["alien"])


def test_injected_anomalies_are_detectable(features_df: pd.DataFrame):
    df = P.clean_categoricals(features_df)
    pre = P.build_preprocessor()
    X = pre.fit_transform(df)
    inj, kinds = A.inject_anomalies(df, n_per_kind=20, seed=0)
    det = D.RobustZScore(agg="mean").fit(X)
    real, fake = det.score(X), det.score(pre.transform(inj))
    table = A.detection_by_kind({"z": real}, {"z": fake}, kinds)
    assert set(table["kind"]) == set(A.INJECTION_KINDS)
    assert table["ROC-AUC"].mean() > 0.7  # gross, constructed anomalies stand out
    assert {"ROC-AUC", "caught (top 5%)"} <= set(table.columns)
    summ = A.detection_summary(table)
    assert list(summ.columns)[-1] == "mean" and summ.shape == (1, len(A.INJECTION_KINDS) + 1)
    assert 0 < A.pr_auc_injected(real, fake) <= 1


def test_fit_time_curve_caps_sizes():
    X = np.random.default_rng(0).normal(size=(300, 4))
    curve = A.fit_time_curve(lambda: D.IForest(n_estimators=10, max_samples=50), X, [100, 200, 10_000])
    assert curve["training users"].tolist() == [100, 200, 300]
    assert (curve["fit seconds"] > 0).all() and np.isnan(curve["log-log slope"].iloc[0])
    assert A.loglog_slope(np.array([10, 100, 1000]), np.array([1.0, 100.0, 10_000.0])) == pytest.approx(2.0)


def test_anchors_one_row_per_train_user(con):
    a = F.anchors(con)
    n_train = con.execute("SELECT COUNT(*) FROM train").fetchone()[0]
    assert len(a) == n_train and a["msno"].is_unique
    assert a["anchor"].dropna().between(20000101, 20991231).all()


def test_anomaly_signs_and_lift(features_df: pd.DataFrame):
    signs = A.anomaly_signs(features_df)
    assert list(signs.columns) == list(A.SIGNS) and signs.dtypes.eq(bool).all()
    flagged = (features_df["skip_ratio"] > 0.5).to_numpy()
    if not flagged.any() or flagged.all():
        pytest.skip("synthetic sample has no heavy skipper split")
    lift = A.sign_lift(signs, flagged, clusters=np.zeros(flagged.sum(), int))
    assert lift.loc["heavy skipper (skip ratio > 0.5)", "flagged"] == 1
    assert lift.loc["heavy skipper (skip ratio > 0.5)", "not flagged"] == 0
    assert {"not flagged", "flagged", "cluster 0", "lift"} <= set(lift.columns)


def test_relabel_by_size_orders_clusters_largest_first() -> None:
    labels = np.array([2, 2, 0, 1, 1, 1, 2, 1])
    out = A.relabel_by_size(labels)
    assert out.tolist() == [1, 1, 2, 0, 0, 0, 1, 0]
    assert np.array_equal(A.relabel_by_size(out), out)


def test_real_feature_rows_are_consistent(features_df: pd.DataFrame) -> None:
    """The constraints hold for features built from logs, so an injected row breaking them would be detectable."""
    assert A.consistency_violations(features_df).sum() == 0


@pytest.mark.parametrize("kind", A.INJECTION_KINDS)
def test_injected_anomalies_are_consistent(features_df: pd.DataFrame, kind: str) -> None:
    df = P.clean_categoricals(features_df)
    inj, _ = A.inject_anomalies(df, n_per_kind=300, kinds=[kind], seed=5)
    bad = A.consistency_violations(inj, bad_days_are_clipped=kind == "data error")
    assert bad.sum() == 0, bad[bad > 0].to_dict()
    if kind == "bot":  # a bot listens > 20 h on almost every day, so almost every active day is a heavy day
        heavy = inj["mean_daily_secs"] > 21 * 3600
        assert (inj.loc[heavy, "n_heavy_days"] >= 0.9 * inj.loc[heavy, "days_active"]).all()
    if kind == "data error":
        assert (inj["n_bad_secs_days"] >= 3).all() and (inj["days_active"] >= inj["n_bad_secs_days"]).all()
        assert (inj["n_heavy_days"] >= inj["n_bad_secs_days"]).all()  # days clipped to 24 h are also > 20 h
        # the clipped days are part of the listening volume: the mean holds them, and secs_per_play follows the mean
        assert (inj["mean_daily_secs"] * inj["days_active"] >= inj["n_bad_secs_days"] * 86_400 - 1e-6).all()
        assert (inj["mean_daily_secs"] > df["mean_daily_secs"].median()).all()


def test_distinctive_features_reports_units_separately():
    rng = np.random.default_rng(0)
    raw = pd.DataFrame(
        {"cont": rng.normal(0, 1, 300), "rare": np.r_[np.zeros(270), np.ones(5), np.zeros(15), np.ones(10)]}
    )
    flagged = np.r_[np.zeros(280, bool), np.ones(20, bool)]
    raw.loc[flagged, "cont"] += 3
    out = A.distinctive_features(raw, flagged, np.zeros(20, int), ["cont", "rare"], top=1, top_rare=1)
    assert dict(zip(out["feature"], out["unit"], strict=True)) == {"cont": "IQR", "rare": "sd"}


def test_sign_kinds_counts_overlapping_signs():
    signs = pd.DataFrame({"a": [True, True, False, False], "b": [True, False, False, True]})
    out = A.sign_kinds(signs, np.array([True, True, True, False]), y=np.array([1, 0, 0, 1]))
    assert out.loc["a", "flagged users"] == 2 and out.loc["a", "churn rate"] == 0.5
    assert out.loc["b", "flagged users"] == 1
    assert out.loc["none of the signs", "flagged users"] == 1


def test_bootstrap_intervals_contain_the_estimate_and_diff_is_paired():
    rng = np.random.default_rng(0)
    y = (rng.random(2_000) < 0.1).astype(int)
    s = y + rng.normal(0, 1, len(y))
    res = A.bootstrap_metrics(y, {"m": s, "noise": rng.random(len(y))}, n_boot=100)
    for m in res.index:
        assert res.loc[m, "PR-AUC 2.5%"] <= res.loc[m, "PR-AUC"] <= res.loc[m, "PR-AUC 97.5%"]
    assert res.loc["m", "PR-AUC 2.5%"] > res.loc["noise", "PR-AUC 97.5%"]
    d, lo, hi = A.bootstrap_diff(y, s, s, n_boot=50)
    assert d == lo == hi == 0  # paired: identical scores give exactly zero difference


def test_wilson_interval():
    lo, hi = A.wilson_interval(np.array([0, 50]), np.array([10, 100]))
    assert lo[0] == pytest.approx(0, abs=1e-12) and 0 < hi[0] < 0.35
    assert lo[1] < 0.5 < hi[1] and hi[1] - lo[1] == pytest.approx(0.19, abs=0.01)


def test_summary_over_seeds_gives_mean_and_sd():
    t = pd.DataFrame(
        {
            "method": ["m", "m", "m", "m"],
            "kind": ["k", "k", "k", "k"],
            "ROC-AUC": [0.6, 0.8, 0.7, 0.7],
            "seed": [1, 2, 3, 4],
        }
    )
    mean, sd = A.summary_over_seeds(t)
    assert mean.loc["m", "k"] == pytest.approx(0.7) and sd.loc["m", "k"] == pytest.approx(
        np.std([0.6, 0.8, 0.7, 0.7], ddof=1)
    )


def test_spe_by_feature():
    X = np.array([[0.0, 0.0, 1.0], [2.0, 1.0, 0.0], [4.0, 0.0, 1.0], [6.0, 1.0, 0.0]])
    residual = np.array([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0]])
    out = A.spe_by_feature(residual, X, ["plays", "city", "city"], np.array([False, False, True, True]))
    assert out.index.tolist() == ["city", "plays"]
    assert out["share of SPE (flagged)"].tolist() == pytest.approx([2 / 3, 1 / 3])
    assert out["share of SPE (others)"].tolist() == pytest.approx([0, 1])
    assert out.loc["plays", "explained"] == pytest.approx(1 - 4 / 20)
