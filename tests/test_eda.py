"""EDA summary tables: correct shapes, no user IDs, sensible values."""

from __future__ import annotations

import pandas as pd

from src import eda
from src import features as F
from src import preprocess as P


def test_describe_has_skew_and_missing(features_df: pd.DataFrame):
    d = eda.describe_with_skew(features_df)
    assert {"skew", "missing", "50%"} <= set(d.columns)
    assert list(d.index) == eda.NUMERIC_FEATURES


def test_missing_share_excludes_ids_and_complete_columns(features_df: pd.DataFrame):
    m = eda.missing_share(features_df)
    assert "msno" not in m.index
    assert (m > 0).all() and m.is_monotonic_decreasing


def test_top_correlations_are_unique_pairs_sorted(features_df: pd.DataFrame):
    t = eda.top_correlations(features_df, n=10)
    assert len(t) == 10
    assert (t.feature_a != t.feature_b).all()
    assert t.spearman.abs().is_monotonic_decreasing
    assert t.spearman.abs().max() <= 1


def test_by_label_has_both_classes(features_df: pd.DataFrame):
    b = eda.by_label(features_df)
    assert {"median (churn=0)", "median (churn=1)", "mean (churn=0)", "mean (churn=1)"} == set(b.columns)
    assert list(b.index) == eda.NUMERIC_FEATURES


def test_category_shares_sum_to_at_most_one(features_df: pd.DataFrame):
    shares = eda.category_shares(features_df)
    assert set(shares) == set(F.PROFILE_CATEGORICAL)
    assert all(s.sum() <= 1 + 1e-9 for s in shares.values())


def test_split_summary(features_df: pd.DataFrame):
    df = P.clean_categoricals(features_df)
    tr, va, te = P.make_splits(df)
    s = eda.split_summary(df, {"train": tr, "validation": va, "test": te})
    assert s["users"].sum() == len(df)


def test_by_label_is_numeric_so_it_rounds(features_df):
    from src import eda

    out = eda.by_label(features_df)
    assert all(t.kind == "f" for t in out.dtypes)
    assert (out.round(3) == out.round(3).round(3)).all().all()


def test_rare_events(features_df):
    s = eda.rare_events(features_df)
    assert s.is_monotonic_increasing and s.between(0, 1).all() and len(s) == 7
    assert s["a day above 24 h logged"] == (features_df["n_bad_secs_days"] > 0).mean()
    assert s["3 or more payment methods"] == (features_df["n_payment_methods"] > 2).mean()
