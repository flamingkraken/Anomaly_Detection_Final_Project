"""Preprocessing and splits: no leakage, no label in the inputs, correct split sizes."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import features as F
from src import preprocess as P


@pytest.fixture(scope="module")
def df(features_df: pd.DataFrame) -> pd.DataFrame:
    return P.clean_categoricals(features_df)


@pytest.fixture(scope="module")
def splits(df: pd.DataFrame):
    return P.make_splits(df, seed=42)


def test_every_column_is_assigned_once():
    cols = P.LOG_COLS + P.LIN_COLS + P.CAT_COLS
    assert len(cols) == len(set(cols))
    all_features = set(F.LISTENING_FEATURES + F.PAYMENT_FEATURES + F.PROFILE_NUMERIC + F.PROFILE_CATEGORICAL)
    assert set(cols) | set(P.DROPPED) == all_features
    assert not set(cols) & set(P.DROPPED)


def test_label_and_id_are_not_inputs():
    cols = P.LOG_COLS + P.LIN_COLS + P.CAT_COLS
    assert F.LABEL not in cols and "msno" not in cols


def test_clean_categoricals_returns_copy_with_strings(features_df: pd.DataFrame):
    out = P.clean_categoricals(features_df)
    assert out is not features_df
    for c in P.CAT_COLS:
        assert out[c].map(type).eq(str).all()
        assert not out[c].isna().any()
    assert features_df["gender"].isna().any()  # original untouched


def test_splits_are_disjoint_and_complete(df: pd.DataFrame, splits):
    tr, va, te = splits
    assert not (set(tr) & set(va) or set(tr) & set(te) or set(va) & set(te))
    assert len(tr) + len(va) + len(te) == len(df)
    assert abs(len(tr) / len(df) - 0.6) < 0.01


def test_splits_are_stratified(df: pd.DataFrame, splits):
    rates = [df.loc[i, F.LABEL].mean() for i in splits]
    assert max(rates) - min(rates) < 0.02


def test_splits_are_reproducible(df: pd.DataFrame, splits):
    again = P.make_splits(df, seed=42)
    assert all(a.equals(b) for a, b in zip(splits, again, strict=True))


def test_splits_do_not_depend_on_row_order(df: pd.DataFrame, splits):
    # Same users in another row order with a fresh 0..n index (what a different DuckDB result order looks like).
    shuffled = df.sample(frac=1.0, random_state=0).reset_index(drop=True)
    for a, b in zip(splits, P.make_splits(shuffled, seed=42), strict=True):
        assert set(df.loc[a, "msno"]) == set(shuffled.loc[b, "msno"])


def test_eval_downsampling_changes_only_val_and_test(df: pd.DataFrame, splits):
    tr, va, te = P.make_splits(df, seed=42, eval_churn_rate=0.03)
    assert tr.equals(splits[0])
    for idx in (va, te):
        assert df.loc[idx, F.LABEL].mean() == pytest.approx(0.03, abs=0.01)


def test_preprocessor_output_is_finite(df: pd.DataFrame, splits):
    pre = P.build_preprocessor()
    X = pre.fit_transform(df.loc[splits[0]])
    assert np.isfinite(X).all()
    assert X.shape[1] == len(pre.get_feature_names_out())


def test_preprocessor_is_fitted_on_train_only(df: pd.DataFrame, splits):
    """Changing validation/test rows must not change the transform learned from train."""
    tr, va, _ = splits
    pre_a = P.build_preprocessor().fit(df.loc[tr])
    shifted = df.copy()
    shifted.loc[va, "mean_daily_secs"] = 1e9
    pre_b = P.build_preprocessor().fit(shifted.loc[tr])
    np.testing.assert_allclose(pre_a.transform(df.loc[va]), pre_b.transform(df.loc[va]))


def test_robust_scaling_centres_train_medians(df: pd.DataFrame, splits):
    pre = P.build_preprocessor().fit(df.loc[splits[0]])
    X = pre.transform(df.loc[splits[0]])
    names = list(pre.get_feature_names_out())
    i = names.index("lin__skip_ratio")
    assert np.median(X[:, i]) == pytest.approx(0, abs=1e-9)


def test_unseen_category_does_not_crash(df: pd.DataFrame, splits):
    pre = P.build_preprocessor().fit(df.loc[splits[0]])
    new = df.loc[splits[1]].head(3).assign(city="never-seen-city")
    assert np.isfinite(pre.transform(new)).all()


@pytest.mark.parametrize(
    "out_name, raw",
    [
        ("log__days_active", "days_active"),
        ("lin__missingindicator_age", "age"),
        ("cat__city_13", "city"),
        ("cat__registered_via_infrequent_sklearn", "registered_via"),
        ("lin__skip_ratio", "skip_ratio"),
    ],
)
def test_source_feature(out_name: str, raw: str):
    assert P.source_feature(out_name) == raw


def test_feature_groups_partition_the_model_inputs(df: pd.DataFrame, splits):
    names = P.build_preprocessor().fit(df.loc[splits[0]]).get_feature_names_out()
    parts = [P.group_columns(names, [g]) for g in P.FEATURE_GROUPS]
    together = np.concatenate(parts)
    assert len(together) == len(names) == len(set(together))  # every output column in exactly one group
    both = P.group_columns(names, ["listening", "profile"])
    assert len(both) == len(parts[0]) + len(parts[2])
    with pytest.raises(KeyError):
        P.group_columns(names, ["nonsense"])


def test_mostly_missing_column_is_scaled_by_the_iqr_of_its_observed_values(df: pd.DataFrame, splits):
    """A column missing for more than half of the users (like age, 51% on Kaggle) must still get its own IQR.

    Imputing before scaling would set both quartiles to the median, so the IQR would be 0 and the column would keep
    its raw unit (scale 1). Scaling first fits on the observed values only.
    """
    train = df.loc[splits[0]].copy()
    rng = np.random.default_rng(0)
    train["age"] = rng.normal(30, 8, len(train)).round()
    train.loc[rng.random(len(train)) < 0.6, "age"] = np.nan
    observed = train["age"].dropna()
    iqr = observed.quantile(0.75) - observed.quantile(0.25)

    pre = P.build_preprocessor().fit(train)
    sc = pre.named_transformers_["lin"].named_steps["sc"]
    i = P.LIN_COLS.index("age")
    assert sc.scale_[i] == pytest.approx(iqr)
    X = pre.transform(train)
    names = list(pre.get_feature_names_out())
    age = X[:, names.index("lin__age")]
    assert np.allclose(age[train["age"].isna().to_numpy()], 0)  # missing -> median = 0 on the scaled axis
    assert "lin__missingindicator_age" in names

    old = P.build_preprocessor(impute_first=True).fit(train)
    assert old.named_transformers_["lin"].named_steps["sc"].scale_[i] == 1.0  # the flaw the new order fixes
