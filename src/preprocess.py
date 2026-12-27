"""Preprocessing and train / validation / test split, shared by every method.

Everything that learns a statistic (median, IQR, category list) is fitted on the TRAIN split only,
inside a scikit-learn ``ColumnTransformer``, so validation and test never leak into it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, RobustScaler

from src import evaluation as E
from src import features as F

# Heavy-tailed, non-negative counts and durations: log1p before scaling.
LOG_COLS: list[str] = [
    "mean_daily_secs",
    "std_daily_secs",
    "max_daily_secs",
    "mean_daily_plays",
    "max_daily_plays",
    "cv_daily_plays",
    "secs_per_play",
    "n_heavy_days",
    "n_bad_secs_days",
    "n_transactions",
    "n_cancels",
    "n_free_txn",
    "n_expire_before_txn",
    "last_plan_days",
    "tenure_days",
]
# Kept in the feature table for the EDA, but not used as model inputs (reasons from the EDA).
DROPPED: dict[str, str] = {
    "days_active": "active_ratio x observed days: the ratio is comparable across users whose pre-expiry window differs",
    "has_member": "constant for 99.999% of users",
    "has_txn": "1 for every user of the leak-free window",
    "age_missing": "the imputer adds the same indicator, so a missing age would count twice in every distance",
}
LIN_COLS: list[str] = [
    c for c in F.LISTENING_FEATURES + F.PAYMENT_FEATURES + F.PROFILE_NUMERIC if c not in LOG_COLS and c not in DROPPED
]
CAT_COLS: list[str] = list(F.PROFILE_CATEGORICAL)

# Raw feature groups, used to pick the model inputs (Part 2) and for the feature-group ablation.
FEATURE_GROUPS: dict[str, list[str]] = {
    "listening": list(F.LISTENING_FEATURES),
    "payment": list(F.PAYMENT_FEATURES),
    "profile": F.PROFILE_NUMERIC + F.PROFILE_CATEGORICAL,
}


def _log1p_nonneg(x: np.ndarray) -> np.ndarray:
    """log(1 + x) after clipping negatives to 0 (a module-level function, so the pipeline can be pickled)."""
    return np.log1p(np.clip(x, 0, None))


def build_preprocessor(min_category_frequency: float = 0.01, impute_first: bool = False) -> ColumnTransformer:
    """log1p for heavy tails, RobustScaler, median imputation (+ missing indicators), one-hot for categoricals.

    RobustScaler (median / IQR) is used so that the anomalies we are looking for do not distort the scaling. It is
    fitted on the **observed** values (it ignores NaN) and the missing values are imputed afterwards, with the median,
    i.e. 0 on the scaled axis. Imputing first would put every missing value at the median before the IQR is computed:
    for a column that is missing for more than half of the users (``age``, 51%) both quartiles then equal the median,
    the IQR is 0 and scikit-learn falls back to scale 1, so the column would enter the models in its raw unit (years).
    ``impute_first=True`` reproduces that earlier, flawed order; it is kept only for the "unsuccessful attempts"
    comparison in the notebook. Categories rarer than ``min_category_frequency`` are grouped into one "infrequent"
    column.
    """
    imp = ("imp", SimpleImputer(strategy="median", add_indicator=True))
    if impute_first:
        log_steps = [
            imp,
            ("log", FunctionTransformer(_log1p_nonneg, feature_names_out="one-to-one")),
            ("sc", RobustScaler()),
        ]
        lin_steps = [imp, ("sc", RobustScaler())]
    else:
        log_steps = [
            ("log", FunctionTransformer(_log1p_nonneg, feature_names_out="one-to-one")),
            ("sc", RobustScaler()),
            imp,
        ]
        lin_steps = [("sc", RobustScaler()), imp]
    return ColumnTransformer(
        [
            ("log", Pipeline(log_steps), LOG_COLS),
            ("lin", Pipeline(lin_steps), LIN_COLS),
            (
                "cat",
                OneHotEncoder(
                    handle_unknown="infrequent_if_exist", min_frequency=min_category_frequency, sparse_output=False
                ),
                CAT_COLS,
            ),
        ]
    )


def source_feature(output_name: str) -> str:
    """Raw feature behind one preprocessor output column.

    ``"log__days_active"`` -> ``"days_active"``, ``"lin__missingindicator_age"`` -> ``"age"``,
    ``"cat__city_13"`` -> ``"city"``.
    """
    name = output_name.split("__", 1)[-1].removeprefix("missingindicator_")
    for c in CAT_COLS:
        if name.startswith(c + "_"):
            return c
    return name


def group_columns(feature_names: list[str] | np.ndarray, groups: list[str]) -> np.ndarray:
    """Indices of the preprocessed columns whose raw feature belongs to one of ``groups`` (keys of FEATURE_GROUPS)."""
    unknown = set(groups) - set(FEATURE_GROUPS)
    if unknown:
        raise KeyError(f"unknown feature groups {sorted(unknown)}")
    wanted = {c for g in groups for c in FEATURE_GROUPS[g]}
    return np.array([i for i, n in enumerate(feature_names) if source_feature(n) in wanted], dtype=int)


def clean_categoricals(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy where categorical codes are plain strings and missing values are the string "missing"."""
    out = df.copy()
    for c in CAT_COLS:
        v = out[c]
        if pd.api.types.is_numeric_dtype(v):
            v = v.astype("Int64")
        out[c] = v.astype(object).where(v.notna(), "missing").astype(str)
    return out


def make_splits(
    df: pd.DataFrame,
    seed: int = 42,
    eval_churn_rate: float | None = None,
) -> tuple[pd.Index, pd.Index, pd.Index]:
    """Stratified 60 / 20 / 20 split of ``df.index`` into train, validation and test.

    If ``eval_churn_rate`` is set, churners are downsampled in validation and test only, so that churn is a
    rare class there (as in standard anomaly-detection benchmarks). The train split is never changed.

    The split depends only on the users, not on the row order: rows are put in ``msno`` order first (when the column
    exists). DuckDB returned the same users in a different order on two Kaggle machines, which changed the split.
    """
    order = df.sort_values("msno", kind="stable").index if "msno" in df.columns else df.index
    y = df[F.LABEL].loc[order]
    idx_train, idx_tmp = train_test_split(order, test_size=0.4, stratify=y, random_state=seed)
    idx_val, idx_test = train_test_split(idx_tmp, test_size=0.5, stratify=y.loc[idx_tmp], random_state=seed)
    if eval_churn_rate:
        idx_val = pd.Index(E.downsample_positives(idx_val, y.loc[idx_val], eval_churn_rate, seed))
        idx_test = pd.Index(E.downsample_positives(idx_test, y.loc[idx_test], eval_churn_rate, seed))
    return idx_train, idx_val, idx_test
