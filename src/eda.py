"""Summary tables for the EDA section (Part 1). Aggregates only: no user IDs ever leave these functions."""

from __future__ import annotations

import pandas as pd

from src import features as F

NUMERIC_FEATURES: list[str] = F.LISTENING_FEATURES + F.PAYMENT_FEATURES + F.PROFILE_NUMERIC


def describe_with_skew(df: pd.DataFrame, cols: list[str] | None = None) -> pd.DataFrame:
    """``describe()`` of the numeric features plus skewness and missing share, one row per feature."""
    cols = cols or NUMERIC_FEATURES
    d = df[cols].astype(float)
    out = d.describe().T
    out["skew"] = d.skew()
    out["missing"] = d.isna().mean()
    return out


def missing_share(df: pd.DataFrame) -> pd.Series:
    """Share of missing values per column, only columns with any missing value, largest first."""
    m = df.drop(columns=["msno"], errors="ignore").isna().mean()
    return m[m > 0].sort_values(ascending=False).rename("missing share")


def top_correlations(df: pd.DataFrame, n: int = 15, cols: list[str] | None = None) -> pd.DataFrame:
    """The ``n`` feature pairs with the largest absolute Spearman correlation (each pair once)."""
    cols = cols or NUMERIC_FEATURES
    corr = df[cols].astype(float).corr(method="spearman")
    pairs = [(a, b, corr.loc[a, b]) for i, a in enumerate(cols) for b in cols[i + 1 :] if pd.notna(corr.loc[a, b])]
    out = pd.DataFrame(pairs, columns=["feature_a", "feature_b", "spearman"])
    return out.reindex(out["spearman"].abs().sort_values(ascending=False).index).head(n).reset_index(drop=True)


def by_label(df: pd.DataFrame, cols: list[str] | None = None) -> pd.DataFrame:
    """Median and mean of each numeric feature for renewers (0) and churners (1)."""
    cols = cols or NUMERIC_FEATURES
    g = df.groupby(F.LABEL)[cols].agg(["median", "mean"]).T.unstack()
    g.columns = [f"{stat} (churn={lab})" for lab, stat in g.columns]
    return g.astype(float)  # the transpose leaves object columns, on which .round() does nothing


def category_shares(df: pd.DataFrame, top: int = 10) -> dict[str, pd.Series]:
    """Top category shares for each categorical profile column (missing counted as its own category)."""
    return {
        c: df[c].astype(object).fillna("missing").value_counts(normalize=True).head(top).rename("share")
        for c in F.PROFILE_CATEGORICAL
    }


def rare_events(df: pd.DataFrame) -> pd.Series:
    """Share of users with each rare event or value, smallest first: the anomalies that single features already show."""
    events = {
        "invalid age": df["age_invalid"] > 0,
        "a day above 24 h logged": df["n_bad_secs_days"] > 0,
        "a day above 20 h": df["n_heavy_days"] > 0,
        "last plan > 30 days": df["last_plan_days"] > 30,
        "3 or more payment methods": df["n_payment_methods"] >= 3,
        "expiry before transaction": df["n_expire_before_txn"] > 0,
        "a free transaction": df["n_free_txn"] > 0,
    }
    return pd.Series({name: flag.mean() for name, flag in events.items()}, name="share of users").sort_values()


def split_summary(df: pd.DataFrame, splits: dict[str, pd.Index]) -> pd.DataFrame:
    """Size and churn rate of each split."""
    return pd.DataFrame(
        {name: {"users": len(idx), "churn rate": df.loc[idx, F.LABEL].mean()} for name, idx in splits.items()}
    ).T
