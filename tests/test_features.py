"""Feature table: shape, ranges and the data-quality rules described in the report."""

from __future__ import annotations

import pandas as pd
import pytest

from src import features as F


def test_missing_files_raise_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="download_data.py"):
        F.connect(tmp_path)


def test_one_row_per_user(features_df: pd.DataFrame):
    assert features_df["msno"].is_unique
    assert len(features_df) > 0


def test_rows_are_in_user_order_with_a_fresh_index(features_df: pd.DataFrame):
    assert features_df["msno"].is_monotonic_increasing
    assert features_df.index.equals(pd.RangeIndex(len(features_df)))


def test_all_feature_groups_present(features_df: pd.DataFrame):
    expected = F.LISTENING_FEATURES + F.PAYMENT_FEATURES + F.PROFILE_NUMERIC + F.PROFILE_CATEGORICAL + [F.LABEL]
    assert not set(expected) - set(features_df.columns)


def test_users_without_logs_are_excluded(con):
    with_logs = con.execute("SELECT COUNT(DISTINCT msno) FROM logs SEMI JOIN train USING (msno)").fetchone()[0]
    assert len(F.build_features(con, window="v2")) == with_logs


def test_users_without_logs_before_their_anchor_are_excluded(con, features_df: pd.DataFrame):
    n = con.execute(
        f"SELECT COUNT(DISTINCT l.msno) FROM logs l SEMI JOIN train USING (msno) "
        f"JOIN ({F.ANCHOR_SQL}) a USING (msno) WHERE l.date < LEAST(a.anchor, 20170401)"
    ).fetchone()[0]
    assert len(features_df) == n


@pytest.mark.parametrize("col", ["skip_ratio", "completion_ratio", "active_ratio"])
def test_ratios_between_0_and_1(features_df: pd.DataFrame, col: str):
    s = features_df[col].dropna()
    assert s.between(0, 1).all()


def test_seconds_are_clipped_to_one_day(features_df: pd.DataFrame):
    assert features_df["max_daily_secs"].between(0, F.SECONDS_PER_DAY).all()


def test_corrupt_seconds_are_counted(con):
    """Every log row with total_secs outside [0, 86400] is counted once in n_bad_secs_days (whole v2 window)."""
    features_df = F.build_features(con, window="v2")
    n_bad = con.execute(
        f"SELECT COUNT(*) FROM logs SEMI JOIN train USING (msno) "
        f"WHERE total_secs < 0 OR total_secs > {F.SECONDS_PER_DAY}"
    ).fetchone()[0]
    assert n_bad >= 20  # the sample has 20 rows with total_secs = -9.2e15, plus bot days above 24 h
    assert features_df["n_bad_secs_days"].sum() == n_bad


def test_age_rules(con, features_df: pd.DataFrame):
    m = (
        con.execute("SELECT msno, bd FROM members")
        .df()
        .merge(features_df[["msno", "age", "age_missing", "age_invalid"]], on="msno")
    )
    zero, bad, ok = m[m.bd == 0], m[(m.bd != 0) & ~m.bd.between(*F.VALID_AGE)], m[m.bd.between(*F.VALID_AGE)]
    assert len(zero) and len(bad) and len(ok)
    assert zero.age.isna().all() and (zero.age_missing == 1).all() and (zero.age_invalid == 0).all()
    assert bad.age.isna().all() and (bad.age_invalid == 1).all()
    assert (ok.age == ok.bd).all() and (ok.age_invalid == 0).all()


def test_label_is_binary(features_df: pd.DataFrame):
    assert set(features_df[F.LABEL].unique()) <= {0, 1}


def test_sampling_is_repeatable(con):
    a = F.build_features(con, sample_users=200, seed=1)["msno"].tolist()
    b = F.build_features(con, sample_users=200, seed=1)["msno"].tolist()
    assert a == b and len(a) <= 200


def test_data_quality_report_has_checks(con):
    dq = F.data_quality_report(con)
    assert list(dq.columns) == ["check", "value"] and len(dq) >= 15


def test_sample_is_unbiased_when_file_is_sorted_by_label(tmp_path, sample_dir):
    """Regression: the real train_v2.csv lists churners first. A reservoir sample on DuckDB's parallel CSV scan
    then over-sampled churners (25% instead of 9%). The sample must keep the overall churn rate."""
    import shutil

    for f in sample_dir.glob("*.csv"):
        shutil.copy(f, tmp_path / f.name)
    n, n_churn = 400_000, 40_000  # large enough for a multi-chunk parallel scan
    train = pd.DataFrame({"msno": [f"s{i:07d}" for i in range(n)], "is_churn": [1] * n_churn + [0] * (n - n_churn)})
    train.to_csv(tmp_path / "train_v2.csv", index=False)  # 10% churn, all churners at the top of the file
    con = F.connect(tmp_path)
    df = F.build_features(con, sample_users=20_000, seed=42, require_logs=False)
    con.close()
    assert len(df) == 20_000
    assert abs(df[F.LABEL].mean() - 0.10) < 0.01


def test_build_features_sample_size_and_rate(sample_dir):
    con = F.connect(sample_dir)
    full = F.build_features(con)
    part = F.build_features(con, sample_users=300, seed=3)
    assert len(part) <= 300 and set(part["msno"]) <= set(full["msno"])
    con.close()


def test_last_transaction_ties_are_resolved_from_one_row(tmp_path, sample_dir):
    """Two transactions on the same last date (renewal + cancellation): both last_* features must come from the same
    row, chosen by the documented key (later expiry first, then the cancellation), whatever the file order."""
    import shutil

    for f in sample_dir.glob("*.csv"):
        shutil.copy(f, tmp_path / f.name)
    user = pd.read_csv(tmp_path / "train_v2.csv")["msno"].iloc[0]
    txn = pd.read_csv(tmp_path / "transactions_v2.csv")
    txn = txn[txn["msno"] != user]
    rows = pd.DataFrame(
        {
            "msno": [user] * 3,
            "payment_method_id": [41, 41, 38],
            "payment_plan_days": [30, 90, 7],
            "plan_list_price": [149, 447, 35],
            "actual_amount_paid": [149, 447, 35],
            "is_auto_renew": [1, 0, 1],
            "transaction_date": [20170320, 20170320, 20170301],
            "membership_expire_date": [20170420, 20170420, 20170308],
            "is_cancel": [0, 1, 0],
        }
    )
    for order in ([0, 1, 2], [1, 0, 2], [2, 1, 0]):
        pd.concat([rows.iloc[order], txn]).to_csv(tmp_path / "transactions_v2.csv", index=False)
        con = F.connect(tmp_path)
        r = F.build_features(con, require_logs=False, window="v2").set_index("msno").loc[user]
        con.close()
        assert (r["last_plan_days"], r["last_auto_renew"]) == (90, 0)  # the cancellation row, never a mix


def test_build_features_is_reproducible(con):
    a, b = F.build_features(con), F.build_features(con)
    pd.testing.assert_frame_equal(a, b)


def test_pre_expiry_window_uses_only_rows_before_the_outcome(tmp_path, sample_dir):
    """Leak-free window: a renewal in March and listening after the anchor must not change any feature."""
    import shutil

    for f in sample_dir.glob("*.csv"):
        shutil.copy(f, tmp_path / f.name)
    con = F.connect(tmp_path)
    before = F.build_features(con).set_index("msno")
    anchors = con.execute(F.ANCHOR_SQL).df().set_index("msno")["anchor"]
    con.close()
    user = before.index[0]
    anchor = int(anchors.loc[user])
    assert 20170301 < anchor <= 20170331
    # add (a) a March renewal and (b) a heavy listening day on the anchor date for that user
    txn = pd.read_csv(tmp_path / "transactions_v2.csv")
    extra = txn.iloc[[0]].assign(msno=user, transaction_date=20170331, membership_expire_date=20170430, is_cancel=0)
    pd.concat([txn, extra]).to_csv(tmp_path / "transactions_v2.csv", index=False)
    logs = pd.read_csv(tmp_path / "user_logs_v2.csv")
    day = logs.iloc[[0]].assign(msno=user, date=anchor, num_100=999, total_secs=80_000.0)
    pd.concat([logs, day]).to_csv(tmp_path / "user_logs_v2.csv", index=False)
    con = F.connect(tmp_path)
    after = F.build_features(con).set_index("msno")
    leaky = F.build_features(con, window="v2").set_index("msno")
    con.close()
    pd.testing.assert_series_equal(before.loc[user], after.loc[user])
    assert leaky.loc[user, "max_daily_plays"] >= 999  # the v2 window does see the post-anchor day


def test_pre_expiry_payment_features_come_from_pre_march_history(con, features_df: pd.DataFrame):
    n = (
        con.execute("SELECT msno, COUNT(*) AS n FROM txn_all WHERE transaction_date < 20170301 GROUP BY msno")
        .df()
        .set_index("msno")["n"]
    )
    got = features_df.set_index("msno")["n_transactions"].dropna()
    assert (got == n.reindex(got.index)).all()


def test_active_ratio_uses_the_observed_window(features_df: pd.DataFrame):
    assert (features_df["observed_days"].between(1, 31)).all()
    assert (features_df["days_active"] <= features_df["observed_days"]).all()
    expected = (features_df["days_active"] / features_df["observed_days"]).round(F.FLOAT_DECIMALS)
    assert (features_df["active_ratio"] - expected).abs().max() < 1e-6


def test_window_argument_is_validated(con):
    with pytest.raises(ValueError, match="window"):
        F.build_features(con, window="march")


def test_pre_expiry_needs_the_transaction_history(tmp_path, sample_dir):
    import shutil

    for f in sample_dir.glob("*.csv"):
        if f.name != "transactions.csv":
            shutil.copy(f, tmp_path / f.name)
    con = F.connect(tmp_path)
    with pytest.raises(FileNotFoundError, match="transactions.csv"):
        F.build_features(con)
    with pytest.raises(FileNotFoundError, match="transactions.csv"):
        F.leakage_report(con)
    assert len(F.build_features(con, window="v2")) > 0
    con.close()


def test_leakage_report_shape(con):
    r = F.leakage_report(con)
    assert list(r.index) == [0, 1]
    shares = r.drop(columns="users")
    assert ((shares >= 0) & (shares <= 1)).all().all()


def test_leakage_report_counts_users_without_rows_as_zero(tmp_path, sample_dir):
    """Users with no logs / no pre-March transaction must count as 0 in the shares, not be skipped."""
    import shutil

    for f in sample_dir.glob("*.csv"):
        shutil.copy(f, tmp_path / f.name)
    train = pd.read_csv(tmp_path / "train_v2.csv")
    extra = pd.DataFrame({"msno": [f"x{i}" for i in range(100)], "is_churn": 0})
    pd.concat([train, extra]).to_csv(tmp_path / "train_v2.csv", index=False)
    con = F.connect(tmp_path)
    r = F.leakage_report(con)
    con.close()
    assert r.loc[0, "has March logs"] < 1
    assert r.loc[0, "anchor in March"] + r.loc[0, "no transaction before March"] <= 1 + 1e-9
    total = r.loc[0, ["no transaction before March", "anchor in March", "anchor before March", "anchor after March"]]
    assert total.sum() == pytest.approx(1.0)
