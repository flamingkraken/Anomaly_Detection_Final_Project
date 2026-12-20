"""Build one-row-per-user feature table from the KKBox v2 files using DuckDB.

DuckDB reads the CSVs directly and aggregates on disk, so the multi-GB
user_logs_v2.csv never has to fit into pandas memory.

Expected raw files (in data/raw/):
    train_v2.csv          msno, is_churn
    user_logs_v2.csv      msno, date, num_25, num_50, num_75, num_985, num_100, num_unq, total_secs
    transactions_v2.csv   msno, payment_method_id, payment_plan_days, plan_list_price,
                          actual_amount_paid, is_auto_renew, transaction_date,
                          membership_expire_date, is_cancel
    members_v3.csv        msno, city, bd, gender, registered_via, registration_init_time
"""

from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd

SECONDS_PER_DAY = 86_400
HEAVY_DAY_SECS = 20 * 3_600  # "near impossible" listening day
VALID_AGE = (10, 90)  # bd = 0 means "not provided"; other values outside this range are invalid
REFERENCE_DATE = "2017-03-31"  # end of the v2 observation window
# Several transactions often share the last date (e.g. a renewal and a cancellation on the same day). Ordering by the
# date alone would pick one of them arbitrarily (DuckDB scans in parallel), so the "last" transaction is defined by a
# full ordering key: latest date, then latest expiry, then a cancellation after a non-cancellation, then the remaining
# columns. Both "last_*" features therefore come from the same row, identically in every run.
LAST_TXN_KEY = (
    "(transaction_date, membership_expire_date, is_cancel, is_auto_renew, payment_plan_days, "
    "payment_method_id, actual_amount_paid, plan_list_price)"
)
FLOAT_DECIMALS = 6  # parallel float sums differ in the last bits between runs; rounding makes the table reproducible

FILES = {
    "train": "train_v2.csv",
    "logs": "user_logs_v2.csv",
    "txn": "transactions_v2.csv",
    "members": "members_v3.csv",
}


def _paths(raw_dir: str | Path) -> dict[str, str]:
    raw_dir = Path(raw_dir)
    paths = {k: raw_dir / v for k, v in FILES.items()}
    missing = [str(p) for p in paths.values() if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing raw files:\n  " + "\n  ".join(missing) + "\nRun `python scripts/download_data.py` first."
        )
    return {k: p.as_posix() for k, p in paths.items()}


def connect(raw_dir: str | Path, memory_limit: str = "4GB") -> duckdb.DuckDBPyConnection:
    """Open DuckDB with one view per raw file."""
    p = _paths(raw_dir)
    con = duckdb.connect()
    con.execute(f"SET memory_limit = '{memory_limit}'")
    for name, path in p.items():
        con.execute(f"CREATE OR REPLACE VIEW {name} AS SELECT * FROM read_csv_auto('{path}', header = true)")
    return con


def data_quality_report(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Row counts and known data-quality problems, for the EDA section."""
    logged = "(SELECT DISTINCT msno FROM logs) l"
    checks = {
        "train: users": "SELECT COUNT(*) FROM train",
        "train: churn rate": "SELECT AVG(is_churn) FROM train",
        "logs: rows": "SELECT COUNT(*) FROM logs",
        "logs: users": "SELECT COUNT(DISTINCT msno) FROM logs",
        "logs: distinct dates": "SELECT COUNT(DISTINCT date) FROM logs",
        "logs: total_secs < 0": "SELECT COUNT(*) FROM logs WHERE total_secs < 0",
        f"logs: total_secs > {SECONDS_PER_DAY}": f"SELECT COUNT(*) FROM logs WHERE total_secs > {SECONDS_PER_DAY}",
        "txn: rows": "SELECT COUNT(*) FROM txn",
        "txn: paid != list price": "SELECT COUNT(*) FROM txn WHERE actual_amount_paid <> plan_list_price",
        "txn: paid = 0": "SELECT COUNT(*) FROM txn WHERE actual_amount_paid = 0",
        "txn: expire < transaction": "SELECT COUNT(*) FROM txn WHERE membership_expire_date < transaction_date",
        "txn: users with >1 transaction on their last date": (
            "SELECT COUNT(*) FROM (SELECT msno FROM (SELECT msno FROM txn QUALIFY transaction_date = "
            "MAX(transaction_date) OVER (PARTITION BY msno)) GROUP BY msno HAVING COUNT(*) > 1)"
        ),
        "members: rows": "SELECT COUNT(*) FROM members",
        "members: bd = 0 (age not provided)": "SELECT COUNT(*) FROM members WHERE bd = 0",
        f"members: bd invalid (non-zero, outside {VALID_AGE})": (
            f"SELECT COUNT(*) FROM members WHERE bd <> 0 AND bd NOT BETWEEN {VALID_AGE[0]} AND {VALID_AGE[1]}"
        ),
        "members: gender missing": "SELECT COUNT(*) FROM members WHERE gender IS NULL",
        "train users without logs": f"SELECT COUNT(*) FROM train t ANTI JOIN {logged} USING (msno)",
        "churn rate: users WITH logs": f"SELECT AVG(is_churn) FROM train t SEMI JOIN {logged} USING (msno)",
        "churn rate: users WITHOUT logs": f"SELECT AVG(is_churn) FROM train t ANTI JOIN {logged} USING (msno)",
        "train users without member row": "SELECT COUNT(*) FROM train t ANTI JOIN members m USING (msno)",
    }
    rows = [(name, con.execute(sql).fetchone()[0]) for name, sql in checks.items()]
    return pd.DataFrame(rows, columns=["check", "value"])


def build_features(
    con: duckdb.DuckDBPyConnection,
    sample_users: int | None = None,
    seed: int = 42,
    require_logs: bool = True,
) -> pd.DataFrame:
    """Return the per-user feature table (one row per msno, label `is_churn`)."""
    # Uniform, order-independent and reproducible sample: rank users by a seeded hash of their ID.
    # (DuckDB's reservoir sample on a parallel CSV scan favours early chunks of the file, and train_v2.csv
    # lists most churners first, which gave a 25% churn rate instead of 9% on the real data.)
    sample_clause = f"ORDER BY hash(msno || '{int(seed)}') LIMIT {int(sample_users)}" if sample_users else ""
    join_logs = "INNER JOIN" if require_logs else "LEFT JOIN"

    sql = f"""
    WITH users AS MATERIALIZED (
        SELECT msno, is_churn FROM train {sample_clause}
    ),
    window_days AS (
        SELECT COUNT(DISTINCT date) AS n_days FROM logs
    ),
    daily AS (
        SELECT
            l.msno, l.date,
            l.num_25, l.num_100, l.num_unq,
            l.num_25 + l.num_50 + l.num_75 + l.num_985 + l.num_100      AS plays,
            (l.total_secs < 0 OR l.total_secs > {SECONDS_PER_DAY})::INT AS bad_secs,
            LEAST(GREATEST(l.total_secs, 0), {SECONDS_PER_DAY})         AS secs
        FROM logs l SEMI JOIN users u USING (msno)
    ),
    logs_f AS (
        SELECT
            msno,
            COUNT(DISTINCT date)                                   AS days_active,
            COUNT(DISTINCT date) / ANY_VALUE(w.n_days)             AS active_ratio,
            AVG(secs)                                              AS mean_daily_secs,
            COALESCE(STDDEV_SAMP(secs), 0)                         AS std_daily_secs,
            MAX(secs)                                              AS max_daily_secs,
            AVG(plays)                                             AS mean_daily_plays,
            MAX(plays)                                             AS max_daily_plays,
            COALESCE(STDDEV_SAMP(plays), 0) / NULLIF(AVG(plays), 0) AS cv_daily_plays,
            SUM(num_25)  / NULLIF(SUM(plays), 0)                   AS skip_ratio,
            SUM(num_100) / NULLIF(SUM(plays), 0)                   AS completion_ratio,
            -- num_unq is unique songs per day, so this is a daily-average variety ratio
            SUM(num_unq) / NULLIF(SUM(plays), 0)                   AS unique_ratio,
            SUM(secs)    / NULLIF(SUM(plays), 0)                   AS secs_per_play,
            SUM((secs > {HEAVY_DAY_SECS})::INT)                    AS n_heavy_days,
            SUM(bad_secs)                                          AS n_bad_secs_days
        FROM daily, window_days w
        GROUP BY msno
    ),
    txn_f AS (
        SELECT
            msno,
            COUNT(*)                                                   AS n_transactions,
            SUM(is_cancel)                                             AS n_cancels,
            AVG(actual_amount_paid / NULLIF(plan_list_price, 0))       AS mean_paid_ratio,
            SUM((actual_amount_paid = 0)::INT)                         AS n_free_txn,
            COUNT(DISTINCT payment_method_id)                          AS n_payment_methods,
            SUM((membership_expire_date < transaction_date)::INT)      AS n_expire_before_txn,
            ARG_MAX(payment_plan_days, {LAST_TXN_KEY})                AS last_plan_days,
            ARG_MAX(is_auto_renew, {LAST_TXN_KEY})                    AS last_auto_renew
        FROM txn SEMI JOIN users USING (msno)
        GROUP BY msno
    ),
    mem_f AS (
        SELECT
            msno,
            city,
            registered_via,
            gender,
            CASE WHEN bd BETWEEN {VALID_AGE[0]} AND {VALID_AGE[1]} THEN bd END AS age,
            (bd IS NULL OR bd = 0)::INT                                        AS age_missing,
            (bd <> 0 AND bd NOT BETWEEN {VALID_AGE[0]} AND {VALID_AGE[1]})::INT AS age_invalid,
            DATE_DIFF('day',
                      STRPTIME(CAST(registration_init_time AS VARCHAR), '%Y%m%d'),
                      DATE '{REFERENCE_DATE}')                                AS tenure_days
        FROM members SEMI JOIN users USING (msno)
    )
    SELECT
        u.msno,
        l.* EXCLUDE (msno),
        t.* EXCLUDE (msno),
        m.* EXCLUDE (msno),
        (t.msno IS NOT NULL)::INT AS has_txn,
        (m.msno IS NOT NULL)::INT AS has_member,
        u.is_churn
    FROM users u
    {join_logs} logs_f l USING (msno)
    LEFT JOIN txn_f t USING (msno)
    LEFT JOIN mem_f m USING (msno)
    ORDER BY u.msno
    """
    df = con.execute(sql).df()
    floats = df.select_dtypes("floating").columns
    df[floats] = df[floats].round(FLOAT_DECIMALS)
    return df


# Column groups used later in the notebook
LISTENING_FEATURES = [
    "days_active",
    "active_ratio",
    "mean_daily_secs",
    "std_daily_secs",
    "max_daily_secs",
    "mean_daily_plays",
    "max_daily_plays",
    "cv_daily_plays",
    "skip_ratio",
    "completion_ratio",
    "unique_ratio",
    "secs_per_play",
    "n_heavy_days",
    "n_bad_secs_days",
]
PAYMENT_FEATURES = [
    "n_transactions",
    "n_cancels",
    "mean_paid_ratio",
    "n_free_txn",
    "n_payment_methods",
    "n_expire_before_txn",
    "last_plan_days",
    "last_auto_renew",
    "has_txn",
]
PROFILE_NUMERIC = ["age", "age_missing", "age_invalid", "tenure_days", "has_member"]
PROFILE_CATEGORICAL = ["city", "registered_via", "gender"]
LABEL = "is_churn"
