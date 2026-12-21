"""Build one-row-per-user feature table from the KKBox v2 files using DuckDB.

DuckDB reads the CSVs directly and aggregates on disk, so the multi-GB
user_logs_v2.csv never has to fit into pandas memory.

Expected raw files (in data/raw/):
    train_v2.csv          msno, is_churn
    user_logs_v2.csv      msno, date, num_25, num_50, num_75, num_985, num_100, num_unq, total_secs
    transactions_v2.csv   msno, payment_method_id, payment_plan_days, plan_list_price,
                          actual_amount_paid, is_auto_renew, transaction_date,
                          membership_expire_date, is_cancel
    transactions.csv      same columns, history up to 2017-02-28 (needed for the leak-free window)
    members_v3.csv        msno, city, bd, gender, registered_via, registration_init_time

Feature windows (``build_features(window=...)``)
------------------------------------------------
The label in train_v2 is about the membership that expires in March 2017: a user churns if there is no new valid
subscription within 30 days of that expiry. transactions_v2 and user_logs_v2 run to 2017-03-31, so for most users they
contain the renewal (or its absence) and the listening after the expiry: information about the outcome itself.

* ``"pre_expiry"`` (main, leak-free): payment features from all transactions dated before 2017-03-01 (v1 history plus
  the v2 rows before March), and listening features from the March logs dated before the user's *anchor*, the expiry
  date of the membership that was current at the end of February (``ANCHOR_SQL``). Only users with at least one
  listening day before their anchor are kept.
* ``"v2"`` (the original Parts 1-3 window, kept for comparison only): every v2 row up to 2017-03-31.
"""

from __future__ import annotations

import os
import tempfile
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
OPTIONAL_FILES = {"txn_hist": "transactions.csv"}  # needed only for window="pre_expiry"
WINDOWS = ("pre_expiry", "v2")
CUTOFF = 20170301  # first day of the label month: transactions from this day on may be the outcome itself
TXN_COLS = (
    "msno, payment_method_id, payment_plan_days, plan_list_price, actual_amount_paid, is_auto_renew, "
    "transaction_date, membership_expire_date, is_cancel"
)


def _paths(raw_dir: str | Path) -> dict[str, str]:
    raw_dir = Path(raw_dir)
    paths = {k: raw_dir / v for k, v in FILES.items()}
    missing = [str(p) for p in paths.values() if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing raw files:\n  " + "\n  ".join(missing) + "\nRun `python scripts/download_data.py` first."
        )
    paths.update({k: raw_dir / v for k, v in OPTIONAL_FILES.items() if (raw_dir / v).exists()})
    return {k: p.as_posix() for k, p in paths.items()}


def connect(raw_dir: str | Path, memory_limit: str | None = None) -> duckdb.DuckDBPyConnection:
    """Open DuckDB with one view per raw file, plus the table ``txn_all`` (v1 history and v2 transactions of the
    train users, exact duplicates removed) when the v1 transactions file is present.

    ``memory_limit`` defaults to the ``KKBOX_DUCKDB_MEMORY`` environment variable, else 4GB; DuckDB spills to a
    temporary directory beyond it.
    """
    p = _paths(raw_dir)
    con = duckdb.connect()
    con.execute(f"SET memory_limit = '{memory_limit or os.environ.get('KKBOX_DUCKDB_MEMORY', '4GB')}'")
    con.execute("SET preserve_insertion_order = false")  # lets large joins / unions stream instead of buffering
    con.execute(f"SET temp_directory = '{(Path(tempfile.gettempdir()) / 'kkbox_duckdb').as_posix()}'")
    for name, path in p.items():
        con.execute(f"CREATE OR REPLACE VIEW {name} AS SELECT * FROM read_csv_auto('{path}', header = true)")
    if "txn_hist" in p:
        # materialised once (the v1 file has 21.5 M rows); only train users are ever needed
        con.execute(
            f"CREATE OR REPLACE TABLE txn_all AS "
            f"SELECT {TXN_COLS} FROM txn_hist SEMI JOIN train USING (msno) "
            f"UNION SELECT {TXN_COLS} FROM txn SEMI JOIN train USING (msno)"
        )
    return con


def _has_view(con: duckdb.DuckDBPyConnection, name: str) -> bool:
    """True if a view or table called ``name`` exists."""
    q = (
        "SELECT COUNT(*) FROM (SELECT view_name AS n FROM duckdb_views() "
        "UNION ALL SELECT table_name FROM duckdb_tables())"
    )
    return bool(con.execute(q + " WHERE n = ?", [name]).fetchone()[0])


# Anchor = expiry date of the user's last transaction before March (same ordering key as the last_* features): the
# membership the March label is about. Computed from pre-March rows only, so it is known before the outcome.
ANCHOR_SQL = f"""
    SELECT msno, ARG_MAX(membership_expire_date, {LAST_TXN_KEY}) AS anchor
    FROM txn_all WHERE transaction_date < {CUTOFF} GROUP BY msno
"""


def anchors(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Per train user: the anchor (expiry of the last pre-March transaction, YYYYMMDD) or NA if there is none.

    Used only for sensitivity checks of the leak-free window (for example users whose anchor lies after March, who keep
    all their March logs); it is never a model input and is never displayed per user.
    """
    q = f"SELECT t.msno, a.anchor FROM train t LEFT JOIN ({ANCHOR_SQL}) a USING (msno) ORDER BY t.msno"
    return con.execute(q).df()


def leakage_report(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """By churn class: how much of the v2 window lies after the outcome starts (review item M1).

    Columns are shares of users (or of listening days) per class. A large gap between the classes in a column that
    only exists *after* the anchor (a renewal in March, an expiry after March, logs after the anchor) means the v2
    window encodes the label.
    """
    if not _has_view(con, "txn_all"):
        raise FileNotFoundError("leakage_report needs transactions.csv (the v1 transaction history) in the raw folder")
    sql = f"""
    WITH a AS ({ANCHOR_SQL}),
    v2 AS (
        SELECT msno,
               MAX((transaction_date >= {CUTOFF})::INT)                              AS txn_in_march,
               MAX((transaction_date >= {CUTOFF} AND is_cancel = 0)::INT)           AS payment_in_march,
               MAX((membership_expire_date > 20170331)::INT)                         AS expiry_after_march
        FROM txn GROUP BY msno),
    lg AS (
        SELECT g.msno, COUNT(DISTINCT g.date) AS days,
               COUNT(DISTINCT CASE WHEN a.anchor IS NULL OR g.date >= a.anchor THEN g.date END) AS days_after
        FROM logs g SEMI JOIN train USING (msno) LEFT JOIN a USING (msno) GROUP BY g.msno)
    SELECT t.is_churn,
           COUNT(*)                                                   AS users,
           AVG(COALESCE(v2.txn_in_march, 0))                          AS "any transaction in March",
           AVG(COALESCE(v2.payment_in_march, 0))                      AS "non-cancel transaction in March",
           AVG(COALESCE(v2.expiry_after_march, 0))                    AS "membership expiring after March",
           AVG((a.anchor IS NULL)::INT)                               AS "no transaction before March",
           AVG(COALESCE((a.anchor BETWEEN {CUTOFF} AND 20170331)::INT, 0)) AS "anchor in March",
           AVG(COALESCE((a.anchor < {CUTOFF})::INT, 0))               AS "anchor before March",
           AVG(COALESCE((a.anchor > 20170331)::INT, 0))               AS "anchor after March",
           AVG(COALESCE((lg.days > 0)::INT, 0))                       AS "has March logs",
           SUM(lg.days_after) / NULLIF(SUM(lg.days), 0)              AS "share of log days on/after anchor"
    FROM train t LEFT JOIN v2 USING (msno) LEFT JOIN a USING (msno) LEFT JOIN lg USING (msno)
    GROUP BY t.is_churn ORDER BY t.is_churn
    """
    return con.execute(sql).df().set_index("is_churn")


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
    if _has_view(con, "txn_all"):
        anchored = (
            f"(SELECT DISTINCT l.msno FROM logs l JOIN ({ANCHOR_SQL}) a USING (msno) "
            f"WHERE l.date < LEAST(a.anchor, 20170401)) la"
        )
        checks.update(
            {
                "txn history (v1): rows": "SELECT COUNT(*) FROM txn_hist",
                "txn history (v1): last date": "SELECT MAX(transaction_date) FROM txn_hist",
                "txn (v2): rows dated before March": f"SELECT COUNT(*) FROM txn WHERE transaction_date < {CUTOFF}",
                "txn (v2): pre-March rows whose (user, date, expiry) is also in v1": (
                    f"SELECT COUNT(*) FROM txn v SEMI JOIN txn_hist h USING (msno, transaction_date, "
                    f"membership_expire_date) WHERE v.transaction_date < {CUTOFF}"
                ),
                "txn history of train users: rows after removing exact duplicates (v1 + v2 before March)": (
                    f"SELECT COUNT(*) FROM txn_all WHERE transaction_date < {CUTOFF}"
                ),
                "train users with logs before their anchor": (
                    f"SELECT COUNT(*) FROM train t SEMI JOIN {anchored} USING (msno)"
                ),
                "churn rate: users with logs before their anchor": (
                    f"SELECT AVG(is_churn) FROM train t SEMI JOIN {anchored} USING (msno)"
                ),
            }
        )
    rows = [(name, con.execute(sql).fetchone()[0]) for name, sql in checks.items()]
    return pd.DataFrame(rows, columns=["check", "value"])


def build_features(
    con: duckdb.DuckDBPyConnection,
    sample_users: int | None = None,
    seed: int = 42,
    require_logs: bool = True,
    window: str = "pre_expiry",
) -> pd.DataFrame:
    """Return the per-user feature table (one row per msno, label `is_churn`).

    ``window`` selects which rows the features may use (see the module docstring): ``"pre_expiry"`` (leak-free, needs
    transactions.csv) or ``"v2"`` (the whole v2 window, which contains the outcome; for comparison only).
    """
    if window not in WINDOWS:
        raise ValueError(f"window must be one of {WINDOWS}, got {window!r}")
    if window == "pre_expiry":
        if not _has_view(con, "txn_all"):
            raise FileNotFoundError("window='pre_expiry' needs transactions.csv (v1 transaction history)")
        # per user: listening days strictly before the anchor (capped at April 1); transactions strictly before March
        cutoff_cte = f"""cutoff AS (
        SELECT u.msno,
               LEAST(COALESCE(a.anchor, {CUTOFF}), 20170401)                         AS log_end
        FROM users u LEFT JOIN ({ANCHOR_SQL}) a USING (msno)
    ),"""
        txn_src = f"(SELECT * FROM txn_all WHERE transaction_date < {CUTOFF})"
        log_filter = "JOIN cutoff c USING (msno) WHERE l.date < c.log_end"
        observed = "DATE_DIFF('day', DATE '2017-03-01', STRPTIME(CAST(ANY_VALUE(log_end) AS VARCHAR), '%Y%m%d')::DATE)"
        daily_extra = ", c.log_end"
    else:
        cutoff_cte = ""
        txn_src = "txn"
        log_filter = ""
        observed = "ANY_VALUE(w.n_days)"
        daily_extra = ""
    # Uniform, order-independent and reproducible sample: rank users by a seeded hash of their ID.
    # (DuckDB's reservoir sample on a parallel CSV scan favours early chunks of the file, and train_v2.csv
    # lists most churners first, which gave a 25% churn rate instead of 9% on the real data.)
    sample_clause = f"ORDER BY hash(msno || '{int(seed)}') LIMIT {int(sample_users)}" if sample_users else ""
    join_logs = "INNER JOIN" if require_logs else "LEFT JOIN"

    sql = f"""
    WITH users AS MATERIALIZED (
        SELECT msno, is_churn FROM train {sample_clause}
    ),
    {cutoff_cte}
    window_days AS (
        SELECT COUNT(DISTINCT date) AS n_days FROM logs
    ),
    daily AS (
        SELECT
            l.msno, l.date{daily_extra},
            l.num_25, l.num_100, l.num_unq,
            l.num_25 + l.num_50 + l.num_75 + l.num_985 + l.num_100      AS plays,
            (l.total_secs < 0 OR l.total_secs > {SECONDS_PER_DAY})::INT AS bad_secs,
            LEAST(GREATEST(l.total_secs, 0), {SECONDS_PER_DAY})         AS secs
        FROM logs l SEMI JOIN users u USING (msno) {log_filter}
    ),
    logs_f AS (
        SELECT
            msno,
            COUNT(DISTINCT date)                                   AS days_active,
            COUNT(DISTINCT date) / {observed}                      AS active_ratio,
            {observed}                                             AS observed_days,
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
        FROM {txn_src} SEMI JOIN users USING (msno)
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
    # Sort in pandas as well: the row order of the DuckDB result differed between two Kaggle machines.
    df = df.sort_values("msno", kind="stable").reset_index(drop=True)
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
