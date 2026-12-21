"""Kaggle kernel: aggregate checks for temporal leakage between the v2 files and the March-2017 churn label.

Review item M1 on PR #1. train_v2 labels users whose membership expires in March 2017 (churn = no new valid
subscription within 30 days of expiry), while transactions_v2 / user_logs_v2 run to 2017-03-31. A renewal inside March
is then both a feature and (part of) the label. This kernel measures how much of the feature window lies after each
user's expiry, by churn class, and compares single-feature ROC-AUC of features built with and without a cutoff.
Outputs only aggregates (no user IDs): /kaggle/working/outputs/leakcheck.md
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

TMP = Path("/tmp/kkbox")
RAW = TMP / "raw"
OUT = Path("/kaggle/working/outputs")
WANTED = ["train_v2", "user_logs_v2", "transactions_v2", "transactions", "members_v3"]


def find_input_files() -> dict[str, Path]:
    found: dict[str, Path] = {}
    for p in sorted(Path("/kaggle/input").rglob("*")):
        for w in WANTED:
            if p.is_file() and p.name.split(".")[0] == w and w not in found:
                found[w] = p
    missing = set(WANTED) - set(found)
    if missing:
        sys.exit(f"Missing {missing}: " + "\n".join(str(p) for p in Path("/kaggle/input").rglob("*")))
    return found


def extract(src: Path, dest: Path) -> None:
    if src.suffix == ".csv":
        os.symlink(src, dest / src.name)
    elif src.suffix == ".7z":
        import py7zr

        with py7zr.SevenZipFile(src) as z:
            z.extractall(dest)
    elif src.suffix == ".zip":
        shutil.unpack_archive(src, dest)
    for f in dest.rglob("*.csv"):
        if f.parent != dest:
            f.replace(dest / f.name)


def main() -> None:
    t0 = time.time()
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "py7zr", "duckdb", "tabulate"], check=True)
    import duckdb
    import pandas as pd
    from sklearn.metrics import roc_auc_score

    RAW.mkdir(parents=True, exist_ok=True)
    for name, path in find_input_files().items():
        print("input", name, path, f"{path.stat().st_size / 1e6:.0f} MB", flush=True)
        extract(path, RAW)
    con = duckdb.connect()
    con.execute("SET memory_limit = '12GB'")
    for v, f in {
        "train": "train_v2",
        "logs": "user_logs_v2",
        "txn2": "transactions_v2",
        "txn1": "transactions",
        "members": "members_v3",
    }.items():
        con.execute(f"CREATE VIEW {v} AS SELECT * FROM read_csv_auto('{(RAW / (f + '.csv')).as_posix()}')")
    parts = ["# Leakage check (M1)\n"]

    def add(title: str, sql: str, fmt: str = ".4f") -> pd.DataFrame:
        df = con.execute(sql).df()
        parts.append(f"## {title}\n\n" + df.to_markdown(index=False, floatfmt=fmt) + "\n")
        print(title, "\n", df, flush=True)
        return df

    add(
        "Date ranges",
        """
        SELECT 'transactions_v2' f, COUNT(*) n, MIN(transaction_date) min_date, MAX(transaction_date) max_date,
               SUM((transaction_date >= 20170301)::INT) n_march, MIN(membership_expire_date) min_exp,
               MAX(membership_expire_date) max_exp FROM txn2
        UNION ALL
        SELECT 'transactions (v1)', COUNT(*), MIN(transaction_date), MAX(transaction_date),
               SUM((transaction_date >= 20170301)::INT), MIN(membership_expire_date), MAX(membership_expire_date)
        FROM txn1
        UNION ALL
        SELECT 'user_logs_v2', COUNT(*), MIN(date), MAX(date), SUM((date >= 20170301)::INT), NULL, NULL FROM logs
    """,
        fmt=".0f",
    )
    add(
        "v2 rows dated before March that are also in v1",
        """
        SELECT COUNT(*) n_v2_pre_march,
               (SELECT COUNT(*) FROM (SELECT * FROM txn2 WHERE transaction_date < 20170301
                                      INTERSECT SELECT * FROM txn1)) n_identical_in_v1
        FROM txn2 WHERE transaction_date < 20170301
    """,
        fmt=".0f",
    )

    # all transactions, v1 and v2 de-duplicated; anchor = last expiry known BEFORE March (the membership that the
    # March label is about)
    con.execute("""
        CREATE TABLE alltxn AS SELECT * FROM txn1 SEMI JOIN train USING (msno)
                               UNION SELECT * FROM txn2 SEMI JOIN train USING (msno)""")
    con.execute("""
        CREATE TABLE u AS
        SELECT t.msno, t.is_churn,
               p.anchor, p.n_pre,
               v.n_v2, v.n_v2_march, v.any_exp_april, v.max_exp_v2, v.n_cancel_march,
               a.n_after_anchor, a.renew_after_anchor,
               l.n_log_days, l.n_log_days_after_anchor
        FROM train t
        LEFT JOIN (SELECT msno, MAX(membership_expire_date) anchor, COUNT(*) n_pre FROM alltxn
                   WHERE transaction_date < 20170301 GROUP BY msno) p USING (msno)
        LEFT JOIN (SELECT msno, COUNT(*) n_v2, SUM((transaction_date >= 20170301)::INT) n_v2_march,
                          MAX((membership_expire_date >= 20170401)::INT) any_exp_april,
                          MAX(membership_expire_date) max_exp_v2,
                          SUM((transaction_date >= 20170301 AND is_cancel = 1)::INT) n_cancel_march
                   FROM txn2 GROUP BY msno) v USING (msno)
        LEFT JOIN (SELECT x.msno, COUNT(*) n_after_anchor,
                          MAX((x.is_cancel = 0 AND x.membership_expire_date > p.anchor)::INT) renew_after_anchor
                   FROM alltxn x JOIN (SELECT msno, MAX(membership_expire_date) anchor FROM alltxn
                                       WHERE transaction_date < 20170301 GROUP BY msno) p USING (msno)
                   WHERE x.transaction_date >= 20170301 GROUP BY x.msno) a USING (msno)
        LEFT JOIN (SELECT g.msno, COUNT(DISTINCT g.date) n_log_days,
                          COUNT(DISTINCT CASE WHEN g.date >= p.anchor THEN g.date END) n_log_days_after_anchor
                   FROM logs g LEFT JOIN (SELECT msno, MAX(membership_expire_date) anchor FROM alltxn
                                          WHERE transaction_date < 20170301 GROUP BY msno) p USING (msno)
                   GROUP BY g.msno) l USING (msno)
    """)
    add(
        "By churn class: how much of the v2 window is after the label's anchor",
        """
        SELECT is_churn, COUNT(*) users,
               AVG(COALESCE((n_v2 > 0)::INT, 0)) any_v2_txn,
               AVG(COALESCE((n_v2_march > 0)::INT, 0)) any_txn_in_march,
               AVG(COALESCE(any_exp_april, 0)) any_expiry_after_march,
               AVG((anchor IS NULL)::INT) no_pre_march_txn,
               AVG((anchor BETWEEN 20170301 AND 20170331)::INT) anchor_in_march,
               AVG((anchor < 20170301)::INT) anchor_before_march,
               AVG((anchor > 20170331)::INT) anchor_after_march,
               AVG(COALESCE(renew_after_anchor, 0)) renewal_txn_in_march,
               AVG(COALESCE((n_cancel_march > 0)::INT, 0)) cancel_in_march,
               AVG(COALESCE((n_log_days > 0)::INT, 0)) has_logs,
               AVG(n_log_days_after_anchor / NULLIF(n_log_days, 0)) share_log_days_on_or_after_anchor
        FROM u GROUP BY is_churn ORDER BY is_churn
    """,
    )
    add(
        "Anchor (last pre-March expiry) by day of March, churn rate",
        """
        SELECT CASE WHEN anchor IS NULL THEN 'none' WHEN anchor < 20170301 THEN 'before March'
                    WHEN anchor > 20170331 THEN 'after March'
                    ELSE 'Mar ' || LPAD(CAST(((anchor - 20170301) // 5) * 5 + 1 AS VARCHAR), 2, '0') || '-' END grp,
               COUNT(*) users, AVG(is_churn) churn
        FROM u GROUP BY grp ORDER BY grp
    """,
    )

    # single-feature ROC-AUC: the same payment features built from v2 as is (current) and from pre-March history only
    feats = con.execute("""
        WITH cur AS (
            SELECT msno, COUNT(*) n_transactions, SUM(is_cancel) n_cancels,
                   ARG_MAX(is_auto_renew, (transaction_date, membership_expire_date, is_cancel)) last_auto_renew,
                   ARG_MAX(payment_plan_days, (transaction_date, membership_expire_date, is_cancel)) last_plan_days,
                   MAX(membership_expire_date) max_expire
            FROM txn2 GROUP BY msno),
        pre AS (
            SELECT msno, COUNT(*) n_transactions, SUM(is_cancel) n_cancels,
                   ARG_MAX(is_auto_renew, (transaction_date, membership_expire_date, is_cancel)) last_auto_renew,
                   ARG_MAX(payment_plan_days, (transaction_date, membership_expire_date, is_cancel)) last_plan_days,
                   MAX(membership_expire_date) max_expire
            FROM alltxn WHERE transaction_date < 20170301 GROUP BY msno),
        lg AS (
            SELECT g.msno, COUNT(DISTINCT g.date) days_all,
                   COUNT(DISTINCT CASE WHEN g.date < u.anchor THEN g.date END) days_before_anchor
            FROM logs g JOIN u USING (msno) GROUP BY g.msno)
        SELECT u.is_churn,
               c.n_transactions cur_n_transactions, c.n_cancels cur_n_cancels, c.last_auto_renew cur_last_auto_renew,
               c.last_plan_days cur_last_plan_days, c.max_expire cur_max_expire,
               p.n_transactions pre_n_transactions, p.n_cancels pre_n_cancels, p.last_auto_renew pre_last_auto_renew,
               p.last_plan_days pre_last_plan_days, p.max_expire pre_max_expire,
               lg.days_all logs_days_all, lg.days_before_anchor logs_days_before_anchor
        FROM u LEFT JOIN cur c USING (msno) LEFT JOIN pre p USING (msno) LEFT JOIN lg USING (msno)
    """).df()
    rows = []
    for col in feats.columns.drop("is_churn"):
        x = feats[col].astype(float).fillna(-1)
        auc = roc_auc_score(feats["is_churn"], x)
        rows.append((col, max(auc, 1 - auc), feats[col].isna().mean()))
    t = pd.DataFrame(rows, columns=["feature", "ROC-AUC (max of both directions)", "missing share"])
    parts.append(
        "## Single-feature ROC-AUC: current v2 features vs pre-March history\n\n"
        + t.to_markdown(index=False, floatfmt=".4f")
        + "\n"
    )
    print(t, flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "leakcheck.md").write_text("\n".join(parts))
    print(f"done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
