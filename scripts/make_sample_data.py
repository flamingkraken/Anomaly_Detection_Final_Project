"""Write a SMALL SYNTHETIC dataset with the same columns as the KKBox v2 files.

For testing the pipeline only -- never use these numbers in the report.

Usage:
  python scripts/make_sample_data.py            # writes to data/sample/
  then run the notebook with KKBOX_RAW_DIR=data/sample
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[1] / "data" / "sample"


def main(out: Path = OUT, n_users: int = 3000, seed: int = 0) -> Path:
    """Write the five synthetic CSVs to ``out`` and return that folder."""
    out = Path(out)
    rng = np.random.default_rng(seed)
    out.mkdir(parents=True, exist_ok=True)
    msno = [f"u{i:06d}" for i in range(n_users)]
    kind = rng.choice(["normal", "bot", "skipper", "superfan"], n_users, p=[0.9, 0.03, 0.04, 0.03])
    churn = (rng.random(n_users) < np.select([kind == "skipper", kind == "superfan"], [0.35, 0.03], 0.08)).astype(int)
    pd.DataFrame({"msno": msno, "is_churn": churn}).to_csv(out / "train_v2.csv", index=False)

    dates = pd.date_range("2017-03-01", "2017-03-31").strftime("%Y%m%d").astype(int)
    rows = []
    for u, k in zip(msno, kind, strict=True):
        p_active = {"normal": 0.5, "bot": 1.0, "skipper": 0.6, "superfan": 0.95}[k]
        for d in dates[rng.random(len(dates)) < p_active]:
            plays = {
                "normal": rng.poisson(25),
                "bot": 400 + rng.integers(-5, 5),
                "skipper": rng.poisson(60),
                "superfan": rng.poisson(120),
            }[k]
            share25 = {"skipper": 0.8, "bot": 0.0}.get(k, 0.15)
            n25 = int(plays * share25)
            n100 = plays - n25 - int(plays * 0.1)
            n50 = n75 = n985 = int(plays * 0.1) // 3
            unq = {"bot": 3}.get(k, max(1, int(plays * rng.uniform(0.5, 0.9))))
            secs = n100 * 230 + n25 * 20 + (n50 + n75 + n985) * 120
            rows.append((u, d, n25, n50, n75, n985, n100, unq, float(secs)))
    logs = pd.DataFrame(
        rows, columns=["msno", "date", "num_25", "num_50", "num_75", "num_985", "num_100", "num_unq", "total_secs"]
    )
    bad = rng.choice(len(logs), 20, replace=False)  # mimic corrupt total_secs
    logs.loc[bad, "total_secs"] = -9.2e15
    logs.to_csv(out / "user_logs_v2.csv", index=False)

    txn = pd.DataFrame(
        {
            "msno": rng.choice(msno, n_users * 2),
            "payment_method_id": rng.choice([38, 39, 40, 41], n_users * 2),
            "payment_plan_days": rng.choice([30, 30, 30, 7, 0, 410], n_users * 2),
            "plan_list_price": 149,
            "actual_amount_paid": rng.choice([149, 149, 149, 0, 99], n_users * 2),
            "is_auto_renew": rng.integers(0, 2, n_users * 2),
            "transaction_date": rng.choice(dates, n_users * 2),
            "membership_expire_date": rng.choice([20170401, 20170430, 20170301], n_users * 2),
            "is_cancel": (rng.random(n_users * 2) < 0.05).astype(int),
        }
    )
    txn.to_csv(out / "transactions_v2.csv", index=False)

    # v1 history (transactions.csv, up to 2017-02-28): monthly payments from a random start, so that the membership
    # current at the end of February usually expires in March, as for the real train_v2 users.
    hist = []
    for u in msno:
        day = pd.Timestamp("2015-01-01") + pd.Timedelta(days=int(rng.integers(0, 700)))
        auto, method = int(rng.random() < 0.8), int(rng.choice([38, 39, 40, 41]))
        while day < pd.Timestamp("2017-03-01"):
            expire = day + pd.Timedelta(days=30)
            hist.append((u, method, 30, 149, 149, auto, int(day.strftime("%Y%m%d")), int(expire.strftime("%Y%m%d")), 0))
            day = expire - pd.Timedelta(days=int(rng.integers(0, 3)))
    pd.DataFrame(hist, columns=list(txn.columns)).to_csv(out / "transactions.csv", index=False)

    pd.DataFrame(
        {
            "msno": msno,
            "city": rng.integers(1, 22, n_users),
            "bd": np.where(
                rng.random(n_users) < 0.1, rng.choice([0, -38, 1051], n_users), rng.integers(15, 60, n_users)
            ),
            "gender": rng.choice(["male", "female", None], n_users),
            "registered_via": rng.choice([3, 4, 7, 9], n_users),
            "registration_init_time": rng.choice(
                pd.date_range("2005-01-01", "2017-02-01").strftime("%Y%m%d").astype(int), n_users
            ),
        }
    ).to_csv(out / "members_v3.csv", index=False)
    print(f"Synthetic sample written to {out}")
    return out


if __name__ == "__main__":
    main()
