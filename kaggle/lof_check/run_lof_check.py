"""Robustness check after the final run: would a larger neighbourhood have changed the verdict on LOF?

The stability rule chose k = 1,600, the largest value of the grid. This script repeats, for k = 1,600, 3,200 and 6,400,
the stability search and the three label-free tests with the seeds of the notebook. k = 1,600 must reproduce the final
run. The chosen setting is NOT changed by this check: it only tells how much the edge of the grid matters. No label is
used.

Run on Kaggle with the competition data attached (see ``kaggle/unsupervised``). Output: outputs/lof_check.json.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "kaggle" / "unsupervised")]

import numpy as np  # noqa: E402
from sklearn.cluster import KMeans  # noqa: E402

from src import analysis as A  # noqa: E402
from src import detectors as D  # noqa: E402
from src import features as F  # noqa: E402
from src import labelfree as L  # noqa: E402
from src import preprocess as P  # noqa: E402

SEED, FRAC = 42, 0.05
KS = [int(k) for k in os.environ.get("LOF_KS", "1600,3200,6400").split(",")]


def main() -> None:
    raw = os.environ.get("KKBOX_RAW_DIR")
    out = Path(os.environ.get("KKBOX_OUT", "/kaggle/working/outputs"))
    out.mkdir(parents=True, exist_ok=True)
    if raw is None:
        import run_unsupervised as launcher

        launcher.RAW.mkdir(parents=True, exist_ok=True)
        for path in launcher.find_input_files().values():
            launcher.extract(path, launcher.RAW)
        raw = str(launcher.RAW)
        os.environ["KKBOX_DUCKDB_MEMORY"] = "12GB"
    users = int(os.environ.get("KKBOX_SAMPLE_USERS", 200_000)) or None
    df = P.clean_categoricals(F.build_features(F.connect(raw), sample_users=users, seed=SEED, window="pre_expiry"))
    idx_train, idx_val, idx_test = P.make_splits(df, seed=SEED)
    pre = P.build_preprocessor()
    X_tr = pre.fit_transform(df.loc[idx_train])
    X_va, X_te = pre.transform(df.loc[idx_val]), pre.transform(df.loc[idx_test])
    X_ref = X_va[np.sort(np.random.default_rng(SEED).choice(len(X_va), min(10_000, len(X_va)), replace=False))]
    centres = KMeans(n_clusters=2, n_init=10, random_state=SEED).fit(X_tr).cluster_centers_
    planted = []
    for strength in [0.1, 0.25, 0.5, 0.75, 1.0]:
        for seed in [SEED, 7, 2027, 1, 99]:
            n = max(20, int(0.005 * len(idx_test)))
            planted.append(pre.transform(A.inject_anomalies(df.loc[idx_test], n, seed=seed, strength=strength)[0]))
    rows = []
    for k in KS:
        t0 = time.time()
        lof = D.LOF(n_neighbors=k).fit(X_tr)
        s = lof.score(X_te)
        gain = L.improvement_over_random(L.removal_test(X_te, {"LOF": s}, centres, [0, FRAC], seed=SEED), FRAC)
        limit = np.quantile(s, 1 - FRAC)
        row = {
            "k": k,
            "search stability": L.split_half_stability(D.LOF(n_neighbors=k), X_tr, X_ref, FRAC)["stability"],
            "final stability": L.split_half_stability(lof, X_tr, X_te, FRAC, seed=SEED + 1)["stability"],
            "power": float(np.mean([(lof.score(x) > limit).mean() for x in planted])),
            **{f"gain {c}": float(v) for c, v in gain.loc["LOF"].items()},
        }
        flagged = s > limit
        rows.append(row)
        if k == KS[0]:
            first = flagged
        row["overlap with k = 1600"] = L.jaccard(first, flagged)
        row["seconds"] = time.time() - t0
        print(row, flush=True)
        (out / "lof_check.json").write_text(json.dumps(rows, indent=1) + "\n")


if __name__ == "__main__":
    main()
