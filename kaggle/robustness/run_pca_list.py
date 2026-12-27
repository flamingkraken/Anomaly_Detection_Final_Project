"""Whom does PCA flag among the well-observed users, and why? (section 7 of the report)

For every limit on the number of active days, PCA (SPE + T^2, 90% of the variance) is fitted on the training users who
reach it and flags the top 5% of such test users. For the main limit of five days the list is grouped with K-means and
every score is split into the parts of its inputs. One example per group is stored: the flagged user closest to the
centre of the group, a rule that leaves no room for picking a nice case. Of the example only rounded listening and
payment features are kept and no ID; profile features appear only as their (rounded) part of the score.
Output: outputs/pca_list.json.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import run_robustness as R  # noqa: E402  (also puts the repository on the path)

from src import detectors as D  # noqa: E402
from src import features as F  # noqa: E402
from src import labelfree as L  # noqa: E402
from src import preprocess as P  # noqa: E402
from src.evaluation import threshold_top_frac  # noqa: E402

LIMITS = [1, 3, 5, 7, 10]
MAIN = 5
VALUES = [*F.LISTENING_FEATURES, *F.PAYMENT_FEATURES]


def by_source(parts: np.ndarray, sources: list[str]) -> pd.DataFrame:
    """Contributions summed over the inputs that come from one feature (one-hot columns, indicators)."""
    return pd.DataFrame(parts).T.groupby(np.asarray(sources)).sum().T


def main() -> None:
    out = Path(os.environ.get("KKBOX_OUT", "/kaggle/working/outputs"))
    out.mkdir(parents=True, exist_ok=True)
    df = R.prepare()
    train, _, test = P.make_splits(df, seed=R.SEED)
    days = df["days_active"]
    result: dict = {"limits": {}, "overlap": {}}
    lists: dict[int, pd.Series] = {}
    for limit in LIMITS:
        tr, te = train[days.loc[train].to_numpy() >= limit], test[days.loc[test].to_numpy() >= limit]
        pre = P.build_preprocessor().fit(df.loc[tr])
        X, raw = pre.transform(df.loc[te]), df.loc[te]
        det = D.PCAReconstruction(0.9, "both", random_state=R.SEED).fit(pre.transform(df.loc[tr]))
        score = det.score(X)
        flagged = threshold_top_frac(score, 0.05).astype(bool)
        lists[limit] = pd.Series(flagged, index=te)
        spe, t2 = det._parts(X)
        result["limits"][str(limit)] = R.describe(raw, flagged) | {
            "train": len(tr), "test": len(te), "components": det.n_components_, "alarm limit": score[flagged].min(),
            "median score": np.median(score),
            "also by SPE alone": (threshold_top_frac(spe, 0.05).astype(bool) & flagged).sum() / flagged.sum(),
            "also by T2 alone": (threshold_top_frac(t2, 0.05).astype(bool) & flagged).sum() / flagged.sum(),
        }  # fmt: skip
        if limit != MAIN:
            continue
        parts = by_source(det.contributions(X), [P.source_feature(n) for n in pre.get_feature_names_out()])
        assert np.allclose(parts.sum(axis=1), score)
        share = parts.div(parts.sum(axis=1), axis=0)
        kinds = R.kinds_of(raw, X, flagged)
        _, labels = R.group_flagged(X, flagged)
        pos = np.flatnonzero(flagged)
        for c, group in enumerate(kinds["groups"]):
            members = pos[labels == c]
            centre = X[members].mean(axis=0)
            one = members[np.argmin(((X[members] - centre) ** 2).sum(axis=1))]
            group["share of the score"] = share.iloc[members].mean().sort_values(ascending=False).to_dict()
            group["example"] = {
                "score": round(float(score[one]), 2),
                "contributions": parts.iloc[one].sort_values(ascending=False).round(2).to_dict(),
                "values": {k: float(f"{v:.3g}") for k, v in raw.iloc[one][VALUES].astype(float).items()},
            }
        result["kinds"] = kinds
        result["median, all"] = raw[VALUES].astype(float).median().to_dict()
        result["share of the score, flagged"] = share[flagged].mean().sort_values(ascending=False).to_dict()
    for a in LIMITS:  # the same users under two limits: only those who reach both
        for b in LIMITS:
            both = lists[max(a, b)].index
            result["overlap"][f"{a}-{b}"] = L.jaccard(lists[a].loc[both].to_numpy(), lists[b].loc[both].to_numpy())
    (out / "pca_list.json").write_text(json.dumps(result, indent=1, default=lambda x: x.item()) + "\n")
    print("done", flush=True)


if __name__ == "__main__":
    main()
