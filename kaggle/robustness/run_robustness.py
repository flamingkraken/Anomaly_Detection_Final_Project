"""Robustness of the label-free decision: does the chosen detector survive other reasonable choices?

One scenario per run (environment variable ``SCENARIO``):

* ``baseline``  the final setup, plus the whole range of k for LOF and kNN distance (the churn-tuned version of the
  project had searched LOF up to k = 6,400), and both methods with other distances;
* ``behaviour`` the profile inputs (age, city, registration channel, gender, tenure) are left out;
* ``active5``   only users with at least five active days, before the split statistics are learned (any other limit
  works the same way: ``active3``, ``active7``, ``active10``).

``run_pca_list.py`` describes whom PCA flags among those users.

Every candidate gets the raw results of the three label-free tests at several alarm rates, also on random 80%
subsamples of the test users, so that any ranking can be recomputed from the output. Churn is used only at the end, to
describe groups. Outputs are aggregates: outputs/robustness_<scenario>.json, no user IDs.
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
import pandas as pd  # noqa: E402
from sklearn.cluster import KMeans  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.metrics import average_precision_score  # noqa: E402
from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors  # noqa: E402

from src import analysis as A  # noqa: E402
from src import deep  # noqa: E402
from src import detectors as D  # noqa: E402
from src import features as F  # noqa: E402
from src import labelfree as L  # noqa: E402
from src import preprocess as P  # noqa: E402
from src.evaluation import threshold_top_frac  # noqa: E402

SEED = 42
SEEDS = [SEED, 7, 2027]
FRACS = [0.01, 0.02, 0.05, 0.10]
SCENARIO = os.environ.get("SCENARIO", "baseline")
FAST = os.environ.get("ROBUSTNESS_FAST") == "1"  # tiny settings, for the synthetic sample only
N_RESAMPLES = 2 if FAST else 10


class NeighbourSweep(D.Detector):
    """LOF or kNN distance with another metric; ``whiten`` = Euclidean on whitened components (Mahalanobis)."""

    def __init__(self, kind: str, k: int, metric: str = "euclidean", whiten: bool = False) -> None:
        self.kind, self.k, self.metric, self.whiten, self.random_state = kind, k, metric, whiten, SEED

    def fit(self, X: np.ndarray) -> NeighbourSweep:
        Xf = D._subsample(X, 30_000, self.random_state)
        self.pca_ = PCA(0.9, whiten=True, svd_solver="full").fit(X) if self.whiten else None
        Z = self.pca_.transform(Xf) if self.whiten else Xf
        k = min(self.k, len(Z) - 1)
        if self.kind == "LOF":
            self.model_ = LocalOutlierFactor(n_neighbors=k, metric=self.metric, novelty=True, n_jobs=-1).fit(Z)
        else:
            self.model_ = NearestNeighbors(n_neighbors=k, metric=self.metric, n_jobs=-1).fit(Z)
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        Z = self.pca_.transform(X) if self.whiten else X
        if self.kind == "LOF":
            return -self.model_.score_samples(Z)
        return self.model_.kneighbors(Z, return_distance=True)[0].mean(axis=1)


def candidates(numbers: dict) -> dict[str, D.Detector]:
    """The ten final detectors with the settings of the final run, plus the sweeps of the scenario."""
    small = {"n_estimators": 20} if FAST else {"n_estimators": 1000}
    k_gmm = 3 if FAST else 30
    ae, svdd = deep.Autoencoder(bottleneck=8, hidden=(64, 32)), deep.DeepSVDD(nu=0.05, rep_dim=32, epochs=100)
    seeds = SEEDS[:1] if FAST else SEEDS
    out: dict[str, D.Detector] = {
        "Robust z-score (MAD)": D.RobustZScore("top3"),
        "kNN distance": D.KNNDistance(100),
        "LOF": D.LOF(1600),
        "DBSCAN": D.DBSCANDetector(eps=numbers["knee"], min_samples=20, random_state=SEED),
        "Isolation Forest": D.SeedEnsemble(D.IForest(max_samples=256, **small), seeds),
        "GMM": D.SeedEnsemble(D.GMM(k_gmm, "full", max_train=30_000), seeds),
        "One-Class SVM": D.OCSVM(nu=0.05, gamma_scale=0.3),
        "PCA (SPE + T²)": D.PCAReconstruction(0.9, "both", random_state=SEED),
        "Autoencoder": D.SeedEnsemble(ae, seeds),
        "Deep SVDD": D.SeedEnsemble(svdd, seeds),
    }
    if SCENARIO == "baseline":
        out |= {f"LOF k={k}": D.LOF(k) for k in (100, 200, 400, 800, 3200, 6400)}
        out |= {f"kNN distance k={k}": D.KNNDistance(k) for k in (10, 20, 50, 200, 400, 800, 1600, 3200)}
        for kind, k in (("LOF", 1600), ("kNN distance", 100)):
            out[f"{kind} manhattan"] = NeighbourSweep(kind, k, "manhattan")
            out[f"{kind} mahalanobis"] = NeighbourSweep(kind, k, whiten=True)
    return out


def describe(raw: pd.DataFrame, flagged: np.ndarray) -> dict:
    """Aggregates of one group of flagged users: size, medians, readable signs, share with few active days, churn."""
    signs = A.anomaly_signs(raw)
    cols = [*F.LISTENING_FEATURES, "n_transactions", "n_payment_methods", "last_plan_days", "tenure_days"]
    sub, rest = raw[flagged], raw[~flagged]
    return {
        "users": int(flagged.sum()),
        "median": sub[cols].median().to_dict(),
        "median, others": rest[cols].median().to_dict(),
        "signs": signs[flagged].mean().to_dict(),
        "signs, others": signs[~flagged].mean().to_dict(),
        "one active day": float((sub["days_active"] == 1).mean()),
        "under 5 active days": float((sub["days_active"] < 5).mean()),
        "under 5 active days, others": float((rest["days_active"] < 5).mean()),
        "churn": float(sub[F.LABEL].mean()),
        "churn, others": float(rest[F.LABEL].mean()),
    }


def group_flagged(X: np.ndarray, flagged: np.ndarray) -> tuple[pd.DataFrame, np.ndarray]:
    """K-means on the flagged users: silhouette for k = 2 to 8, and the labels at the best k of 4 to 8."""
    ks = A.kmeans_silhouette(X[flagged], range(2, min(9, int(flagged.sum()))), seed=SEED)
    fine = ks[ks["k"] >= min(4, ks["k"].max())]
    k = int(fine.loc[fine["silhouette"].idxmax(), "k"])
    return ks, A.relabel_by_size(KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(X[flagged]).labels_)


def kinds_of(raw: pd.DataFrame, X: np.ndarray, flagged: np.ndarray) -> dict:
    """The groups of flagged users (see ``group_flagged``), described by aggregates."""
    ks, labels = group_flagged(X, flagged)
    pos, k = np.flatnonzero(flagged), int(labels.max()) + 1
    groups = []
    for c in range(k):
        mask = np.zeros(len(raw), bool)
        mask[pos[labels == c]] = True
        groups.append(describe(raw, mask))
    return {"silhouette": ks.set_index("k")["silhouette"].to_dict(), "k": k, "groups": groups}


def prepare() -> pd.DataFrame:
    """The per-user table of the notebook (competition data on Kaggle, or ``KKBOX_RAW_DIR``)."""
    raw = os.environ.get("KKBOX_RAW_DIR")
    if raw is None:
        import run_unsupervised as launcher

        launcher.RAW.mkdir(parents=True, exist_ok=True)
        for path in launcher.find_input_files().values():
            launcher.extract(path, launcher.RAW)
        raw = str(launcher.RAW)
        os.environ["KKBOX_DUCKDB_MEMORY"] = "12GB"
    users = int(os.environ.get("KKBOX_SAMPLE_USERS", 200_000)) or None
    return P.clean_categoricals(F.build_features(F.connect(raw), sample_users=users, seed=SEED, window="pre_expiry"))


def main() -> None:
    t0 = time.time()
    out = Path(os.environ.get("KKBOX_OUT", "/kaggle/working/outputs"))
    out.mkdir(parents=True, exist_ok=True)
    df = prepare()
    splits = P.make_splits(df, seed=SEED)
    if SCENARIO.startswith("active"):
        limit = int(SCENARIO.removeprefix("active"))
        splits = tuple(i[df.loc[i, "days_active"].to_numpy() >= limit] for i in splits)
    idx_train, _, idx_test = splits
    pre = P.build_preprocessor().fit(df.loc[idx_train])
    names = pre.get_feature_names_out()
    keep = P.group_columns(names, ["listening", "payment"]) if SCENARIO == "behaviour" else np.arange(len(names))

    def inputs(d: pd.DataFrame) -> np.ndarray:
        return pre.transform(d)[:, keep]

    X_tr, X_te, raw_te = inputs(df.loc[idx_train]), inputs(df.loc[idx_test]), df.loc[idx_test]
    centres = KMeans(n_clusters=2, n_init=10, random_state=SEED).fit(X_tr).cluster_centers_
    knee_fit = D.DBSCANDetector(n_components=10, random_state=SEED).fit(X_tr)
    knee = round(D.knee(D.k_distance(knee_fit.Z_fit_, 20)), 3)
    planted, n = [], max(20, int(0.005 * len(idx_test)))
    for strength in [0.1, 0.25, 0.5, 0.75, 1.0]:
        for seed in [SEED, 7, 2027, 1, 99]:
            planted.append(inputs(A.inject_anomalies(raw_te, n, seed=seed, strength=strength)[0]))
    planted = np.vstack(planted)
    rng = np.random.default_rng(SEED)
    # "all" = every test user; the others are random 80% subsamples, the same for every method
    samples = {"all": np.arange(len(X_te))} | {
        f"r{i}": np.sort(rng.choice(len(X_te), int(0.8 * len(X_te)), replace=False)) for i in range(N_RESAMPLES)
    }
    halves = [np.array_split(np.random.default_rng([SEED + 1, i]).permutation(len(X_tr)), 2) for i in range(3)]
    result = {
        "scenario": SCENARIO, "train": len(X_tr), "test": len(X_te), "inputs": len(keep), "knee": knee,
        "rows": [], "groups": {}, "overlap": {},
    }  # fmt: skip
    path = out / f"robustness_{SCENARIO}.json"
    baseline: dict[tuple[str, float], dict[str, float]] = {}
    for key, idx in samples.items():  # the random-removal baseline of every sample and alarm rate
        for f in FRACS if key == "all" else [0.05]:
            table = L.removal_test(X_te[idx], {}, centres, [0, f], seed=SEED)
            baseline[key, f] = table[table["removed"] > 0].iloc[0][list(L.INDICES)].to_dict()
    print(f"ready after {time.time() - t0:.0f}s", flush=True)

    scores = {}
    for name, det in candidates(result).items():
        t = time.time()
        det.fit(X_tr)
        s, s_planted = det.score(X_te), det.score(planted)
        pairs = []
        for i, two in enumerate(halves):
            pairs.append(
                [L._reseeded(det, 1000 * i + 100 * h).fit(X_tr[np.sort(j)]).score(X_te) for h, j in enumerate(two)]
            )
        for key, idx in samples.items():
            mask = np.zeros(len(X_te), bool)
            mask[np.random.default_rng(SEED).choice(len(idx), min(8_000, len(idx)), replace=False)] = True
            for f in FRACS if key == "all" else [0.05]:
                stay = threshold_top_frac(s[idx], f) == 0
                q = L.cluster_quality(X_te[idx][stay], centres, mask[: len(idx)][stay], SEED)
                caught = s_planted > np.quantile(s[idx], 1 - f)
                jac = [L.jaccard(threshold_top_frac(a[idx], f), threshold_top_frac(b[idx], f)) for a, b in pairs]
                result["rows"].append(
                    {"method": name, "sample": key, "frac": f, "power": caught.mean(), "stability": np.mean(jac)}
                    | {c: (q[c] - baseline[key, f][c]) * sign for c, sign in L.INDICES.items()}
                )
        scores[name] = s
        result["groups"][name] = {str(f): describe(raw_te, threshold_top_frac(s, f).astype(bool)) for f in (0.01, 0.05)}
        result["groups"][name]["PR-AUC"] = average_precision_score(raw_te[F.LABEL], s)
        print(f"{name}: {time.time() - t:.0f}s, total {time.time() - t0:.0f}s", flush=True)
        path.write_text(json.dumps(result, indent=1, default=lambda x: x.item()) + "\n")

    ten = pd.DataFrame({m: scores[m] for m in list(scores)[:10]})
    consensus = A.consensus_score(ten).to_numpy()
    tops = {**scores, "consensus": consensus}
    for f in (0.01, 0.05):
        sets = {m: threshold_top_frac(s, f).astype(bool) for m, s in tops.items()}
        result["overlap"][str(f)] = {a: {b: L.jaccard(x, y) for b, y in sets.items()} for a, x in sets.items()}
    result["kinds"] = {
        name: kinds_of(raw_te, X_te, threshold_top_frac(tops[m], f).astype(bool))
        for name, m, f in (
            ("LOF", "LOF", 0.05),
            ("kNN distance", "kNN distance", 0.05),
            ("GMM", "GMM", 0.05),
            # In the stored runs (76f74eb) both had the key "consensus", so those files hold only the top 1%.
            ("consensus top 5%", "consensus", 0.05),
            ("consensus", "consensus", 0.01),
        )
    }
    path.write_text(json.dumps(result, indent=1, default=lambda x: x.item()) + "\n")
    print(f"done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
