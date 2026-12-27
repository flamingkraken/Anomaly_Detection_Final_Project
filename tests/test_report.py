"""The statements of the report and the notebook that carry no number, checked on the committed results of the run."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pandas as pd
import pytest

from src import labelfree as L
from src import robustness

REPORT = Path(__file__).resolve().parents[1] / "report"


def load_script(name: str):
    """A script of the ``report`` folder as a module."""
    spec = importlib.util.spec_from_file_location(name, REPORT / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


un = load_script("update_numbers")

Z, PCA = "Robust z-score (MAD)", "PCA (SPE + T²)"
RANKING = ["LOF", "kNN distance", "GMM", "One-Class SVM", PCA, "DBSCAN", "Deep SVDD", Z, "Autoencoder"]
RANKING += ["Isolation Forest"]


@pytest.fixture(scope="module")
def numbers():
    return json.loads((REPORT / "numbers.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def tab(numbers):
    """Look up a table of the run as a data frame, indexed by its row names if it has any."""

    def get(name: str) -> pd.DataFrame:
        df = pd.DataFrame(numbers["tables"][name])
        return df.set_index("row") if "row" in df else df

    return get


def test_update_keeps_the_earlier_block_and_refuses_errors(tmp_path):
    target = tmp_path / "target.json"
    target.write_text(json.dumps({"earlier": {"run": "x"}, "lof_check": [1]}))
    (tmp_path / "numbers.json").write_text(json.dumps({"scalar": {"run": "y"}}))
    (tmp_path / "executed.ipynb").write_text(json.dumps({"cells": [{"outputs": []}]}))
    new = un.update(tmp_path, target)
    assert (new["earlier"], new["lof_check"], new["scalar"]) == ({"run": "x"}, [1], {"run": "y"})
    (tmp_path / "executed.ipynb").write_text(json.dumps({"cells": [{"outputs": [{"output_type": "error"}]}]}))
    with pytest.raises(ValueError, match="error"):
        un.update(tmp_path, target)


def test_settings_follow_the_rules_of_the_plan(numbers, tab):
    for name in ("mad", "knn", "lof", "if", "svm", "svdd"):
        t = tab(f"search_{name}")
        first = (t["stability"] >= t["stability"].max() - 0.05).idxmax()
        assert t["chosen"].tolist() == [i == first for i in range(len(t))], name
    bic = tab("bic")
    assert bic.loc[bic["BIC"].idxmin(), ["covariance_type", "n_components"]].tolist() == ["full", 30]
    ae, ev = tab("search_ae"), "explained variance (held-out)"
    enough = ae[ae[ev] >= 0.9]
    smallest = enough[enough["bottleneck"] == enough["bottleneck"].min()]
    assert ae[ae["chosen"]].index.tolist() == [smallest[ev].idxmax()]
    chosen = {n: tab(f"search_{n}").query("chosen").iloc[0] for n in ("mad", "lof", "if", "svdd")}
    assert chosen["mad"]["agg"] == "top3"
    assert chosen["lof"]["n_neighbors"] == tab("search_lof")["n_neighbors"].max()  # the edge of the grid, as we say
    assert (chosen["if"]["n_estimators"], chosen["svdd"]["objective"]) == (1000, "one-class")


def test_the_decision(numbers, tab):
    d = tab("decision")
    assert d.index.tolist() == RANKING and numbers["scalar"]["best"] == "LOF"
    ranks = d[["rank: removal", "rank: power", "rank: stability"]]
    assert ranks.loc["LOF"].tolist() == [1, 3, 3]
    for c in ranks:  # LOF stays first when any one test is left out
        assert ranks.drop(columns=c).mean(axis=1).sort_values().index[0] == "LOF"
        assert (ranks.drop(columns=c).mean(axis=1).drop("LOF") > ranks.drop(columns=c).mean(axis=1)["LOF"]).all()
    assert d.loc["kNN distance", "mean rank"] == d.loc["GMM", "mean rank"]


def test_lof_with_larger_neighbourhoods(numbers, tab):
    """The later check reproduces the final run, and its places follow from the same ranking."""
    winners = []
    for r in numbers["lof_check"]:
        gain, power, stable = tab("gain"), tab("power")["power"].copy(), tab("stability")["stability"].copy()
        new = [r[f"gain {c}"] for c in gain]
        if r["k"] == 1600:
            assert gain.loc["LOF"].tolist() == pytest.approx(new)
            assert (power["LOF"], stable["LOF"]) == pytest.approx((r["power"], r["final stability"]))
        gain.loc["LOF"], power["LOF"], stable["LOF"] = new, r["power"], r["final stability"]
        d = L.rank_methods(gain, power, stable, tab("main")["runtime_s"])
        assert d.index.get_loc("LOF") + 1 == r["place"] and d.loc["LOF", "mean rank"] == pytest.approx(r["mean rank"])
        winners.append(d.index[0])
    assert winners == ["LOF", "LOF", "kNN distance"]
    search = [*tab("search_lof")["stability"], *(r["search stability"] for r in numbers["lof_check"][1:])]
    assert L.first_within(search[:-1]) == 7 and L.first_within(search) == 9  # 6,400 would have been chosen


def test_removal_test(tab):
    g = tab("gain")
    assert (g.loc["LOF"] > 0).all()
    assert g["Silhouette"].idxmax() == g["Calinski-Harabasz"].idxmax() == "LOF"
    assert (g["Davies-Bouldin"].idxmax(), g["Dunn"].idxmax()) == ("DBSCAN", "One-Class SVM")
    assert (g.loc[["DBSCAN", "One-Class SVM"], "Calinski-Harabasz"] < 0).all()
    assert ((g > 0).any(axis=1) & (g < 0).any(axis=1)).sum() >= 6  # "most other methods raise some and lower others"


def test_detection_power(numbers, tab):
    power = tab("power")["power"].sort_values(ascending=False)
    assert power.index[:3].tolist() == ["GMM", "Deep SVDD", "LOF"] and power.index[-1] == "Isolation Forest"
    oc = tab("oc")
    assert (oc["1.0"] >= 0.95).sum() == 5
    k = tab("oc_kind").set_index(["kind", "method"])
    assert k.drop(index="data error", level="kind")["0.1"].max() < 0.1  # at 10% only data errors are found
    ae = k.loc[("heavy skipper", "Autoencoder")]
    assert ae["1.0"] < ae["0.5"] / 2
    pay = k.loc["payment irregular", "0.5"]
    assert pay["GMM"] > 0.95 and pay["LOF"] < 0.5
    assert numbers["scalar"]["violations"] == 0


def test_stability_and_agreement(numbers, tab):
    s = tab("stability")["stability"].sort_values(ascending=False)
    assert s.index[:3].tolist() == [Z, PCA, "LOF"] and s.index[-1] == "Deep SVDD"
    j = s["Deep SVDD"]
    assert 0.4 < 1 - 2 * j / (1 + j) < 0.55  # "would replace about half of its list"
    tuned = [tab(f"search_{n}").query("chosen")["stability"].item() for n in ("mad", "knn", "lof", "if", "svm")]
    assert min(tuned) > 0.8 > 2 * tab("search_svdd")["stability"].max()
    assert tab("collapse")["distance / ||c||"].max() < 0.001
    assert tab("votes")["count"].sum() == numbers["scalar"]["test_users"]


def test_kinds_of_unusual_users(tab):
    p, s = tab("profile_fine"), tab("lift_fine")
    kinds = [f"cluster {i}" for i in range(4)]
    assert p.loc["mean_daily_secs", kinds].idxmax() == "cluster 0"
    assert p.loc["mean_daily_secs", "cluster 0"] / 3600 == pytest.approx(6.9, abs=0.1)
    assert (p.loc["days_active", "cluster 1"], p.loc["days_active", "cluster 3"]) == (2, 1)
    assert p.loc["mean_daily_secs", "cluster 1"] / 60 == pytest.approx(15, abs=1)
    assert p.loc["skip_ratio", "cluster 2"] > 0.5 and p.loc["skip_ratio", "cluster 3"] == 1
    assert p.loc["mean_daily_secs", "cluster 3"] < 60
    contract = s.loc[["long last plan (> 30 days)", ">= 3 payment methods", "free transaction", "auto-renew off"]]
    assert (contract[kinds[:3]].min(axis=1) > 2 * contract["not flagged"]).all()
    ks = tab("ks").set_index("k")["silhouette"]
    assert ks.idxmax() == 2 and ks[ks.index >= 4].idxmax() == 4


def test_churn_is_another_question(numbers, tab):
    pr = tab("main")["PR-AUC"].sort_values(ascending=False)
    assert pr.index[:3].tolist() == [PCA, "Isolation Forest", "GMM"]
    assert pr.index.get_loc("LOF") == 7  # eighth of ten
    assert tab("rule")["PR-AUC"].item() > pr.max()
    base = numbers["scalar"]["test_churners"] / numbers["scalar"]["test_users"]
    assert tab("main")["accuracy (top 5%)"].max() < 1 - base
    assert abs(tab("groups").loc["listening", "ROC-AUC"] - 0.5) < 0.02
    assert numbers["earlier"]["PR-AUC"]["PCA (SPE)"] > pr[PCA]
    late = tab("late")
    assert (late["ROC-AUC (without them)"] > late["ROC-AUC (all)"]).all()


def test_unusual_users_leave_more_often_because_of_contracts(tab):
    kinds = tab("churn_kind")
    assert (kinds["95% low"][:4] > kinds.loc["not flagged", "95% high"]).all()
    votes = tab("by_votes")["churn_rate"]
    assert votes.idxmax() == 8 and votes.idxmin() == 0
    sign = tab("churn_sign")["churn rate"]
    ordinary = kinds.loc["not flagged", "churn rate"]
    assert sign["heavy day (> 20 h)"] - ordinary < 0.03
    assert min(sign["long last plan (> 30 days)"], sign["auto-renew off"]) > 0.6


def test_what_went_wrong(tab):
    leaky = tab("leaky")
    gain = leaky["leaky PR-AUC"] - leaky["leak-free PR-AUC"]
    assert (gain > 0).all() and gain.idxmax() == "Isolation Forest"
    share = tab("scaling")["PC1 share of variance"]
    assert share.iloc[0] > 0.7 > 0.4 > share.iloc[1]


def test_trade_offs(tab):
    main, power, stable = tab("main"), tab("power")["power"], tab("stability")["stability"]
    assert main["ROC-AUC"].idxmax() == "Isolation Forest" and main["PR-AUC"].idxmax() == PCA
    assert power.idxmax() == "GMM" and stable.idxmax() == Z and power[Z] < power["LOF"]
    longer_is_better = main.index[main["precision@5%"] > main["precision@1%"]]
    assert {PCA, "LOF"} <= set(longer_is_better) and "Autoencoder" not in longer_is_better
    assert len(longer_is_better) == 5  # "for half of the methods"


def test_robustness_of_the_decision():
    """The statements of "How robust is the decision?", on numbers recomputed from the stored runs."""
    stored = json.loads((REPORT / "robust.json").read_text(encoding="utf-8"))
    r = robustness.build(REPORT.parent / "notebooks" / "robustness")
    assert json.loads(json.dumps(r, default=lambda x: x.item())) == stored
    c = r["choices"]
    for same in ("rate 0.01", "rate 0.02", "rate 0.05", "rate 0.1", "manhattan", "behaviour"):
        assert c[same]["first"] == ["LOF"], same
    assert r["resamples won"] == 10 and all(x["first"] == ["LOF"] for x in r["knn"])
    assert {x["k"]: x["first"] for x in r["lof"]} == {
        **dict.fromkeys((100, 200, 400, 6400), ["kNN distance"]),
        800: ["kNN distance", "LOF k=800"],
        1600: ["LOF"],
        3200: ["LOF k=3200"],
    }
    first = c["mahalanobis"]["mean rank"]
    assert sorted(first, key=first.get)[:4] == ["GMM", "One-Class SVM", PCA, "LOF"]
    for limit, place in ((3, 5), (5, 3), (7, 2), (10, 2)):
        d = c[f"active{limit}"]
        assert d["first"] == [PCA] and d["LOF place"] == place
        assert min(v for m, v in d["mean rank"].items() if m != PCA) > d["mean rank"][PCA] + 1.5  # "clearly"
    assert c["mahalanobis, LOF only"]["first"] == ["kNN distance"] and c["mahalanobis, LOF only"]["LOF place"] == 6
    assert c["manhattan, LOF only"]["first"] == ["LOF"] and r["svdd"]["power place"] == 8
    once, few = ({m: g["0.05"][k] for m, g in r["groups"].items()} for k in ("one active day", "under 5 active days"))
    assert once["LOF"] < once[PCA] and few["LOF"] > few[PCA]  # why the cause of LOF's win is not established
    assert once["Autoencoder"] < once["LOF"] < once["LOF k=3200"]
    low, high = zip(*(g["churn 95%"] for g in r["lof kinds"]), strict=True)
    base = 0.0899  # churn rate of the test users
    assert min(low[:2]) > base and max(low[2:]) < base < min(high[2:])
    skip = [g["skip_ratio"] for g in r["lof kinds"]]
    assert [g["days_active"] for g in r["lof kinds"]] == [11, 3, 3, 1] and skip[2] > 0.5 and skip[3] == 1


def test_whom_pca_flags():
    """The statements about PCA's list among the well-observed users, and about the example."""
    pca = robustness.build(REPORT.parent / "notebooks" / "robustness")["pca"]
    payers, plans, heavy, skippers = groups = pca["kinds"]["groups"]
    flagged = pca["limits"]["5"]
    others = flagged["median, others"]
    assert sum(g["users"] for g in groups) == flagged["users"]
    assert (payers["users"] + plans["users"]) / flagged["users"] == pytest.approx(2 / 3, abs=0.01)
    for g in (payers, plans):  # their listening is ordinary
        assert 0.8 < g["median"]["mean_daily_secs"] / others["mean_daily_secs"] < 1.2
        assert g["median"]["skip_ratio"] == pytest.approx(others["skip_ratio"], abs=0.01)
    assert plans["median"]["last_plan_days"] == 410 and plans["signs"]["auto-renew off"] > 0.95
    assert heavy["median"]["mean_daily_secs"] > 5 * others["mean_daily_secs"] and skippers["median"]["skip_ratio"] > 0.5
    assert skippers["median"]["days_active"] >= 10
    assert plans["churn 95%"][0] > max(g["churn 95%"][1] for g in (payers, heavy, skippers))
    parts = [sorted(g["example"]["contributions"], key=g["example"]["contributions"].get)[::-1] for g in groups]
    assert parts[0][0] == parts[3][0] == "city" and parts[2][0] == "n_heavy_days"
    assert parts[1][:2] == ["last_plan_days", "n_transactions"]
    example = plans["example"]
    assert sum(example["contributions"].values()) == pytest.approx(example["score"], abs=0.05)  # rounded
    assert example["contributions"]["last_plan_days"] > flagged["median score"]
    assert example["values"]["n_transactions"] == 1 and example["values"]["last_auto_renew"] == 0
    profile = ("city", "age", "registered_via", "gender", "tenure_days")
    of_profile = [sum(g["example"]["contributions"][k] for k in profile) / g["example"]["score"] for g in groups]
    assert min(of_profile) == of_profile[1] and of_profile[0] > 0.5  # the shown example has the clearest reasons
    assert payers["users"] == max(g["users"] for g in groups)
    for g in (heavy, skippers):  # they leave more often too, and more of them have no auto-renewal
        assert g["churn 95%"][0] > flagged["churn, others"]
        assert g["signs"]["auto-renew off"] > 2 * flagged["signs, others"]["auto-renew off"]
    share = pca["share of the score, flagged"]
    assert sum(share[k] for k in profile) == pytest.approx(1 / 3, abs=0.01)


def test_no_placeholder_is_left():
    root = REPORT.parent
    for path in ("report/report.typ", "notebooks/anomaly_detection.ipynb"):
        text = (root / path).read_text(encoding="utf-8")
        assert "TODO" not in text and "Written after the run" not in text
