"""Tests of the report: the parser of the run outputs, and the statements in its text that carry no number."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

pytest.importorskip("lxml", reason='needs `pip install -e ".[report]"`')

REPORT = Path(__file__).resolve().parents[1] / "report"
spec = importlib.util.spec_from_file_location("extract_numbers", REPORT / "extract_numbers.py")
en = importlib.util.module_from_spec(spec)
spec.loader.exec_module(en)

CHURN = ["PCA (SPE)", "Autoencoder", "Isolation Forest", "GMM", "One-Class SVM"]
CHURN += ["Robust z-score (MAD)", "Deep SVDD", "DBSCAN", "LOF"]


# ---- parser, on small synthetic input ------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "value"), [("12", 12), ("0.250", 0.25), ("1.4e+05", 140000.0), ("nan", None), ("", None), ("mean", "mean")]
)
def test_to_value(text, value):
    assert en.to_value(text) == value


def test_parse_stats_tables_and_free_text():
    table = "| | ||c|| | x |\n|---|---|---|\n| m1 | 0.5 | |\n| m2 | 2 | 0.1 |"
    text = f"Users: 1,234; done\n## A table\n\n{table}\n## Next\nend"
    tables, free = en.parse_stats(text)
    assert tables["A table"]["cols"] == ["row", "norm of c", "x"]
    assert tables["A table"]["by"]["m1"] == {"row": "m1", "norm of c": 0.5, "x": None}
    assert free == "Users: 1,234; done\nend"
    assert en.find(r"Users: ([\d,]+);", free) == [1234.0]
    with pytest.raises(ValueError, match="pattern not found"):
        en.find(r"Rows: (\d+)", free)


def test_html_tables():
    head, body = "<tr><th></th><th>PR</th></tr>", "<tr><th>m</th><td>0.25</td></tr>"
    html = f"<div><table><thead>{head}</thead><tbody>{body}</tbody></table></div>"
    (table,) = en.html_tables({"outputs": [{"data": {"text/html": [html]}}, {"text": "no table"}]})
    assert table["rows"] == [{"row": "m", "PR": 0.25}]


def test_confusion_recovers_counts():
    # 200 users, 20 positives, 10 flagged, 4 of them positive
    table = {"by": {"m": {"precision@5%": 0.4}}}
    assert en.confusion(table, 200, 20) == {"m": {"TP": 4, "FP": 6, "FN": 16, "TN": 174}}
    with pytest.raises(ValueError, match="not an integer"):
        en.confusion({"by": {"m": {"precision@5%": 0.45}}}, 200, 20)


def test_pair_summary_ignores_the_diagonal():
    rows = [{"row": "a", "a": 1.0, "b": 0.2, "c": 0.4}, {"row": "b", "a": 0.2, "b": 1.0, "c": 0.6}]
    rows += [{"row": "c", "a": 0.4, "b": 0.6, "c": 1.0}]
    summary = en.pair_summary({"cols": ["row"], "rows": rows, "by": {r["row"]: r for r in rows}})
    assert summary == {"median": 0.4, "min": 0.2, "max": 0.6}


def test_rounded_halves_follow_python_formatting():
    assert en.rounded_halves({"a": [0.2105, 0.123, 1], "b": {"c": -0.4145}}) == {"0.2105": "0.210", "0.4145": "0.414"}


# ---- statements of the report, on the committed numbers ------------------------------------------------------------


@pytest.fixture(scope="module")
def numbers():
    return json.loads((REPORT / "numbers.json").read_text(encoding="utf-8"))


def by_name(table):
    """The rows of a table by their first column."""
    return {str(next(iter(r.values()))): r for r in table["rows"]}


def column(table, col, names=None):
    """One column of a table as {row name: value}."""
    return {k: r[col] for k, r in by_name(table).items() if names is None or k in names}


def test_ranking_on_churn(numbers):
    pr = column(numbers["main"], "PR-AUC")
    assert sorted(pr, key=pr.get, reverse=True) == CHURN
    roc = column(numbers["main"], "ROC-AUC")
    top6 = sorted(roc, key=roc.get, reverse=True)[:6]
    assert (top6[0], top6[-1]) == ("PCA (SPE)", "Robust z-score (MAD)")
    p1 = column(numbers["main"], "precision@1%")
    assert max(p1, key=p1.get) == "Autoencoder"
    sil = column(numbers["main"], "silhouette (flagged vs normal)")
    assert sorted(sil, key=sil.get, reverse=True)[:2] == ["Isolation Forest", "LOF"]
    boot = by_name(numbers["stats"]["Bootstrap 95% intervals (test)"])
    assert boot["Deep SVDD"]["PR-AUC 97.5%"] < boot["One-Class SVM"]["PR-AUC 2.5%"]
    assert boot["PCA (SPE)"]["PR-AUC 2.5%"] > max(boot[m]["PR-AUC 97.5%"] for m in CHURN[1:])
    trivial = 1 - numbers["scalar"]["test_churners"] / numbers["scalar"]["test_users"]
    assert max(column(numbers["main"], "accuracy (top 5%)").values()) < trivial


def test_rule_and_consensus(numbers):
    rule = numbers["stats"]["Reference rule (test)"]["rows"][0]
    consensus = numbers["stats"]["Consensus (test)"]["rows"][0]
    main = numbers["main"]
    assert rule["PR-AUC"] > max(column(main, "PR-AUC").values())
    assert consensus["precision@1%"] > max(column(main, "precision@1%").values())
    # The rule's users are tied, so its expected precision at any depth is its overall precision. The two best detectors
    # are not clearly better at 1%, the others are worse, and only PCA is better at 5%.
    expected = numbers["scalar"]["rule_precision"]
    boot = by_name(numbers["stats"]["Bootstrap 95% intervals (test)"])
    p1, p5 = column(main, "precision@1%"), column(main, "precision@5%")
    assert {m for m in CHURN if p1[m] > expected} == {"PCA (SPE)", "Autoencoder"}
    assert all(boot[m]["precision@1% 2.5%"] < expected for m in CHURN)
    assert {m for m in CHURN if p5[m] > expected} == {"PCA (SPE)"}
    assert consensus["precision@1%"] > expected


def test_chosen_settings(numbers):
    stats = numbers["stats"]
    best = {k: v["rows"][0] for k, v in stats.items() if k.startswith("search_")}
    for name, table in stats.items():
        if name.startswith("search_"):
            assert table["rows"][0]["val PR-AUC"] == max(r["val PR-AUC"] for r in table["rows"]), name
    assert best["search_mad"]["agg"] == "mean"
    assert best["search_lof"]["n_neighbors"] == 1600
    assert (best["search_db"]["eps"], best["search_db"]["min_samples"]) == (5.46, 10)
    assert (best["search_if"]["n_estimators"], best["search_if"]["max_samples"]) == (100, 256)
    assert (best["search_gmm"]["n_components"], best["search_gmm"]["covariance_type"]) == (4, "diag")
    assert (best["search_svm"]["nu"], best["search_svm"]["gamma_scale"]) == (0.05, 30)
    assert (best["search_pca"]["n_components"], best["search_pca"]["score_type"]) == (0.9, "spe")
    assert (best["search_ae"]["bottleneck"], best["search_ae"]["hidden"]) == (3, "(32,)")
    assert (best["search_svdd"]["rep_dim"], best["search_svdd"]["pretrain_epochs"]) == (32, 20)


def test_scaling_and_pca_statements(numbers):
    constant = {"has_txn", "has_member"}
    flat = {k for k, r in by_name(numbers["eda"]["describe"]).items() if r["25%"] == r["75%"]} - constant
    assert len(flat) == 10 and {"n_cancels", "n_free_txn", "last_plan_days", "last_auto_renew"} <= flat
    pca = {(r["n_components"], r["score_type"]): r["val PR-AUC"] for r in numbers["stats"]["search_pca"]["rows"]}
    assert pca[0.9, "spe"] > pca[0.95, "spe"] > pca[0.99, "spe"]
    assert pca[0.9, "spe"] > pca[0.9, "t2"]
    assert all(pca[v, "t2"] > pca[v, "spe"] for v in (0.95, 0.99))


def test_leak_had_the_largest_effect(numbers):
    leak = numbers["stats"]["Leak-free vs leaky (test)"]["rows"]
    pr = column(numbers["main"], "PR-AUC")
    first = column(numbers["first"]["Main (test)"], "PR-AUC", CHURN)
    spread = max(pr.values()) - min(pr.values())
    scaling = max(abs(pr[m] - first[m]) for m in CHURN)
    assert max(r["leaky PR-AUC"] - r["leak-free PR-AUC"] for r in leak) > spread > scaling
    assert max(first, key=first.get) != max(pr, key=pr.get)


def test_synthetic_anomalies(numbers):
    mean = column(numbers["stats"]["Injected: ROC-AUC"], "mean")
    assert (max(mean, key=mean.get), min(mean, key=mean.get)) == ("LOF", "Isolation Forest")
    skipper = column(numbers["stats"]["Injected: caught"], "heavy skipper")
    escape = ["Robust z-score (MAD)", "Autoencoder", "Isolation Forest", "GMM"]
    assert sorted(skipper, key=skipper.get)[:4] == escape
    assert min(v for m, v in skipper.items() if m not in escape) > 0.8
    assert mean["Deep SVDD"] > mean["PCA (SPE)"]


def test_deep_svdd_interval(numbers):
    rows = by_name(numbers["stats"]["Bootstrap 95% intervals (test)"])
    low, high = "PR-AUC 2.5%", "PR-AUC 97.5%"
    assert rows["Deep SVDD"][high] > rows["Robust z-score (MAD)"][low]  # overlaps the z-score
    assert rows["Deep SVDD"][high] < rows["One-Class SVM"][low]  # but not the One-Class SVM


def test_top_of_the_list_against_the_rule(numbers):
    """The Isolation Forest's interval reaches the precision of "auto-renew off"; six methods lie below it."""
    rows, rule = by_name(numbers["stats"]["Bootstrap 95% intervals (test)"]), numbers["scalar"]["rule_precision"]
    assert rows["Isolation Forest"]["precision@1%"] < rule < rows["Isolation Forest"]["precision@1% 97.5%"]
    others = [m for m in CHURN if m not in ("PCA (SPE)", "Autoencoder", "Isolation Forest")]
    assert len(others) == 6 and max(rows[m]["precision@1% 97.5%"] for m in others) < rule


def test_redundant_inputs(numbers):
    """The missing-age flag and the imputer's indicator differ only for invalid ages; every user has a transaction."""
    seen = by_name(numbers["eda"]["describe"])
    missing = by_name(numbers["eda"]["missing"])["age"]["missing share"]
    assert 0 <= missing - seen["age_missing"]["mean"] < 0.001
    assert seen["has_txn"]["min"] == seen["has_txn"]["max"] == 1


def test_agreement(numbers):
    votes = [r["churn_rate"] for r in numbers["stats"]["Churn rate by number of methods flagging (top 5%)"]["rows"]]
    assert votes[:9] == sorted(votes[:9])
    assert votes[9] < votes[8]  # described only; the runs share test users and seven detectors, so no conclusion
    spearman = by_name(numbers["stats"]["Spearman of test scores"])
    assert spearman["Robust z-score (MAD)"]["GMM"] == numbers["pairs"]["spearman"]["max"]
    average = {m: sum(v for k, v in r.items() if k in CHURN and k != m) for m, r in spearman.items()}
    assert min(average, key=average.get) == "LOF"
    overlap = by_name(numbers["stats"]["Jaccard overlap of top 1%"])["PCA (SPE)"]
    assert max((m for m in CHURN if m != "PCA (SPE)"), key=overlap.get) == "LOF"


def test_robustness_statements(numbers):
    for r in numbers["stats"]["Short-history sensitivity"]["rows"]:
        full = next(v for k, v in r.items() if k.startswith("PR-AUC (all"))
        assert r["PR-AUC (>= 5 active days)"] > full
    main = column(numbers["stats"]["Main (test)"], "PR-AUC", CHURN)
    again = column(numbers["repeat"]["Main (test)"], "PR-AUC", CHURN)
    assert {m for m in CHURN if main[m] != again[m]} == {"Autoencoder", "Deep SVDD"}
    order = sorted(CHURN, key=again.get, reverse=True)
    assert order.index("Deep SVDD") == 5 and [m for m in order if m != "Deep SVDD"] == [
        m for m in CHURN if m != "Deep SVDD"
    ]


def test_kinds_of_anomalies(numbers):
    kinds = by_name(numbers["stats"]["Finer cluster profile"])
    clusters = [f"cluster {i}" for i in range(4)]
    assert [kinds["users"][c] for c in clusters] == sorted((kinds["users"][c] for c in clusters), reverse=True)
    assert max(clusters, key=lambda c: kinds["churn rate"][c]) == "cluster 0"
    assert max(clusters, key=lambda c: kinds["last_plan_days"][c]) == "cluster 0"
    assert max(clusters, key=lambda c: kinds["mean_daily_secs"][c]) == "cluster 1"
    assert max(clusters, key=lambda c: kinds["skip_ratio"][c]) == "cluster 3"
    # The extreme-listener group mixes two populations, in both runs: those with a day above 20 h mostly stay, while the
    # others churn about as much as the contract anomalies.
    share = by_name(numbers["stats"]["Finer clusters: signs"])["heavy day (> 20 h)"]
    heavy = by_name(numbers["stats"]["Sign kinds (flagged)"])["heavy day (> 20 h)"]
    assert round(share["cluster 1"] * kinds["users"]["cluster 1"]) == heavy["flagged users"]
    for run in (numbers["stats"], numbers["repeat"]):
        profile = by_name(run["Finer cluster profile"])
        heavy = by_name(run["Sign kinds (flagged)"])["heavy day (> 20 h)"]
        users, churn = profile["users"], profile["churn rate"]
        churners = churn["cluster 1"] * users["cluster 1"] - heavy["churn rate"] * heavy["flagged users"]
        others = churners / (users["cluster 1"] - heavy["flagged users"])
        assert heavy["churn rate"] < 0.2 and abs(others - churn["cluster 0"]) < 0.06
    silhouette = {r["k"]: r["silhouette"] for r in numbers["stats"]["K-means silhouette on flagged users"]["rows"]}
    assert max(silhouette, key=silhouette.get) == 2 and silhouette[3] > silhouette[4]
    assert max((k for k in silhouette if k >= 4), key=silhouette.get) == 4
    again = by_name(numbers["repeat"]["Finer cluster profile"])["users"]
    assert [again[c] for c in clusters] == sorted((again[c] for c in clusters), reverse=True)


def test_base_rate_example(numbers):
    """With PCA's power and false-alarm rate but a 1% base rate, more than nine of ten alarms would be false."""
    c = numbers["confusion"]["PCA (SPE)"]
    power, false_alarm = c["TP"] / (c["TP"] + c["FN"]), c["FP"] / (c["FP"] + c["TN"])
    assert 0.01 * power / (0.01 * power + 0.99 * false_alarm) == pytest.approx(0.071, abs=0.001)


def test_sources_of_the_pca_error(numbers):
    share = {r["row"]: r for r in numbers["eda"]["spe"]["rows"]}
    skipping = [share[k] for k in ("completion_ratio", "secs_per_play", "skip_ratio")]
    assert sum(r["share of SPE (flagged)"] for r in skipping) > 0.5 and min(r["explained"] for r in skipping) > 0.8
    contract = [share[k] for k in ("last_plan_days", "n_free_txn")]
    assert all(0.2 < r["explained"] < 0.3 for r in contract)


def test_blind_spots_and_two_yardsticks(numbers):
    kinds = ["bot", "heavy skipper", "payment irregular", "data error", "super-fan"]
    weakest = {m: min(r[k] for k in kinds) for m, r in by_name(numbers["stats"]["Injected: caught"]).items()}
    blind = {m for m, v in weakest.items() if v < 2 / 3}
    assert blind == {"Robust z-score (MAD)", "Isolation Forest", "GMM", "Autoencoder"}
    assert max(weakest, key=weakest.get) == "LOF"
    mean = column(numbers["stats"]["Injected: ROC-AUC"], "mean")
    order = sorted(mean, key=mean.get, reverse=True)
    assert [order.index(m) for m in ("LOF", "Autoencoder", "Isolation Forest")] == [0, 7, 8]
    moved = {m: abs(order.index(m) - CHURN.index(m)) for m in CHURN}
    assert set(sorted(moved, key=moved.get)[-3:]) == {"LOF", "Autoencoder", "Isolation Forest"}


def test_good_anomalies(numbers):
    heavy = by_name(numbers["stats"]["Sign kinds (flagged)"])["heavy day (> 20 h)"]["churn rate"]
    churn = by_name(numbers["stats"]["Finer cluster profile"])["churn rate"]
    assert churn["not flagged"] < heavy < min(churn[f"cluster {i}"] for i in range(4))


def test_rule_against_the_best_detector(numbers):
    rule = numbers["stats"]["Reference rule (test)"]["rows"][0]["PR-AUC"]
    pca = by_name(numbers["stats"]["Bootstrap 95% intervals (test)"])["PCA (SPE)"]
    assert pca["PR-AUC"] < rule < pca["PR-AUC 97.5%"]  # ahead, but PCA's interval just reaches it


def test_graphs_show_the_committed_numbers(tmp_path):
    spec = importlib.util.spec_from_file_location("make_graphs", REPORT / "make_graphs.py")
    graphs = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(graphs)
    graphs.main(tmp_path)
    source = (REPORT / "report.typ").read_text(encoding="utf-8")
    for name in graphs.GRAPHS:
        assert f'graph("{name}"' in source
        assert (REPORT.parent / "figures" / f"{name}.svg").exists() and (tmp_path / f"{name}.svg").stat().st_size > 5000
