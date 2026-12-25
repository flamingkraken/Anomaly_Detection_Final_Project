"""Draw the summary graphs of the report from ``numbers.json`` (the outputs of the Kaggle run) into ``figures/``.

No data is needed: every mark is a value of the run, or a sum or difference of such values.
Usage: ``python report/make_graphs.py``.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("agg")
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure

ROOT = Path(__file__).resolve().parents[1]
BLUE, ORANGE = "#257de0", "#f47230"  # the subject and its contrast (a pair that colour-blind readers can separate)
GREY, INK, MUTED, GRID = "#b9bec5", "#191919", "#5f6670", "#e6e8eb"
SHORT = {"Robust z-score (MAD)": "Robust z-score", "PCA (SPE)": "PCA"}
Table = dict[str, Any]


def by_name(table: Table) -> dict[str, dict[str, Any]]:
    """The rows of a table by the value in their first column."""
    return {str(next(iter(r.values()))): r for r in table["rows"]}


def short(method: str) -> str:
    """Method name as printed on a graph."""
    return SHORT.get(method, method)


def style(ax: Axes, title: str, grid: str | None = "x") -> None:
    """Title at the left, no frame, and light grid lines along one axis."""
    ax.set_title(title, loc="left", fontsize=8.6, fontweight="bold", color=INK, pad=7)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, labelsize=7.8, labelcolor=INK)
    ax.set_axisbelow(True)
    if grid:
        ax.grid(axis=grid, color=GRID, lw=0.8)


def bars(ax: Axes, names: list[str], values: list[float], colors: list[str], fmt: Callable[[float], str]) -> None:
    """Horizontal bars, first name on top, with the value written at the end of each bar."""
    ax.barh(names, values, color=colors, height=0.62)
    for i, v in enumerate(values):
        ax.text(v + max(values) * 0.015, i, fmt(v), va="center", fontsize=7.6, color=INK)
    ax.invert_yaxis()
    ax.set_xlim(0, max(values) * 1.16)
    ax.set_xticks([])


def pct(x: float) -> str:
    """A share as a whole percentage."""
    return f"{100 * x:.0f}%"


def leak(n: Table) -> Figure:
    """PR-AUC with and without the March data that contained the outcome."""
    rows = sorted(n["stats"]["Leak-free vs leaky (test)"]["rows"], key=lambda r: r["leaky PR-AUC"])
    fig, ax = plt.subplots(figsize=(6.6, 2.75))
    for i, r in enumerate(rows):
        a, b = r["leak-free PR-AUC"], r["leaky PR-AUC"]
        ax.plot([a, b], [i, i], color=GREY, lw=2, zorder=1)
        ax.scatter(a, i, s=42, color=BLUE, zorder=2, label="without the leak (used in this report)" if i == 0 else None)
        ax.scatter(b, i, s=42, color=ORANGE, zorder=2, label="with the leak" if i == 0 else None)
        ax.text(b + 0.008, i, f"+{b - a:.2f}", va="center", fontsize=7.6, color=MUTED)
    ax.set_yticks(range(len(rows)), [short(r["method"]) for r in rows])
    ax.set_xlim(0.1, 0.55)
    ax.set_xlabel("test PR-AUC", fontsize=7.8, color=MUTED)
    style(ax, "The leak made every method look better than it is")
    ax.legend(fontsize=7.6, frameon=False, loc="lower right")
    return fig


def signal(n: Table) -> Figure:
    """Where the churn signal sits: single features and feature groups."""
    group = {"last_auto_renew": "payment", "n_transactions": "payment", "last_plan_days": "payment"}
    group |= {"n_payment_methods": "payment", "age_missing": "profile", "days_active": "listening"}
    group |= {"max_daily_plays": "listening", "skip_ratio": "listening"}
    label = {
        "last_auto_renew": "auto-renewal",
        "n_transactions": "number of transactions",
        "last_plan_days": "length of last plan",
        "age_missing": "age not given",
        "n_payment_methods": "payment methods",
        "days_active": "active days",
        "max_daily_plays": "most songs in a day",
        "skip_ratio": "skip ratio",
    }
    color = {"payment": ORANGE, "listening": BLUE, "profile": GREY}
    auc = by_name(n["stats"]["Single-feature ROC-AUC (train)"])
    names = sorted(label, key=lambda k: -auc[k]["single-feature ROC-AUC"])
    fig, (left, right) = plt.subplots(1, 2, figsize=(6.9, 2.4), width_ratios=(1.05, 1))
    for i, k in enumerate(names):
        v = auc[k]["single-feature ROC-AUC"]
        left.barh(i, v - 0.5, left=0.5, color=color[group[k]], height=0.62)
        left.text(v + 0.006, i, f"{v:.2f}", va="center", fontsize=7.6, color=INK)
    left.set_yticks(range(len(names)), [label[k] for k in names])
    left.invert_yaxis()
    left.set_xlim(0.5, 0.84)
    left.set_xticks([])
    left.axvline(0.5, color=MUTED, lw=1)
    style(left, "One feature: ROC-AUC (0.5 = chance)", None)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in color.values()]
    left.legend(handles, list(color), fontsize=7.4, frameon=False, loc="lower right")
    table = by_name(n["stats"]["Feature-group ablation (IF defaults, validation)"])
    groups = ["payment", "all features", "profile", "listening + profile", "listening"]
    shade = [ORANGE, INK, GREY, GREY, BLUE]
    bars(right, groups, [table[g]["val PR-AUC"] for g in groups], shade, lambda v: f"{v:.3f}")
    base = n["scalar"]["test_churners"] / n["scalar"]["test_users"]
    right.axvline(base, color=MUTED, lw=1, ls="--")
    style(right, "Feature groups: PR-AUC", None)
    return fig


def lof_result(n: Table) -> Figure:
    """What LOF catches of each injected kind, against the other eight methods."""
    caught = by_name(n["stats"]["Injected: caught"])
    kinds = ["heavy skipper", "bot", "data error", "payment irregular", "super-fan"]
    fig, ax = plt.subplots(figsize=(6.6, 1.95))
    for i, k in enumerate(kinds):
        others = [r[k] for m, r in caught.items() if m != "LOF"]
        ax.scatter(others, [i] * len(others), s=30, color=GREY, label="the other eight methods" if i == 0 else None)
        ax.scatter(caught["LOF"][k], i, s=60, color=BLUE, edgecolor="white", zorder=3, label="LOF" if i == 0 else None)
        ax.text(1.03, i, pct(caught["LOF"][k]), va="center", fontsize=7.8, color=INK)
    ax.set_yticks(range(len(kinds)), kinds)
    ax.invert_yaxis()
    ax.set_xlim(0.08, 1.1)
    ax.set_xticks([0.2, 0.4, 0.6, 0.8, 1.0], ["20%", "40%", "60%", "80%", "100%"])
    style(ax, "Share of synthetic anomalies caught at the top-5% threshold")
    ax.legend(fontsize=7.6, frameon=False, loc="upper center", bbox_to_anchor=(0.45, -0.12), ncols=2)
    return fig


def seeds(n: Table) -> Figure:
    """Range of three single fits per method, in both runs."""
    now = by_name(n["stats"]["Seed stability (validation)"])
    again = by_name(n["repeat"]["Seed stability (validation)"])
    low, high = "('val PR-AUC', 'min')", "('val PR-AUC', 'max')"
    order = sorted(now, key=lambda m: now[m][high] - now[m][low], reverse=True)
    fig, ax = plt.subplots(figsize=(6.6, 2.35))
    for table, color, dy, name in ((now, BLUE, -0.16, "final run"), (again, ORANGE, 0.16, "repeat run")):
        for i, m in enumerate(order):
            ax.plot([table[m][low], table[m][high]], [i + dy] * 2, color=color, lw=5, solid_capstyle="round")
        ax.plot([], [], color=color, lw=5, label=name)
    ax.set_yticks(range(len(order)), [short(m) for m in order])
    ax.invert_yaxis()
    ax.set_xlabel("validation PR-AUC", fontsize=7.8, color=MUTED)
    style(ax, "The same settings, three random seeds: from worst to best fit")
    ax.legend(fontsize=7.6, frameon=False, loc="lower right")
    return fig


def ranking(n: Table) -> Figure:
    """Test PR-AUC with bootstrap intervals, next to the one-line rule and chance."""
    rows = sorted(n["stats"]["Bootstrap 95% intervals (test)"]["rows"], key=lambda r: r["PR-AUC"])
    fig, ax = plt.subplots(figsize=(6.6, 2.85))
    for i, r in enumerate(rows):
        color = BLUE if r["method"] == "PCA (SPE)" else GREY
        ax.plot([r["PR-AUC 2.5%"], r["PR-AUC 97.5%"]], [i, i], color=color, lw=6, solid_capstyle="round", alpha=0.55)
        ax.scatter(r["PR-AUC"], i, s=36, color=BLUE if color == BLUE else MUTED, zorder=3)
        ax.text(r["PR-AUC 97.5%"] + 0.005, i, f"{r['PR-AUC']:.3f}", va="center", fontsize=7.6, color=INK)
    rule = n["stats"]["Reference rule (test)"]["rows"][0]["PR-AUC"]
    base = n["scalar"]["test_churners"] / n["scalar"]["test_users"]
    for x, text, color in ((rule, "one-line rule:\nauto-renewal off", ORANGE), (base, "chance", MUTED)):
        ax.axvline(x, color=color, lw=1.4, ls="--", zorder=0)
        ax.text(x + 0.003, 0.0 if color == ORANGE else 8.0, text, fontsize=7.6, color=INK, va="center")
    ax.set_yticks(range(len(rows)), [short(r["method"]) for r in rows])
    ax.set_xlim(0.08, 0.335)
    ax.set_xlabel("test PR-AUC with 95% bootstrap interval", fontsize=7.8, color=MUTED)
    style(ax, "PCA leads the detectors, yet trails a one-line rule")
    return fig


def spe_sources(n: Table) -> Figure:
    """What the PCA error of flagged users is made of."""
    spe = by_name(n["eda"]["spe"])
    parts = {
        "skipping behaviour": ["completion_ratio", "secs_per_play", "skip_ratio"],
        "plan length, free transactions": ["last_plan_days", "n_free_txn"],
        "city, registration channel": ["city", "registered_via"],
    }
    fig, ax = plt.subplots(figsize=(6.6, 1.65))
    for cols, color, dy, name in (("flagged", BLUE, -0.19, "top 1% by PCA"), ("others", GREY, 0.19, "everyone else")):
        for i, keys in enumerate(parts.values()):
            v = sum(spe[k][f"share of SPE ({cols})"] for k in keys)
            ax.barh(i + dy, v, height=0.34, color=color, label=name if i == 0 else None)
            ax.text(v + 0.008, i + dy, pct(v), va="center", fontsize=7.6, color=INK)
    ax.set_yticks(range(len(parts)), list(parts))
    ax.invert_yaxis()
    ax.set_xticks([])
    ax.set_xlim(0, 0.62)
    style(ax, "Share of the PCA error that comes from …", None)
    ax.legend(fontsize=7.6, frameon=False, loc="center right", bbox_to_anchor=(1, 0.56))
    return fig


def votes(n: Table) -> Figure:
    """Churn rate by the number of methods that flag a user."""
    rows = n["stats"]["Churn rate by number of methods flagging (top 5%)"]["rows"]
    fig, ax = plt.subplots(figsize=(6.6, 2.5))
    rate = [r["churn_rate"] for r in rows]
    error = [[r["churn_rate"] - r["95% low"] for r in rows], [r["95% high"] - r["churn_rate"] for r in rows]]
    ax.bar(range(len(rows)), rate, color=[BLUE] * 9 + [GREY], width=0.62)
    ax.errorbar(range(len(rows)), rate, yerr=error, fmt="none", ecolor=INK, elinewidth=0.9, capsize=2.5)
    for i, r in enumerate(rows):
        ax.text(i, r["95% high"] + 0.015, pct(r["churn_rate"]), ha="center", fontsize=7.8, color=INK)
    ax.set_xticks(range(len(rows)), [f"{r['flagged by']}\n{r['users']:,.0f}" for r in rows])
    ax.text(-0.75, -0.055, "methods\nusers", ha="right", va="top", fontsize=7.4, color=MUTED)
    ax.set_yticks([])
    ax.set_ylim(0, 0.72)
    style(ax, "Churn rate by the number of methods that flag a user (95% intervals)", None)
    return fig


def kinds(n: Table) -> Figure:
    """Churn per kind of anomaly, and the two populations inside the extreme listeners."""
    profile = by_name(n["stats"]["Finer cluster profile"])
    churn, users = profile["churn rate"], profile["users"]
    heavy = by_name(n["stats"]["Sign kinds (flagged)"])["heavy day (> 20 h)"]
    rest = churn["cluster 1"] * users["cluster 1"] - heavy["churn rate"] * heavy["flagged users"]
    rest /= users["cluster 1"] - heavy["flagged users"]
    fig, (left, right) = plt.subplots(1, 2, figsize=(6.6, 1.9), width_ratios=(1.25, 1))
    names = ["contract anomalies", "barely active users", "extreme listeners", "one-day skippers", "not flagged"]
    values = [churn[c] for c in ("cluster 0", "cluster 2", "cluster 1", "cluster 3", "not flagged")]
    bars(left, names, values, [BLUE, BLUE, ORANGE, BLUE, GREY], pct)
    style(left, "Churn rate by kind of anomaly", None)
    bars(right, ["a day above 20 h", "the others"], [heavy["churn rate"], rest], [ORANGE, ORANGE], pct)
    right.margins(y=0.6)
    style(right, "Inside the extreme listeners", None)
    return fig


def yardsticks(n: Table) -> Figure:
    """Churn against synthetic anomalies: two yardsticks, two rankings."""
    pr = {r["row"]: r["PR-AUC"] for r in n["main"]["rows"]}
    injected = {m: r["mean"] for m, r in by_name(n["stats"]["Injected: ROC-AUC"]).items()}
    mark = {"LOF": ORANGE, "Isolation Forest": ORANGE, "Autoencoder": ORANGE, "PCA (SPE)": BLUE}
    fig, ax = plt.subplots(figsize=(6.6, 2.9))
    for m, x in pr.items():
        ax.scatter(x, injected[m], s=58, color=mark.get(m, GREY), zorder=3)
        ax.text(x + 0.0025, injected[m] + 0.0035, short(m), fontsize=7.8, color=INK)
    ax.set_xlim(0.14, 0.29)
    ax.set_ylim(0.893, 1.004)
    ax.set_xlabel("churn: test PR-AUC", fontsize=7.8, color=MUTED)
    ax.set_ylabel("synthetic anomalies: mean ROC-AUC", fontsize=7.8, color=MUTED)
    style(ax, "Good at churn is not the same as good at anomalies", "both")
    return fig


def scaling(n: Table) -> Figure:
    """Test PR-AUC before and after the order of scaling and imputing was fixed."""
    first, now = by_name(n["first"]["Main (test)"]), by_name(n["main"])
    order = sorted(now, key=lambda m: now[m]["PR-AUC"] - first[m]["PR-AUC"])
    diff = [now[m]["PR-AUC"] - first[m]["PR-AUC"] for m in order]
    fig, ax = plt.subplots(figsize=(6.6, 2.35))
    ax.barh([short(m) for m in order], diff, color=[ORANGE if d < 0 else BLUE for d in diff], height=0.62)
    for i, d in enumerate(diff):
        side = -1 if d < 0 else 1
        text = f"{d:+.3f}".replace("-", "−") if abs(d) >= 0.0005 else "0.000"
        ax.text(d + side * 0.0008, i, text, va="center", ha="right" if d < 0 else "left", fontsize=7.6, color=INK)
    ax.axvline(0, color=MUTED, lw=1)
    ax.invert_yaxis()
    ax.set_xlim(-0.056, 0.034)
    ax.set_xticks([])
    style(ax, "Change in test PR-AUC after the scaling mistake was fixed", None)
    return fig


GRAPHS: dict[str, Callable[[Table], Figure]] = {
    "report_leak": leak,
    "report_signal": signal,
    "report_lof": lof_result,
    "report_seeds": seeds,
    "report_ranking": ranking,
    "report_spe": spe_sources,
    "report_votes": votes,
    "report_kinds": kinds,
    "report_yardsticks": yardsticks,
    "report_scaling": scaling,
}


def main(folder: Path = ROOT / "figures") -> None:
    """Write every graph as an SVG file (vector graphics, identical in every build)."""
    numbers = json.loads((ROOT / "report" / "numbers.json").read_text(encoding="utf-8"))
    plt.rcParams.update({"font.family": "DejaVu Sans", "svg.hashsalt": "kkbox", "svg.fonttype": "path"})
    for name, draw in GRAPHS.items():
        fig = draw(numbers)
        fig.tight_layout(pad=0.4, w_pad=1.6)
        fig.savefig(folder / f"{name}.svg", metadata={"Date": None})
        plt.close(fig)


if __name__ == "__main__":
    main()
