"""Draw the summary graphs of the report from the results of the Kaggle runs into ``figures/``.

No data is needed: every mark is a value in ``numbers.json`` (final run) or ``robust.json`` (robustness runs).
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
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

ROOT = Path(__file__).resolve().parents[1]
BLUE, ORANGE = "#257de0", "#f47230"  # the subject and its contrast (a pair that colour-blind readers can separate)
GREY, INK, MUTED, GRID = "#b9bec5", "#191919", "#5f6670", "#e6e8eb"
SHORT = {"Robust z-score (MAD)": "Robust z-score", "PCA (SPE + T²)": "PCA"}
KINDS = ["Heavy listeners", "Barely active", "Skippers", "One-day visitors"]
Numbers = dict[str, Any]


def rows(n: Numbers, table: str) -> dict[str, dict[str, Any]]:
    """The rows of a table by their name."""
    return {str(r["row"]): r for r in n["tables"][table]}


def short(method: str) -> str:
    """Method name as printed on a graph."""
    return SHORT.get(method, method)


def pct(x: float) -> str:
    """A share as a whole percentage."""
    return f"{100 * x:.0f}%"


def style(ax: Axes, title: str, grid: str | None = "x") -> None:
    """Title at the left, no frame, and light grid lines along one axis."""
    ax.set_title(title, loc="left", fontsize=8.6, fontweight="bold", color=INK, pad=7)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, labelsize=7.6, labelcolor=INK)
    ax.set_axisbelow(True)
    if grid:
        ax.grid(axis=grid, color=GRID, lw=0.8)


def label(ax: Axes, x: str = "", y: str = "") -> None:
    """Axis titles in muted small type."""
    ax.set_xlabel(x, fontsize=7.6, color=MUTED)
    ax.set_ylabel(y, fontsize=7.6, color=MUTED)


def settings(n: Numbers) -> Figure:
    """Stability of every setting of the six methods tuned by the stability rule."""
    panels = [
        ("search_mad", "Robust z-score: combine by", lambda r: r["agg"].replace("top3", "top 3")),
        ("search_knn", "kNN distance: k", lambda r: str(r["n_neighbors"])),
        ("search_lof", "LOF: k", lambda r: str(r["n_neighbors"])),
        ("search_if", "Isolation Forest: trees / users", lambda r: f"{r['n_estimators']}\n{r['max_samples']}"),
        ("search_svm", "One-Class SVM: γ (× default)", lambda r: f"{r['gamma_scale']:g}"),
        ("search_svdd", "Deep SVDD: objective / size", lambda r: f"{r['objective'].split('-')[0]}\n{r['rep_dim']}"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(7, 3.7), sharey=True)
    for ax, (table, title, name) in zip(axes.flat, panels, strict=True):
        t = n["tables"][table]
        v = [r["stability"] for r in t]
        ax.bar(range(len(t)), v, color=[ORANGE if r["chosen"] else GREY for r in t], width=0.7)
        ax.axhline(max(v) - 0.05, color=MUTED, lw=0.9, ls=":")
        i = next(i for i, r in enumerate(t) if r["chosen"])
        ax.text(i, v[i] + 0.02, f"{v[i]:.2f}", ha="center", fontsize=7.4, color=INK)
        ax.set_xticks(range(len(t)), [name(r) for r in t])
        ax.set_ylim(0, 1.08)
        style(ax, title, "y")
        ax.tick_params(axis="x", labelsize=6.8)
    for ax in axes[:, 0]:
        label(ax, y="stability")
    return fig


def removal(n: Numbers) -> Figure:
    """Four clustering indices while the top users of each method are removed."""
    colors = {"LOF": BLUE, "Random removal": INK}
    fig, axes = plt.subplots(1, 4, figsize=(7.1, 2.35))
    titles = {"Silhouette": "↑", "Davies-Bouldin": "↓", "Calinski-Harabasz": "↑", "Dunn": "↑"}
    methods = list(dict.fromkeys(r["method"] for r in n["tables"]["removal"]))
    for ax, (index, arrow) in zip(axes, titles.items(), strict=True):
        scale = 1000 if index == "Calinski-Harabasz" else 1
        for m in sorted(methods, key=lambda m: m in colors):
            t = [r for r in n["tables"]["removal"] if r["method"] == m]
            ax.plot(
                [100 * r["removed"] for r in t],
                [r[index] / scale for r in t],
                color=colors.get(m, GREY),
                lw=2.2 if m == "LOF" else 1.1,
                ls="--" if m == "Random removal" else "-",
                label={"LOF": "LOF", "Random removal": "random users"}.get(m),
            )
        ax.set_xticks([0, 5, 10])
        style(ax, f"{index} {arrow}", "y")
        ax.title.set_fontsize(7.8)
        label(ax, "users removed (%)", "in thousands" if scale > 1 else "")
    axes[0].plot([], [], color=GREY, label="the other nine methods")
    handles = axes[0].get_legend_handles_labels()
    fig.legend(*handles, loc="lower center", ncols=3, fontsize=7.6, frameon=False, bbox_to_anchor=(0.5, -0.08))
    return fig


def oc_curves(n: Numbers) -> Figure:
    """Operating-characteristic curves: share of planted anomalies missed against their strength."""
    colors = {"LOF": BLUE, "GMM": ORANGE, "Isolation Forest": INK}
    levels = ["0.1", "0.25", "0.5", "0.75", "1.0"]
    x = [0, *(100 * float(v) for v in levels)]
    kinds = ["bot", "heavy skipper", "payment irregular", "data error", "super-fan"]
    fig, axes = plt.subplots(2, 3, figsize=(7, 3.9), sharex=True, sharey=True)
    overall = n["tables"]["oc"]
    panels = [("all kinds", overall)]
    panels += [(k, [r | {"row": r["method"]} for r in n["tables"]["oc_kind"] if r["kind"] == k]) for k in kinds]
    for ax, (title, table) in zip(axes.flat, panels, strict=True):
        for r in sorted(table, key=lambda r: r["row"] in colors):
            c = colors.get(r["row"])
            y = [0.95, *(1 - r[v] for v in levels)]
            ax.plot(
                x, y, color=c or GREY, lw=2 if c else 1, marker="o", ms=3 if c else 0, label=r["row"] if c else None
            )
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_yticks([0, 0.5, 1], ["0%", "50%", "100%"])
        style(ax, title, "y")
    for ax in axes[1]:
        label(ax, "strength of the anomaly (%)")
    for ax in axes[:, 0]:
        label(ax, y="missed (β)")
    axes[0, 0].plot([], [], color=GREY, label="the other seven methods")
    handles = axes[0, 0].get_legend_handles_labels()
    fig.legend(*handles, loc="lower center", ncols=4, fontsize=7.6, frameon=False, bbox_to_anchor=(0.5, -0.05))
    return fig


def decision(n: Numbers) -> Figure:
    """Rank of every method on the three label-free tests, sorted by the mean rank."""
    t = n["tables"]["decision"]
    cols = ["rank: removal", "rank: power", "rank: stability", "mean rank"]
    names = [
        "Removal\n(clusters get cleaner)",
        "Power\n(planted anomalies)",
        "Stability\n(other training data)",
        "Mean rank",
    ]
    fig, ax = plt.subplots(figsize=(6.4, 3.1))
    for i, r in enumerate(t):
        for j, c in enumerate(cols):
            share = (10 - r[c]) / 9
            rgb = tuple(1 - (1 - v) * share * 0.92 for v in matplotlib.colors.to_rgb("#1f4e79"))
            ax.add_patch(plt.Rectangle((j + (0.12 if j == 3 else 0), i), 0.97, 0.92, color=rgb, lw=0))
            text = f"{r[c]:.1f}" if j == 3 else f"{r[c]:.0f}"
            ink = "white" if share > 0.6 else INK
            ax.text(j + 0.48 + (0.12 if j == 3 else 0), i + 0.47, text, ha="center", va="center", fontsize=8, color=ink)
    ax.set_xlim(0, 4.15)
    ax.set_ylim(len(t), -0.05)
    ax.set_xticks([0.48, 1.48, 2.48, 3.6], names)
    ax.xaxis.tick_top()
    ax.set_yticks([i + 0.46 for i in range(len(t))], [short(r["row"]) for r in t])
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, labelsize=7.8, labelcolor=INK)
    ax.get_yticklabels()[0].set_fontweight("bold")
    return fig


def stability(n: Numbers) -> Figure:
    """Overlap of the flagged users when a method is trained on two different halves."""
    t = sorted(n["tables"]["stability"], key=lambda r: r["stability"])
    fig, ax = plt.subplots(figsize=(3.4, 2.7))
    ax.barh(
        [short(r["row"]) for r in t],
        [r["stability"] for r in t],
        height=0.62,
        color=[BLUE if r["row"] == "LOF" else GREY for r in t],
    )
    for i, r in enumerate(t):
        ax.text(r["stability"] + 0.015, i, f"{r['stability']:.2f}", va="center", fontsize=7.4, color=INK)
    ax.axvline(0.05 / 1.95, color=MUTED, ls="--", lw=1)
    ax.set_xlim(0, 1.12)
    ax.set_xticks([])
    style(ax, "Would other data flag the same users?", None)
    return fig


def agreement(n: Numbers) -> Figure:
    """How many methods flag a test user (those flagged by at least one)."""
    t = [r for r in n["tables"]["votes"]]
    count = [r["count"] for r in t][1:]
    fig, ax = plt.subplots(figsize=(3.4, 2.7))
    ax.bar(range(1, 11), count, color=GREY, width=0.66)
    for i, c in enumerate(count, 1):
        ax.text(i, c + 40, f"{c:,}", ha="center", fontsize=7, color=INK)
    ax.set_xticks(range(1, 11))
    ax.set_yticks([])
    label(ax, "number of methods that flag the user")
    style(ax, "Test users by number of votes", None)
    return fig


def churn_groups(n: Numbers) -> Figure:
    """Churn rate by number of votes, by kind of anomaly, and by selected signs."""
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.55), width_ratios=(1.25, 1, 1))
    votes = n["tables"]["by_votes"]
    axes[0].bar(range(11), [r["churn_rate"] for r in votes], color=GREY, width=0.68)
    low = [r["churn_rate"] - r["95% low"] for r in votes]
    high = [r["95% high"] - r["churn_rate"] for r in votes]
    axes[0].errorbar(
        range(11), [r["churn_rate"] for r in votes], yerr=[low, high], fmt="none", ecolor=INK, elinewidth=0.8, capsize=2
    )
    axes[0].set_xticks(range(11))
    label(axes[0], "methods that flag the user")
    kind = rows(n, "churn_kind")
    names = [*KINDS, "Not flagged"]
    v = [kind[k]["churn rate"] for k in ("group 0", "group 1", "group 2", "group 3", "not flagged")]
    sign = rows(n, "churn_sign")
    pick = {
        "long last plan (> 30 days)": "plan over 30 days",
        "auto-renew off": "auto-renewal off",
        "heavy day (> 20 h)": "a day above 20 h",
    }
    pick |= {"corrupt day (> 24 h logged)": "a day above 24 h"}
    for ax, labels, values, colors in (
        (axes[1], names, v, [GREY] * 4 + [MUTED]),
        (axes[2], list(pick.values()), [sign[k]["churn rate"] for k in pick], [ORANGE, ORANGE, BLUE, BLUE]),
    ):
        ax.barh(range(len(values)), values, color=colors, height=0.62)
        for i, x in enumerate(values):
            ax.text(x + 0.015 * max(values), i, pct(x), va="center", fontsize=7.4, color=INK)
        ax.set_yticks(range(len(values)), labels)
        ax.invert_yaxis()
        ax.set_xticks([])
        ax.set_xlim(0, max(values) * 1.2)
    axes[0].set_yticks([0, 0.2, 0.4], ["0%", "20%", "40%"])
    style(axes[0], "Churn by votes", "y")
    style(axes[1], "By kind", None)
    style(axes[2], "Flagged users with …", None)
    return fig


def leak(n: Numbers) -> Figure:
    """PR-AUC on churn with and without the March data that contained the outcome."""
    t = sorted(n["tables"]["leaky"], key=lambda r: r["leaky PR-AUC"])
    fig, ax = plt.subplots(figsize=(6.4, 2.6))
    for i, r in enumerate(t):
        x, y = r["leak-free PR-AUC"], r["leaky PR-AUC"]
        ax.plot([x, y], [i, i], color=GREY, lw=2, zorder=1)
        ax.scatter(x, i, s=38, color=BLUE, zorder=2, label="without the leak (this report)" if i == 0 else None)
        ax.scatter(y, i, s=38, color=ORANGE, zorder=2, label="with the leak" if i == 0 else None)
        ax.text(y + 0.009, i, f"+{y - x:.2f}", va="center", fontsize=7.4, color=MUTED)
    ax.set_yticks(range(len(t)), [short(r["row"]) for r in t])
    ax.set_xlim(0.1, 0.57)
    label(ax, "PR-AUC on churn")
    style(ax, "The leak would have flattered every method")
    ax.legend(fontsize=7.6, frameon=False, loc="lower right")
    return fig


def confusion(n: Numbers) -> Figure:
    """Confusion matrices for churn at a 5% alarm rate: our detector and the one that matches churn best."""
    t = rows(n, "confusion")
    fig, axes = plt.subplots(1, 2, figsize=(5.6, 1.75))
    for ax, m in zip(axes, ("LOF", "PCA (SPE + T²)"), strict=True):
        cells = [["TN", "FP"], ["FN", "TP"]]
        for i, line in enumerate(cells):
            for j, c in enumerate(line):
                share = t[m][c] / sum(t[m][x] for x in line)  # share of the users of the true class
                rgb = tuple(1 - (1 - v) * share for v in matplotlib.colors.to_rgb("#1f4e79"))
                ax.add_patch(plt.Rectangle((j, i), 0.97, 0.94, color=rgb, lw=0))
                ink = "white" if share > 0.6 else INK
                text = f"{t[m][c]:,.0f}  ({pct(share)})"
                ax.text(j + 0.485, i + 0.47, text, ha="center", va="center", fontsize=8, color=ink)
        ax.set_xlim(0, 2)
        ax.set_ylim(2, -0.02)
        style(ax, f"{short(m)}: top 5% flagged", None)
        ax.set_xticks([0.485, 1.485], ["not flagged", "flagged"])
        ax.set_yticks([0.47, 1.47], ["stayed", "churned"])
    return fig


def robust(r: Numbers) -> Figure:
    """The decision after one choice is changed: LOF's k (left) and everything else (right)."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.1, 3.1), width_ratios=(1, 1.25))
    t = r["lof"]
    a.plot(range(len(t)), [x["best other"] for x in t], color=GREY, lw=2, marker="o", ms=4, label="best other method")
    a.plot(range(len(t)), [x["mean rank"] for x in t], color=BLUE, lw=2.2, marker="o", ms=4.5, label="LOF")
    a.axvline([x["k"] for x in t].index(1600), color=MUTED, lw=0.9, ls=":")
    a.text([x["k"] for x in t].index(1600) - 0.08, 7.2, "our k", ha="right", fontsize=7.2, color=MUTED)
    a.set_xticks(range(len(t)), [f"{x['k']:,}" for x in t])
    a.set_ylim(7.6, 0.8)
    label(a, "k of LOF", "mean rank (1 = best)")
    style(a, "LOF needs the right neighbourhood", "y")
    a.legend(fontsize=7.4, frameon=False, loc="lower left")
    names = {
        "rate 0.05": "as decided",
        "rate 0.01": "alarm rate 1%",
        "rate 0.02": "alarm rate 2%",
        "rate 0.1": "alarm rate 10%",
        "manhattan": "Manhattan distance",
        "behaviour": "no profile inputs",
        "mahalanobis": "Mahalanobis distance",
        **{f"active{limit}": f"{limit}+ active days only" for limit in (3, 5, 7, 10)},
    }
    mark = {"LOF": BLUE, "PCA (SPE + T²)": ORANGE}
    for i, k in enumerate(names):
        ranks = r["choices"][k]["mean rank"]
        for m in sorted(ranks, key=lambda m: m in mark):
            b.scatter(
                ranks[m], i, s=46 if m in mark else 20, color=mark.get(m, GREY), zorder=3 if m in mark else 2, lw=0
            )
    for m, c in mark.items():
        b.scatter([], [], s=40, color=c, lw=0, label=short(m))
    b.scatter([], [], s=20, color=GREY, lw=0, label="the other eight")
    b.axhline(5.5, color=MUTED, lw=0.9, ls=":")
    b.set_yticks(range(len(names)), list(names.values()))
    b.set_ylim(len(names) - 0.4, -0.6)
    b.set_xlim(0.8, 10.2)
    label(b, "mean rank (1 = best)")
    style(b, "Changing one other choice at a time")
    b.legend(fontsize=7.2, frameon=False, loc="upper center", ncols=3, bbox_to_anchor=(0.45, -0.17), handletextpad=0.2)
    return fig


def example(r: Numbers, group: int = 1, shown: int = 7) -> Figure:
    """Why one user is flagged: the parts of the PCA score that come from each feature."""
    names = {
        "last_plan_days": "length of the last plan",
        "n_transactions": "number of transactions",
        "city": "city",
        "registered_via": "registration channel",
        "gender": "gender",
        "last_auto_renew": "auto-renewal",
        "tenure_days": "days since registration",
    }
    user, limits = r["pca"]["kinds"]["groups"][group]["example"], r["pca"]["limits"]["5"]
    parts = sorted(user["contributions"].items(), key=lambda x: -x[1])
    bars = [(names[k], v) for k, v in parts[:shown]]
    bars.append((f"the other {len(parts) - shown} features", sum(v for _, v in parts[shown:])))
    fig, ax = plt.subplots(figsize=(4.3, 2.3))
    left = 0.0
    for i, (_, v) in enumerate(bars):  # a waterfall: every bar starts where the one above it ends
        ax.barh(i, v, left=left, height=0.68, color=ORANGE if i < 2 else GREY)
        box = {"facecolor": "white", "lw": 0, "pad": 0.8}  # keeps the dotted lines away from the number
        ax.text(left + v + 0.08, i, f"+{v:.1f}", va="center", fontsize=7.4, color=INK, bbox=box)
        left += v
    for x, text in ((limits["median score"], "typical user"), (limits["alarm limit"], "alarm limit")):
        ax.axvline(x, color=MUTED, lw=0.9, ls=":", zorder=0)
        ax.text(x, -0.75, text, ha="center", fontsize=7.2, color=MUTED)
    ax.set_yticks(range(len(bars)), [name for name, _ in bars])
    ax.set_ylim(len(bars) - 0.5, -0.6)
    ax.set_xlim(0, left + 0.6)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, labelsize=7.6, labelcolor=INK)
    label(ax, f"PCA score, adding up to {left:.1f}")
    return fig


GRAPHS: dict[str, Callable[[Numbers], Figure]] = {
    "report_settings": settings,
    "report_removal": removal,
    "report_oc": oc_curves,
    "report_stability": stability,
    "report_votes": agreement,
    "report_decision": decision,
    "report_churn_groups": churn_groups,
    "report_leak": leak,
    "report_confusion": confusion,
}


def maps(folder: Path) -> None:
    """One picture of the "who is flagged" maps: the map panel of every method's notebook figure."""
    panel = {  # file: (panel number, number of panels)
        "m1_mad": (1, 3), "m1_knn": (2, 3), "m1_lof": (2, 3), "m2_iforest": (2, 3), "m2_gmm": (2, 3),
        "m2_ocsvm": (2, 3), "m3_pca": (2, 3), "m3_autoencoder": (2, 3), "m4_deep_svdd": (3, 4),
    }  # fmt: skip
    names = [
        "Robust z-score",
        "kNN distance",
        "LOF",
        "Isolation Forest",
        "GMM",
        "One-Class SVM",
        "PCA",
        "Autoencoder",
        "Deep SVDD",
    ]
    fig, axes = plt.subplots(3, 3, figsize=(7, 6.1))
    for ax, name, (file, (i, k)) in zip(axes.flat, names, panel.items(), strict=True):
        img = plt.imread(folder / f"{file}.png")[..., :3]
        ax.imshow(plot_area(img, i, k), aspect="auto")
        ax.set_title(name, fontsize=8.6, fontweight="bold", color=INK, pad=4)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.spines[:].set_color(GRID)
    fig.tight_layout(pad=0.3)
    fig.savefig(folder / "report_maps.png", dpi=200)
    plt.close(fig)


def plot_area(img: np.ndarray, i: int, k: int) -> np.ndarray:
    """The inside of the axes that hold the red dots of panel ``i`` of ``k``: bounded by the frame of the panel."""
    h, w = img.shape[:2]
    part = img[:, int(w * i / k) : int(w * (i + 1) / k)]
    frame = np.abs(part - 0.8).max(axis=2) < 0.02  # the light grey frame and grid lines of the seaborn style
    cols, lines = np.flatnonzero(frame.mean(axis=0) > 0.6), np.flatnonzero(frame.mean(axis=1) > 0.6)
    return part[lines[0] : lines[-1] + 1, cols[0] : cols[-1] + 1]


def main(folder: Path = ROOT / "figures") -> None:
    """Write every graph as an SVG file (vector graphics, identical in every build) and the picture of the maps."""
    numbers = json.loads((ROOT / "report" / "numbers.json").read_text(encoding="utf-8"))
    plt.rcParams.update({"font.family": "DejaVu Sans", "svg.hashsalt": "kkbox", "svg.fonttype": "path"})
    later = json.loads((ROOT / "report" / "robust.json").read_text(encoding="utf-8"))
    figures = {name: draw(numbers) for name, draw in GRAPHS.items()} | {
        "report_robust": robust(later),
        "report_example": example(later),
    }
    for name, fig in figures.items():
        fig.tight_layout(pad=0.4, w_pad=1.4, h_pad=1.2)
        fig.savefig(folder / f"{name}.svg", metadata={"Date": None}, bbox_inches="tight", pad_inches=0.03)
        plt.close(fig)
    maps(folder)


if __name__ == "__main__":
    main()
