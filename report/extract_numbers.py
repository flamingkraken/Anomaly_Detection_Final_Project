"""Collect every number the report quotes from the outputs of the final Kaggle run into ``report/numbers.json``.

The report source (``report.typ``) never contains a result typed by hand: its text and tables look every result up in
``numbers.json``. This script builds that file from the two outputs of the Kaggle kernel ``kaggle/part4``:

* ``part4_stats.md``: every table the notebook's takeaways quote (4 significant digits);
* ``executed.ipynb``: the executed notebook, for the EDA tables and for the test metrics with 6 decimals
  (so that rounding to 3 decimals is done once, from the full value).

Usage: ``python report/extract_numbers.py <final run> <repeat run> <run before the scaling fix>``, where each argument
is a folder with the kernel's outputs (``GIT_SHA``, ``part4_stats.md``; the first two also need ``executed.ipynb``).
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from statistics import median
from typing import Any

import lxml.html

HERE = Path(__file__).resolve().parent
Table = dict[str, Any]

# Notebook cells whose HTML tables are used, identified by the start of a line of their source.
NOTEBOOK_TABLES = {
    "describe": "eda.describe_with_skew(df)",
    "missing": "eda.missing_share(df)",
    "correlations": "eda.top_correlations(df, 15)",
    "by_label": "eda.by_label(df)",
    "splits": "eda.split_summary(df",
    "spe": "spe_share = A.spe_by_feature(",
}
# Column names that contain the "|" that also separates Markdown cells.
PIPE_NAMES = {"||c||": "norm of c", "||phi(x) - c||": "distance to c", "|c_j|": "abs c_j"}
REPEAT_TABLES = [
    "Main (test)",
    "Consensus (test)",
    "Churn rate by number of methods flagging (top 5%)",
    "Finer cluster profile",
    "Sign kinds (flagged)",
    "Seed stability (validation)",
    "search_svdd",
]
METHOD_CELLS = ["mad", "lof", "db", "iforest_ens", "gmm_ens", "svm", "pca_det", "ae_ens", "svdd_ens"]


def to_value(text: str) -> Any:
    """A table cell as a number when it is one, None for an empty or NaN cell, else the stripped text."""
    text = text.strip()
    if text in {"", "nan", "NaN", "None"}:
        return None
    try:
        number = float(text.replace("−", "-"))
    except ValueError:
        return text
    return int(number) if number.is_integer() and "e" not in text and "." not in text else number


def make_table(header: list[str], rows: list[list[str]]) -> Table:
    """``{"cols": [...], "rows": [{col: value}], "by": {first column: row}}``; the first column is the row name."""
    cols = [h.strip() or "row" for h in header]
    records = [dict(zip(cols, [r[0].strip(), *map(to_value, r[1:])], strict=True)) for r in rows]
    return {"cols": cols, "rows": records, "by": {str(rec[cols[0]]): rec for rec in records}}


def parse_stats(text: str) -> tuple[dict[str, Table], str]:
    """All Markdown tables of ``part4_stats.md`` by their section title, and the remaining free text."""
    tables: dict[str, Table] = {}
    free: list[str] = []
    title, block = "", []

    def flush() -> None:
        if block:
            cells = [[c.strip() for c in line.strip()[1:-1].split("|")] for line in block]
            tables[title] = make_table(cells[0], cells[2:])
            block.clear()

    for line in text.splitlines():
        if line.startswith("|"):
            for symbol, words in PIPE_NAMES.items():
                line = line.replace(symbol, words)
            block.append(line)
            continue
        flush()
        if line.startswith("## "):
            title = line[3:].strip()
        elif line.strip():
            free.append(line)
    flush()
    return tables, "\n".join(free)


def html_tables(cell: dict[str, Any]) -> list[Table]:
    """The pandas tables displayed by one executed notebook cell."""
    out = []
    for output in cell.get("outputs", []):
        html = "".join(output.get("data", {}).get("text/html", ""))
        if "<table" not in html:
            continue
        tab = lxml.html.fromstring(html).find(".//table")
        head = [th.text_content() for th in tab.findall(".//thead/tr")[0]]
        body = [[c.text_content() for c in tr] for tr in tab.findall(".//tbody/tr")]
        out.append(make_table(head, body))
    return out


def cell_with(nb: dict[str, Any], line_start: str) -> dict[str, Any]:
    """The only code cell of an executed notebook that has a line starting with ``line_start``."""
    code = [c for c in nb["cells"] if c["cell_type"] == "code"]
    hits = [c for c in code if any(ln.startswith(line_start) for ln in "".join(c["source"]).splitlines())]
    if len(hits) != 1:
        raise ValueError(f"{len(hits)} notebook cells contain {line_start!r}, expected 1")
    return hits[0]


def parse_metrics(nb: dict[str, Any]) -> dict[str, Table]:
    """The test metrics of every method ("main" and "behaviour") with 6 decimals."""
    if any(o["output_type"] == "error" for c in nb["cells"] for o in c.get("outputs", [])):
        raise ValueError("the executed notebook contains an error cell")
    main: Table = {"rows": [], "by": {}}
    behaviour: Table = {"rows": [], "by": {}}
    for var in METHOD_CELLS:
        shown = html_tables(cell_with(nb, f"s, secs = {var}.fit_score(X_tr, X_te)"))
        for target, table in ((main, shown[0]), (behaviour, shown[-1])):
            rec = table["rows"][0]
            target["rows"].append(rec)
            target["by"][rec["row"]] = rec
    return {"main": main, "behaviour": behaviour}


def parse_eda(nb: dict[str, Any]) -> dict[str, Table]:
    """The first table shown by each of the ``NOTEBOOK_TABLES`` cells."""
    return {name: html_tables(cell_with(nb, start))[0] for name, start in NOTEBOOK_TABLES.items()}


def find(pattern: str, text: str) -> list[float]:
    """The numbers captured by ``pattern`` (thousands separators removed)."""
    m = re.search(pattern, text)
    if m is None:
        raise ValueError(f"pattern not found in part4_stats.md: {pattern}")
    return [float(g.replace(",", "")) for g in m.groups()]


def scalars(free: str) -> dict[str, float]:
    """Single numbers that ``part4_stats.md`` states outside its tables."""
    num = r"(-?[\d.,]*\d)"
    out: dict[str, float] = {}

    def add(names: str, pattern: str) -> None:
        out.update(zip(names.split(), find(pattern, free), strict=True))

    add("users", rf"Users: {num};")
    add("pca10_variance", rf"PCA-10 variance {num}")
    add("knee10 knee25", rf"knees \{{10: {num}, 25: {num}\}}")
    add("knee_val_pr knee_val_roc", rf"DBSCAN knee eps validation: PR-AUC {num}, ROC-AUC {num}")
    add("bic_test_pr bic_test_roc", rf"full test PR-AUC {num} ROC-AUC {num}")
    add("pca_k", rf"PCA k={num}")
    add("observed_days", rf"observed days median {num}")
    add("late_users late_share late_churn other_churn", rf"users: {num} \({num}\); churn {num} vs {num}")
    add("rule_flags rule_precision rule_recall", rf"flags {num} of test users; precision {num}; recall {num}")
    add("diff diff_low diff_high", rf"PR-AUC diff {num} \[{num}, {num}\]")
    add("flag_test flag_train flag_val", rf"'test': {num}, 'train': {num}, 'validation': {num}")
    add("sign_flagged sign_others", rf"at least one sign: flagged {num}; others {num}")
    add("short_flagged short_others long_test", rf"flagged {num} vs others {num}; test users with >= 5 days {num}")
    add("n_injected", rf"injection: {num} per kind")
    add("violations real_violations", rf"violations {num}; real test users violations {num}")
    add("test_users test_churners", rf"test users {num}; test churners {num}")
    cumulative = re.search(r"PCA cumulative variance: ([\d., ]+)", free)
    out.update({f"cumvar{i}": float(v) for i, v in enumerate(cumulative.group(1).split(","), start=1)})
    return out


def pair_summary(table: Table) -> dict[str, Any]:
    """Median and extreme values of a symmetric method-by-method matrix, without its diagonal."""
    names = [r[table["cols"][0]] for r in table["rows"]]
    pairs = {(a, b): table["by"][a][b] for i, a in enumerate(names) for b in names[i + 1 :]}
    return {"median": median(pairs.values()), "min": min(pairs.values()), "max": max(pairs.values())}


def confusion(main: Table, n: int, positives: int, frac: float = 0.05) -> dict[str, dict[str, int]]:
    """Confusion-matrix counts at the top-5% threshold, recovered exactly from precision@5% and the split sizes."""
    k = round(n * frac)
    out = {}
    for name, rec in main["by"].items():
        tp = rec["precision@5%"] * k
        if abs(tp - round(tp)) > 0.01:
            raise ValueError(f"{name}: {tp} true positives is not an integer")
        tp = round(tp)
        out[name] = {"TP": tp, "FP": k - tp, "FN": positives - tp, "TN": n - k - positives + tp}
    return out


def collect(run_dir: Path) -> dict[str, Any]:
    """Everything the report needs from one run folder."""
    stats, free = parse_stats((run_dir / "part4_stats.md").read_text(encoding="utf-8"))
    nb = json.loads((run_dir / "executed.ipynb").read_text(encoding="utf-8"))
    eda, metrics = parse_eda(nb), parse_metrics(nb)
    s = scalars(free)
    return {
        "run": (run_dir / "GIT_SHA").read_text().strip()[:7],
        "stats": stats,
        "eda": eda,
        **metrics,
        "scalar": s,
        "confusion": confusion(metrics["main"], int(s["test_users"]), int(s["test_churners"])),
        "pairs": {
            "spearman": pair_summary(stats["Spearman of test scores"]),
            "jaccard": pair_summary(stats["Jaccard overlap of top 1%"]),
        },
    }


def without_index(node: Any) -> Any:
    """The same structure without the "by" look-up of every table (it only repeats the rows)."""
    if isinstance(node, dict):
        return {k: without_index(v) for k, v in node.items() if k != "by"}
    return [without_index(v) for v in node] if isinstance(node, list) else node


def rounded_halves(node: Any) -> dict[str, str]:
    """Three-decimal texts, rounded as in the notebook, of the values that lie exactly between two such decimals.

    For example 0.2105: ``f"{0.2105:.3f}"`` is "0.210". Without this table the report could differ from the notebook in
    the last digit.
    """
    if isinstance(node, dict):
        return {k: v for child in node.values() for k, v in rounded_halves(child).items()}
    if isinstance(node, list):
        return {k: v for child in node for k, v in rounded_halves(child).items()}
    if isinstance(node, float) and re.fullmatch(r"-?0\.\d{3}5", str(node)):
        return {str(abs(node)): f"{abs(node):.3f}"}
    return {}


def main(run_dir: str, repeat_dir: str, first_dir: str, out: Path = HERE / "numbers.json") -> None:
    """Write ``numbers.json`` from the final run, its identical repeat run and the run before the scaling fix."""
    numbers = collect(Path(run_dir))
    repeat, repeat_free = parse_stats((Path(repeat_dir) / "part4_stats.md").read_text(encoding="utf-8"))
    first, _ = parse_stats((Path(first_dir) / "part4_stats.md").read_text(encoding="utf-8"))
    numbers["repeat"] = {name: repeat[name] for name in REPEAT_TABLES}
    repeat_nb = json.loads((Path(repeat_dir) / "executed.ipynb").read_text(encoding="utf-8"))
    numbers["repeat"]["main"] = parse_metrics(repeat_nb)["main"]
    numbers["repeat_scalar"] = scalars(repeat_free)
    numbers["first"] = {"Main (test)": first["Main (test)"]}
    numbers["halves"] = dict(sorted(rounded_halves(numbers).items()))
    text = json.dumps(without_index(numbers), ensure_ascii=False, separators=(",", ":"))
    out.write_text(text.replace('"},"', '"},\n"').replace("}]},", "}]},\n") + "\n", encoding="utf-8")
    print(f"wrote {out} from run {numbers['run']}: {len(numbers['stats'])} tables")


if __name__ == "__main__":
    main(*sys.argv[1:4])
