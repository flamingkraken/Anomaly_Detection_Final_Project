"""Build ``report/report.pdf`` from ``report.typ``, ``numbers.json`` and the figures of the final run.

Also lists every number in the report that lies exactly on a rounding boundary: it may already have been rounded once
in ``part4_stats.md``, so its last digit has to be checked against the notebook.

Usage: ``python report/build_report.py`` (needs ``pip install typst``).
"""

from __future__ import annotations

import json
from pathlib import Path

import typst

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "report" / "report.typ"


def build(out: Path = ROOT / "report" / "report.pdf") -> list[str]:
    """Compile the report and return the numbers whose rounding is ambiguous."""
    typst.compile(str(SOURCE), output=str(out), root=str(ROOT))
    found = json.loads(typst.query(str(SOURCE), "<ambiguous>", field="value", root=str(ROOT)))
    return sorted(set(found))


if __name__ == "__main__":
    ambiguous = build()
    print("built report/report.pdf")
    print("on a rounding boundary:", "; ".join(ambiguous) or "none")
