"""Build ``report/report.pdf`` from ``report.typ``, ``numbers.json`` and the figures of the final run.

Usage: ``python report/build_report.py`` (needs ``pip install typst``).
"""

from __future__ import annotations

from pathlib import Path

import typst

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "report" / "report.typ"


def build(out: Path = ROOT / "report" / "report.pdf") -> Path:
    """Compile the report."""
    typst.compile(str(SOURCE), output=str(out), root=str(ROOT))
    return out


if __name__ == "__main__":
    print("built", build())
