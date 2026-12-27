"""Summarise the robustness runs (``notebooks/robustness/*.json``) into ``report/robust.json`` for the report.

Usage: ``python report/update_robust.py``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.robustness import build  # noqa: E402

if __name__ == "__main__":
    text = json.dumps(
        build(ROOT / "notebooks" / "robustness"), ensure_ascii=False, indent=1, default=lambda x: x.item()
    )
    (ROOT / "report" / "robust.json").write_text(text + "\n", encoding="utf-8")
