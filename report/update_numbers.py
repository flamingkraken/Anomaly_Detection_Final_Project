"""Take over the numbers of a Kaggle run into ``report/numbers.json``, the only source of the numbers in the report.

The run writes ``numbers.json`` itself (``kaggle/unsupervised/export_cell.py``, full precision). This script checks that
the executed notebook has no error, and keeps two blocks that come from other runs: ``earlier``, the churn-tuned PR-AUC
of run ``fcc63a3``, and ``lof_check``, the output of ``kaggle/lof_check`` with LOF's resulting mean rank and place.

Usage: ``python report/update_numbers.py <folder with numbers.json and executed.ipynb>``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

TARGET = Path(__file__).resolve().parent / "numbers.json"


def update(run_dir: Path, target: Path = TARGET) -> dict:
    """Write the run's numbers, plus the two extra blocks of the present file, to ``target``."""
    nb = json.loads((run_dir / "executed.ipynb").read_text(encoding="utf-8"))
    if any(o["output_type"] == "error" for c in nb["cells"] for o in c.get("outputs", [])):
        raise ValueError("the executed notebook contains an error")
    numbers = json.loads((run_dir / "numbers.json").read_text(encoding="utf-8"))
    present = json.loads(target.read_text(encoding="utf-8"))
    numbers |= {k: present[k] for k in ("earlier", "lof_check")}
    target.write_text(json.dumps(numbers, ensure_ascii=False, indent=0) + "\n", encoding="utf-8")
    return numbers


if __name__ == "__main__":
    print("numbers of run", update(Path(sys.argv[1]))["scalar"]["run"])
