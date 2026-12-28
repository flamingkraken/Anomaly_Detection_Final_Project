"""Build the ZIP to submit: the report PDF, the executed notebooks and the code they import.

The executed notebook takes its outputs from the final Kaggle run and its Markdown from ``notebooks/``, because the
takeaways are written after the run. Every code cell must be exactly the one that ran.

Usage: ``python scripts/build_submission.py <folder with executed.ipynb> <output.zip>``.
"""

from __future__ import annotations

import json
import re
import sys
import zipfile
from pathlib import Path
from typing import Any

WIDGET = "application/vnd.jupyter.widget-view+json"
ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks" / "anomaly_detection.ipynb"
# What the README's install and test-data steps need (requirements.txt installs the project from pyproject.toml).
EXTRA = ("README.md", "requirements.txt", "pyproject.toml", "scripts/download_data.py", "scripts/make_sample_data.py")
# The second notebook is committed with its outputs, because it needs only the stored results next to it.
RUNS = ("baseline", "behaviour", "active3", "active5", "active7", "active10", "pca_list")
ROBUSTNESS = ("notebooks/robustness.ipynb",)
ROBUSTNESS += tuple(f"kaggle/robustness/{script}.py" for script in ("run_robustness", "run_pca_list"))
ROBUSTNESS += ("kaggle/lof_check/run_lof_check.py",)
ROBUSTNESS += tuple(f"notebooks/robustness/{run}.json" for run in RUNS)
USER_ID = re.compile(r"(?<![A-Za-z0-9+/])[A-Za-z0-9+/]{43}=(?![A-Za-z0-9+/=])")  # KKBox user IDs are base64 SHA-256


def rules(plan: str) -> str:
    """The rules fixed before the final run: that section of ``PLAN.md``, without our work plan and later results."""
    start = plan.index("## Rebuild: unsupervised first")
    return (
        "# Rules fixed before the final run\n\n"
        + plan[start : plan.index("**Result (Kaggle run", start)].strip()
        + "\n"
    )


def with_outputs(source: dict[str, Any], executed: dict[str, Any]) -> dict[str, Any]:
    """``source`` with the outputs of ``executed``; raises if a code cell differs, failed or shows a user ID."""
    ran = [c for c in executed["cells"] if c["cell_type"] == "code"]
    code = [c for c in source["cells"] if c["cell_type"] == "code"]
    if "export.save(" in "".join(ran[-1]["source"]):  # the export cell that the Kaggle script appends
        ran = ran[:-1]
    if ["".join(c["source"]) for c in ran] != ["".join(c["source"]) for c in code]:
        raise ValueError("the code of the notebook is not the code that ran")
    outputs = {id(c): (r["outputs"], r["execution_count"]) for c, r in zip(code, ran, strict=True)}
    cells = []
    for c in source["cells"]:
        out, count = outputs.get(id(c), (None, None))
        if out is not None:  # progress bars are live widgets: elsewhere they show only as "FloatProgress(...)"
            out = [o for o in out if WIDGET not in o.get("data", {})]
            c = c | {"outputs": out, "execution_count": count}
        cells.append(c)
    for cell in cells:
        for out in cell.get("outputs", []):
            if out["output_type"] == "error":
                raise ValueError("the executed notebook contains an error")
            shown = {k: v for k, v in out.get("data", {}).items() if not k.startswith("image/")}
            if USER_ID.search(json.dumps([shown, out.get("text", "")])):
                raise ValueError("an output shows a user ID")
    metadata = {k: v for k, v in executed["metadata"].items() if k != "widgets"}
    return source | {"cells": cells, "metadata": metadata}


def main(run_dir: str, target: str) -> None:
    """Write the ZIP."""
    source = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    executed = json.loads((Path(run_dir) / "executed.ipynb").read_text(encoding="utf-8"))
    notebook = json.dumps(with_outputs(source, executed), ensure_ascii=False, indent=1)
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(ROOT / "report" / "report.pdf", "report.pdf")
        z.writestr("notebooks/anomaly_detection.ipynb", notebook)
        z.writestr("PLAN.md", rules((ROOT / "PLAN.md").read_text(encoding="utf-8")))
        for path in [*sorted((ROOT / "src").glob("*.py")), *(ROOT / f for f in EXTRA + ROBUSTNESS)]:
            z.write(path, str(path.relative_to(ROOT)))
        print("\n".join(z.namelist()))


if __name__ == "__main__":
    main(*sys.argv[1:3])
