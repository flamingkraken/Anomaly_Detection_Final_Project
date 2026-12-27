"""Smoke test: the notebook runs top to bottom on the synthetic sample (slow; `pytest -m slow`)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import nbformat
import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.slow
def test_notebook_executes_on_sample(sample_dir: Path, tmp_path: Path):
    env = {
        **os.environ,
        "KKBOX_RAW_DIR": str(sample_dir),
        "KKBOX_SAMPLE_USERS": "0",
        "MPLBACKEND": "Agg",
        "KKBOX_FIG_DIR": str(tmp_path / "figures"),
        "KKBOX_PROC_DIR": str(tmp_path / "processed"),
    }
    nb = nbformat.read(ROOT / "notebooks" / "anomaly_detection.ipynb", as_version=4)
    nb.cells.append(nbformat.v4.new_code_cell((ROOT / "kaggle" / "unsupervised" / "export_cell.py").read_text()))
    nbformat.write(nb, tmp_path / "notebook.ipynb")
    env |= {"KKBOX_EXPORT": str(tmp_path / "numbers.json"), "PYTHONPATH": str(ROOT)}
    out = tmp_path / "executed.ipynb"
    res = subprocess.run(
        [
            sys.executable,
            "-m",
            "jupyter",
            "nbconvert",
            "--to",
            "notebook",
            "--execute",
            str(tmp_path / "notebook.ipynb"),
            "--output",
            str(out),
            "--ExecutePreprocessor.timeout=900",
        ],
        env=env,
        capture_output=True,
        text=True,
        cwd=ROOT,
    )
    assert res.returncode == 0, res.stderr[-3000:]
    numbers = json.loads((tmp_path / "numbers.json").read_text(encoding="utf-8"))
    assert len(numbers["tables"]) > 50 and numbers["scalar"]["violations"] == 0
