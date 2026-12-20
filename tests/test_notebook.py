"""Smoke test: the notebook runs top to bottom on the synthetic sample (slow; `pytest -m slow`)."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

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
            str(ROOT / "notebooks" / "anomaly_detection.ipynb"),
            "--output",
            str(out),
            "--ExecutePreprocessor.timeout=600",
        ],
        env=env,
        capture_output=True,
        text=True,
        cwd=ROOT / "notebooks",
    )
    assert res.returncode == 0, res.stderr[-3000:]
