"""The notebook to submit: outputs of the run, Markdown of the repository."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

PATH = Path(__file__).resolve().parents[1] / "scripts" / "build_submission.py"
spec = importlib.util.spec_from_file_location("build_submission", PATH)
bs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bs)


def code(source: str, text: str | None = None) -> dict:
    outputs = [] if text is None else [{"output_type": "stream", "text": text}]
    return {"cell_type": "code", "source": source, "outputs": outputs, "execution_count": text and 1}


def notebook(*cells: dict) -> dict:
    return {"cells": list(cells), "metadata": {}}


def test_outputs_are_merged_and_the_statistics_cell_is_dropped():
    note = {"cell_type": "markdown", "source": "new text"}
    out = bs.with_outputs(
        notebook(note, code("x")), notebook(code("x", "shown"), code('Path("part4_stats.md").write_text("")', ""))
    )
    assert [c["source"] for c in out["cells"]] == ["new text", "x"]
    assert out["cells"][1]["outputs"][0]["text"] == "shown"


def test_changed_code_and_user_ids_are_refused():
    with pytest.raises(ValueError, match="not the code that ran"):
        bs.with_outputs(notebook(code("x")), notebook(code("y", "")))
    with pytest.raises(ValueError, match="user ID"):
        bs.with_outputs(notebook(code("x")), notebook(code("x", "a " + "A" * 43 + "= b")))
