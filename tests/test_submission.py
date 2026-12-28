"""The notebook to submit: outputs of the run, Markdown of the repository."""

from __future__ import annotations

import importlib.util
import json
import zipfile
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
        notebook(note, code("x")), notebook(code("x", "shown"), code("export.save(path, tables, scalars)", ""))
    )
    assert [c["source"] for c in out["cells"]] == ["new text", "x"]
    assert out["cells"][1]["outputs"][0]["text"] == "shown"


def test_changed_code_and_user_ids_are_refused():
    with pytest.raises(ValueError, match="not the code that ran"):
        bs.with_outputs(notebook(code("x")), notebook(code("y", "")))
    with pytest.raises(ValueError, match="user ID"):
        bs.with_outputs(notebook(code("x")), notebook(code("x", "a " + "A" * 43 + "= b")))


def test_progress_bars_are_removed():
    bar = {"output_type": "display_data", "data": {bs.WIDGET: {}, "text/plain": "FloatProgress(value=0.0)"}}
    ran = notebook(code("x", "shown"))
    ran["cells"][0]["outputs"].insert(0, bar)
    ran["metadata"] = {"widgets": {}, "kernelspec": {}}
    out = bs.with_outputs(notebook(code("x")), ran)
    assert [o["output_type"] for o in out["cells"][0]["outputs"]] == ["stream"]
    assert out["metadata"] == {"kernelspec": {}}


def test_zip_holds_what_the_install_needs(tmp_path):
    source = json.loads(bs.NOTEBOOK.read_text(encoding="utf-8"))
    (tmp_path / "executed.ipynb").write_text(json.dumps(source), encoding="utf-8")
    bs.main(str(tmp_path), str(tmp_path / "out.zip"))
    names = set(zipfile.ZipFile(tmp_path / "out.zip").namelist())
    assert {"report.pdf", "notebooks/anomaly_detection.ipynb", "src/features.py", *bs.EXTRA, *bs.ROBUSTNESS} <= names


def test_robustness_notebook_is_executed_and_clean():
    notebook = json.loads((bs.ROOT / bs.ROBUSTNESS[0]).read_text(encoding="utf-8"))
    cells = [c for c in notebook["cells"] if c["cell_type"] == "code"]
    assert [c["execution_count"] for c in cells] == list(range(1, len(cells) + 1))
    text = json.dumps([c["outputs"] for c in cells])
    assert '"output_type": "error"' not in text
    for path in bs.ROBUSTNESS[1:]:
        text += (bs.ROOT / path).read_text(encoding="utf-8")
    assert "msno" not in text


def test_the_zip_gets_only_the_rules_of_the_plan():
    out = bs.rules((PATH.parents[1] / "PLAN.md").read_text(encoding="utf-8"))
    assert "stability rule" in out and "**Winner:**" in out
    assert not any(word in out for word in ("commit", "PR #", "Zoom", "run `", "Workflow"))
