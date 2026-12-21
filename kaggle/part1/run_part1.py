"""Kaggle kernel: run Part 1 (data loading, data quality, features, EDA, preprocessing) on the full KKBox data.

The competition data is attached to the kernel (competition_sources), so nothing is downloaded to a laptop and the
data never leaves Kaggle. The code is cloned from GitHub at a fixed branch; the commit SHA is printed and saved.

Push from the repo root:   kaggle kernels push -p kaggle/part1
Get the outputs:           kaggle kernels output inbarkedem/kkbox-anomaly-part1 -p <folder>

Outputs (in /kaggle/working/outputs): part1_executed.ipynb (notebook cells up to the preprocessing split),
part1_stats.md (aggregate tables only, no user IDs), the EDA figures, and GIT_SHA.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO = "https://github.com/flamingkraken/anomaly_detection_final_project"
BRANCH = os.environ.get("KKBOX_BRANCH", "part1-eda-preprocessing")
WORK = Path("/kaggle/working")
TMP = Path("/tmp/kkbox")  # outside /kaggle/working, so the competition data is never part of the kernel output
CODE = TMP / "code"
RAW = TMP / "raw"
OUT = WORK / "outputs"
WANTED = ["train_v2", "user_logs_v2", "transactions_v2", "transactions", "members_v3"]
END_OF_PART1 = "### Evaluation protocol"  # first Markdown cell after Part 1


def sh(*cmd: str, cwd: Path | None = None) -> str:
    print("$", " ".join(cmd), flush=True)
    return subprocess.run(cmd, cwd=cwd, check=True, capture_output=True, text=True).stdout


def find_input_files() -> dict[str, Path]:
    """Locate the v2 files under /kaggle/input (the mount layout differs between Kaggle versions)."""
    found: dict[str, Path] = {}
    for p in Path("/kaggle/input").rglob("*"):
        for w in WANTED:
            if p.is_file() and p.name.startswith(w + ".") and w not in found:
                found[w] = p
    missing = set(WANTED) - set(found)
    if missing:
        listing = "\n".join(str(p) for p in Path("/kaggle/input").rglob("*"))
        sys.exit(f"Missing input files {missing}. /kaggle/input contains:\n{listing}")
    return found


def extract(src: Path, dest: Path) -> None:
    """Copy or extract one input file into dest as <name>.csv."""
    if src.suffix == ".csv":
        os.symlink(src, dest / src.name)
    elif src.suffix == ".7z":
        import py7zr

        with py7zr.SevenZipFile(src) as z:
            z.extractall(dest)
    elif src.suffix == ".zip":
        shutil.unpack_archive(src, dest)
    else:
        sys.exit(f"Unknown format: {src}")
    for f in dest.rglob("*.csv"):  # some archives unpack into a sub-folder
        if f.parent != dest:
            f.replace(dest / f.name)


def main() -> None:
    t0 = time.time()
    sh("git", "clone", "--depth", "1", "-b", BRANCH, REPO, str(CODE))
    sha = sh("git", "rev-parse", "HEAD", cwd=CODE).strip()
    print("code commit", sha, flush=True)
    sh(sys.executable, "-m", "pip", "install", "-q", "-e", ".", "py7zr", "nbclient", "ipykernel", cwd=CODE)
    sys.path.insert(0, str(CODE))

    RAW.mkdir(parents=True, exist_ok=True)
    for name, path in find_input_files().items():
        print("input", name, path, f"{path.stat().st_size / 1e6:.0f} MB", flush=True)
        extract(path, RAW)
    for f in sorted(RAW.glob("*.csv")):
        print("raw", f.name, f"{f.stat().st_size / 1e6:.0f} MB", flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "GIT_SHA").write_text(sha + "\n")
    os.environ.update(
        KKBOX_RAW_DIR=str(RAW),
        KKBOX_FIG_DIR=str(OUT / "figures"),
        KKBOX_PROC_DIR=str(TMP / "processed"),
        MPLBACKEND="Agg",
    )

    import nbformat
    from nbclient import NotebookClient

    nb = nbformat.read(CODE / "notebooks" / "anomaly_detection.ipynb", as_version=4)
    end = next(i for i, c in enumerate(nb.cells) if c.source.startswith(END_OF_PART1))
    nb.cells = nb.cells[:end]
    stats_cell = f"""
from src import eda
from pathlib import Path
parts = []
def add(title, obj):
    parts.append(f"## {{title}}\\n\\n" + obj.to_markdown(floatfmt=".4g") + "\\n")
parts.append(f"# Part 1 statistics (commit {sha[:7]}, sample of {{SAMPLE_USERS or 'all'}} train users)\\n")
parts.append(f"Users after sampling: {{len(df):,}}; churn rate {{df[F.LABEL].mean():.4f}}; "
             f"X_train {{X_train.shape}}; SAMPLE_USERS={{SAMPLE_USERS}}\\n")
add("Data-quality report (raw files)", dq.set_index("check"))
add("Numeric features: describe + skew + missing", eda.describe_with_skew(df))
add("Missing share", eda.missing_share(df).to_frame())
add("Strongest Spearman pairs", eda.top_correlations(df, 15))
add("Feature median / mean by churn", eda.by_label(df))
for c, s in eda.category_shares(df).items():
    add(f"Category shares: {{c}}", s.to_frame())
add("Splits", eda.split_summary(df, {{"train": idx_train, "validation": idx_val, "test": idx_test}}))
Path("{OUT / "part1_stats.md"}").write_text("\\n".join(parts))
"""
    nb.cells.append(nbformat.v4.new_code_cell(stats_cell))
    NotebookClient(
        nb, timeout=3600, kernel_name="python3", resources={"metadata": {"path": str(CODE / "notebooks")}}
    ).execute()
    nbformat.write(nb, OUT / "part1_executed.ipynb")
    print(f"done in {time.time() - t0:.0f}s; outputs in {OUT}", flush=True)


if __name__ == "__main__":
    main()
