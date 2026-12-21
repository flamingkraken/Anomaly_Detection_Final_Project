"""Download and extract the KKBox files we use (v2 files + v1 transaction history) from Kaggle into data/raw/.

Before running:
  1. pip install -r requirements.txt
  2. Create a Kaggle API token (kaggle.com -> Settings -> API -> Create New Token)
     and save kaggle.json to ~/.kaggle/ (Windows: C:\\Users\\<you>\\.kaggle\\).
  3. Open https://www.kaggle.com/c/kkbox-churn-prediction-challenge/rules
     and accept the competition rules (each partner with their own account).

Usage:
  python scripts/download_data.py
"""

from __future__ import annotations

import csv
import io
import subprocess
import sys
import zipfile
from pathlib import Path

COMPETITION = "kkbox-churn-prediction-challenge"
WANTED = ["train_v2", "transactions_v2", "transactions.csv", "user_logs_v2", "members_v3"]
RAW = Path(__file__).resolve().parents[1] / "data" / "raw"


def run(cmd: list[str]) -> str:
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        sys.exit(f"Command failed: {' '.join(cmd)}\n{res.stdout}\n{res.stderr}")
    return res.stdout


def list_remote_files() -> list[str]:
    out = run(["kaggle", "competitions", "files", "-c", COMPETITION, "-v"])
    return [row["name"] for row in csv.DictReader(io.StringIO(out))]


def extract(path: Path) -> None:
    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as z:
            z.extractall(RAW)
        path.unlink()
        for inner in RAW.glob("*.7z"):
            extract(inner)
    elif path.suffix == ".7z":
        import py7zr

        with py7zr.SevenZipFile(path) as z:
            z.extractall(RAW)
        path.unlink()


def main() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    remote = list_remote_files()
    targets = [f for f in remote if any(w in f for w in WANTED)]
    if not targets:
        sys.exit("No v2 files found. Remote files are:\n  " + "\n  ".join(remote))

    for name in targets:
        csv_name = name.split("/")[-1].split(".")[0] + ".csv"
        if (RAW / csv_name).exists():
            print(f"[skip] {csv_name} already present")
            continue
        print(f"[download] {name}")
        run(["kaggle", "competitions", "download", "-c", COMPETITION, "-f", name, "-p", str(RAW)])
        for f in list(RAW.glob("*.zip")) + list(RAW.glob("*.7z")):
            print(f"[extract] {f.name}")
            extract(f)

    # Some archives unpack into a sub-folder; move CSVs up to data/raw/
    for f in RAW.rglob("*.csv"):
        if f.parent != RAW:
            f.replace(RAW / f.name)

    print("\nFiles in data/raw/:")
    for f in sorted(RAW.glob("*.csv")):
        print(f"  {f.name:28s} {f.stat().st_size / 1e6:10.1f} MB")


if __name__ == "__main__":
    main()
