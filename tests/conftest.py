"""Shared fixtures: a small synthetic KKBox-like dataset built once per test session (never the real data)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pandas as pd
import pytest

from src import features as F

ROOT = Path(__file__).resolve().parents[1]


def _load_sample_module():
    spec = importlib.util.spec_from_file_location("make_sample_data", ROOT / "scripts" / "make_sample_data.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="session")
def sample_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return _load_sample_module().main(out=tmp_path_factory.mktemp("sample"), n_users=600, seed=0)


@pytest.fixture(scope="session")
def con(sample_dir: Path):
    c = F.connect(sample_dir)
    yield c
    c.close()


@pytest.fixture(scope="session")
def features_df(con) -> pd.DataFrame:
    return F.build_features(con)
