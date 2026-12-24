"""Shared paths and data for the tests."""

import os
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))

# Must be set before matplotlib is imported by the model scripts.
os.environ.setdefault("MPLBACKEND", "Agg")


@pytest.fixture(scope="session")
def root() -> Path:
    return ROOT


@pytest.fixture(scope="session")
def _weekly_file() -> pd.DataFrame:
    return pd.read_csv(
        ROOT / "data/weekly_business_metrics.csv", parse_dates=["week"]
    )


@pytest.fixture
def weekly(_weekly_file) -> pd.DataFrame:
    """The real weekly metrics, as a fresh copy for each test."""
    return _weekly_file.copy()
