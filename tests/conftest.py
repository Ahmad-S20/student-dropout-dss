"""Shared test setup: make `from src...` work and load the data once."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # project root

from src.data import load_raw, prepare, get_split  # noqa: E402


@pytest.fixture(scope="session")
def raw():
    return load_raw()


@pytest.fixture(scope="session")
def prepared(raw):
    return prepare(raw)


@pytest.fixture(scope="session")
def split():
    return get_split()
