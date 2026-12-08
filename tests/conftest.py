from pathlib import Path

import pytest

from fap import config

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def cfg():
    return config.load(ROOT)
