from __future__ import annotations

import os
from pathlib import Path

import pytest

from cadcheck.config import Config, load_config

DATA = Path(os.environ.get("CADCHECK_DATA", Path(__file__).resolve().parents[1] / "data" / "AI_sample_CAD"))


@pytest.fixture(scope="session")
def cfg() -> Config:
    return load_config()


@pytest.fixture(scope="session")
def data_dir() -> Path:
    if not (DATA / "Mask_00_00.bmp").exists():
        pytest.skip("AI_sample_CAD dataset not available (set CADCHECK_DATA)")
    return DATA
