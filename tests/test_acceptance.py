from __future__ import annotations

import os
from functools import cache
from pathlib import Path

import pytest

from cadcheck.config import Config, config_dir, load_config
from cadcheck.decide.base import Decider, RulesDecider
from cadcheck.decide.fusion import Calibration, FusionDecider
from cadcheck.io.adapter import Assembly, load_assembly
from cadcheck.pipeline import Analysis, analyse
from tests.acceptance import ACCEPTANCE, check

pytestmark = [pytest.mark.data, pytest.mark.slow]


@cache
def _asm(data: str, sub: str, photo: str) -> Assembly:
    case = Path(data) / sub if sub else Path(data)
    return load_assembly(case / "Mask_00_00.bmp", case / "0000.json", case / photo, case / "FG_00.png")


def run_one(data_dir: Path, cfg: Config, decider: Decider, sub: str, photo: str) -> Analysis:
    return analyse(_asm(str(data_dir), sub, photo), cfg, decider, f"{sub or 'c1'}_{photo}")


@pytest.mark.parametrize(("sub", "photo", "absent", "present", "_na", "ambiguous"), ACCEPTANCE)
def test_rules_fallback_acceptance(
    data_dir: Path,
    cfg: Config,
    sub: str,
    photo: str,
    absent: set[int],
    present: set[int],
    _na: None,
    ambiguous: set[int],
) -> None:
    an = run_one(data_dir, cfg, RulesDecider(cfg.rules), sub, photo)
    status = {p.stencil: p.status for p in an.report.parts}
    assert check(sub, absent, present, ambiguous, status) == []


def test_hidden_parts_never_absent(data_dir: Path, cfg: Config) -> None:
    an = run_one(data_dir, cfg, RulesDecider(cfg.rules), "TestCase2", "BG_00.png")
    for p in an.report.parts:
        if p.raw_px == 0 or p.cls == "not_visible":
            assert p.status == "NOT_VISIBLE_IN_VIEW"


def test_deterministic_json(data_dir: Path) -> None:
    cfg = load_config()
    a = run_one(data_dir, cfg, RulesDecider(cfg.rules), "TestCase2", "BG_00.png").report.model_dump_json()
    b = run_one(data_dir, cfg, RulesDecider(cfg.rules), "TestCase2", "BG_00.png").report.model_dump_json()
    assert a == b


@pytest.mark.skipif(os.environ.get("CI") == "true", reason="dataset is not in CI")
def test_washers_on_unedited_image_not_absent(data_dir: Path, cfg: Config) -> None:
    an = run_one(data_dir, cfg, RulesDecider(cfg.rules), "", "BG_00.png")
    for p in an.report.parts:
        if p.cls in ("washer", "small_fastener"):
            assert p.status != "ABSENT"


@pytest.mark.parametrize(("sub", "photo", "absent", "present", "_na", "ambiguous"), ACCEPTANCE)
def test_calibrated_model_never_confidently_wrong(
    data_dir: Path,
    cfg: Config,
    sub: str,
    photo: str,
    absent: set[int],
    present: set[int],
    _na: None,
    ambiguous: set[int],
) -> None:
    """The shipped calibration may abstain (UNCERTAIN) but must not call a present part ABSENT or an
    absent part PRESENT, and must keep the hidden-part counts."""
    cal_path = config_dir() / "calibration.json"
    if not cal_path.exists():
        pytest.skip("no configs/calibration.json")
    an = run_one(data_dir, cfg, FusionDecider(Calibration.load(cal_path), cfg.rules), sub, photo)
    status = {p.stencil: p.status for p in an.report.parts}
    for s in absent:
        assert status[s] in ("ABSENT", "UNCERTAIN"), (s, status[s])
    for s, st in status.items():
        if st == "ABSENT":
            assert s in absent or s in ambiguous, s
    errs = [e for e in check(sub, set(), set(), set(), status) if e.startswith("NOT_VISIBLE")]
    assert errs == []
