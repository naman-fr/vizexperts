from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from cadcheck.config import Config
from cadcheck.decide.calibrate import calibrate, conformal_thresholds
from cadcheck.decide.fusion import Calibration, FusionDecider, verdict_from_p
from cadcheck.eval.metrics import Row, summarise
from cadcheck.eval.synth_negatives import Sample, generate
from cadcheck.evidence.base import WorkImage
from cadcheck.evidence.extract import PartFeatures
from cadcheck.mask.sanitise import Region


def _pf(ch: float, dl: float, sd: float, gr: float = 1.5, ed: float = 0.04) -> PartFeatures:
    return PartFeatures(ch, ch, dl, sd, gr, ed, (0, 0), 0.5, 80.0, True)


def _toy_samples(n_parts: int = 8, per: int = 30, seed: int = 0) -> list[Sample]:
    rng = np.random.default_rng(seed)
    out = []
    for part in range(n_parts):
        for i in range(per):
            lab = int(i % 2)
            if lab:
                f = _pf(rng.normal(22, 3), rng.normal(-5, 4), rng.normal(9, 3))
            else:
                f = _pf(rng.normal(7, 2), rng.normal(25, 6), rng.normal(27, 4))
            out.append(Sample("toy", part, "bolt_head", "remove" if lab else "present", lab, f))
    return out


def test_conformal_thresholds_bound_error_rates() -> None:
    rng = np.random.default_rng(0)
    pa = rng.beta(5, 2, 400)  # P(absent) on absent samples
    pp = rng.beta(2, 5, 400)
    lo, hi = conformal_thresholds(pa, pp, 0.05, 0.05)
    assert lo <= hi
    assert np.mean(pa <= lo) <= 0.05 + 1e-9
    assert np.mean(pp >= hi) <= 0.05 + 1e-9


def test_conformal_thresholds_separable_collapse() -> None:
    lo, hi = conformal_thresholds(np.full(50, 0.9), np.full(50, 0.1), 0.05, 0.05)
    assert lo == hi and 0.1 < lo < 0.9


def test_verdict_bands() -> None:
    assert verdict_from_p(0.99, 0.2, 0.8, "g").status == "ABSENT"
    assert verdict_from_p(0.01, 0.2, 0.8, "g").status == "PRESENT"
    assert verdict_from_p(0.5, 0.2, 0.8, "g").status == "UNCERTAIN"


def test_calibrate_separable_toy_and_roundtrip(cfg: Config, tmp_path: Path) -> None:
    cal = calibrate(_toy_samples(), cfg, "toy")
    assert "bolt_head" in cal.models and "bolt_head" in cal.thresholds
    oof = cal.meta["out_of_fold"]["bolt_head"]
    assert oof["missed_absent"] <= 0.05 and oof["false_alarm"] <= 0.05
    p = tmp_path / "cal.json"
    cal.save(p)
    cal2 = Calibration.load(p)
    dec = FusionDecider(cal2, cfg.rules)
    assert dec.decide(_pf(25, -8, 7), "part", "bolt_head").status == "ABSENT"
    assert dec.decide(_pf(6, 30, 28), "part", "bolt_head").status == "PRESENT"
    cal2.save(tmp_path / "again.json")
    assert p.read_text() == (tmp_path / "again.json").read_text()  # stable serialisation


def test_unseen_class_and_out_of_range_are_uncertain(cfg: Config) -> None:
    dec = FusionDecider(calibrate(_toy_samples(), cfg, "toy"), cfg.rules)
    v = dec.decide(_pf(25, -8, 7), "part", "washer")
    assert v.status == "UNCERTAIN" and v.decided_by.endswith("unseen_class")
    w = dec.decide(_pf(300, 200, 150, 40, 0.9), "part", "bolt_head")
    assert w.status == "UNCERTAIN" and w.decided_by.endswith("out_of_range")


def test_calibrate_rejects_single_label(cfg: Config) -> None:
    s = [x for x in _toy_samples() if x.label == 0]
    with pytest.raises(ValueError):
        calibrate(s, cfg, "toy")


def test_generator_labels_and_features(cfg: Config) -> None:
    rng = np.random.default_rng(0)
    img = np.clip(rng.normal(110, 6, (600, 800, 3)), 0, 255).astype(np.uint8)
    cv2.circle(img, (400, 300), 45, (210, 210, 215), -1)  # bright metal head on grey plate
    cv2.circle(img, (400, 300), 45, (40, 40, 40), 3)
    work = WorkImage.from_small(img, 1.0, cfg.work)
    m = np.zeros((600, 800), np.uint8)
    cv2.circle(m, (400, 300), 45, 1, -1)
    x, y, w, h = cv2.boundingRect(m)
    reg = Region(x, y, m[y : y + h, x : x + w].astype(bool))
    samples = generate("toy", img, work, [(1, "bolt_head", reg)], cfg, seed=1)
    assert {s.kind for s in samples} >= {"present", "remove", "flat", "degrade", "hole"}
    pres = [s.features for s in samples if s.label == 0]
    absn = [s.features for s in samples if s.label == 1]
    assert np.median([f.lum_contrast for f in pres]) > np.median([f.lum_contrast for f in absn])
    assert np.median([f.chamfer_pct for f in pres]) < np.median([f.chamfer_pct for f in absn])


def test_metrics_counts() -> None:
    rows = [
        Row("p", 1, "c", 1, "ABSENT"),
        Row("p", 2, "c", 1, "UNCERTAIN"),
        Row("p", 3, "c", 0, "PRESENT"),
        Row("p", 4, "c", 0, "ABSENT"),
    ]
    s = summarise(rows, n_boot=50)
    assert (s["tp"], s["fn"], s["fp"], s["uncertain"]) == (1, 0, 1, 1)
    assert s["recall_absent"] == 0.5 and s["false_alarm"] == 0.5
