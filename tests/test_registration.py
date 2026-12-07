from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from cadcheck.align.local_snap import fit_similarity
from cadcheck.align.register import register
from cadcheck.align.transform import Transform, similarity, translation, warp_region
from cadcheck.config import Config
from cadcheck.evidence.base import WorkImage
from cadcheck.io.adapter import load_assembly
from cadcheck.mask.classes import assign_classes
from cadcheck.mask.sanitise import Region, clean_parts


def test_warp_region_translation_and_scale() -> None:
    r = Region(100, 50, np.ones((20, 30), bool))
    w = warp_region(r, translation(10, -5), 1.0)
    assert (w.x, w.y, w.w, w.h) == (110, 45, 30, 20)
    h = warp_region(r, np.eye(3), 0.5)
    assert abs(h.x - 50) <= 1 and abs(h.w - 15) <= 1


def test_transform_params_roundtrip() -> None:
    t = Transform(H=similarity(1.02, 1.5, 12.0, -7.0))
    dx, dy, s, rot = t.params()
    assert (round(dx, 6), round(dy, 6)) == (12.0, -7.0)
    assert abs(s - 1.02) < 1e-9 and abs(rot - 1.5) < 1e-9
    p = t.apply(np.array([[0.0, 0.0]]))
    assert np.allclose(p, [[12.0, -7.0]])


def test_similarity_fit_rejects_outliers(cfg: Config) -> None:
    rng = np.random.default_rng(1)
    src = rng.uniform(0, 4000, (8, 2))
    H = similarity(1.03, 0.8, 25.0, -40.0)
    dst = src @ H[:2, :2].T + H[:2, 2] + rng.normal(0, 1.0, (8, 2))
    dst[2] += (300, -200)  # displaced part
    dst[5] += (-150, 90)
    fit = fit_similarity(list(range(8)), src, dst, 4000, cfg.registration.constellation)
    assert fit is not None
    assert 2 not in fit.inliers and 5 not in fit.inliers and len(fit.inliers) == 6
    assert abs(fit.scale - 1.03) < 0.002 and abs(fit.rotation_deg - 0.8) < 0.1
    assert fit.residual_px < 3


def test_similarity_fit_needs_enough_parts(cfg: Config) -> None:
    src = np.array([[0.0, 0.0], [100.0, 0.0], [0.0, 100.0]])
    assert fit_similarity([1, 2, 3], src, src, 1000, cfg.registration.constellation) is None


def _case2(data_dir: Path, cfg: Config):  # type: ignore[no-untyped-def]
    case = data_dir / "TestCase2"
    asm = load_assembly(case / "Mask_00_00.bmp", case / "0000.json", case / "BG_00.png")
    h, w = asm.ids.shape
    parts = clean_parts(asm.ids, asm.parts, cfg.mask)
    assign_classes(parts, h * w, cfg.classes)
    pts = np.array([p.region().centroid() for p in parts if p.visible and p.role == "part"])
    return asm, parts, pts


def _map(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
    return cv2.perspectiveTransform(pts.reshape(-1, 1, 2), H).reshape(-1, 2)


@pytest.mark.data
@pytest.mark.slow
@pytest.mark.parametrize(("dx", "dy", "s"), [(36, -22, 1.0), (90, -70, 1.0), (20, 30, 1.01), (-60, 45, 1.0)])
def test_registration_recovers_injected_shift(data_dir: Path, cfg: Config, dx: float, dy: float, s: float) -> None:
    """Warp the case-2 photo by a known similarity; registration must follow it at every visible part."""
    asm, parts, pts = _case2(data_dir, cfg)
    h, w = asm.ids.shape
    base = register(parts, WorkImage.from_rgb(asm.real_rgb, cfg.work), cfg)
    c = np.array([w / 2, h / 2])
    inj = translation(*c) @ similarity(s, 0.0, dx, dy) @ translation(*-c)
    img = cv2.warpPerspective(asm.real_rgb, inj, (w, h), borderMode=cv2.BORDER_REFLECT)
    t = register(parts, WorkImage.from_rgb(img, cfg.work), cfg)
    err = np.abs(_map(t.H, pts) - _map(inj @ base.H, pts)).max()
    assert err <= 6.0  # 0.2 % of the image width
    assert abs(t.params()[2] / base.params()[2] - s) <= 0.01


@pytest.mark.data
def test_registration_falls_back_on_unrelated_photo(data_dir: Path, cfg: Config) -> None:
    """A photo with no assembly in it (pure texture) must not be 'registered' to anything."""
    asm, parts, _ = _case2(data_dir, cfg)
    rng = np.random.default_rng(3)
    noise = rng.integers(0, 255, asm.real_rgb.shape, dtype=np.uint8)
    noise = cv2.GaussianBlur(noise, (0, 0), 2.0)
    t = register(parts, WorkImage.from_rgb(noise, cfg.work), cfg)
    assert t.method == "identity"
    assert np.allclose(t.H, np.eye(3))
    assert any(n.startswith("coarse: rejected") for n in t.notes)  # every decision is logged
