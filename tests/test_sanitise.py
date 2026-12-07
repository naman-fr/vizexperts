from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from cadcheck.config import Config, MaskCfg
from cadcheck.io.adapter import PartMeta, load_mask_ids, load_parts
from cadcheck.mask.classes import assign_classes, classify_shape
from cadcheck.mask.sanitise import Region, clean_parts, shape_of, union

CFG = MaskCfg(open_frac=0.0016, open_min_px=3, min_area_frac=2.5e-5)


def _parts(*ids: int) -> list[PartMeta]:
    return [PartMeta(stencil=i, name=f"p{i}") for i in ids]


def test_blended_border_removed_true_part_kept() -> None:
    ids = np.zeros((400, 400), np.uint8)
    ids[50:350, 50:350] = 2  # big anchor
    ids[49, 50:350] = 1  # 1-px anti-aliasing border between 0 and 2 -> label 1
    ids[50:350, 349] = 1
    ids[150:170, 150:170] = 9  # true 20x20 part
    out = {p.stencil: p for p in clean_parts(ids, _parts(1, 2, 9), CFG)}
    assert not out[1].visible
    assert out[1].raw_px > 0
    assert out[9].visible and out[9].region().area >= 392  # opening rounds the 4 corners only
    assert out[9].region().bbox == (150, 150, 20, 20)


def test_label_bleed_scattered_slivers_not_visible() -> None:
    rng = np.random.default_rng(0)
    ids = np.zeros((600, 800), np.uint8)
    ids[100:500, 100:700] = 2
    ys, xs = rng.integers(0, 600, 300), rng.integers(0, 800, 300)
    ids[ys, xs] = 4  # scattered single pixels across the image
    out = {p.stencil: p for p in clean_parts(ids, _parts(2, 4), CFG)}
    assert out[2].visible and not out[4].visible


def test_split_part_keeps_all_components() -> None:
    ids = np.zeros((300, 300), np.uint8)
    ids[50:80, 50:80] = 6
    ids[50:80, 150:180] = 6
    pr = clean_parts(ids, _parts(6), CFG)[0]
    assert len(pr.components) == 2
    assert pr.region().area >= 1780


def test_region_paste_and_union() -> None:
    a = Region(2, 3, np.ones((4, 5), bool))
    b = Region(10, 1, np.ones((2, 2), bool))
    u = union([a, b])
    assert u.bbox == (2, 1, 10, 6) and u.area == 24
    full = u.paste((20, 20))
    assert full.sum() == 24 and full[3, 2] and full[1, 10]
    edge = Region(-2, -2, np.ones((4, 4), bool)).paste((10, 10))
    assert edge.sum() == 4


def _draw(kind: str) -> Region:
    m = np.zeros((300, 300), np.uint8)
    if kind == "ring":
        cv2.circle(m, (150, 150), 100, 1, -1)
        cv2.circle(m, (150, 150), 70, 0, -1)
        m[150:, :] = 0  # crescent: lower half hidden by a bolt head
    elif kind == "hex":
        pts = np.array([[150 + 80 * np.cos(a), 150 + 80 * np.sin(a)] for a in np.arange(6) * np.pi / 3], np.int32)
        cv2.fillPoly(m, [pts], 1)
    elif kind == "bar":
        m[20:280, 140:165] = 1
    elif kind == "blob":
        cv2.ellipse(m, (150, 150), (60, 30), 0, 0, 360, 1, -1)
    return Region(0, 0, m.astype(bool))


@pytest.mark.parametrize(
    ("kind", "expected"),
    [("ring", "washer"), ("hex", "bolt_head"), ("bar", "side_fastener"), ("blob", "small_fastener")],
)
def test_geometric_classes(kind: str, expected: str, cfg: Config) -> None:
    assert classify_shape(shape_of(_draw(kind)), 4000 * 3000, cfg.classes) == expected


def test_anchor_by_area(cfg: Config) -> None:
    assert classify_shape(shape_of(_draw("hex")), 300 * 300, cfg.classes) == "anchor"


def test_override_by_stencil_and_regex(cfg: Config) -> None:
    ids = np.zeros((3000, 4000), np.uint8)
    ids[100:180, 100:180] = 3
    ids[500:580, 500:580] = 4
    parts = clean_parts(ids, [PartMeta(3, "a"), PartMeta(4, "special washer")], cfg.mask)
    assign_classes(parts, ids.size, cfg.classes, {"stencil:3": "small_fastener", "(?i)washer": "washer"})
    assert [p.cls for p in parts] == ["small_fastener", "washer"]
    with pytest.raises(ValueError):
        assign_classes(parts, ids.size, cfg.classes, {"stencil:3": "bogus"})


@pytest.mark.data
@pytest.mark.parametrize(("sub", "n_visible", "n_hidden"), [("", 14, 18), ("TestCase2", 8, 24)])
def test_visibility_counts_on_data(data_dir: Path, cfg: Config, sub: str, n_visible: int, n_hidden: int) -> None:
    case = data_dir / sub if sub else data_dir
    ids = load_mask_ids(case / "Mask_00_00.bmp")
    parts = clean_parts(ids, load_parts(case / "0000.json"), cfg.mask)
    assert sum(p.visible for p in parts) == n_visible
    assert sum(not p.visible for p in parts) == n_hidden


@pytest.mark.data
def test_washers_found_by_shape_not_name(data_dir: Path, cfg: Config) -> None:
    ids = load_mask_ids(data_dir / "Mask_00_00.bmp")
    parts = clean_parts(ids, load_parts(data_dir / "0000.json"), cfg.mask)
    assign_classes(parts, ids.size, cfg.classes)
    by_cls: dict[str, list[int]] = {}
    for p in parts:
        by_cls.setdefault(p.cls, []).append(p.stencil)
    assert by_cls["washer"] == [6, 7, 8, 9, 10]
    assert by_cls["bolt_head"] == [22, 23, 24, 25, 26]
    assert by_cls["anchor"] == [2]
