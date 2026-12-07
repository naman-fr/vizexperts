from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from cadcheck.io.adapter import DataError, discover, load_mask_ids, load_parts, match_mask_to_image


def _write_case(root: Path, key: str = "whatever.bmp", crlf: bool = False) -> None:
    ids = np.zeros((40, 60, 3), np.uint8)
    ids[10:30, 10:30, 0] = 5
    Image.fromarray(ids).save(root / "Mask_00_00.bmp")
    Image.fromarray(np.full((40, 60, 3), 90, np.uint8)).save(root / "BG_00.png")
    Image.fromarray(np.zeros((40, 60, 3), np.uint8)).save(root / "FG_00.png")
    txt = json.dumps({key: [{"NodeId": 1, "Name": "bolt", "StencilValue": 5}]}, indent=1)
    if crlf:
        txt = txt.replace("\n", "\r\n")
    (root / "0000.json").write_bytes(txt.encode())


def test_discover_by_pattern(tmp_path: Path) -> None:
    _write_case(tmp_path)
    f = discover(tmp_path)
    assert f.mask.name == "Mask_00_00.bmp"
    assert f.cad is not None and f.cad.name == "FG_00.png"
    assert [p.name for p in f.reals] == ["BG_00.png"]


def test_json_key_ignored_and_crlf(tmp_path: Path) -> None:
    _write_case(tmp_path, key="0000_00.bmp", crlf=True)
    parts = load_parts(tmp_path / "0000.json")
    assert parts[0].stencil == 5 and parts[0].name == "bolt" and parts[0].node_id == "1"


def test_json_rejects_two_keys(tmp_path: Path) -> None:
    (tmp_path / "x.json").write_text(json.dumps({"a": [], "b": []}))
    with pytest.raises(DataError):
        load_parts(tmp_path / "x.json")


def test_json_rejects_duplicate_ids(tmp_path: Path) -> None:
    item = {"NodeId": 1, "Name": "a", "StencilValue": 3}
    (tmp_path / "x.json").write_text(json.dumps({"k": [item, item]}))
    with pytest.raises(DataError):
        load_parts(tmp_path / "x.json")


def test_r_channel_extraction(tmp_path: Path) -> None:
    _write_case(tmp_path)
    ids = load_mask_ids(tmp_path / "Mask_00_00.bmp")
    assert ids.shape == (40, 60) and set(np.unique(ids)) == {0, 5}


def test_nonzero_gb_raises(tmp_path: Path) -> None:
    a = np.zeros((10, 10, 3), np.uint8)
    a[2, 2] = (4, 1, 0)
    Image.fromarray(a).save(tmp_path / "m.bmp")
    with pytest.raises(DataError):
        load_mask_ids(tmp_path / "m.bmp")


def test_resolution_mismatch_nearest() -> None:
    ids = np.zeros((30, 40), np.uint8)
    ids[10:20, 10:20] = 7
    up = match_mask_to_image(ids, (80, 60), 0.01)
    assert up.shape == (60, 80) and set(np.unique(up)) == {0, 7}


def test_resolution_mismatch_aspect_fails() -> None:
    with pytest.raises(DataError):
        match_mask_to_image(np.zeros((30, 40), np.uint8), (80, 80), 0.01)


def test_missing_dir() -> None:
    with pytest.raises(DataError):
        discover(Path("does/not/exist"))
