from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image
from typer.testing import CliRunner

from cadcheck.cli import app


def _case(root: Path) -> None:
    h, w = 600, 800
    yy, xx = np.mgrid[:h, :w]
    ids = np.zeros((h, w, 3), np.uint8)
    ids[100:500, 150:650, 0] = 2
    ids[(yy - 300) ** 2 + (xx - 300) ** 2 < 40**2, 0] = 7
    ids[(yy - 300) ** 2 + (xx - 500) ** 2 < 40**2, 0] = 8
    Image.fromarray(ids).save(root / "Mask_00_00.bmp")
    real = np.full((h, w, 3), 60, np.uint8)
    real[100:500, 150:650] = 120
    real[(yy - 300) ** 2 + (xx - 300) ** 2 < 40**2] = 220  # part 7 present, part 8 missing
    Image.fromarray(real).save(root / "BG_00.png")
    Image.fromarray((ids > 0).astype(np.uint8) * 90).save(root / "FG_00.png")
    parts = [{"NodeId": i, "Name": n, "StencilValue": i} for i, n in [(2, "box"), (7, "a"), (8, "b"), (9, "hidden")]]
    (root / "0000.json").write_text(json.dumps({"k": parts}))


def test_inspect_and_run(tmp_path: Path) -> None:
    _case(tmp_path)
    r = CliRunner().invoke(app, ["inspect", "--case", str(tmp_path)])
    assert r.exit_code == 0, r.output
    assert "not visible in this view: 1" in r.output
    out = tmp_path / "out"
    r = CliRunner().invoke(app, ["run", "--case", str(tmp_path), "--out", str(out), "--rules", "--tag", "t"])
    assert r.exit_code == 0, r.output
    for suffix in (
        "report.json",
        "real_highlight.jpg",
        "cad_highlight.jpg",
        "side_by_side.jpg",
        "report.html",
        "summary.txt",
    ):
        assert (out / f"t_{suffix}").exists(), suffix
    assert "t_report.html" in (out / "index_t.html").read_text()
    rep = json.loads((out / "t_report.json").read_text())
    st = {p["stencil"]: p["status"] for p in rep["parts"]}
    assert st[9] == "NOT_VISIBLE_IN_VIEW"
    assert st[8] != "PRESENT"


def test_run_requires_inputs() -> None:
    r = CliRunner().invoke(app, ["run"])
    assert r.exit_code != 0
