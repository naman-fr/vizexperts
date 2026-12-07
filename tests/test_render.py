from __future__ import annotations

import numpy as np

from cadcheck.config import Config
from cadcheck.io.schema import PartOut, Report, Summary
from cadcheck.mask.sanitise import Region
from cadcheck.render.overlay import draw, legend_text, side_by_side


def _report() -> Report:
    parts = [
        PartOut(stencil=1, name="a", cls="bolt_head", role="part", status="PRESENT", raw_px=400),
        PartOut(stencil=2, name="b", cls="bolt_head", role="part", status="ABSENT", raw_px=400),
        PartOut(stencil=3, name="c", cls="washer", role="part", status="NOT_VISIBLE_IN_VIEW", raw_px=0),
        PartOut(stencil=4, name="box", cls="anchor", role="anchor", status="PRESENT", raw_px=9000),
    ]
    s = Summary(present=1, absent=1, uncertain=0, not_visible_in_view=1, misplaced=0)
    return Report(
        tag="t",
        real="r.png",
        cad=None,
        mask=None,
        image_size=(900, 600),
        decision_model="rules",
        registration=None,
        summary=s,
        parts=parts,
    )


def test_overlay_colour_semantics(cfg: Config) -> None:
    base = np.full((600, 900, 3), 100, np.uint8)
    sq = np.ones((60, 60), bool)
    regions = {1: Region(100, 200, sq), 2: Region(500, 200, sq), 4: Region(0, 0, np.ones((600, 900), bool))}
    img = draw(base, _report(), regions, cfg.render)
    top = img.shape[0] - 600
    absent_centre = img[top + 230, 530]
    assert absent_centre[0] > 130 and absent_centre[1] < 100  # red fill
    present_centre = img[top + 230, 130]
    assert (present_centre == 100).all()  # present parts are outlined, not filled
    present_edge = img[top + 200, 130]
    assert present_edge[1] > 150 and present_edge[0] < 100  # green outline
    assert (img[top + 450, 450] == 100).all()  # anchor not drawn
    assert img.shape[0] > 600  # legend strip added


def test_legend_mentions_hidden_parts() -> None:
    assert "1 parts not visible" in legend_text(_report())


def test_side_by_side_heights() -> None:
    a = np.zeros((100, 150, 3), np.uint8)
    b = np.zeros((200, 300, 3), np.uint8)
    assert side_by_side(a, b).shape[0] == 100


def test_report_schema_roundtrip() -> None:
    r = _report()
    assert Report.model_validate_json(r.model_dump_json()) == r
