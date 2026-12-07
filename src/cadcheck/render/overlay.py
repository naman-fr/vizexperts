"""S6: highlight images. Green = present, red outline + fill = absent, amber = uncertain.

Hidden (NOT_VISIBLE_IN_VIEW) parts are not drawn but counted in the legend strip. Anchors are not drawn.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

from cadcheck.config import RenderCfg
from cadcheck.io.schema import Report
from cadcheck.mask.sanitise import Region

U8 = NDArray[np.uint8]


def _contours(region: Region) -> list[NDArray[np.int32]]:
    cnts, _ = cv2.findContours(region.mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return [np.asarray(c + np.array([[region.x, region.y]]), np.int32) for c in cnts]


def legend_text(report: Report) -> str:
    s = report.summary
    txt = (
        f"{report.tag}: present {s.present}  ABSENT {s.absent}  uncertain {s.uncertain}"
        f"  | {s.not_visible_in_view} parts not visible from this view"
    )
    if s.misplaced:
        txt += f"  | misplaced {s.misplaced}"
    return txt


def draw(
    base: U8,
    report: Report,
    regions: dict[int, Region],
    cfg: RenderCfg,
    offsets: dict[int, tuple[float, float]] | None = None,
) -> U8:
    """Draw part outlines on a copy of ``base`` (RGB, full resolution) and add the legend strip."""
    img = base.copy()
    W = img.shape[1]
    t = max(3, W // 450)
    fs = W / 1800
    ft = max(2, W // 900)
    for p in report.parts:
        if p.role == "anchor" or p.status == "NOT_VISIBLE_IN_VIEW" or p.stencil not in regions:
            continue
        reg = regions[p.stencil]
        cnts = _contours(reg)
        col = tuple(int(c) for c in cfg.colors[p.status])
        if p.status == "ABSENT":
            ov = img.copy()
            cv2.drawContours(ov, cnts, -1, col, -1)
            img = np.asarray(cv2.addWeighted(ov, cfg.fill_alpha, img, 1 - cfg.fill_alpha, 0), np.uint8)
        cv2.drawContours(img, cnts, -1, col, t)
        cv2.putText(
            img, str(p.stencil), (reg.x, max(30, reg.y - 8)), cv2.FONT_HERSHEY_SIMPLEX, fs, col, ft, cv2.LINE_AA
        )
        if offsets is not None and p.placement is not None and p.placement.misplaced and p.status != "ABSENT":
            mcol = tuple(int(c) for c in cfg.colors["MISPLACED"])
            cx, cy = reg.centroid()
            dx, dy = offsets.get(p.stencil, (0.0, 0.0))
            cv2.arrowedLine(img, (int(cx), int(cy)), (int(cx + dx), int(cy + dy)), mcol, t, cv2.LINE_AA, tipLength=0.25)
            moved = Region(reg.x + int(dx), reg.y + int(dy), reg.mask)
            cv2.drawContours(img, _contours(moved), -1, mcol, max(2, t // 2))
            cv2.putText(
                img,
                "MISPLACED",
                (reg.x, reg.y + reg.h + int(40 * fs)),
                cv2.FONT_HERSHEY_SIMPLEX,
                fs * 0.8,
                mcol,
                ft,
                cv2.LINE_AA,
            )
    bar_h = int(W * 0.045)
    strip = np.zeros((bar_h, W, 3), np.uint8)
    cv2.putText(
        strip,
        legend_text(report),
        (20, int(bar_h * 0.7)),
        cv2.FONT_HERSHEY_SIMPLEX,
        W / 2400,
        (255, 255, 255),
        max(2, W // 1100),
        cv2.LINE_AA,
    )
    return np.vstack([strip, img])


def downscale(img: U8, max_long_side: int) -> U8:
    h, w = img.shape[:2]
    s = min(1.0, max_long_side / max(h, w))
    if s == 1.0:
        return img
    return np.asarray(cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), np.uint8)


def save_jpg(path: Path, rgb: U8, cfg: RenderCfg) -> None:
    small = downscale(rgb, cfg.max_long_side)
    cv2.imwrite(str(path), cv2.cvtColor(small, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, cfg.jpeg_quality])


def side_by_side(cad: U8, real: U8) -> U8:
    h = min(cad.shape[0], real.shape[0])

    def fit(im: U8) -> U8:
        s = h / im.shape[0]
        return np.asarray(cv2.resize(im, (int(im.shape[1] * s), h), interpolation=cv2.INTER_AREA), np.uint8)

    gap = np.full((h, max(8, h // 100), 3), 255, np.uint8)
    return np.hstack([fit(cad), gap, fit(real)])
