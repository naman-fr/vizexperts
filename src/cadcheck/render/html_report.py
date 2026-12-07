"""Self-contained HTML report: overview, per-part CAD/photo crop pairs and evidence."""

from __future__ import annotations

import base64
from pathlib import Path

import cv2
import numpy as np
from jinja2 import Environment, PackageLoader, select_autoescape
from numpy.typing import NDArray

from cadcheck.config import Config
from cadcheck.io.adapter import Assembly
from cadcheck.mask.sanitise import Region
from cadcheck.render.overlay import downscale

U8 = NDArray[np.uint8]


def data_uri(rgb: U8, quality: int = 85) -> str:
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:  # pragma: no cover
        raise RuntimeError("JPEG encoding failed")
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def crop_with_outline(img: U8, reg: Region, ctx_frac: float, color: tuple[int, int, int]) -> U8:
    H, W = img.shape[:2]
    m = int(max(reg.w, reg.h) * ctx_frac) + 8
    x0, y0 = max(0, reg.x - m), max(0, reg.y - m)
    x1, y1 = min(W, reg.x + reg.w + m), min(H, reg.y + reg.h + m)
    crop = img[y0:y1, x0:x1].copy()
    cnts, _ = cv2.findContours(reg.mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnts = [c + np.array([[reg.x - x0, reg.y - y0]]) for c in cnts]
    cv2.drawContours(crop, cnts, -1, color, max(2, crop.shape[1] // 120))
    return downscale(np.asarray(crop, np.uint8), 240)


def write_html(
    report_obj: object,
    asm: Assembly,
    cfg: Config,
    out: Path,
    real_regions: dict[int, Region],
    cad_regions: dict[int, Region],
    side_by_side: U8,
) -> Path:
    from cadcheck.io.schema import Report

    r = report_obj if isinstance(report_obj, Report) else Report.model_validate(report_obj)
    env = Environment(loader=PackageLoader("cadcheck", "templates"), autoescape=select_autoescape(["html", "j2"]))
    cad = asm.cad_rgb if asm.cad_rgb is not None else np.zeros_like(asm.real_rgb)
    crops: dict[int, tuple[str, str] | None] = {}
    parts = [p for p in r.parts if p.status != "NOT_VISIBLE_IN_VIEW" and p.role == "part"]
    for p in parts:
        rgb = cfg.render.colors.get(p.status, (128, 128, 128))
        col = (int(rgb[0]), int(rgb[1]), int(rgb[2]))
        if p.stencil in real_regions and p.stencil in cad_regions:
            crops[p.stencil] = (
                data_uri(crop_with_outline(cad, cad_regions[p.stencil], cfg.render.crop_context_frac, col)),
                data_uri(crop_with_outline(asm.real_rgb, real_regions[p.stencil], cfg.render.crop_context_frac, col)),
            )
        else:
            crops[p.stencil] = None
    hidden = [p for p in r.parts if p.status == "NOT_VISIBLE_IN_VIEW"]
    html = env.get_template("report.html.j2").render(
        r=r, parts=parts, hidden=hidden, crops=crops, side_by_side=data_uri(downscale(side_by_side, 1600), 80)
    )
    path = out / f"{r.tag}_report.html"
    path.write_text(html, encoding="utf-8", newline="\n")
    return path
