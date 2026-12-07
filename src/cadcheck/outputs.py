"""Write all outputs of one analysis: JSON report, highlight images, side-by-side, summary text."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from cadcheck.config import Config
from cadcheck.io.adapter import Assembly
from cadcheck.pipeline import Analysis
from cadcheck.render.html_report import write_html
from cadcheck.render.overlay import draw, legend_text, save_jpg, side_by_side


def write_report_json(an: Analysis, path: Path) -> None:
    path.write_text(an.report.model_dump_json(indent=1) + "\n", encoding="utf-8", newline="\n")


def write_outputs(an: Analysis, asm: Assembly, cfg: Config, out: Path) -> dict[str, Path]:
    out.mkdir(parents=True, exist_ok=True)
    tag = an.report.tag
    paths: dict[str, Path] = {}
    paths["json"] = out / f"{tag}_report.json"
    write_report_json(an, paths["json"])
    offsets = {}
    for p in an.report.parts:
        if p.placement is not None:
            offsets[p.stencil] = p.placement.local_offset_px
    real = draw(asm.real_rgb, an.report, an.real_regions, cfg.render, offsets)
    cad_regions = {pr.stencil: pr.region() for pr in an.parts if pr.visible}
    cad_base = asm.cad_rgb if asm.cad_rgb is not None else np.zeros_like(asm.real_rgb)
    cad = draw(cad_base, an.report, cad_regions, cfg.render)
    paths["real"] = out / f"{tag}_real_highlight.jpg"
    paths["cad"] = out / f"{tag}_cad_highlight.jpg"
    paths["side"] = out / f"{tag}_side_by_side.jpg"
    save_jpg(paths["real"], real, cfg.render)
    save_jpg(paths["cad"], cad, cfg.render)
    sbs = side_by_side(cad, real)
    save_jpg(paths["side"], sbs, cfg.render)
    lines = [legend_text(an.report), f"decision model: {an.report.decision_model}"]
    if an.report.registration is not None:
        r = an.report.registration
        lines.append(f"registration: {r.method} dx={r.dx} dy={r.dy} scale={r.scale} rot={r.rotation_deg} deg")
        lines += [f"  note: {n}" for n in r.notes]
    lines.append(f"runtime: {an.runtime_s:.2f} s")
    lines.append("")
    for p in an.report.parts:
        if p.role == "anchor":
            continue
        ev = p.evidence
        extra = (
            ""
            if ev is None
            else (f" chamfer%={ev.chamfer_pct} dL={ev.lum_contrast} sd={ev.texture_sd} p_absent={p.p_absent}")
        )
        mis = " MISPLACED" if p.placement is not None and p.placement.misplaced else ""
        lines.append(f"{p.stencil:3d} {p.status:20s} {p.cls:15s} {p.name[:40]}{extra}{mis}")
    paths["summary"] = out / f"{tag}_summary.txt"
    paths["summary"].write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    paths["html"] = write_html(an.report, asm, cfg, out, an.real_regions, cad_regions, sbs)
    return paths
