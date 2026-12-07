"""End-to-end analysis of one photo: S1 clean -> S2 register -> S3 evidence -> S4 decide -> report."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from cadcheck.align.register import register
from cadcheck.align.transform import Transform, warp_region
from cadcheck.config import Config, load_class_overrides
from cadcheck.decide.base import Decider
from cadcheck.evidence.base import WorkImage
from cadcheck.evidence.extract import PartFeatures, part_features
from cadcheck.io.adapter import Assembly
from cadcheck.io.schema import EvidenceOut, PartOut, Placement, Registration, Report, Summary
from cadcheck.mask.classes import assign_classes
from cadcheck.mask.sanitise import PartRegion, Region, clean_parts

log = logging.getLogger(__name__)

NOT_VISIBLE_REASON = "no stable pixels in the CAD mask for this camera pose (hidden or occluded); not verifiable"


@dataclass
class Analysis:
    report: Report
    parts: list[PartRegion]
    transform: Transform
    real_regions: dict[int, Region] = field(default_factory=dict)  # registered footprint, full-res photo coords
    features: dict[int, PartFeatures] = field(default_factory=dict)
    runtime_s: float = 0.0


def _r(x: float, n: int = 2) -> float:
    return float(round(x, n))


def _placement(f: PartFeatures | None, cfg: Config) -> Placement | None:
    """Residual placement after full (part-level) registration; the wide snap looks for a displaced part."""
    if f is None:
        return None
    ox, oy = f.offset_full
    d_full = f.diam_work / f.scale
    frac = float(np.hypot(ox, oy) / max(d_full, 1.0))
    misplaced = False
    snapped: float | None = None
    if f.wide_offset_work is not None and f.wide_chamfer_pct is not None:
        wx, wy = f.wide_offset_work
        wfrac = float(np.hypot(wx, wy) / max(f.diam_work, 1.0))
        snapped = _r(f.wide_chamfer_pct)
        misplaced = (
            wfrac > cfg.misplacement.max_offset_frac
            and f.wide_chamfer_pct < cfg.misplacement.max_chamfer_pct
            and f.wide_chamfer_pct < f.chamfer_pct
        )
        if misplaced:
            ox, oy, frac = wx / f.scale, wy / f.scale, wfrac
    return Placement(
        local_offset_px=(_r(ox, 1), _r(oy, 1)),
        offset_frac=_r(frac, 3),
        misplaced=misplaced,
        snapped_chamfer_pct=snapped,
    )


def analyse(asm: Assembly, cfg: Config, decider: Decider, tag: str, use_registration: bool = True) -> Analysis:
    t0 = time.perf_counter()
    h, w = asm.ids.shape
    parts = clean_parts(asm.ids, asm.parts, cfg.mask)
    assign_classes(parts, h * w, cfg.classes, load_class_overrides())
    work = WorkImage.from_rgb(asm.real_rgb, cfg.work)
    tf = register(parts, work, cfg) if (use_registration and cfg.registration.enabled) else Transform()
    an = Analysis(report=None, parts=parts, transform=tf)  # type: ignore[arg-type]
    out: list[PartOut] = []
    for pr in parts:
        base = dict(stencil=pr.stencil, name=pr.meta.name, node_id=pr.meta.node_id, raw_px=pr.raw_px)
        if not pr.visible:
            out.append(
                PartOut(**base, cls="not_visible", role="part", status="NOT_VISIBLE_IN_VIEW", reason=NOT_VISIBLE_REASON)
            )
            continue
        reg = pr.region()
        real_reg = warp_region(reg, tf.H, 1.0)
        an.real_regions[pr.stencil] = real_reg
        reg_work = warp_region(reg, tf.H_global, work.scale)
        anchor = pr.role == "anchor"
        f = part_features(work, reg_work, cfg, anchor=anchor)
        if f is None:
            out.append(
                PartOut(
                    **base,
                    cls=pr.cls,
                    role="anchor" if anchor else "part",
                    status="UNCERTAIN",
                    area_px=reg.area,
                    bbox=reg.bbox,
                    reason="part footprint falls outside the photo",
                )
            )
            continue
        an.features[pr.stencil] = f
        v = decider.decide(f, pr.role, pr.cls)
        out.append(
            PartOut(
                **base,
                cls=pr.cls,
                role="anchor" if anchor else "part",
                status=v.status,  # type: ignore[arg-type]
                p_absent=None if v.p_absent is None else _r(v.p_absent, 4),
                confidence=_r(v.confidence, 3),
                decided_by=v.decided_by,
                area_px=reg.area,
                bbox=reg.bbox,
                evidence=EvidenceOut(
                    chamfer_pct=_r(f.chamfer_pct),
                    lum_contrast=_r(f.lum_contrast, 1),
                    core_contrast=_r(f.core_contrast, 1),
                    texture_sd=_r(f.texture_sd, 1),
                    grad_ratio=_r(f.grad_ratio),
                    edge_density=_r(f.edge_density, 3),
                ),
                placement=None
                if anchor
                else _placement(
                    part_features(work, warp_region(reg, tf.H, work.scale), cfg, wide=cfg.misplacement.enabled), cfg
                ),
            )
        )
    dx, dy, s, rot = tf.params()
    reg_out = Registration(
        method=tf.method,
        matrix=[[_r(float(v), 6) for v in row] for row in np.asarray(tf.H, np.float64)],
        dx=_r(dx, 1),
        dy=_r(dy, 1),
        scale=_r(s, 4),
        rotation_deg=_r(rot, 3),
        anchor_chamfer=None if tf.anchor_chamfer is None else _r(tf.anchor_chamfer),
        residual_px=None if tf.residual_px is None else _r(tf.residual_px),
        stages=tf.stages,
        notes=tf.notes,
    )
    cnt = {
        s_: sum(p.status == s_ and p.role == "part" for p in out)
        for s_ in ("PRESENT", "ABSENT", "UNCERTAIN", "NOT_VISIBLE_IN_VIEW")
    }
    summary = Summary(
        present=cnt["PRESENT"],
        absent=cnt["ABSENT"],
        uncertain=cnt["UNCERTAIN"],
        not_visible_in_view=cnt["NOT_VISIBLE_IN_VIEW"],
        misplaced=sum(bool(p.placement and p.placement.misplaced and p.status != "ABSENT") for p in out),
    )
    an.report = Report(
        tag=tag,
        real=asm.real_path.name,
        cad=asm.cad_path.name if asm.cad_path else None,
        mask=asm.mask_path.name if asm.mask_path else None,
        image_size=(w, h),
        decision_model=decider.name,
        registration=reg_out,
        summary=summary,
        parts=out,
    )
    an.runtime_s = time.perf_counter() - t0
    return an


def default_tag(real: Path, case_root: Path) -> str:
    return f"{case_root.name}_{real.stem}".replace(" ", "_")
