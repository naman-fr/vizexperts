"""Compute the CPU evidence (E1-E3) for one part."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from cadcheck.config import Config
from cadcheck.evidence.base import WorkImage, build_roi
from cadcheck.evidence.edge import local_snap
from cadcheck.evidence.luminance import luminance_contrast
from cadcheck.evidence.texture import texture
from cadcheck.mask.sanitise import Region

# Order matters: it is the feature order of the calibrated model.
FEATURES: tuple[str, ...] = (
    "chamfer_pct",
    "lum_contrast",
    "core_contrast",
    "texture_sd",
    "grad_ratio",
    "edge_density",
)


@dataclass
class PartFeatures:
    chamfer_pct: float
    chamfer0_pct: float
    lum_contrast: float
    core_contrast: float
    texture_sd: float
    grad_ratio: float
    edge_density: float
    offset_work: tuple[int, int]
    scale: float
    diam_work: float
    valid: bool
    wide_offset_work: tuple[int, int] | None = None
    wide_chamfer_pct: float | None = None

    def vector(self) -> NDArray[np.float64]:
        return np.array([getattr(self, f) for f in FEATURES], np.float64)

    @property
    def offset_full(self) -> tuple[float, float]:
        return self.offset_work[0] / self.scale, self.offset_work[1] / self.scale

    def as_dict(self) -> dict[str, float]:
        return {f: float(getattr(self, f)) for f in FEATURES}


def part_features(
    work: WorkImage, region_work: Region, cfg: Config, anchor: bool = False, wide: bool = False
) -> PartFeatures | None:
    """Evidence for one part whose expected footprint ``region_work`` is in working-image coordinates."""
    ev = cfg.evidence
    diam = float(np.sqrt(4.0 * max(region_work.area, 1) / np.pi))
    frac = ev.anchor_search_frac if anchor else ev.search_frac
    radius = int(max(ev.search_min_px, frac * diam))
    ring = int(diam * max(ev.ring_frac, ev.grad_ring_frac) / 2) + ev.ring_gap_px
    roi = build_roi(work, region_work, radius + ring)
    if roi is None:
        return None
    snap = local_snap(roi, radius)
    lum = luminance_contrast(roi, snap.dx, snap.dy, ev)
    tex = texture(roi, snap.dx, snap.dy, ev)
    pf = PartFeatures(
        chamfer_pct=snap.chamfer_pct,
        chamfer0_pct=snap.chamfer0_pct,
        lum_contrast=lum.lum_contrast,
        core_contrast=lum.core_contrast,
        texture_sd=lum.texture_sd,
        grad_ratio=tex.grad_ratio,
        edge_density=tex.edge_density,
        offset_work=(snap.dx, snap.dy),
        scale=work.scale,
        diam_work=roi.diam,
        valid=lum.valid and tex.valid,
    )
    if wide and not anchor:
        wr = int(max(ev.search_min_px, cfg.misplacement.search_frac * diam))
        wroi = build_roi(work, region_work, wr + ring)
        if wroi is not None:
            ws = local_snap(wroi, wr)
            pf.wide_offset_work = (ws.dx, ws.dy)
            pf.wide_chamfer_pct = ws.chamfer_pct
    return pf
