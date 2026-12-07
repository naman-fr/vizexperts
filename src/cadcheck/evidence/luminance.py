"""E2: metallic contrast. Mean L* inside the (eroded) part minus mean L* of a surrounding ring."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from cadcheck.config import EvidenceCfg
from cadcheck.evidence.base import Roi, odd, shift_mask


@dataclass(frozen=True)
class LumResult:
    lum_contrast: float
    texture_sd: float
    valid: bool
    core_contrast: float = 0.0


def luminance_contrast(roi: Roi, dx: int, dy: int, cfg: EvidenceCfg) -> LumResult:
    m = shift_mask(roi.mask, dx, dy).astype(np.uint8)
    k_er = cfg.inner_erode_px
    inner = cv2.erode(m, np.ones((k_er, k_er), np.uint8)) > 0
    k = odd(roi.diam * cfg.ring_frac)
    g = cfg.ring_gap_px
    ring = (cv2.dilate(m, np.ones((k, k), np.uint8)) > 0) & (cv2.dilate(m, np.ones((g, g), np.uint8)) == 0)
    if not inner.any() or not ring.any():
        return LumResult(0.0, 0.0, False)
    vals = roi.L[inner]
    ring_mean = float(roi.L[ring].mean())
    # Core = the inner half of the part by distance to its outline. A bolt head is brightest in the middle;
    # an empty hole or a painted-over patch is not, even when a bright washer rim still surrounds it.
    dist = cv2.distanceTransform(m, cv2.DIST_L2, 3)
    core = dist > cfg.core_frac * float(dist.max())
    core_c = float(roi.L[core].mean() - ring_mean) if core.any() else float(vals.mean() - ring_mean)
    return LumResult(float(vals.mean() - ring_mean), float(vals.std()), True, core_c)
