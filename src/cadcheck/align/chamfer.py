"""Coarse registration: chamfer matching of the anchor silhouette boundary against photo edges."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray

from cadcheck.align.transform import F64, scale_matrix, translation
from cadcheck.config import RegistrationCfg, WorkCfg

U8 = NDArray[np.uint8]
F32 = NDArray[np.float32]


@dataclass(frozen=True)
class CoarseResult:
    H: F64  # full-res mask -> full-res photo
    chamfer: float  # mean distance (coarse px) of the anchor boundary to the nearest photo edge
    scale: float
    at_range_edge: bool


def edge_distance(gray_small: U8, work: WorkCfg, cap: float) -> F32:
    """Capped distance transform to Canny edges, using the same threshold rule as the evidence stage."""
    gb = np.asarray(cv2.GaussianBlur(gray_small, (0, 0), work.canny_blur_sigma), np.uint8)
    v = float(np.median(gb))
    e = cv2.Canny(
        gb, work.canny_low_gain * v + work.canny_low_offset, work.canny_high_gain * v + work.canny_high_offset
    )
    return np.minimum(cv2.distanceTransform(255 - e, cv2.DIST_L2, 3), cap).astype(np.float32)


def coarse_chamfer(anchor_small: U8, dt: F32, cfg: RegistrationCfg, sc: float) -> CoarseResult:
    """Search scale (about the image origin) and translation; return the best full-resolution homography."""
    w = dt.shape[1]
    T = int(cfg.coarse_translation_frac * w)
    dtp = cv2.copyMakeBorder(dt, T, T, T, T, cv2.BORDER_CONSTANT, value=float(cfg.coarse_dt_cap))
    best: tuple[float, float, float, float] | None = None
    for s in cfg.coarse_scales:
        mm = cv2.resize(anchor_small, None, fx=s, fy=s, interpolation=cv2.INTER_NEAREST)
        b = cv2.morphologyEx(mm, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
        x, y, bw, bh = cv2.boundingRect(b)
        if bw == 0 or bh == 0 or bw >= dtp.shape[1] or bh >= dtp.shape[0]:
            continue
        tpl = b[y : y + bh, x : x + bw].astype(np.float32)
        n = max(float(tpl.sum()), 1.0)
        r = cv2.matchTemplate(dtp, tpl, cv2.TM_CCORR) / n
        iy, ix = np.unravel_index(int(np.argmin(r)), r.shape)
        val = float(r[iy, ix])
        if best is None or val < best[0]:
            best = (val, s, float(ix - T - x), float(iy - T - y))
    if best is None:
        return CoarseResult(np.eye(3), float("inf"), 1.0, True)
    val, s, dx, dy = best
    # small coords: p_s' = s * p_s + d ; full coords: p = p_s / sc
    H = scale_matrix(1 / sc) @ translation(dx, dy) @ scale_matrix(s) @ scale_matrix(sc)
    edge = s in (min(cfg.coarse_scales), max(cfg.coarse_scales))
    return CoarseResult(np.asarray(H, np.float64), val, s, edge)
