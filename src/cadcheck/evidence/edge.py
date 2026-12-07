"""E1: edge fit. Chamfer distance of the expected part boundary to real Canny edges, with a local search."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray

from cadcheck.evidence.base import Roi


@dataclass(frozen=True)
class SnapResult:
    dx: int  # best offset in working px
    dy: int
    chamfer_px: float
    chamfer_pct: float  # % of equivalent diameter (lower = better fit)
    chamfer0_pct: float  # at zero offset


def boundary(mask: NDArray[np.bool_]) -> NDArray[np.uint8]:
    m = mask.astype(np.uint8)
    return np.asarray(cv2.morphologyEx(m, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)), np.uint8)


def local_snap(roi: Roi, radius: int) -> SnapResult:
    """Slide the part boundary over the distance transform within +-radius and return the best fit."""
    x, y, w, h = roi.bbox
    tpl = boundary(roi.mask)[y : y + h, x : x + w].astype(np.float32)
    n = max(float(tpl.sum()), 1.0)
    H, W = roi.dt.shape
    x0, y0 = max(0, x - radius), max(0, y - radius)
    x1, y1 = min(W, x + w + radius), min(H, y + h + radius)
    win = roi.dt[y0:y1, x0:x1]
    res = cv2.matchTemplate(win, tpl, cv2.TM_CCORR) / n
    iy, ix = np.unravel_index(int(np.argmin(res)), res.shape)
    best = float(res[iy, ix])
    zero = float(res[min(res.shape[0] - 1, y - y0), min(res.shape[1] - 1, x - x0)])
    d = max(roi.diam, 1.0)
    return SnapResult(
        dx=int(x0 + ix - x),
        dy=int(y0 + iy - y),
        chamfer_px=best,
        chamfer_pct=best / d * 100.0,
        chamfer0_pct=zero / d * 100.0,
    )
