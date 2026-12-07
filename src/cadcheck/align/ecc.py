"""Refinement: translation ECC of the anchor boundary on the photo's edge-proximity map.

Only pixels within a band around the CAD anchor boundary take part, so background clutter (bedsheet
pattern, laptop) far from the housing does not pull the solution. A full affine ECC did not converge on
the cluttered case-1 photo; translation is what the data supports.
"""

from __future__ import annotations

import logging

import cv2
import numpy as np
from numpy.typing import NDArray

from cadcheck.align.transform import F64
from cadcheck.config import EccCfg

log = logging.getLogger(__name__)
F32 = NDArray[np.float32]
U8 = NDArray[np.uint8]


def proximity(dt: F32, sigma: float) -> F32:
    """Smooth edge-proximity image (1 on an edge, decaying with distance)."""
    return np.asarray(np.exp(-dt / max(sigma, 1e-3)), np.float32)


def ecc_translation(anchor_dt: F32, photo_dt: F32, init: F64, cfg: EccCfg) -> tuple[F64, float] | None:
    """Translation W with anchor(x) ~ photo(x + t), starting from ``init`` (3x3, coarse coords)."""
    tpl = proximity(anchor_dt, cfg.sigma_px)
    img = proximity(photo_dt, cfg.sigma_px)
    mask: U8 = (anchor_dt < cfg.band_sigmas * cfg.sigma_px).astype(np.uint8)
    warp = np.array([[1, 0, init[0, 2]], [0, 1, init[1, 2]]], np.float32)
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, cfg.max_iters, cfg.eps)
    try:
        cc, res = cv2.findTransformECC(tpl, img, warp, cv2.MOTION_TRANSLATION, crit, mask, cfg.gauss_size)
        warp = np.asarray(res, np.float32)
    except cv2.error as e:
        log.info("ECC did not converge: %s", str(e).strip().splitlines()[-1])
        return None
    out = np.array(init, np.float64).copy()
    out[0, 2], out[1, 2] = float(warp[0, 2]), float(warp[1, 2])
    return out, float(cc)
