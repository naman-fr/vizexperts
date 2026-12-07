"""E3: texture. Gradient energy inside the part relative to its surroundings, and edge density."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from cadcheck.config import EvidenceCfg
from cadcheck.evidence.base import Roi, odd, shift_mask


@dataclass(frozen=True)
class TextureResult:
    grad_ratio: float
    edge_density: float
    valid: bool


def texture(roi: Roi, dx: int, dy: int, cfg: EvidenceCfg) -> TextureResult:
    m = shift_mask(roi.mask, dx, dy).astype(np.uint8)
    inner = cv2.erode(m, np.ones((3, 3), np.uint8)) > 0
    k = odd(roi.diam * cfg.grad_ring_frac)
    g = cfg.grad_gap_px
    ring = (cv2.dilate(m, np.ones((k, k), np.uint8)) > 0) & (cv2.dilate(m, np.ones((g, g), np.uint8)) == 0)
    if not inner.any() or not ring.any():
        return TextureResult(0.0, 0.0, False)
    mi = float(roi.mag[inner].mean())
    mr = float(roi.mag[ring].mean())
    return TextureResult(mi / (mr + 1e-6), float((roi.edges[inner] > 0).mean()), True)
