"""Shared evidence plumbing: the working image and per-part regions of interest."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray

from cadcheck.config import WorkCfg
from cadcheck.mask.sanitise import Region

F32 = NDArray[np.float32]
U8 = NDArray[np.uint8]


@dataclass(frozen=True)
class Evidence:
    """One named piece of evidence. ``valid`` is False when the cue could not be computed."""

    name: str
    value: float
    valid: bool = True


def working_scale(w: int, h: int, max_long_side: int) -> float:
    return min(1.0, max_long_side / max(w, h))


@dataclass
class WorkImage:
    """The photo at working resolution plus global edge thresholds (computed once per image)."""

    scale: float
    gray: F32  # blurred grey level
    L: F32  # CIE L* (0-255 OpenCV scale)
    canny_lo: float
    canny_hi: float
    cfg: WorkCfg

    @classmethod
    def from_rgb(cls, rgb: U8, cfg: WorkCfg) -> WorkImage:
        h, w = rgb.shape[:2]
        sc = working_scale(w, h, cfg.max_long_side)
        small = (
            rgb
            if sc == 1.0
            else np.asarray(cv2.resize(rgb, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA), np.uint8)
        )
        return cls.from_small(small, sc, cfg)

    @classmethod
    def from_small(cls, small: U8, sc: float, cfg: WorkCfg) -> WorkImage:
        g = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
        gb = np.asarray(cv2.GaussianBlur(g, (0, 0), cfg.canny_blur_sigma), np.uint8)
        v = float(np.median(gb))
        L = cv2.cvtColor(small, cv2.COLOR_RGB2LAB)[..., 0].astype(np.float32)
        return cls(
            scale=sc,
            gray=gb.astype(np.float32),
            L=L,
            canny_lo=cfg.canny_low_gain * v + cfg.canny_low_offset,
            canny_hi=cfg.canny_high_gain * v + cfg.canny_high_offset,
            cfg=cfg,
        )

    @property
    def shape(self) -> tuple[int, int]:
        h, w = self.gray.shape
        return h, w


@dataclass
class Roi:
    """A crop of the working image around one part, with edge maps computed on the crop."""

    x0: int
    y0: int
    gray: F32
    L: F32
    edges: U8
    mag: F32
    dt: F32
    mask: NDArray[np.bool_]  # expected part footprint in crop coordinates (same size as crop)
    bbox: tuple[int, int, int, int]  # expected footprint bbox in crop coordinates
    diam: float


def build_roi(work: WorkImage, part: Region, margin: int) -> Roi | None:
    """Crop the working image around ``part`` (already in working coordinates) and compute edge maps.

    Canny thresholds are the global ones of the full working image, so a crop gives the same edges as
    the full image away from the crop border (which is padded by ``roi_pad``).
    """
    H, W = work.shape
    pad = margin + work.cfg.roi_pad
    x0, y0 = max(0, part.x - pad), max(0, part.y - pad)
    x1, y1 = min(W, part.x + part.w + pad), min(H, part.y + part.h + pad)
    if x1 - x0 < 8 or y1 - y0 < 8 or part.area == 0:
        return None
    g = work.gray[y0:y1, x0:x1]
    g8 = np.clip(g, 0, 255).astype(np.uint8)
    edges = np.asarray(cv2.Canny(g8, work.canny_lo, work.canny_hi), np.uint8)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    dt = np.minimum(cv2.distanceTransform(255 - edges, cv2.DIST_L2, 3), work.cfg.dt_cap).astype(np.float32)
    m = np.zeros((y1 - y0, x1 - x0), bool)
    px0, py0 = part.x - x0, part.y - y0
    sx0, sy0 = max(0, -px0), max(0, -py0)
    ex0, ey0 = max(0, px0), max(0, py0)
    ex1, ey1 = min(m.shape[1], px0 + part.w), min(m.shape[0], py0 + part.h)
    m[ey0:ey1, ex0:ex1] = part.mask[sy0 : sy0 + ey1 - ey0, sx0 : sx0 + ex1 - ex0]
    if not m.any():
        return None
    x, y, w, h = cv2.boundingRect(m.astype(np.uint8))
    return Roi(
        x0=x0,
        y0=y0,
        gray=g,
        L=work.L[y0:y1, x0:x1],
        edges=edges,
        mag=np.hypot(gx, gy).astype(np.float32),
        dt=dt,
        mask=m,
        bbox=(x, y, w, h),
        diam=float(np.sqrt(4.0 * m.sum() / np.pi)),
    )


def shift_mask(m: NDArray[np.bool_], dx: int, dy: int) -> NDArray[np.bool_]:
    """Shift a boolean mask by (dx, dy) with zero fill (no wrap-around)."""
    out = np.zeros_like(m)
    h, w = m.shape
    xs0, xs1 = max(0, -dx), min(w, w - dx)
    ys0, ys1 = max(0, -dy), min(h, h - dy)
    if xs1 > xs0 and ys1 > ys0:
        out[ys0 + dy : ys1 + dy, xs0 + dx : xs1 + dx] = m[ys0:ys1, xs0:xs1]
    return out


def odd(n: float) -> int:
    return max(1, int(n) | 1)
