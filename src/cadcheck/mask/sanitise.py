"""S1: clean the stencil mask.

Edge pixels between two labels carry interpolated stencil values (a 0/2 border becomes label 1),
which creates fake parts and bloated bounding boxes. Per label we apply a morphological opening and
drop connected components below a minimum area. Labels with nothing left are not visible from this
camera pose and must never be judged absent.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np
from numpy.typing import NDArray

from cadcheck.config import MaskCfg
from cadcheck.io.adapter import PartMeta

BoolArr = NDArray[np.bool_]


@dataclass
class Region:
    """A bbox-cropped boolean mask in full-resolution image coordinates."""

    x: int
    y: int
    mask: BoolArr

    @property
    def w(self) -> int:
        return int(self.mask.shape[1])

    @property
    def h(self) -> int:
        return int(self.mask.shape[0])

    @property
    def bbox(self) -> tuple[int, int, int, int]:
        return self.x, self.y, self.w, self.h

    @property
    def area(self) -> int:
        return int(self.mask.sum())

    def centroid(self) -> tuple[float, float]:
        ys, xs = np.nonzero(self.mask)
        return float(xs.mean() + self.x), float(ys.mean() + self.y)

    def paste(self, shape: tuple[int, int]) -> BoolArr:
        out = np.zeros(shape, bool)
        H, W = shape
        x0, y0 = max(0, self.x), max(0, self.y)
        x1, y1 = min(W, self.x + self.w), min(H, self.y + self.h)
        if x1 > x0 and y1 > y0:
            out[y0:y1, x0:x1] = self.mask[y0 - self.y : y1 - self.y, x0 - self.x : x1 - self.x]
        return out


def union(regions: list[Region]) -> Region:
    x0 = min(r.x for r in regions)
    y0 = min(r.y for r in regions)
    x1 = max(r.x + r.w for r in regions)
    y1 = max(r.y + r.h for r in regions)
    m = np.zeros((y1 - y0, x1 - x0), bool)
    for r in regions:
        m[r.y - y0 : r.y - y0 + r.h, r.x - x0 : r.x - x0 + r.w] |= r.mask
    return Region(x0, y0, m)


@dataclass
class Shape:
    area: int
    equiv_diam: float
    circularity: float
    solidity: float
    axis_ratio: float


@dataclass
class PartRegion:
    meta: PartMeta
    raw_px: int
    components: list[Region] = field(default_factory=list)
    role: str = "part"
    cls: str = "unknown"
    shape: Shape | None = None

    @property
    def visible(self) -> bool:
        return bool(self.components)

    @property
    def stencil(self) -> int:
        return self.meta.stencil

    def region(self) -> Region:
        """Union of the surviving components (used for scoring)."""
        return union(self.components)


def opening_kernel_size(width: int, cfg: MaskCfg) -> int:
    return max(cfg.open_min_px, round(cfg.open_frac * width) | 1)


def shape_of(region: Region) -> Shape:
    m = region.mask.astype(np.uint8)
    area = int(m.sum())
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    big = max(cnts, key=cv2.contourArea)
    per = float(cv2.arcLength(big, True))
    a = float(cv2.contourArea(big))
    hull_area = float(sum(cv2.contourArea(cv2.convexHull(c)) for c in cnts))
    if len(big) >= 5:
        _, (ma, mb), _ = cv2.fitEllipse(big)
        ratio = float(min(ma, mb) / max(ma, mb, 1e-6))
    else:
        ratio = 1.0
    return Shape(
        area=area,
        equiv_diam=float(np.sqrt(4.0 * area / np.pi)),
        circularity=float(4.0 * np.pi * a / max(per * per, 1e-6)),
        solidity=float(min(1.0, area / max(hull_area, 1.0))),
        axis_ratio=ratio,
    )


def clean_parts(ids: NDArray[np.uint8], parts: list[PartMeta], cfg: MaskCfg) -> list[PartRegion]:
    """Open each label, keep components above the minimum area, and return per-part regions."""
    H, W = ids.shape
    k = opening_kernel_size(W, cfg)
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    min_area = cfg.min_area_frac * H * W
    out: list[PartRegion] = []
    for meta in parts:
        raw = (ids == meta.stencil).astype(np.uint8)
        rawn = int(raw.sum())
        pr = PartRegion(meta=meta, raw_px=rawn)
        if rawn:
            # Work only inside the label's bounding box (+ kernel margin) to keep memory bounded.
            x, y, w, h = cv2.boundingRect(raw)
            x0, y0 = max(0, x - k), max(0, y - k)
            x1, y1 = min(W, x + w + k), min(H, y + h + k)
            sub = cv2.morphologyEx(raw[y0:y1, x0:x1], cv2.MORPH_OPEN, ker)
            n, lab, st, _ = cv2.connectedComponentsWithStats(sub, connectivity=8)
            for i in range(1, n):
                if st[i, cv2.CC_STAT_AREA] >= min_area:
                    cx, cy, cw, ch = (int(v) for v in st[i, :4])
                    m = lab[cy : cy + ch, cx : cx + cw] == i
                    pr.components.append(Region(x0 + cx, y0 + cy, m))
        if pr.components:
            pr.shape = shape_of(pr.region())
        out.append(pr)
    return out
