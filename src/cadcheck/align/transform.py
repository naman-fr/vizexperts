"""Projective transforms from mask (CAD) coordinates to photo coordinates."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np
from numpy.typing import NDArray

from cadcheck.mask.sanitise import Region

F64 = NDArray[np.float64]


@dataclass
class Transform:
    """3x3 homography mapping full-resolution mask pixels to full-resolution photo pixels."""

    H: F64 = field(default_factory=lambda: np.eye(3))
    method: str = "identity"
    stages: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    anchor_chamfer: float | None = None
    residual_px: float | None = None

    def apply(self, pts: F64) -> F64:
        p = np.asarray(pts, np.float64).reshape(-1, 1, 2)
        return np.asarray(cv2.perspectiveTransform(p, self.H), np.float64).reshape(-1, 2)

    def params(self) -> tuple[float, float, float, float]:
        """(dx, dy, scale, rotation_deg) of the similarity closest to H at the origin."""
        a, b = float(self.H[0, 0]), float(self.H[1, 0])
        return float(self.H[0, 2]), float(self.H[1, 2]), math.hypot(a, b), math.degrees(math.atan2(b, a))

    def compose(self, other: F64) -> Transform:
        """Return ``other @ self`` (apply self first, then other)."""
        return Transform(
            other @ self.H, self.method, list(self.stages), list(self.notes), self.anchor_chamfer, self.residual_px
        )


def scale_matrix(s: float) -> F64:
    return np.diag([s, s, 1.0])


def translation(dx: float, dy: float) -> F64:
    return np.array([[1.0, 0.0, dx], [0.0, 1.0, dy], [0.0, 0.0, 1.0]])


def similarity(scale: float, rot_deg: float, dx: float, dy: float) -> F64:
    c, s = math.cos(math.radians(rot_deg)) * scale, math.sin(math.radians(rot_deg)) * scale
    return np.array([[c, -s, dx], [s, c, dy], [0.0, 0.0, 1.0]])


def warp_region(region: Region, H: F64, out_scale: float = 1.0) -> Region:
    """Warp a bbox-cropped mask by ``H`` (full-res mask -> full-res photo) and rescale by ``out_scale``.

    The result is a Region in the output (photo at ``out_scale``) coordinate frame.
    """
    S = scale_matrix(out_scale)
    M = S @ H @ translation(region.x, region.y)
    h, w = region.mask.shape
    corners = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float64).reshape(-1, 1, 2)
    tc = cv2.perspectiveTransform(corners, M).reshape(-1, 2)
    x0, y0 = np.floor(tc.min(0)).astype(int) - 1
    x1, y1 = np.ceil(tc.max(0)).astype(int) + 1
    D = translation(-x0, -y0) @ M
    src = region.mask.astype(np.float32)
    dst = cv2.warpPerspective(src, D, (int(x1 - x0), int(y1 - y0)), flags=cv2.INTER_LINEAR)
    m = dst >= 0.5
    if not m.any():
        return Region(int(x0), int(y0), m)
    ys, xs = np.nonzero(m)
    return Region(int(x0 + xs.min()), int(y0 + ys.min()), m[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1])
