"""Part-constellation refinement: a robust similarity fit to the per-part local snaps.

Each visible part's boundary is snapped to photo edges within a small window. The snaps are point
correspondences (expected centroid -> snapped centroid). The similarity (scale, rotation, translation)
supported by the most parts removes the shared pose error; what is left per part is evidence about that
part's own placement.

The search is exhaustive over pairs of correspondences (there are at most a few dozen visible parts), so
the result is deterministic, unlike sampled RANSAC.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import numpy as np

from cadcheck.align.transform import F64
from cadcheck.config import ConstellationCfg


@dataclass(frozen=True)
class ConstellationFit:
    H: F64  # maps current-expected photo coords -> corrected photo coords
    inliers: list[int]  # stencil ids
    residual_px: float
    scale: float
    rotation_deg: float


def _similarity_lsq(src: F64, dst: F64) -> F64:
    """Least-squares similarity (Umeyama without reflection) mapping src -> dst, as 3x3."""
    ms, md = src.mean(0), dst.mean(0)
    a, b = src - ms, dst - md
    cov = b.T @ a / len(src)
    U, S, Vt = np.linalg.svd(cov)
    d = np.sign(np.linalg.det(U @ Vt))
    D = np.diag([1.0, d])
    R = U @ D @ Vt
    var = float((a**2).sum() / len(src))
    s = float(np.trace(np.diag(S) @ D) / var) if var > 0 else 1.0
    t = md - s * R @ ms
    H = np.eye(3)
    H[:2, :2] = s * R
    H[:2, 2] = t
    return H


def _apply(H: F64, p: F64) -> F64:
    return np.asarray(p @ H[:2, :2].T + H[:2, 2], np.float64)


def fit_similarity(
    ids: list[int], src: F64, dst: F64, image_width: int, cfg: ConstellationCfg
) -> ConstellationFit | None:
    n = len(ids)
    if n < cfg.min_parts:
        return None
    thr = cfg.inlier_frac * image_width
    best: tuple[int, float, F64] | None = None
    for i, j in itertools.combinations(range(n), 2):
        if np.linalg.norm(src[i] - src[j]) < 1e-6:
            continue
        H = _similarity_lsq(src[[i, j]], dst[[i, j]])
        err = np.linalg.norm(_apply(H, src) - dst, axis=1)
        inl = err < thr
        key = (int(inl.sum()), -float(np.sum(np.minimum(err, thr))))
        if best is None or key > (best[0], best[1]):
            best = (key[0], key[1], inl.astype(np.float64))
    if best is None or best[0] < cfg.min_parts:
        return None
    inl = best[2].astype(bool)
    H = _similarity_lsq(src[inl], dst[inl])
    err = np.linalg.norm(_apply(H, src) - dst, axis=1)
    inl = err < thr
    if int(inl.sum()) < cfg.min_parts:
        return None
    H = _similarity_lsq(src[inl], dst[inl])
    res = float(np.sqrt(np.mean(np.linalg.norm(_apply(H, src[inl]) - dst[inl], axis=1) ** 2)))
    s = math.hypot(float(H[0, 0]), float(H[1, 0]))
    rot = math.degrees(math.atan2(float(H[1, 0]), float(H[0, 0])))
    return ConstellationFit(H, [k for k, m in zip(ids, inl, strict=True) if m], res, s, rot)
