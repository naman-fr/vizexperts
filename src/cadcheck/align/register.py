"""S2 registration: CAD mask -> photo.

Stages, each gated and logged; a rejected stage leaves the transform unchanged:

1. coarse  anchor-boundary chamfer search over scale and translation (1/4 resolution)
2. ecc     translation ECC of the anchor boundary on the photo's edge-proximity map
3. parts   similarity fit to per-part local snaps (removes the shared part-level pose error)

Besides its own bounds, every stage must not make the parts' zero-offset edge fit worse than the
transform it would replace. This is the safety net in cluttered scenes where the housing edges are weak.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray

from cadcheck.align.chamfer import coarse_chamfer, edge_distance
from cadcheck.align.ecc import ecc_translation
from cadcheck.align.local_snap import fit_similarity
from cadcheck.align.transform import F64, Transform, scale_matrix, warp_region
from cadcheck.config import Config
from cadcheck.evidence.base import WorkImage
from cadcheck.evidence.extract import part_features
from cadcheck.mask.sanitise import PartRegion

log = logging.getLogger(__name__)
U8 = NDArray[np.uint8]


@dataclass(frozen=True)
class Snap:
    x: float  # expected centroid under the current transform (full-res photo px)
    y: float
    dx: float  # best local offset (full-res px)
    dy: float
    chamfer_pct: float
    cls: str


def anchor_mask(parts: list[PartRegion], shape: tuple[int, int], sc: float) -> U8:
    H, W = shape
    hs, ws = int(round(H * sc)), int(round(W * sc))
    m = np.zeros((hs, ws), np.uint8)
    for p in parts:
        if p.role != "anchor":
            continue
        for c in p.components:
            small = np.asarray(
                cv2.resize(c.mask.astype(np.uint8), None, fx=sc, fy=sc, interpolation=cv2.INTER_NEAREST), np.uint8
            )
            x, y = int(round(c.x * sc)), int(round(c.y * sc))
            hh, ww = min(small.shape[0], hs - y), min(small.shape[1], ws - x)
            if hh > 0 and ww > 0:
                m[y : y + hh, x : x + ww] |= small[:hh, :ww]
    return m


def anchor_shift(H: F64, parts: list[PartRegion]) -> float:
    pts = [p.region().centroid() for p in parts if p.role == "anchor"]
    if not pts:
        return 0.0
    a = np.array(pts, np.float64).reshape(-1, 1, 2)
    b = cv2.perspectiveTransform(a, H).reshape(-1, 2)
    return float(np.max(np.linalg.norm(b - a.reshape(-1, 2), axis=1)))


def part_fit(parts: list[PartRegion], work: WorkImage, H: F64, cfg: Config) -> tuple[float, dict[int, Snap]]:
    """Median zero-offset chamfer (% of diameter) of visible non-anchor parts under H, plus their snaps."""
    vals: list[float] = []
    snaps: dict[int, Snap] = {}
    for p in parts:
        if not p.visible or p.role == "anchor":
            continue
        reg = p.region()
        f = part_features(work, warp_region(reg, H, work.scale), cfg)
        if f is None:
            continue
        vals.append(f.chamfer0_pct)
        cx, cy = reg.centroid()
        pc = cv2.perspectiveTransform(np.array([[[cx, cy]]], np.float64), H)[0, 0]
        ox, oy = f.offset_full
        snaps[p.stencil] = Snap(float(pc[0]), float(pc[1]), ox, oy, f.chamfer_pct, p.cls)
    return (float(np.median(vals)) if vals else float("inf")), snaps


class _State:
    def __init__(self, parts: list[PartRegion], work: WorkImage, cfg: Config) -> None:
        self.parts, self.work, self.cfg = parts, work, cfg
        self.t = Transform(method="identity")
        self.score, self.snaps = part_fit(parts, work, self.t.H, cfg)
        self.t.notes.append(f"identity: median part edge distance {self.score:.1f}% of diameter")

    def offer(self, name: str, H: F64, detail: str) -> bool:
        score, snaps = part_fit(self.parts, self.work, H, self.cfg)
        if score <= self.score * (1.0 - self.cfg.registration.min_gain_frac):
            self.t.H, self.score, self.snaps = H, score, snaps
            self.t.stages.append(name)
            self.t.notes.append(f"{name}: accepted ({detail}); part edge distance {score:.1f}%")
            return True
        self.t.notes.append(
            f"{name}: rejected ({detail}); part edge distance {score:.1f}% vs {self.score:.1f}%, gain too small"
        )
        return False


def _gray_small(work: WorkImage, sc: float) -> U8:
    f = sc / work.scale
    g = cv2.resize(work.gray, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    return np.clip(g, 0, 255).astype(np.uint8)


def register(parts: list[PartRegion], work: WorkImage, cfg: Config) -> Transform:
    rc = cfg.registration
    Hf, Wf = int(round(work.shape[0] / work.scale)), int(round(work.shape[1] / work.scale))
    st = _State(parts, work, cfg)
    sc = rc.coarse_scale
    anchor = anchor_mask(parts, (Hf, Wf), sc)
    if anchor.any():
        dt = edge_distance(_gray_small(work, sc), cfg.work, rc.coarse_dt_cap)
        co = coarse_chamfer(anchor, dt, rc, sc)
        st.t.anchor_chamfer = co.chamfer
        detail = f"anchor chamfer {co.chamfer:.2f} coarse px, scale {co.scale}"
        if co.chamfer >= rc.coarse_max_chamfer or co.at_range_edge:
            st.t.notes.append(f"coarse: rejected ({detail}; gate {rc.coarse_max_chamfer}, scale inside range)")
        elif anchor_shift(co.H, parts) > rc.coarse_translation_frac * Wf:
            st.t.notes.append(f"coarse: rejected ({detail}; shift too large)")
        else:
            st.offer("coarse", co.H, detail)
        if rc.ecc.enabled:
            S = scale_matrix(sc)
            band = cv2.morphologyEx(anchor, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
            adt = np.minimum(cv2.distanceTransform(255 - band * 255, cv2.DIST_L2, 3), rc.coarse_dt_cap)
            res = ecc_translation(adt.astype(np.float32), dt, S @ st.t.H @ np.linalg.inv(S), rc.ecc)
            if res is None:
                st.t.notes.append("ecc: did not converge; skipped")
            else:
                He = np.linalg.inv(S) @ res[0] @ S
                if anchor_shift(np.linalg.inv(st.t.H) @ He, parts) > rc.ecc.max_shift_frac * Wf:
                    st.t.notes.append("ecc: rejected (moved the anchor too far)")
                else:
                    st.offer("ecc", He, f"correlation {res[1]:.3f}")
    st.t.H_global = st.t.H.copy()
    cc = rc.constellation
    if cc.enabled:
        for rnd in range(cc.rounds):
            ids = [
                k for k, s in sorted(st.snaps.items()) if s.chamfer_pct < cc.max_snap_chamfer_pct and s.cls != "washer"
            ]
            src = np.array([[st.snaps[k].x, st.snaps[k].y] for k in ids], np.float64).reshape(-1, 2)
            dst = src + np.array([[st.snaps[k].dx, st.snaps[k].dy] for k in ids], np.float64).reshape(-1, 2)
            fit = fit_similarity(ids, src, dst, Wf, cc)
            if fit is None:
                st.t.notes.append(f"parts[{rnd}]: skipped ({len(ids)} usable snaps, need {cc.min_parts} agreeing)")
                break
            if abs(fit.scale - 1) > cc.max_scale_dev or abs(fit.rotation_deg) > cc.max_rotation_deg:
                st.t.notes.append(
                    f"parts[{rnd}]: rejected (scale {fit.scale:.3f}, rotation {fit.rotation_deg:.2f} deg)"
                )
                break
            if anchor_shift(fit.H, parts) > cc.max_shift_frac * Wf:
                st.t.notes.append(f"parts[{rnd}]: rejected (moved the anchor too far)")
                break
            detail = f"inliers {fit.inliers}, residual {fit.residual_px:.1f} px"
            if not st.offer(f"parts[{rnd}]", fit.H @ st.t.H, detail):
                break
            st.t.residual_px = fit.residual_px
    st.t.method = "+".join(dict.fromkeys(s.split("[")[0] for s in st.t.stages)) or "identity"
    return st.t
