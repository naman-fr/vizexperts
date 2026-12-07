"""Synthetic defect generator for calibration.

For each part that the current pipeline verifies as present, produce local edits of the photo with known
labels, at working resolution:

* ``present``  photometric jitter only                                   label 0
* ``remove``   inpaint the dilated part footprint from its surroundings  label 1
* ``flat``     fill the footprint with the ring's mean +- a few levels   label 1 (like TestImage 1)
* ``degrade``  replace the footprint with smooth noise of the ring's statistics  label 1 (like TestImage 3)
* ``hole``     plate-coloured fill with a dark disc (empty bolt hole)    label 1 (like case 2)
* ``displace`` move the part 0.3-1.5 diameters, rotated                  not used for presence training

Every sample also gets a random shift of the expected footprint (simulated residual registration error),
so the model learns to cope with the 10-40 px offsets seen on real photos. Features are computed by the
same code as at inference time.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray

from cadcheck.config import Config
from cadcheck.evidence.base import WorkImage, odd
from cadcheck.evidence.extract import PartFeatures, part_features
from cadcheck.mask.sanitise import Region

U8 = NDArray[np.uint8]
KINDS_PRESENT = ("present", "present")
KINDS_ABSENT = ("remove", "flat", "degrade", "hole")


@dataclass(frozen=True)
class Sample:
    source: str  # photo tag
    stencil: int
    cls: str
    kind: str
    label: int  # 1 = absent
    features: PartFeatures


def _photometric(crop: U8, rng: np.random.Generator, cfg: Config) -> U8:
    pc = cfg.calibration.photometric
    x = crop.astype(np.float32) / 255.0
    x = np.power(np.clip(x, 0, 1), rng.uniform(*pc.gamma))
    x = x * rng.uniform(pc.wb_gain[0], pc.wb_gain[1], size=3).astype(np.float32)
    out: U8 = np.asarray(np.clip(x * 255.0, 0, 255), np.uint8)
    s = rng.uniform(*pc.blur_sigma)
    if s > 0.3:
        out = np.asarray(cv2.GaussianBlur(out, (0, 0), s), np.uint8)
    q = int(rng.integers(pc.jpeg_quality[0], pc.jpeg_quality[1] + 1))
    ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, q])
    if ok:
        out = np.asarray(cv2.imdecode(buf, cv2.IMREAD_UNCHANGED), np.uint8)
    return out


def _ring(mask: NDArray[np.bool_], diam: float, cfg: Config) -> NDArray[np.bool_]:
    m = mask.astype(np.uint8)
    k = odd(diam * cfg.evidence.ring_frac)
    g = cfg.evidence.ring_gap_px
    ring = (cv2.dilate(m, np.ones((k, k), np.uint8)) > 0) & (cv2.dilate(m, np.ones((g, g), np.uint8)) == 0)
    return np.asarray(ring, np.bool_)


def _edit(kind: str, crop: U8, mask: NDArray[np.bool_], diam: float, rng: np.random.Generator, cfg: Config) -> U8:
    rc = cfg.calibration.removal
    k = odd(max(3.0, rc.dilate_frac * diam))
    big = cv2.dilate(mask.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))) > 0
    ring = _ring(big, diam, cfg)
    out = crop.copy()
    if not ring.any():
        return out
    if kind == "remove":
        flag = cv2.INPAINT_TELEA if rng.random() < 0.5 else cv2.INPAINT_NS
        out = np.asarray(cv2.inpaint(crop, big.astype(np.uint8) * 255, odd(diam * 0.1), flag), np.uint8)
    elif kind == "flat":
        mean = crop[ring].astype(np.float32).mean(0)
        off = rng.uniform(-rc.flat_offset_levels, rc.flat_offset_levels)
        fill = np.clip(mean + off + rng.normal(0, 1.5, (int(big.sum()), 3)), 0, 255)
        out[big] = fill.astype(np.uint8)
        soft = cv2.GaussianBlur(out, (0, 0), 1.5)
        edge = (cv2.dilate(big.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0) & ~(
            cv2.erode(big.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        )
        out[edge] = soft[edge]
    elif kind == "degrade":
        # Smooth noise with the ring's statistics (pure per-pixel noise would fire Canny everywhere).
        vals = crop[ring].astype(np.float32)
        h, w = mask.shape
        noise = rng.normal(0.0, 1.0, (h, w, 3)).astype(np.float32)
        noise = np.asarray(cv2.GaussianBlur(noise, (0, 0), max(1.0, rc.degrade_blur_frac * diam)), np.float32)
        noise = noise / (noise.std() + 1e-6) * (vals.std(0) * rng.uniform(0.3, 0.8)) + vals.mean(0)
        out[mask] = np.clip(noise[mask], 0, 255).astype(np.uint8)
    elif kind == "hole":
        # Empty hole: plate-coloured fill with a darker disc where the shank was (case-2 style).
        mean = crop[ring].astype(np.float32).mean(0)
        out[big] = np.clip(mean + rng.normal(0, 2.0, (int(big.sum()), 3)), 0, 255).astype(np.uint8)
        ys, xs = np.nonzero(mask)
        c = (int(xs.mean()), int(ys.mean()))
        r = int(max(2.0, rng.uniform(*rc.hole_radius_frac) * diam / 2))
        dark = np.clip(mean - rng.uniform(*rc.hole_darkening), 0, 255)
        cv2.circle(out, c, r, tuple(float(v) for v in dark), -1, cv2.LINE_AA)
        out = np.where(big[..., None], cv2.GaussianBlur(out, (0, 0), 1.2), out).astype(np.uint8)
    elif kind == "displace":
        lo, hi = cfg.calibration.displacement.min_frac, cfg.calibration.displacement.max_frac
        dist = rng.uniform(lo, hi) * diam
        a = rng.uniform(0, 2 * np.pi)
        dx, dy = int(dist * np.cos(a)), int(dist * np.sin(a))
        ys, xs = np.nonzero(big)
        cy, cx = float(ys.mean()), float(xs.mean())
        M = np.asarray(cv2.getRotationMatrix2D((cx, cy), float(rng.uniform(-30, 30)), 1.0), np.float64)
        M[:, 2] += (dx, dy)
        h, w = mask.shape
        moved = cv2.warpAffine(crop, M, (w, h))
        mmask = cv2.warpAffine(big.astype(np.uint8), M, (w, h)) > 0
        out = np.asarray(cv2.inpaint(crop, big.astype(np.uint8) * 255, odd(diam * 0.1), cv2.INPAINT_TELEA), np.uint8)
        out[mmask] = moved[mmask]
    else:
        raise ValueError(kind)
    return out


def _patched_work(work: WorkImage, rgb_small: U8, box: tuple[int, int, int, int], crop: U8) -> WorkImage:
    """Copy of ``work`` whose grey/L channels are recomputed inside ``box`` from the edited ``crop``."""
    x0, y0, x1, y1 = box
    full = rgb_small[y0:y1, x0:x1].copy()
    full[:] = crop
    g = cv2.cvtColor(full, cv2.COLOR_RGB2GRAY)
    gb = cv2.GaussianBlur(g, (0, 0), work.cfg.canny_blur_sigma).astype(np.float32)
    L = cv2.cvtColor(full, cv2.COLOR_RGB2LAB)[..., 0].astype(np.float32)
    gray, lum = work.gray.copy(), work.L.copy()
    gray[y0:y1, x0:x1] = gb
    lum[y0:y1, x0:x1] = L
    return WorkImage(work.scale, gray, lum, work.canny_lo, work.canny_hi, work.cfg)


def generate(
    source: str,
    rgb_small: U8,
    work: WorkImage,
    parts: list[tuple[int, str, Region]],
    cfg: Config,
    seed: int,
    kinds: tuple[str, ...] = KINDS_PRESENT + KINDS_ABSENT,
) -> list[Sample]:
    """Samples for each (stencil, class, footprint-in-working-coords) seed part."""
    rng = np.random.default_rng(seed)
    out: list[Sample] = []
    H, W = work.shape
    n_var = cfg.calibration.variants_per_part
    for stencil, cls, reg in parts:
        diam = float(np.sqrt(4.0 * max(reg.area, 1) / np.pi))
        margin = int(diam * 2.2) + cfg.work.roi_pad
        x0, y0 = max(0, reg.x - margin), max(0, reg.y - margin)
        x1, y1 = min(W, reg.x + reg.w + margin), min(H, reg.y + reg.h + margin)
        crop0 = rgb_small[y0:y1, x0:x1]
        m = reg.paste((H, W))[y0:y1, x0:x1]
        for i in range(n_var):
            kind = kinds[i % len(kinds)]
            crop = crop0 if kind == "present" else _edit(kind, crop0, m, diam, rng, cfg)
            crop = _photometric(crop, rng, cfg)
            w2 = _patched_work(work, rgb_small, (x0, y0, x1, y1), crop)
            j = cfg.calibration.mask_jitter_frac * diam
            jx, jy = int(round(rng.uniform(-j, j))), int(round(rng.uniform(-j, j)))
            f = part_features(w2, Region(reg.x + jx, reg.y + jy, reg.mask), cfg)
            if f is None:
                continue
            label = 0 if kind in ("present", "displace") else 1
            out.append(Sample(source, stencil, cls, kind, label, f))
    return out
