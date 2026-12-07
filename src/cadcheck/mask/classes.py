"""Assign a role (anchor/part) and a geometric class to each visible part.

Part names in the delivered JSON are not reliable (bolt heads are called "hex nut ...", case 2 uses a
different scheme), so the class comes from the cleaned silhouette, not from the name:

* anchor          large housing/cover (> anchor_area_frac of the image); used for registration only
* washer          ring or crescent around a bolt head (low solidity)
* side_fastener   bolt/screw seen from the side (elongated)
* bolt_head       face-on hex head (compact, convex, near-circular)
* small_fastener  any other small part (nuts, obliquely seen bolts)

A per-dataset override file can force a class by stencil id or name regex.
"""

from __future__ import annotations

import logging
import re

from cadcheck.config import ClassesCfg
from cadcheck.mask.sanitise import PartRegion, Shape

log = logging.getLogger(__name__)

CLASSES = ("anchor", "washer", "side_fastener", "bolt_head", "small_fastener")


def classify_shape(shape: Shape, image_area: int, cfg: ClassesCfg) -> str:
    if shape.area > cfg.anchor_area_frac * image_area:
        return "anchor"
    if shape.solidity < cfg.washer_max_solidity:
        return "washer"
    if shape.axis_ratio < cfg.side_max_axis_ratio:
        return "side_fastener"
    if (
        shape.solidity >= cfg.head_min_solidity
        and shape.circularity >= cfg.head_min_circularity
        and shape.axis_ratio >= cfg.head_min_axis_ratio
    ):
        return "bolt_head"
    return "small_fastener"


def _override(pr: PartRegion, overrides: dict[str, str]) -> str | None:
    key = f"stencil:{pr.stencil}"
    if key in overrides:
        return overrides[key]
    for pat, cls in overrides.items():
        if pat.startswith("stencil:"):
            continue
        if re.search(pat, pr.meta.name):
            return cls
    return None


def assign_classes(
    parts: list[PartRegion], image_area: int, cfg: ClassesCfg, overrides: dict[str, str] | None = None
) -> None:
    """Set ``role`` and ``cls`` in place for every visible part."""
    overrides = overrides or {}
    for pr in parts:
        if not pr.visible or pr.shape is None:
            pr.role, pr.cls = "part", "not_visible"
            continue
        cls = classify_shape(pr.shape, image_area, cfg)
        forced = _override(pr, overrides)
        if forced is not None:
            if forced not in CLASSES:
                raise ValueError(f"unknown class {forced!r} in part_classes overrides")
            if forced != cls:
                log.info("stencil %d: class %s overridden to %s", pr.stencil, cls, forced)
            cls = forced
        pr.cls = cls
        pr.role = "anchor" if cls == "anchor" else "part"
