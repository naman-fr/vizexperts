"""Transparent rule set used when no calibrated model is available.

Ported from the reference prototype. Its thresholds were hand-set on the development photos and live
in ``configs/default.yaml`` (section ``rules``); the calibrated model in ``decide/fusion.py`` replaces it
whenever ``configs/calibration.json`` exists.
"""

from __future__ import annotations

from dataclasses import dataclass

from cadcheck.config import RulesCfg
from cadcheck.evidence.extract import PartFeatures


@dataclass(frozen=True)
class Verdict:
    status: str
    confidence: float
    p_absent: float | None
    decided_by: str


def _cls_value(table: dict[str, float], cls: str) -> float:
    return table.get(cls, table["default"])


def decide_rules(f: PartFeatures, role: str, cls: str, cfg: RulesCfg) -> Verdict:
    ch = f.chamfer_pct
    if role == "anchor":
        if ch < cfg.anchor_max_chamfer_pct:
            return Verdict("PRESENT", cfg.confidence_present, None, "rules")
        return Verdict("UNCERTAIN", cfg.confidence_weak, None, "rules")
    flat = f.lum_contrast < cfg.flat_max_lum_contrast and f.texture_sd < cfg.flat_max_texture_sd
    edge_miss = ch > _cls_value(cfg.edge_miss_chamfer_pct, cls)
    if flat and edge_miss:
        return Verdict("ABSENT", cfg.confidence_strong, None, "rules")
    if flat or edge_miss:
        return Verdict("ABSENT", cfg.confidence_single, None, "rules")
    weak = f.lum_contrast < cfg.weak_max_lum_contrast and f.texture_sd < cfg.weak_max_texture_sd
    if weak or ch > _cls_value(cfg.weak_chamfer_pct, cls):
        return Verdict("UNCERTAIN", cfg.confidence_weak, None, "rules")
    return Verdict("PRESENT", cfg.confidence_present, None, "rules")
