"""Typed configuration. All numeric parameters come from ``configs/default.yaml``."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class IngestCfg(_Strict):
    aspect_tolerance: float


class MaskCfg(_Strict):
    open_frac: float
    open_min_px: int
    min_area_frac: float


class ClassesCfg(_Strict):
    anchor_area_frac: float
    washer_max_solidity: float
    side_max_axis_ratio: float
    head_min_solidity: float
    head_min_circularity: float
    head_min_axis_ratio: float


class WorkCfg(_Strict):
    max_long_side: int
    canny_blur_sigma: float
    canny_low_gain: float
    canny_low_offset: float
    canny_high_gain: float
    canny_high_offset: float
    dt_cap: float
    roi_pad: int


class EvidenceCfg(_Strict):
    search_frac: float
    search_min_px: int
    anchor_search_frac: float
    ring_frac: float
    ring_gap_px: int
    inner_erode_px: int
    grad_ring_frac: float
    grad_gap_px: int


class ConstellationCfg(_Strict):
    enabled: bool
    min_parts: int
    inlier_frac: float
    rounds: int
    max_snap_chamfer_pct: float
    max_shift_frac: float
    max_scale_dev: float
    max_rotation_deg: float


class EccCfg(_Strict):
    enabled: bool
    max_iters: int
    eps: float
    gauss_size: int
    sigma_px: float
    band_sigmas: float
    max_shift_frac: float


class RegistrationCfg(_Strict):
    enabled: bool
    coarse_scale: float
    coarse_scales: list[float]
    coarse_translation_frac: float
    coarse_dt_cap: float
    coarse_max_chamfer: float
    min_gain_frac: float
    constellation: ConstellationCfg
    ecc: EccCfg


class MisplacementCfg(_Strict):
    enabled: bool
    max_offset_frac: float
    max_chamfer_pct: float
    search_frac: float


class RulesCfg(_Strict):
    anchor_max_chamfer_pct: float
    flat_max_lum_contrast: float
    flat_max_texture_sd: float
    edge_miss_chamfer_pct: dict[str, float]
    weak_max_lum_contrast: float
    weak_max_texture_sd: float
    weak_chamfer_pct: dict[str, float]
    confidence_strong: float
    confidence_single: float
    confidence_weak: float
    confidence_present: float


class DecisionCfg(_Strict):
    alpha: float
    beta: float


class PhotometricCfg(_Strict):
    gamma: tuple[float, float]
    wb_gain: tuple[float, float]
    blur_sigma: tuple[float, float]
    jpeg_quality: tuple[int, int]


class RemovalCfg(_Strict):
    dilate_frac: float
    flat_offset_levels: int
    degrade_blur_frac: float
    hole_radius_frac: tuple[float, float]
    hole_darkening: tuple[float, float]


class DisplacementCfg(_Strict):
    min_frac: float
    max_frac: float


class CalibrationCfg(_Strict):
    seed: int
    variants_per_part: int
    logreg_c: float
    min_class_samples: int
    cv_folds: int
    min_class_oof: int
    ood_d2: float
    envelope_ridge: float
    photometric: PhotometricCfg
    removal: RemovalCfg
    displacement: DisplacementCfg
    mask_jitter_frac: float


class RenderCfg(_Strict):
    max_long_side: int
    jpeg_quality: int
    fill_alpha: float
    colors: dict[str, tuple[int, int, int]]
    crop_context_frac: float


class VlmCfg(_Strict):
    enabled: bool
    min_confidence: float
    context_frac: float
    cache_dir: str


class Config(_Strict):
    ingest: IngestCfg
    mask: MaskCfg
    classes: ClassesCfg
    work: WorkCfg
    evidence: EvidenceCfg
    registration: RegistrationCfg
    misplacement: MisplacementCfg
    rules: RulesCfg
    decision: DecisionCfg
    calibration: CalibrationCfg
    render: RenderCfg
    vlm: VlmCfg


def config_dir() -> Path:
    """Directory holding default.yaml, part_classes.yaml and calibration.json."""
    env = os.environ.get("CADCHECK_CONFIG_DIR")
    if env:
        return Path(env)
    return Path(__file__).resolve().parents[2] / "configs"


def _deep_update(base: dict[str, Any], upd: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for k, v in upd.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_update(out[k], v)
        else:
            out[k] = v
    return out


def load_config(path: Path | None = None, overrides: dict[str, Any] | None = None) -> Config:
    """Load the default config, optionally merged with a user YAML file and a dict of overrides."""
    with open(config_dir() / "default.yaml", encoding="utf-8") as f:
        data: dict[str, Any] = yaml.safe_load(f)
    if path is not None:
        with open(path, encoding="utf-8") as f:
            data = _deep_update(data, yaml.safe_load(f) or {})
    if overrides:
        data = _deep_update(data, overrides)
    return Config.model_validate(data)


def load_class_overrides(path: Path | None = None) -> dict[str, str]:
    p = path if path is not None else config_dir() / "part_classes.yaml"
    if not p.exists():
        return {}
    with open(p, encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    ov = data.get("overrides") or {}
    return {str(k): str(v) for k, v in ov.items()}
