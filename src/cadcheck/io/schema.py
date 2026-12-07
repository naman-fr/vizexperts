"""Report schema (JSON output contract)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict

Status = Literal["PRESENT", "ABSENT", "UNCERTAIN", "NOT_VISIBLE_IN_VIEW"]
STATUSES: tuple[Status, ...] = ("PRESENT", "ABSENT", "UNCERTAIN", "NOT_VISIBLE_IN_VIEW")


class _M(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Registration(_M):
    method: str
    matrix: list[list[float]]
    dx: float
    dy: float
    scale: float
    rotation_deg: float
    anchor_chamfer: float | None = None
    residual_px: float | None = None
    stages: list[str]
    notes: list[str]


class EvidenceOut(_M):
    chamfer_pct: float | None = None
    lum_contrast: float | None = None
    core_contrast: float | None = None
    texture_sd: float | None = None
    grad_ratio: float | None = None
    edge_density: float | None = None
    dino_dist: float | None = None
    sam3_iou: float | None = None
    golden_dist: float | None = None


class Placement(_M):
    local_offset_px: tuple[float, float]
    offset_frac: float
    misplaced: bool
    snapped_chamfer_pct: float | None = None


class PartOut(_M):
    stencil: int
    name: str
    node_id: str | None = None
    cls: str
    role: Literal["anchor", "part"]
    status: Status
    p_absent: float | None = None
    confidence: float | None = None
    decided_by: str | None = None
    raw_px: int
    area_px: int | None = None
    bbox: tuple[int, int, int, int] | None = None
    evidence: EvidenceOut | None = None
    placement: Placement | None = None
    adjudicated_by: str | None = None
    reason: str | None = None


class Summary(_M):
    present: int
    absent: int
    uncertain: int
    not_visible_in_view: int
    misplaced: int


class Report(_M):
    tag: str
    real: str
    cad: str | None
    mask: str | None
    image_size: tuple[int, int]
    decision_model: str
    registration: Registration | None
    summary: Summary
    parts: list[PartOut]
    runtime_s: float | None = None
