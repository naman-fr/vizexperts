"""S2 registration entry point."""

from __future__ import annotations

from cadcheck.align.transform import Transform
from cadcheck.config import Config
from cadcheck.evidence.base import WorkImage
from cadcheck.mask.sanitise import PartRegion


def register(parts: list[PartRegion], work: WorkImage, cfg: Config) -> Transform:
    """Estimate the mask-to-photo transform. Identity until the registration stage is enabled."""
    t = Transform()
    t.notes.append("registration not implemented yet; identity")
    return t
