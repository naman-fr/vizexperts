"""Dataset adapter: discover and load a case (real photo, CAD render, stencil mask, part list).

File names in the delivered data differ from the assignment text (``BG_00.png`` instead of
``*_Real.jpeg`` and so on), and the JSON key does not always match the mask file name, so files
are found by pattern and the JSON key is never used to locate anything.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageOps

log = logging.getLogger(__name__)

U8 = NDArray[np.uint8]

MASK_PATTERNS = ("*Mask*.bmp", "*Mask*.png", "*mask*.bmp", "*mask*.png")
REAL_PATTERNS = ("BG_*", "*Real*", "*real*")
CAD_PATTERNS = ("FG_*", "*CAD*", "*cad*")
IMAGE_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


class DataError(ValueError):
    """Raised when inputs are missing or malformed."""


@dataclass(frozen=True)
class PartMeta:
    stencil: int
    name: str
    node_id: str | None = None


@dataclass(frozen=True)
class CaseFiles:
    root: Path
    mask: Path
    json: Path
    cad: Path | None
    reals: tuple[Path, ...]


@dataclass
class Assembly:
    """One inspection input: the photo to check plus the CAD-side references."""

    real_path: Path
    real_rgb: U8
    ids: U8
    parts: list[PartMeta]
    cad_rgb: U8 | None = None
    cad_path: Path | None = None
    mask_path: Path | None = None
    json_path: Path | None = None
    notes: list[str] = field(default_factory=list)

    @property
    def size(self) -> tuple[int, int]:
        h, w = self.ids.shape
        return w, h


def _glob_first(root: Path, patterns: tuple[str, ...], exclude: tuple[Path, ...] = ()) -> list[Path]:
    found: list[Path] = []
    for pat in patterns:
        for p in sorted(root.glob(pat)):
            if p.suffix.lower() in IMAGE_EXT and p.is_file() and p not in found and p not in exclude:
                found.append(p)
    return found


def discover(case_dir: Path) -> CaseFiles:
    """Find mask, part list, CAD render and real photos in ``case_dir`` (non-recursive)."""
    root = Path(case_dir)
    if not root.is_dir():
        raise DataError(f"case directory not found: {root}")
    masks = _glob_first(root, MASK_PATTERNS)
    if len(masks) != 1:
        raise DataError(f"expected exactly one mask in {root}, found {[m.name for m in masks]}")
    jsons = sorted(p for p in root.glob("*.json") if p.is_file())
    if len(jsons) != 1:
        raise DataError(f"expected exactly one part-list JSON in {root}, found {[j.name for j in jsons]}")
    cads = _glob_first(root, CAD_PATTERNS, exclude=tuple(masks))
    reals = _glob_first(root, REAL_PATTERNS, exclude=(*masks, *cads))
    if not reals:
        raise DataError(f"no real photo found in {root} (patterns {REAL_PATTERNS})")
    return CaseFiles(root=root, mask=masks[0], json=jsons[0], cad=cads[0] if cads else None, reals=tuple(reals))


def load_parts(json_path: Path) -> list[PartMeta]:
    """Read ``{"<any key>": [{NodeId, Name, StencilValue}, ...]}``. The key is ignored."""
    with open(json_path, encoding="utf-8-sig", newline=None) as f:
        meta = json.load(f)
    if not isinstance(meta, dict) or len(meta) != 1:
        raise DataError(f"{json_path}: expected one top-level key, got {list(meta)[:5]}")
    (lst,) = meta.values()
    parts: list[PartMeta] = []
    seen: set[int] = set()
    for item in lst:
        try:
            v = int(item["StencilValue"])
            name = str(item["Name"])
        except (KeyError, TypeError, ValueError) as e:
            raise DataError(f"{json_path}: malformed part entry {item!r}") from e
        if not 0 < v < 256:
            raise DataError(f"{json_path}: stencil value {v} outside 1..255")
        if v in seen:
            raise DataError(f"{json_path}: duplicate stencil value {v}")
        seen.add(v)
        nid = item.get("NodeId")
        parts.append(PartMeta(stencil=v, name=name, node_id=None if nid is None else str(nid)))
    return parts


def load_rgb(path: Path) -> U8:
    """Load an image as RGB uint8, applying the EXIF orientation."""
    with Image.open(path) as im:
        rot = ImageOps.exif_transpose(im)
        src = rot if rot is not None else im
        return np.asarray(src.convert("RGB"), dtype=np.uint8).copy()


def load_mask_ids(path: Path) -> U8:
    """Stencil ids live in the R channel; G and B must be zero (otherwise this is not a stencil mask)."""
    with Image.open(path) as im:
        if im.mode in ("L", "P", "I;16"):
            return np.asarray(im.convert("L"), dtype=np.uint8).copy()
        arr = np.asarray(im.convert("RGB"), dtype=np.uint8)
    if arr[..., 1].any() or arr[..., 2].any():
        raise DataError(f"{path}: G/B channels are non-zero; expected stencil ids in the R channel only")
    return arr[..., 0].copy()


def match_mask_to_image(ids: U8, size_wh: tuple[int, int], aspect_tol: float) -> U8:
    """Resize the id mask to the photo size with nearest-neighbour, after an aspect-ratio check."""
    w, h = size_wh
    mh, mw = ids.shape
    if (mw, mh) == (w, h):
        return ids
    a_img, a_mask = w / h, mw / mh
    if abs(a_img - a_mask) / a_img > aspect_tol:
        raise DataError(f"mask {mw}x{mh} and photo {w}x{h} have different aspect ratios; cannot align")
    log.warning("resizing mask %dx%d -> %dx%d (nearest neighbour)", mw, mh, w, h)
    return np.asarray(cv2.resize(ids, (w, h), interpolation=cv2.INTER_NEAREST), dtype=np.uint8)


def load_assembly(
    mask: Path,
    json_path: Path,
    real: Path,
    cad: Path | None = None,
    aspect_tol: float = 0.01,
) -> Assembly:
    real_rgb = load_rgb(real)
    h, w = real_rgb.shape[:2]
    ids = match_mask_to_image(load_mask_ids(mask), (w, h), aspect_tol)
    cad_rgb = None
    if cad is not None:
        cad_rgb = load_rgb(cad)
        if cad_rgb.shape[:2] != (h, w):
            cad_rgb = np.asarray(cv2.resize(cad_rgb, (w, h), interpolation=cv2.INTER_AREA), dtype=np.uint8)
    return Assembly(
        real_path=Path(real),
        real_rgb=real_rgb,
        ids=ids,
        parts=load_parts(json_path),
        cad_rgb=cad_rgb,
        cad_path=cad,
        mask_path=Path(mask),
        json_path=Path(json_path),
    )
