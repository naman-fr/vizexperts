"""HTTP API: ``POST /verify`` with multipart files, returns the JSON report.

Run with ``uvicorn cadcheck.api:app`` (needs the ``[api]`` extra).
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, UploadFile

from cadcheck.cli import _pick_decider
from cadcheck.config import load_config
from cadcheck.io.adapter import DataError, load_assembly
from cadcheck.pipeline import analyse

app = FastAPI(title="CADCheck", version="0.1.0")


async def _save(f: UploadFile, d: Path, name: str) -> Path:
    suffix = Path(f.filename or name).suffix or ".bin"
    p = d / f"{name}{suffix}"
    p.write_bytes(await f.read())
    return p


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/verify")
async def verify(
    mask: UploadFile = File(..., description="stencil mask (ids in the R channel)"),
    parts: UploadFile = File(..., description="part list JSON"),
    real: UploadFile = File(..., description="photo to check"),
    cad: UploadFile | None = File(None, description="CAD render (optional)"),
) -> dict[str, Any]:
    cfg = load_config()
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        mp, jp, rp = await _save(mask, d, "mask"), await _save(parts, d, "parts"), await _save(real, d, "real")
        cp = await _save(cad, d, "cad") if cad is not None else None
        try:
            asm = load_assembly(mp, jp, rp, cp, cfg.ingest.aspect_tolerance)
        except DataError as e:
            raise HTTPException(status_code=422, detail=str(e)) from e
        an = analyse(asm, cfg, _pick_decider(cfg, rules=False), tag=Path(real.filename or "real").stem)
        out: dict[str, Any] = an.report.model_dump(mode="json")
        out["runtime_s"] = round(an.runtime_s, 2)
        return out
