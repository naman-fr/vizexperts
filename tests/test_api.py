from __future__ import annotations

import io
import json

import numpy as np
import pytest
from PIL import Image

fastapi = pytest.importorskip("fastapi")
pytest.importorskip("multipart")
from fastapi.testclient import TestClient  # noqa: E402

from cadcheck.api import app  # noqa: E402


def _png(arr: np.ndarray, fmt: str = "PNG") -> bytes:
    b = io.BytesIO()
    Image.fromarray(arr).save(b, format=fmt)
    return b.getvalue()


def test_verify_synthetic_assembly() -> None:
    h, w = 600, 800
    ids = np.zeros((h, w, 3), np.uint8)
    ids[100:500, 150:650, 0] = 2  # housing (anchor)
    yy, xx = np.mgrid[:h, :w]
    ids[(yy - 300) ** 2 + (xx - 400) ** 2 < 40**2, 0] = 7  # bolt head
    real = np.full((h, w, 3), 60, np.uint8)
    real[100:500, 150:650] = 120
    real[(yy - 300) ** 2 + (xx - 400) ** 2 < 40**2] = 220
    parts = {
        "x.bmp": [
            {"NodeId": 1, "Name": "box", "StencilValue": 2},
            {"NodeId": 2, "Name": "b", "StencilValue": 7},
            {"NodeId": 3, "Name": "hidden", "StencilValue": 9},
        ]
    }
    client = TestClient(app)
    r = client.post(
        "/verify",
        files={
            "mask": ("m.bmp", _png(ids, "BMP"), "image/bmp"),
            "parts": ("p.json", json.dumps(parts).encode(), "application/json"),
            "real": ("r.png", _png(real), "image/png"),
        },
    )
    assert r.status_code == 200, r.text
    rep = r.json()
    st = {p["stencil"]: p["status"] for p in rep["parts"]}
    assert st[9] == "NOT_VISIBLE_IN_VIEW"
    assert st[7] in ("PRESENT", "UNCERTAIN")
    assert client.get("/health").json() == {"status": "ok"}


def test_verify_rejects_bad_mask() -> None:
    bad = np.zeros((50, 50, 3), np.uint8)
    bad[..., 1] = 3
    client = TestClient(app)
    r = client.post(
        "/verify",
        files={
            "mask": ("m.png", _png(bad), "image/png"),
            "parts": ("p.json", b'{"k": []}', "application/json"),
            "real": ("r.png", _png(bad), "image/png"),
        },
    )
    assert r.status_code == 422
