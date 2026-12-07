"""Absent-vs-present metrics with bootstrap confidence intervals."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Row:
    photo: str
    stencil: int
    cls: str
    truth: int  # 1 = absent
    status: str


def _rates(rows: list[Row]) -> dict[str, float]:
    ab = [r for r in rows if r.truth == 1]
    pr = [r for r in rows if r.truth == 0]
    return {
        "recall_absent": float(np.mean([r.status == "ABSENT" for r in ab])) if ab else float("nan"),
        "missed_absent": float(np.mean([r.status == "PRESENT" for r in ab])) if ab else float("nan"),
        "false_alarm": float(np.mean([r.status == "ABSENT" for r in pr])) if pr else float("nan"),
        "uncertain_rate": float(np.mean([r.status == "UNCERTAIN" for r in rows])) if rows else float("nan"),
    }


def summarise(rows: list[Row], n_boot: int = 2000, seed: int = 0) -> dict[str, object]:
    """Point estimates, counts and percentile-bootstrap 95 % CIs (resampling parts)."""
    rng = np.random.default_rng(seed)
    point = _rates(rows)
    boots: dict[str, list[float]] = {k: [] for k in point}
    if rows:
        idx = np.arange(len(rows))
        for _ in range(n_boot):
            b = _rates([rows[i] for i in rng.choice(idx, len(idx))])
            for k, v in b.items():
                if not np.isnan(v):
                    boots[k].append(v)
    ci = {k: ([float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if v else None) for k, v in boots.items()}
    return {
        "n_parts": len(rows),
        "n_absent": sum(r.truth == 1 for r in rows),
        "tp": sum(r.truth == 1 and r.status == "ABSENT" for r in rows),
        "fn": sum(r.truth == 1 and r.status == "PRESENT" for r in rows),
        "fp": sum(r.truth == 0 and r.status == "ABSENT" for r in rows),
        "uncertain": sum(r.status == "UNCERTAIN" for r in rows),
        **{k: round(v, 4) for k, v in point.items()},
        "ci95": ci,
    }
