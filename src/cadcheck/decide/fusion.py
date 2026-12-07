"""S4: calibrated evidence fusion with abstention.

A logistic regression per part class (pooled when a class has too few calibration samples) maps the
evidence vector to P(absent). Two thresholds from split-conformal calibration turn it into a verdict:

* ``P >= tau_hi``  ABSENT     (tau_hi bounds the false-alarm rate on present parts by beta)
* ``P <= tau_lo``  PRESENT    (tau_lo bounds the missed-absence rate on absent parts by alpha)
* otherwise        UNCERTAIN  (send to a person or the optional VLM tie-breaker)

The model and thresholds are read from ``calibration.json`` written by ``cadcheck calibrate``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from cadcheck.config import RulesCfg
from cadcheck.decide.rules_fallback import Verdict, decide_rules
from cadcheck.evidence.extract import FEATURES, PartFeatures

F64 = NDArray[np.float64]
POOLED = "_pooled"


@dataclass
class LinearModel:
    mean: F64
    scale: F64
    coef: F64
    intercept: float
    n: int

    def p_absent(self, x: F64) -> F64:
        z = ((x - self.mean) / self.scale) @ self.coef + self.intercept
        return np.asarray(1.0 / (1.0 + np.exp(-z)), np.float64)

    def to_json(self) -> dict[str, Any]:
        return {
            "mean": self.mean.tolist(),
            "scale": self.scale.tolist(),
            "coef": self.coef.tolist(),
            "intercept": self.intercept,
            "n": self.n,
        }

    @classmethod
    def from_json(cls, d: dict[str, Any]) -> LinearModel:
        return cls(
            np.array(d["mean"], np.float64),
            np.array(d["scale"], np.float64),
            np.array(d["coef"], np.float64),
            float(d["intercept"]),
            int(d["n"]),
        )


@dataclass
class Envelope:
    """Feature distribution of a class's calibration samples, for out-of-distribution checks."""

    mean: F64
    prec: F64  # inverse covariance (regularised)

    def d2(self, x: F64) -> float:
        d = x - self.mean
        return float(d @ self.prec @ d)

    def to_json(self) -> dict[str, Any]:
        return {"mean": self.mean.tolist(), "prec": self.prec.tolist()}

    @classmethod
    def from_json(cls, d: dict[str, Any]) -> Envelope:
        return cls(np.array(d["mean"], np.float64), np.array(d["prec"], np.float64))


@dataclass
class Calibration:
    features: list[str]
    models: dict[str, LinearModel]
    thresholds: dict[str, tuple[float, float]]  # class (or _pooled) -> (tau_lo, tau_hi)
    alpha: float
    beta: float
    meta: dict[str, Any]
    envelopes: dict[str, Envelope]
    ood_d2: float

    @property
    def tau_lo(self) -> float:
        return self.thresholds[POOLED][0]

    @property
    def tau_hi(self) -> float:
        return self.thresholds[POOLED][1]

    def thresholds_for(self, cls: str) -> tuple[float, float]:
        return self.thresholds.get(cls, self.thresholds[POOLED])

    def model_for(self, cls: str) -> tuple[str, LinearModel]:
        if cls in self.models:
            return cls, self.models[cls]
        return POOLED, self.models[POOLED]

    def to_json(self) -> dict[str, Any]:
        return {
            "format": "cadcheck-calibration/1",
            "features": self.features,
            "models": {k: v.to_json() for k, v in sorted(self.models.items())},
            "envelopes": {k: v.to_json() for k, v in sorted(self.envelopes.items())},
            "ood_d2": self.ood_d2,
            "thresholds": {k: list(v) for k, v in sorted(self.thresholds.items())},
            "alpha": self.alpha,
            "beta": self.beta,
            "meta": self.meta,
        }

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_json(), indent=1) + "\n", encoding="utf-8", newline="\n")

    @classmethod
    def load(cls, path: Path) -> Calibration:
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        if d.get("format") != "cadcheck-calibration/1":
            raise ValueError(f"{path}: not a cadcheck calibration file")
        if list(d["features"]) != list(FEATURES):
            raise ValueError(f"{path}: feature list {d['features']} does not match this version {list(FEATURES)}")
        return cls(
            list(d["features"]),
            {k: LinearModel.from_json(v) for k, v in d["models"].items()},
            {k: (float(v[0]), float(v[1])) for k, v in d["thresholds"].items()},
            float(d["alpha"]),
            float(d["beta"]),
            dict(d["meta"]),
            {k: Envelope.from_json(v) for k, v in d["envelopes"].items()},
            float(d["ood_d2"]),
        )


def verdict_from_p(p: float, tau_lo: float, tau_hi: float, group: str) -> Verdict:
    if p >= tau_hi:
        return Verdict("ABSENT", p, p, f"calibrated:{group}")
    if p <= tau_lo:
        return Verdict("PRESENT", 1.0 - p, p, f"calibrated:{group}")
    return Verdict("UNCERTAIN", 1.0 - abs(2 * p - 1), p, f"calibrated:{group}")


class FusionDecider:
    def __init__(self, cal: Calibration, rules: RulesCfg) -> None:
        self.cal, self.rules = cal, rules
        self.name = f"calibrated ({cal.meta.get('trained_on', '?')})"

    def decide(self, f: PartFeatures, role: str, cls: str) -> Verdict:
        if role == "anchor":
            # Anchors are registration references, not inspected parts; keep the simple edge check.
            return decide_rules(f, role, cls, self.rules)
        seen = self.cal.meta.get("classes_seen")
        if seen is not None and cls not in seen:
            # No calibration data for this kind of part: the model has no basis for a verdict.
            return Verdict("UNCERTAIN", 0.0, None, "calibrated:unseen_class")
        group, m = self.cal.model_for(cls)
        x = f.vector()
        env = self.cal.envelopes.get(cls)
        if env is not None and env.d2(x) > self.cal.ood_d2:
            # Evidence unlike anything this class showed during calibration (other material, lighting, view).
            return Verdict("UNCERTAIN", 0.0, None, f"calibrated:{group}:out_of_range")
        p = float(m.p_absent(x.reshape(1, -1))[0])
        lo, hi = self.cal.thresholds_for(cls)
        return verdict_from_p(p, lo, hi, group)
