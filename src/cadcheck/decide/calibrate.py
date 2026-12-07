"""Fit the fusion model and conformal thresholds on synthetic samples.

Cross-conformal by *seed part*: samples are grouped by the physical part they were generated from, each
group is predicted by models fit without it (out-of-fold), and the thresholds are quantiles of those
out-of-fold probabilities. The deployed models are then fit on all samples. Thresholds are per class when
the class has enough out-of-fold samples of both labels, otherwise shared. A class whose cues separate
poorly therefore gets a wide UNCERTAIN band instead of dragging every other class's band open.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
from numpy.typing import NDArray
from sklearn.linear_model import LogisticRegression

from cadcheck.config import Config
from cadcheck.decide.fusion import POOLED, Calibration, Envelope, LinearModel
from cadcheck.eval.synth_negatives import Sample
from cadcheck.evidence.extract import FEATURES

log = logging.getLogger(__name__)
F64 = NDArray[np.float64]


def _fit(X: F64, y: NDArray[np.int64], c: float, seed: int) -> LinearModel:
    mean = X.mean(0)
    scale = X.std(0)
    scale[scale < 1e-6] = 1.0
    lr = LogisticRegression(C=c, class_weight="balanced", random_state=seed, max_iter=2000)
    lr.fit((X - mean) / scale, y)
    return LinearModel(mean, scale, lr.coef_[0].astype(np.float64), float(lr.intercept_[0]), int(len(y)))


def conformal_thresholds(p_on_absent: F64, p_on_present: F64, alpha: float, beta: float) -> tuple[float, float]:
    """tau_lo: at most alpha of absent samples have P <= tau_lo; tau_hi: at most beta of present have P >= tau_hi."""
    a = np.sort(p_on_absent)
    p = np.sort(p_on_present)
    k_lo = int(np.floor(alpha * (len(a) + 1))) - 1
    tau_lo = float(a[k_lo]) - 1e-9 if k_lo >= 0 else 0.0
    k_hi = int(np.ceil((1 - beta) * (len(p) + 1))) - 1
    tau_hi = float(p[k_hi]) + 1e-9 if k_hi < len(p) else 1.0
    if tau_lo >= tau_hi:  # the classes separate: one threshold between them
        tau_lo = tau_hi = 0.5 * (tau_lo + tau_hi)
    return max(0.0, tau_lo), min(1.0, tau_hi)


def _xy(ss: list[Sample]) -> tuple[F64, NDArray[np.int64]]:
    return np.array([s.features.vector() for s in ss], np.float64), np.array([s.label for s in ss], np.int64)


def fit_models(train: list[Sample], cfg: Config) -> dict[str, LinearModel]:
    cc = cfg.calibration
    X, y = _xy(train)
    if len(np.unique(y)) < 2:
        raise ValueError("calibration set needs both present and absent samples")
    models = {POOLED: _fit(X, y, cc.logreg_c, cc.seed)}
    for cls in sorted({s.cls for s in train}):
        sub = [s for s in train if s.cls == cls]
        Xc, yc = _xy(sub)
        if len(sub) >= cc.min_class_samples and len(np.unique(yc)) == 2:
            models[cls] = _fit(Xc, yc, cc.logreg_c, cc.seed)
    return models


def _predict(models: dict[str, LinearModel], s: Sample) -> float:
    m = models.get(s.cls, models[POOLED])
    return float(m.p_absent(s.features.vector().reshape(1, -1))[0])


def calibrate(samples: list[Sample], cfg: Config, trained_on: str) -> Calibration:
    cc = cfg.calibration
    keys = sorted({(s.source, s.stencil) for s in samples})
    if len(keys) < 2:
        raise ValueError("need at least two seed parts for cross-conformal calibration")
    rng = np.random.default_rng(cc.seed)
    k = min(cc.cv_folds, len(keys))
    fold_of = {key: int(f) for key, f in zip(keys, rng.permutation(np.arange(len(keys)) % k), strict=True)}
    oof = np.full(len(samples), np.nan)
    for f in range(k):
        train = [s for s in samples if fold_of[(s.source, s.stencil)] != f]
        try:
            models = fit_models(train, cfg)
        except ValueError:
            continue
        for i, s in enumerate(samples):
            if fold_of[(s.source, s.stencil)] == f:
                oof[i] = _predict(models, s)
    ok = ~np.isnan(oof)
    y = np.array([s.label for s in samples])
    cls_arr = np.array([s.cls for s in samples])
    alpha, beta = cfg.decision.alpha, cfg.decision.beta
    if (y[ok] == 1).sum() == 0 or (y[ok] == 0).sum() == 0:
        raise ValueError("out-of-fold predictions lack one of the labels; add seed parts")
    thresholds: dict[str, tuple[float, float]] = {
        POOLED: conformal_thresholds(oof[ok & (y == 1)], oof[ok & (y == 0)], alpha, beta)
    }
    for cls in sorted(set(cls_arr.tolist())):
        sel = ok & (cls_arr == cls)
        if (y[sel] == 1).sum() >= cc.min_class_oof and (y[sel] == 0).sum() >= cc.min_class_oof // 2:
            thresholds[cls] = conformal_thresholds(oof[sel & (y == 1)], oof[sel & (y == 0)], alpha, beta)
    models = fit_models(samples, cfg)

    def rates(sel: NDArray[np.bool_], lo: float, hi: float) -> dict[str, float]:
        pa, pp = oof[sel & (y == 1)], oof[sel & (y == 0)]
        allp = oof[sel]
        return {
            "missed_absent": float(np.mean(pa <= lo)) if len(pa) else float("nan"),
            "false_alarm": float(np.mean(pp >= hi)) if len(pp) else float("nan"),
            "uncertain": float(np.mean((allp > lo) & (allp < hi))) if len(allp) else float("nan"),
            "n": int(sel.sum()),
        }

    per_cls = {}
    for cls in sorted(set(cls_arr.tolist())):
        lo, hi = thresholds.get(cls, thresholds[POOLED])
        per_cls[cls] = {
            "tau_lo": lo,
            "tau_hi": hi,
            "own_thresholds": cls in thresholds,
            **rates(ok & (cls_arr == cls), lo, hi),
        }
    meta: dict[str, Any] = {
        "trained_on": trained_on,
        "n_samples": len(samples),
        "seed_parts": [f"{a}:{b}" for a, b in keys],
        "cv_folds": k,
        "classes_seen": sorted(set(cls_arr.tolist())),
        "classes_with_own_model": sorted(c for c in models if c != POOLED),
        "out_of_fold": per_cls,
        "seed": cc.seed,
    }
    envelopes: dict[str, Envelope] = {}
    for cls in sorted(set(cls_arr.tolist())):
        Xc = np.array([s.features.vector() for s in samples if s.cls == cls], np.float64)
        cov = np.cov(Xc.T) + np.diag(np.maximum(Xc.var(0), 1e-6)) * cc.envelope_ridge
        envelopes[cls] = Envelope(np.asarray(Xc.mean(0), np.float64), np.asarray(np.linalg.inv(cov), np.float64))
    lo, hi = thresholds[POOLED]
    log.info(
        "calibration %s: pooled tau=(%.3f, %.3f); per class %s",
        trained_on,
        lo,
        hi,
        {c: (round(v["tau_lo"], 3), round(v["tau_hi"], 3), round(v["uncertain"], 2)) for c, v in per_cls.items()},
    )
    return Calibration(list(FEATURES), models, thresholds, alpha, beta, meta, envelopes, cc.ood_d2)
