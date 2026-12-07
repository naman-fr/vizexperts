"""Calibration driver and leave-one-assembly-out (LOAO) benchmark."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml
from numpy.typing import NDArray

from cadcheck.align.transform import warp_region
from cadcheck.config import Config, config_dir
from cadcheck.decide.base import Decider, RulesDecider
from cadcheck.decide.calibrate import calibrate
from cadcheck.decide.fusion import Calibration, FusionDecider
from cadcheck.eval.metrics import Row, summarise
from cadcheck.eval.synth_negatives import Sample, generate
from cadcheck.evidence.base import WorkImage
from cadcheck.io.adapter import Assembly, discover, load_assembly
from cadcheck.pipeline import analyse

log = logging.getLogger(__name__)


@cache
def _load(mask: Path, json_path: Path, real: Path, cad: Path | None, tol: float) -> Assembly:
    return load_assembly(mask, json_path, real, cad, tol)


def case_assembly(case: Path, photo: Path, cfg: Config) -> Assembly:
    f = discover(case)
    return _load(f.mask, f.json, photo, f.cad, cfg.ingest.aspect_tolerance)


@dataclass
class Seeds:
    source: str
    rgb_small: NDArray[np.uint8]
    work: WorkImage
    parts: list[tuple[int, str, Any]]


def seeds_for(case: Path, cfg: Config) -> Seeds:
    """Seed parts = parts the rule fallback calls PRESENT on the case's base (first) photo."""
    files = discover(case)
    photo = files.reals[0]
    asm = case_assembly(case, photo, cfg)
    an = analyse(asm, cfg, RulesDecider(cfg.rules), f"seed_{case.name}")
    work = WorkImage.from_rgb(asm.real_rgb, cfg.work)
    sc = work.scale
    rgb_small = cv2.resize(asm.real_rgb, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA) if sc < 1 else asm.real_rgb
    status = {p.stencil: p for p in an.report.parts}
    seeds = []
    for pr in an.parts:
        p = status[pr.stencil]
        if pr.visible and pr.role == "part" and p.status == "PRESENT":
            seeds.append((pr.stencil, pr.cls, warp_region(pr.region(), an.transform.H_global, sc)))
    log.info("%s: %d seed parts %s", case.name, len(seeds), [s[0] for s in seeds])
    return Seeds(f"{case.name}/{photo.name}", np.asarray(rgb_small, np.uint8), work, seeds)


def build_samples(cases: list[Path], cfg: Config) -> list[Sample]:
    out: list[Sample] = []
    for i, c in enumerate(cases):
        s = seeds_for(c, cfg)
        out += generate(s.source, s.rgb_small, s.work, s.parts, cfg, seed=cfg.calibration.seed + 1000 * i)
    return out


def run_calibration(cases: list[Path], cfg: Config) -> Calibration:
    samples = build_samples(cases, cfg)
    return calibrate(samples, cfg, trained_on="+".join(c.name for c in cases))


def load_labels(path: Path | None = None) -> dict[str, dict[str, dict[str, list[int]]]]:
    p = path or config_dir() / "eval_labels.yaml"
    with open(p, encoding="utf-8") as f:
        return dict(yaml.safe_load(f))


def evaluate(
    cases: list[Path], cfg: Config, decider: Decider, labels: dict[str, Any], registration: bool = True
) -> tuple[list[Row], list[dict[str, Any]]]:
    rows: list[Row] = []
    per_photo: list[dict[str, Any]] = []
    for case in cases:
        lab = labels.get(case.name, {})
        for photo in discover(case).reals:
            if photo.name not in lab:
                continue
            absent = set(lab[photo.name].get("absent", []))
            amb = set(lab[photo.name].get("ambiguous", []))
            asm = case_assembly(case, photo, cfg)
            an = analyse(asm, cfg, decider, f"{case.name}_{photo.stem}", use_registration=registration)
            got: dict[str, Any] = {
                "photo": f"{case.name}/{photo.name}",
                "runtime_s": round(an.runtime_s, 2),
                "registration": an.transform.method,
                "parts": {},
            }
            for p in an.report.parts:
                if p.role != "part" or p.status == "NOT_VISIBLE_IN_VIEW":
                    continue
                got["parts"][p.stencil] = {"status": p.status, "p_absent": p.p_absent}
                if p.stencil in amb:
                    continue
                rows.append(Row(got["photo"], p.stencil, p.cls, int(p.stencil in absent), p.status))
            per_photo.append(got)
    return rows, per_photo


def _thr(cal: Calibration) -> dict[str, list[float]]:
    return {k: [round(v[0], 3), round(v[1], 3)] for k, v in sorted(cal.thresholds.items())}


def loao(cases: list[Path], cfg: Config, out: Path) -> dict[str, Any]:
    """For each case: calibrate on synthetic edits of the *other* cases, evaluate on this case's photos."""
    labels = load_labels()
    out.mkdir(parents=True, exist_ok=True)
    result: dict[str, Any] = {"protocol": "leave-one-assembly-out", "folds": [], "overall": {}}
    agg: dict[str, list[Row]] = {}
    for held in cases:
        train = [c for c in cases if c != held]
        cal = run_calibration(train, cfg)
        cal.save(out / f"calibration_without_{held.name}.json")
        variants: dict[str, tuple[Decider, bool]] = {
            "rules_fallback (hand-set on these photos)": (RulesDecider(cfg.rules), True),
            "calibrated, registration on": (FusionDecider(cal, cfg.rules), True),
            "calibrated, registration off": (FusionDecider(cal, cfg.rules), False),
        }
        fold: dict[str, Any] = {
            "held_out": held.name,
            "trained_on": [c.name for c in train],
            "thresholds": _thr(cal),
            "calibration_meta": cal.meta,
            "variants": {},
        }
        for name, (dec, reg) in variants.items():
            rows, per_photo = evaluate([held], cfg, dec, labels, registration=reg)
            agg.setdefault(name, []).extend(rows)
            per_cls = {c: summarise([r for r in rows if r.cls == c]) for c in sorted({r.cls for r in rows})}
            fold["variants"][name] = {"overall": summarise(rows), "per_class": per_cls, "photos": per_photo}
        result["folds"].append(fold)
    # Optimistic protocol: calibrate on synthetic edits of the same assembly's base photo.
    for case in cases:
        cal = run_calibration([case], cfg)
        name = "calibrated on same assembly (scene leakage, optimistic)"
        rows, per_photo = evaluate([case], cfg, FusionDecider(cal, cfg.rules), labels)
        agg.setdefault(name, []).extend(rows)
        result.setdefault("same_assembly", []).append(
            {
                "case": case.name,
                "thresholds": _thr(cal),
                "overall": summarise(rows),
                "photos": per_photo,
                "calibration_meta": cal.meta,
            }
        )
    for name, rows in agg.items():
        result["overall"][name] = summarise(rows)
    (out / "loao_report.json").write_text(json.dumps(result, indent=1, default=str) + "\n", encoding="utf-8")
    (out / "loao_summary.md").write_text(markdown_summary(result), encoding="utf-8")
    return result


def markdown_summary(result: dict[str, Any]) -> str:
    lines = [
        "| variant | parts | absent | TP | FN (said present) | FP | uncertain | recall absent | false alarm |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for name, s in result["overall"].items():
        ci = s["ci95"]
        rec = f"{s['recall_absent']:.2f}" + (
            f" [{ci['recall_absent'][0]:.2f}, {ci['recall_absent'][1]:.2f}]" if ci["recall_absent"] else ""
        )
        fa = f"{s['false_alarm']:.2f}" + (
            f" [{ci['false_alarm'][0]:.2f}, {ci['false_alarm'][1]:.2f}]" if ci["false_alarm"] else ""
        )
        lines.append(
            f"| {name} | {s['n_parts']} | {s['n_absent']} | {s['tp']} | {s['fn']} | {s['fp']} | "
            f"{s['uncertain']} | {rec} | {fa} |"
        )
    lines.append("")
    for fold in result["folds"]:
        lines.append(
            f"Held out **{fold['held_out']}** (calibrated on {', '.join(fold['trained_on'])}): "
            f"thresholds (tau_lo, tau_hi) {fold['thresholds']}"
        )
        for name, v in fold["variants"].items():
            for ph in v["photos"]:
                parts = ", ".join(f"{k}:{d['status'][:4]}" for k, d in ph["parts"].items())
                lines.append(f"- {name} / {ph['photo']}: {parts}")
        lines.append("")
    return "\n".join(lines) + "\n"
