"""Command-line interface."""

from __future__ import annotations

import logging
from pathlib import Path

import typer

from cadcheck.config import Config, config_dir, load_class_overrides, load_config
from cadcheck.decide.base import Decider, RulesDecider
from cadcheck.decide.fusion import Calibration, FusionDecider
from cadcheck.io.adapter import discover, load_assembly, load_mask_ids, load_parts
from cadcheck.logutil import setup_logging
from cadcheck.mask.classes import assign_classes
from cadcheck.mask.sanitise import clean_parts
from cadcheck.outputs import write_outputs
from cadcheck.pipeline import analyse, default_tag
from cadcheck.render.index import Entry, write_index
from cadcheck.render.overlay import legend_text

log = logging.getLogger("cadcheck")
app = typer.Typer(add_completion=False, no_args_is_help=True, help="CAD-vs-real part presence checker")


@app.callback()
def _root() -> None:
    """CAD-vs-real part presence checker."""


@app.command()
def inspect(
    case: Path = typer.Option(..., "--case", help="Directory holding mask, part JSON, CAD render and photos"),
    config: Path | None = typer.Option(None, "--config", help="YAML merged over configs/default.yaml"),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Print the files found, the part list and which parts are visible in the mask."""
    setup_logging(verbose)
    cfg = load_config(config)
    files = discover(case)
    typer.echo(f"mask : {files.mask.name}\njson : {files.json.name}\ncad  : {files.cad.name if files.cad else '-'}")
    typer.echo("real : " + ", ".join(p.name for p in files.reals))
    ids = load_mask_ids(files.mask)
    h, w = ids.shape
    parts = clean_parts(ids, load_parts(files.json), cfg.mask)
    assign_classes(parts, h * w, cfg.classes, load_class_overrides())
    typer.echo(f"size : {w}x{h}  parts listed: {len(parts)}")
    typer.echo(f"{'id':>3} {'name':40s} {'raw_px':>8} {'clean_px':>8} {'bbox':>22} {'class':>14}  visible")
    for pr in parts:
        if pr.visible:
            r = pr.region()
            bbox = f"{r.x},{r.y},{r.w}x{r.h}"
            typer.echo(
                f"{pr.stencil:3d} {pr.meta.name[:40]:40s} {pr.raw_px:8d} {r.area:8d} {bbox:>22} {pr.cls:>14}  yes"
            )
        else:
            typer.echo(f"{pr.stencil:3d} {pr.meta.name[:40]:40s} {pr.raw_px:8d} {0:8d} {'-':>22} {'-':>14}  NO")
    nv = sum(not p.visible for p in parts)
    typer.echo(f"visible: {len(parts) - nv}   not visible in this view: {nv}")


def _pick_decider(cfg: Config, rules: bool, calibration: Path | None = None) -> Decider:
    cal_path = calibration or config_dir() / "calibration.json"
    if rules:
        return RulesDecider(cfg.rules)
    if not cal_path.exists():
        log.warning("no calibration file at %s; using the hand-set rule fallback", cal_path)
        return RulesDecider(cfg.rules)
    return FusionDecider(Calibration.load(cal_path), cfg.rules)


@app.command("calibrate")
def calibrate_cmd(
    case: list[Path] = typer.Option(..., "--case", help="Case directories to generate synthetic defects from"),
    out: Path = typer.Option(Path("configs/calibration.json"), "--out"),
    config: Path | None = typer.Option(None, "--config"),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Fit the evidence-fusion model and conformal thresholds on synthetic defects."""
    from cadcheck.eval.benchmark import run_calibration

    setup_logging(verbose)
    cal = run_calibration(list(case), load_config(config))
    cal.save(out)
    typer.echo(f"wrote {out}")
    for cls, v in cal.meta["out_of_fold"].items():
        typer.echo(
            f"  {cls:15s} tau=({v['tau_lo']:.3f}, {v['tau_hi']:.3f}) out-of-fold: missed-absent "
            f"{v['missed_absent']:.3f} false-alarm {v['false_alarm']:.3f} uncertain {v['uncertain']:.3f} (n={v['n']})"
        )


@app.command()
def benchmark(
    case: list[Path] = typer.Option(..., "--case", help="Case directories (at least two for LOAO)"),
    out: Path = typer.Option(Path("runs/benchmark"), "--out"),
    config: Path | None = typer.Option(None, "--config"),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Leave-one-assembly-out evaluation: calibrate on the other cases, test on the held-out one."""
    from cadcheck.eval.benchmark import loao

    setup_logging(verbose)
    if len(case) < 2:
        raise typer.BadParameter("need at least two --case directories")
    loao(list(case), load_config(config), out)
    typer.echo((out / "loao_summary.md").read_text(encoding="utf-8"))


@app.command()
def run(
    case: Path | None = typer.Option(None, "--case", help="Case directory (auto-discovers files)"),
    real: list[Path] = typer.Option([], "--real", help="Photo(s) to check; default: every photo in --case"),
    mask: Path | None = typer.Option(None, "--mask", help="Stencil mask (overrides discovery)"),
    json_path: Path | None = typer.Option(None, "--json", help="Part list JSON (overrides discovery)"),
    cad: Path | None = typer.Option(None, "--cad", help="CAD render (overrides discovery)"),
    out: Path = typer.Option(Path("out"), "--out", help="Output directory"),
    tag: str | None = typer.Option(None, "--tag", help="Output name prefix (single photo only)"),
    config: Path | None = typer.Option(None, "--config", help="YAML merged over configs/default.yaml"),
    no_register: bool = typer.Option(False, "--no-register", help="Skip registration (identity transform)"),
    rules: bool = typer.Option(False, "--rules", help="Force the hand-set rule fallback"),
    calibration: Path | None = typer.Option(None, "--calibration", help="calibration.json (default: configs/)"),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Check every visible part of the assembly in one or more photos."""
    setup_logging(verbose)
    cfg = load_config(config)
    root = case
    if case is not None:
        files = discover(case)
        mask = mask or files.mask
        json_path = json_path or files.json
        cad = cad or files.cad
        real = real or list(files.reals)
    if mask is None or json_path is None or not real:
        raise typer.BadParameter("give --case, or all of --mask, --json and --real")
    if tag is not None and len(real) > 1:
        raise typer.BadParameter("--tag only works with a single --real")
    decider = _pick_decider(cfg, rules, calibration)
    entries: list[Entry] = []
    for rp in real:
        asm = load_assembly(mask, json_path, rp, cad, cfg.ingest.aspect_tolerance)
        t = tag or default_tag(rp, root if root is not None else rp.parent)
        an = analyse(asm, cfg, decider, t, use_registration=not no_register)
        paths = write_outputs(an, asm, cfg, out)
        entries.append(Entry(an.report, paths["html"].name, paths["real"].name))
        typer.echo(f"{legend_text(an.report)}   [{an.runtime_s:.1f} s] -> {paths['json']}")
    idx = write_index(out / f"index_{entries[0].report.tag}.html" if len(entries) == 1 else out / "index.html", entries)
    typer.echo(f"overview: {idx}")


def main() -> None:  # pragma: no cover
    app()


if __name__ == "__main__":  # pragma: no cover
    main()
