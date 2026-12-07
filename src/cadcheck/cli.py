"""Command-line interface."""

from __future__ import annotations

from pathlib import Path

import typer

from cadcheck.config import load_class_overrides, load_config
from cadcheck.io.adapter import discover, load_mask_ids, load_parts
from cadcheck.logutil import setup_logging
from cadcheck.mask.classes import assign_classes
from cadcheck.mask.sanitise import clean_parts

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


def main() -> None:  # pragma: no cover
    app()


if __name__ == "__main__":  # pragma: no cover
    main()
