"""One overview page for a batch of photos: thumbnail, counts and the parts called absent, per photo."""

from __future__ import annotations

import html
from dataclasses import dataclass
from pathlib import Path

from cadcheck.io.schema import Report


@dataclass(frozen=True)
class Entry:
    report: Report
    report_href: str
    image_href: str


def render_index(entries: list[Entry], title: str = "CADCheck results") -> str:
    rows = []
    for e in entries:
        r, s = e.report, e.report.summary
        absent = ", ".join(str(p.stencil) for p in r.parts if p.status == "ABSENT" and p.role == "part") or "none"
        unc = ", ".join(str(p.stencil) for p in r.parts if p.status == "UNCERTAIN" and p.role == "part") or "none"
        rows.append(
            f'<tr><td><a href="{html.escape(e.report_href)}"><img src="{html.escape(e.image_href)}" alt=""></a></td>'
            f"<td><b>{html.escape(r.real)}</b><div class=m>{html.escape(r.tag)}</div></td>"
            f"<td class=ok>{s.present}</td><td class=bad>{s.absent}</td><td class=unc>{s.uncertain}</td>"
            f"<td class=m>{s.not_visible_in_view}</td><td class=bad>{html.escape(absent)}</td>"
            f"<td class=unc>{html.escape(unc)}</td>"
            f'<td><a href="{html.escape(e.report_href)}">open report</a></td></tr>'
        )
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><title>{html.escape(title)}</title>
<style>body{{font:14px/1.45 system-ui,sans-serif;margin:24px;color:#111827}}
table{{border-collapse:collapse;width:100%}}td,th{{border-bottom:1px solid #e5e7eb;padding:8px;text-align:left;
vertical-align:middle}}th{{background:#f9fafb}}img{{height:120px;border:1px solid #e5e7eb;border-radius:4px}}
.ok{{color:#1f9d3a;font-weight:600}}.bad{{color:#d0312d;font-weight:600}}.unc{{color:#c98a00;font-weight:600}}
.m{{color:#6b7280}}</style></head><body><h1>{html.escape(title)}</h1>
<p class=m>Green = present, red = absent, amber = uncertain (sent to a person). Parts hidden from the camera are
counted as not visible and never judged. Click a row's image or link for the per-part report.</p>
<table><tr><th></th><th>photo</th><th>present</th><th>absent</th><th>uncertain</th><th>not visible</th>
<th>absent parts</th><th>uncertain parts</th><th></th></tr>
{"".join(rows)}</table></body></html>
"""


def write_index(path: Path, entries: list[Entry], title: str = "CADCheck results") -> Path:
    path.write_text(render_index(entries, title), encoding="utf-8", newline="\n")
    return path
