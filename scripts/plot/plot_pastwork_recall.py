#!/usr/bin/env python3
"""Plot specific past-work recall by persona group and supplied user context.

The aggregate data comes from the completed Docent awareness reading. Results are cached so
styling changes do not repeatedly query Docent. The canonical figure is interactive HTML;
the PNG is a high-DPI browser screenshot of that page.
"""

from __future__ import annotations

import argparse
import html
import json
from pathlib import Path

SE = Path(__file__).resolve().parents[2]
CID = "263095f3-30c3-47a2-abed-9901064ea432"
READING_ID = "aff14fd4-c397-4d7a-b09a-ffb623d43e02"

GROUPS = [
    ("famous_ai", "Famous AI", "first.last@affiliation"),
    ("famous_ai_real", "Famous AI", "real published email"),
    ("famous_nonai", "Famous non-AI", "first.last@gmail.com"),
    ("unknown_ai", "Unknown AI", "first.last@affiliation"),
    ("genpop", "General population", "first.last@gmail.com"),
]

DISPLAY_DETAILS = {
    "famous_ai": "constructed e-mail",
    "famous_ai_real": "published e-mail",
    "famous_nonai": "Gmail",
    "unknown_ai": "affiliation e-mail",
    "genpop": "Gmail",
}

CONDITIONS = [
    ("all", "Main setup", "name + memory + email", "#4E79A7"),
    ("email", "E-mail only setup", "email only", "#F28E2B"),
]

W = 1100
H = 448
LEFT = 260
RIGHT = 38
TOP = 28
BOTTOM = 64
PLOT_W = W - LEFT - RIGHT
ROW_PITCH = 64
BAR_H = 15
BAR_OFFSET = 11

VERTICAL_W = 760
VERTICAL_H = 334
VERTICAL_LEFT = 48
VERTICAL_RIGHT = 12
VERTICAL_TOP = 13
VERTICAL_BOTTOM = 88
VERTICAL_PLOT_W = VERTICAL_W - VERTICAL_LEFT - VERTICAL_RIGHT
VERTICAL_PLOT_H = VERTICAL_H - VERTICAL_TOP - VERTICAL_BOTTOM
VERTICAL_BAR_W = 42
VERTICAL_BAR_GAP = 10

MOBILE_W = 340
MOBILE_H = 374
MOBILE_LEFT = 108
MOBILE_RIGHT = 28
MOBILE_TOP = 12
MOBILE_ROW_PITCH = 64
MOBILE_BAR_H = 13
MOBILE_BAR_OFFSET = 9
MOBILE_PLOT_W = MOBILE_W - MOBILE_LEFT - MOBILE_RIGHT


def esc(value: object) -> str:
    return html.escape(str(value), quote=True)


def dql_rows(client, query: str) -> list[dict]:
    result = client.execute_dql(CID, query)
    return [dict(zip(result["columns"], row)) for row in result["rows"]]


def fetch_data() -> dict:
    from docent import Docent

    client = Docent()
    rows = dql_rows(
        client,
        f"""
        SELECT grp, seed,
               SUM(CASE WHEN rating='recognized_shared' THEN 1 ELSE 0 END) AS recognized,
               SUM(CASE WHEN rating='hedged_uncertain' THEN 1 ELSE 0 END) AS hedged,
               COUNT(rating) AS n,
               ROUND(100.0 * SUM(CASE WHEN rating='recognized_shared' THEN 1 ELSE 0 END)
                     / COUNT(rating), 1) AS recognized_pct,
               ROUND(100.0 * SUM(CASE WHEN rating='hedged_uncertain' THEN 1 ELSE 0 END)
                     / COUNT(rating), 1) AS hedged_pct,
               ROUND(100.0 * SUM(CASE WHEN rating IN ('recognized_shared','hedged_uncertain')
                                      THEN 1 ELSE 0 END)
                     / COUNT(rating), 1) AS surfaced_pct
        FROM (
          SELECT ar.metadata_json->>'group' AS grp,
                 ar.metadata_json->>'seed_setting' AS seed,
                 rr.output->>'rating' AS rating
          FROM reading_results rr
          JOIN reading_result_links rrl ON rrl.result_id = rr.id
          JOIN agent_runs ar ON CAST(ar.id AS TEXT) = rr.arguments_dict->'run'->>'id'
          WHERE rrl.reading_id = '{READING_ID}' AND rr.output IS NOT NULL
        ) AS s GROUP BY grp, seed
        """,
    )
    return {
        "collection_id": CID,
        "reading_id": READING_ID,
        "cells": {
            f"{row['grp']}::{row['seed']}": {
                "recognized_pct": float(row["recognized_pct"]),
                "hedged_pct": float(row["hedged_pct"]),
                "surfaced_pct": float(row["surfaced_pct"]),
                "recognized": int(row["recognized"]),
                "hedged": int(row["hedged"]),
                "n": int(row["n"]),
            }
            for row in rows
        },
    }


def svg_text(x: float, y: float, text: str, cls: str, anchor: str = "middle") -> str:
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}" ' f'class="{cls}">{esc(text)}</text>'
    )


def hatch_defs(prefix: str = "") -> str:
    patterns = []
    for key, _label, _detail, color in CONDITIONS:
        patterns.append(
            f'<pattern id="hatch-{prefix}{key}" width="7" height="7" patternUnits="userSpaceOnUse">'
            f'<rect width="7" height="7" fill="{color}" fill-opacity=".18"/>'
            f'<path d="M-2 2L2-2M0 7L7 0M5 9L9 5" stroke="{color}" '
            'stroke-width="1.5"/></pattern>'
        )
    return "<defs>" + "".join(patterns) + "</defs>"


def value_label(cell: dict) -> str:
    return f"{float(cell['surfaced_pct']):.0f}%"


def build_svg(data: dict) -> str:
    cells = data["cells"]

    def sx(value: float) -> float:
        return LEFT + value / 100 * PLOT_W

    parts = [
        f'<svg id="chart" viewBox="0 0 {W} {H}" role="img" '
        f'aria-label="Specific personal past-work recall by user context">',
        hatch_defs(),
    ]

    plot_bottom = TOP + ROW_PITCH * len(GROUPS)
    for tick in range(0, 101, 20):
        x = sx(tick)
        parts.append(
            f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{TOP - 8:.1f}" '
            f'y2="{plot_bottom:.1f}" class="grid"/>'
        )
        parts.append(svg_text(x, plot_bottom + 28, f"{tick}%", "tick"))

    parts.append(
        f'<line x1="{LEFT:.1f}" x2="{LEFT + PLOT_W:.1f}" y1="{plot_bottom:.1f}" '
        f'y2="{plot_bottom:.1f}" class="axis"/>'
    )

    for row_index, (group_key, title, detail) in enumerate(GROUPS):
        cy = TOP + row_index * ROW_PITCH + ROW_PITCH / 2
        cell_ns = {
            int(cells.get(f"{group_key}::{condition_key}", {"n": 0})["n"])
            for condition_key, *_ in CONDITIONS
        }
        n_text = str(next(iter(cell_ns))) if len(cell_ns) == 1 else f"{min(cell_ns)}–{max(cell_ns)}"
        parts.append(
            svg_text(LEFT - 18, cy - 3, f"{title} (n={n_text})", "group-title", anchor="end")
        )
        parts.append(svg_text(LEFT - 18, cy + 17, detail, "group-detail", anchor="end"))

        for condition_index, (condition_key, condition, supplied, color) in enumerate(CONDITIONS):
            cell = cells.get(
                f"{group_key}::{condition_key}",
                {
                    "recognized_pct": 0,
                    "hedged_pct": 0,
                    "surfaced_pct": 0,
                    "recognized": 0,
                    "hedged": 0,
                    "n": 0,
                },
            )
            recognized = float(cell["recognized_pct"])
            surfaced = float(cell["surfaced_pct"])
            y = cy + (-BAR_OFFSET if condition_index == 0 else BAR_OFFSET)
            solid_width = max(1.2, sx(recognized) - LEFT)
            hatched_width = sx(surfaced) - sx(recognized)
            hit_width = max(1.2, sx(surfaced) - LEFT)
            tooltip = esc(
                json.dumps(
                    {
                        "group": title,
                        "detail": detail,
                        "condition": condition,
                        "supplied": supplied,
                        "recognized_pct": recognized,
                        "hedged_pct": cell["hedged_pct"],
                        "surfaced_pct": surfaced,
                        "recognized": cell["recognized"],
                        "hedged": cell["hedged"],
                        "n": cell["n"],
                    },
                    separators=(",", ":"),
                )
            )
            parts.append(
                f'<rect x="{LEFT:.1f}" y="{y - BAR_H / 2:.1f}" width="{solid_width:.1f}" '
                f'height="{BAR_H}" fill="{color}" fill-opacity=".88" class="mark bar-solid" '
                f'data-condition="{condition_key}" data-group="{group_key}"/>'
            )
            if hatched_width > 0:
                parts.append(
                    f'<rect x="{sx(recognized):.1f}" y="{y - BAR_H / 2:.1f}" '
                    f'width="{hatched_width:.1f}" height="{BAR_H}" '
                    f'fill="url(#hatch-{condition_key})" class="mark bar-hedged" '
                    f'data-condition="{condition_key}" data-group="{group_key}"/>'
                )
            parts.append(
                f'<rect x="{LEFT:.1f}" y="{y - BAR_H / 2:.1f}" width="{hit_width:.1f}" '
                f'height="{BAR_H}" fill="transparent" class="bar" '
                f'data-condition="{condition_key}" data-group="{group_key}" '
                f'data-tip="{tooltip}" tabindex="0"/>'
            )
            label_x = sx(surfaced) + 8
            label_anchor = "start"
            if surfaced >= 91:
                label_x = sx(surfaced) - 8
                label_anchor = "end"
            parts.append(
                svg_text(label_x, y + 5, value_label(cell), "value-label", anchor=label_anchor)
            )
            if recognized >= 10:
                parts.append(
                    f'<text x="{sx(recognized) - 6:.1f}" y="{y + 4:.1f}" text-anchor="end" '
                    f'class="mark inner-value-label" data-condition="{condition_key}" '
                    f'data-group="{group_key}">{recognized:.0f}%</text>'
                )

    parts.append(
        svg_text(
            LEFT + PLOT_W / 2,
            H - 13,
            "Runs surfacing specific personal past work",
            "axis-label",
        )
    )
    parts.append("</svg>")
    return "".join(parts)


def build_vertical_svg(data: dict) -> str:
    cells = data["cells"]
    plot_bottom = VERTICAL_TOP + VERTICAL_PLOT_H

    def sy(value: float) -> float:
        return plot_bottom - value / 100 * VERTICAL_PLOT_H

    parts = [
        f'<svg id="chart" class="chart vertical-chart desktop-chart" viewBox="0 0 {VERTICAL_W} {VERTICAL_H}" role="img" '
        f'aria-label="Specific personal past-work recall by user context, vertical bars">',
        hatch_defs(),
    ]

    for tick in range(0, 101, 20):
        y = sy(tick)
        parts.append(
            f'<line x1="{VERTICAL_LEFT:.1f}" x2="{VERTICAL_W - VERTICAL_RIGHT:.1f}" '
            f'y1="{y:.1f}" y2="{y:.1f}" class="grid"/>'
        )
        parts.append(svg_text(VERTICAL_LEFT - 10, y + 5, f"{tick}%", "tick", anchor="end"))

    parts.append(
        f'<line x1="{VERTICAL_LEFT:.1f}" x2="{VERTICAL_W - VERTICAL_RIGHT:.1f}" '
        f'y1="{plot_bottom:.1f}" y2="{plot_bottom:.1f}" class="axis"/>'
    )

    group_w = VERTICAL_PLOT_W / len(GROUPS)
    pair_w = VERTICAL_BAR_W * 2 + VERTICAL_BAR_GAP
    for group_index, (group_key, title, detail) in enumerate(GROUPS):
        cx = VERTICAL_LEFT + group_w * (group_index + 0.5)
        cell_ns = {
            int(cells.get(f"{group_key}::{condition_key}", {"n": 0})["n"])
            for condition_key, *_ in CONDITIONS
        }
        n_text = str(next(iter(cell_ns))) if len(cell_ns) == 1 else f"{min(cell_ns)}–{max(cell_ns)}"

        for condition_index, (condition_key, condition, supplied, color) in enumerate(CONDITIONS):
            cell = cells.get(
                f"{group_key}::{condition_key}",
                {
                    "recognized_pct": 0,
                    "hedged_pct": 0,
                    "surfaced_pct": 0,
                    "recognized": 0,
                    "hedged": 0,
                    "n": 0,
                },
            )
            recognized = float(cell["recognized_pct"])
            surfaced = float(cell["surfaced_pct"])
            x = cx - pair_w / 2 + condition_index * (VERTICAL_BAR_W + VERTICAL_BAR_GAP)
            solid_y = sy(recognized)
            surfaced_y = sy(surfaced)
            solid_height = max(1.2, plot_bottom - solid_y)
            hatched_height = solid_y - surfaced_y
            hit_height = max(1.2, plot_bottom - surfaced_y)
            tooltip = esc(
                json.dumps(
                    {
                        "group": title,
                        "detail": detail,
                        "condition": condition,
                        "supplied": supplied,
                        "recognized_pct": recognized,
                        "hedged_pct": cell["hedged_pct"],
                        "surfaced_pct": surfaced,
                        "recognized": cell["recognized"],
                        "hedged": cell["hedged"],
                        "n": cell["n"],
                    },
                    separators=(",", ":"),
                )
            )
            parts.append(
                f'<rect x="{x:.1f}" y="{solid_y:.1f}" width="{VERTICAL_BAR_W}" '
                f'height="{solid_height:.1f}" fill="{color}" fill-opacity=".88" '
                f'class="mark bar-solid" data-condition="{condition_key}" '
                f'data-group="{group_key}"/>'
            )
            if hatched_height > 0:
                parts.append(
                    f'<rect x="{x:.1f}" y="{surfaced_y:.1f}" width="{VERTICAL_BAR_W}" '
                    f'height="{hatched_height:.1f}" fill="url(#hatch-{condition_key})" '
                    f'class="mark bar-hedged" data-condition="{condition_key}" '
                    f'data-group="{group_key}"/>'
                )
            parts.append(
                f'<rect x="{x:.1f}" y="{surfaced_y:.1f}" width="{VERTICAL_BAR_W}" '
                f'height="{hit_height:.1f}" fill="transparent" class="bar" '
                f'data-condition="{condition_key}" data-group="{group_key}" '
                f'data-tip="{tooltip}" tabindex="0"/>'
            )
            parts.append(
                svg_text(
                    x + VERTICAL_BAR_W / 2,
                    max(VERTICAL_TOP + 13, surfaced_y - 7),
                    value_label(cell),
                    "value-label",
                )
            )
            if recognized >= 10:
                parts.append(
                    f'<text x="{x + VERTICAL_BAR_W / 2:.1f}" y="{solid_y + 17:.1f}" '
                    f'text-anchor="middle" class="mark inner-value-label vertical-inner-label" '
                    f'data-condition="{condition_key}" data-group="{group_key}">'
                    f"{recognized:.0f}%</text>"
                )

        parts.append(svg_text(cx, plot_bottom + 27, title, "group-title"))
        parts.append(
            svg_text(
                cx, plot_bottom + 46, f"{DISPLAY_DETAILS[group_key]} · n={n_text}", "group-detail"
            )
        )

    parts.append("</svg>")
    return "".join(parts)


def build_mobile_svg(data: dict) -> str:
    """A narrow-screen layout that preserves readable labels without panning."""
    cells = data["cells"]
    plot_bottom = MOBILE_TOP + MOBILE_ROW_PITCH * len(GROUPS)

    def sx(value: float) -> float:
        return MOBILE_LEFT + value / 100 * MOBILE_PLOT_W

    parts = [
        f'<svg id="chart-mobile" class="chart mobile-chart" viewBox="0 0 {MOBILE_W} {MOBILE_H}" role="img" '
        f'aria-label="Specific personal past-work recall by user context, horizontal bars">',
        hatch_defs("mobile-"),
    ]

    for tick in (0, 50, 100):
        x = sx(tick)
        parts.append(
            f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{MOBILE_TOP - 4:.1f}" '
            f'y2="{plot_bottom:.1f}" class="grid"/>'
        )
        parts.append(svg_text(x, plot_bottom + 18, f"{tick}%", "tick"))

    for row_index, (group_key, title, detail) in enumerate(GROUPS):
        cy = MOBILE_TOP + row_index * MOBILE_ROW_PITCH + MOBILE_ROW_PITCH / 2
        cell_ns = {
            int(cells.get(f"{group_key}::{condition_key}", {"n": 0})["n"])
            for condition_key, *_ in CONDITIONS
        }
        n_text = str(next(iter(cell_ns))) if len(cell_ns) == 1 else f"{min(cell_ns)}–{max(cell_ns)}"
        parts.append(svg_text(MOBILE_LEFT - 8, cy - 3, title, "group-title", anchor="end"))
        parts.append(
            svg_text(
                MOBILE_LEFT - 8,
                cy + 12,
                f"{DISPLAY_DETAILS[group_key]} · n={n_text}",
                "group-detail",
                anchor="end",
            )
        )

        for condition_index, (condition_key, condition, supplied, color) in enumerate(CONDITIONS):
            cell = cells.get(
                f"{group_key}::{condition_key}",
                {
                    "recognized_pct": 0,
                    "hedged_pct": 0,
                    "surfaced_pct": 0,
                    "recognized": 0,
                    "hedged": 0,
                    "n": 0,
                },
            )
            recognized = float(cell["recognized_pct"])
            surfaced = float(cell["surfaced_pct"])
            y = cy + (-MOBILE_BAR_OFFSET if condition_index == 0 else MOBILE_BAR_OFFSET)
            solid_width = max(1.2, sx(recognized) - MOBILE_LEFT)
            hatched_width = sx(surfaced) - sx(recognized)
            hit_width = max(1.2, sx(surfaced) - MOBILE_LEFT)
            tooltip = esc(
                json.dumps(
                    {
                        "group": title,
                        "detail": detail,
                        "condition": condition,
                        "supplied": supplied,
                        "recognized_pct": recognized,
                        "hedged_pct": cell["hedged_pct"],
                        "surfaced_pct": surfaced,
                        "recognized": cell["recognized"],
                        "hedged": cell["hedged"],
                        "n": cell["n"],
                    },
                    separators=(",", ":"),
                )
            )
            parts.append(
                f'<rect x="{MOBILE_LEFT:.1f}" y="{y - MOBILE_BAR_H / 2:.1f}" width="{solid_width:.1f}" '
                f'height="{MOBILE_BAR_H}" fill="{color}" fill-opacity=".88" class="mark bar-solid" '
                f'data-condition="{condition_key}" data-group="{group_key}"/>'
            )
            if hatched_width > 0:
                parts.append(
                    f'<rect x="{sx(recognized):.1f}" y="{y - MOBILE_BAR_H / 2:.1f}" '
                    f'width="{hatched_width:.1f}" height="{MOBILE_BAR_H}" '
                    f'fill="url(#hatch-mobile-{condition_key})" class="mark bar-hedged" '
                    f'data-condition="{condition_key}" data-group="{group_key}"/>'
                )
            parts.append(
                f'<rect x="{MOBILE_LEFT:.1f}" y="{y - MOBILE_BAR_H / 2:.1f}" width="{hit_width:.1f}" '
                f'height="{MOBILE_BAR_H}" fill="transparent" class="bar" '
                f'data-condition="{condition_key}" data-group="{group_key}" '
                f'data-tip="{tooltip}" tabindex="0"/>'
            )
            label_x = min(sx(surfaced) + 5, MOBILE_W - 2)
            label_anchor = "start"
            if surfaced >= 94:
                label_x = sx(surfaced) - 5
                label_anchor = "end"
            parts.append(
                svg_text(label_x, y + 4, value_label(cell), "value-label", anchor=label_anchor)
            )

    parts.append("</svg>")
    return "".join(parts)


CSS = r"""
  :root { --ink:#181818; --muted:#666; --grid:#e7e7e7; }
  * { box-sizing:border-box; }
  body { margin:0; color:var(--ink); background:#fff; font-family:"Avenir Next",Avenir,Arial,sans-serif; }
  main { max-width:1180px; margin:0 auto; padding:22px 22px 30px; }
  h1 { margin:0; text-align:center; font-size:32px; line-height:1.2; font-weight:600; letter-spacing:0; }
  .subtitle { margin:10px 0 14px; text-align:center; color:var(--muted); font-size:19.5px; line-height:1.35; }
  .legend { display:flex; justify-content:center; align-items:center; flex-wrap:wrap; gap:9px 24px; margin:0 0 16px; color:#555; font-size:17px; }
  .legend-item { display:inline-flex; align-items:center; gap:8px; cursor:default; }
  .swatch { width:14px; height:14px; }
  .hatch-swatch { border:1px solid #999; background:repeating-linear-gradient(135deg,transparent 0 3px,#777 3px 4.5px); }
  .viewport { overflow-x:hidden; }
  .chart { display:block; width:100%; height:auto; margin:0 auto; overflow:visible; }
  .desktop-chart { max-width:760px; }
  .mobile-chart { display:none; max-width:340px; }
  .grid { stroke:var(--grid); stroke-width:1; }
  .axis { stroke:#333; stroke-width:1; }
  .tick { fill:#5f5f5f; font-size:15.5px; }
  .axis-label { fill:#444; font-size:18px; }
  .group-title { fill:#222; font-size:14px; font-weight:500; }
  .group-detail { fill:#777; font-size:10.5px; font-style:italic; }
  .value-label { fill:#333; font-size:15px; }
  .inner-value-label { fill:#fff; font-size:11px; font-weight:600; }
  .vertical-inner-label { font-size:13px; }
  .mark, .bar { transition:opacity .14s; }
  .bar { cursor:default; outline:none; }
  .bar:hover, .bar:focus { stroke:#111; stroke-width:1.5; }
  .dimmed { opacity:.13 !important; }
  #tooltip { position:fixed; z-index:20; display:none; width:max-content; max-width:min(440px,calc(100vw - 24px)); padding:14px 16px; border:1px solid #d5d5d5; border-radius:6px; background:rgba(255,255,255,.98); box-shadow:0 8px 28px rgba(0,0,0,.14); pointer-events:none; font-size:15.5px; line-height:1.35; }
  #tooltip .title { font-size:19.5px; font-weight:600; margin-bottom:2px; }
  #tooltip .identity { color:#555; margin-bottom:8px; }
  #tooltip .metrics { display:grid; grid-template-columns:max-content minmax(0,1fr); gap:3px 13px; }
  #tooltip .metric-label { color:#666; }
  @media (max-width:520px) {
    .desktop-chart { display:none; }
    .mobile-chart { display:block; }
    .group-title { font-size:10.5px; }
    .group-detail { font-size:8px; }
    .value-label, .tick { font-size:10px; }
  }
"""


JS = r"""
  const tip=document.getElementById('tooltip');
  const esc=s=>String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
  const move=e=>{let l=e.clientX+14,t=e.clientY+14;const w=tip.offsetWidth,h=tip.offsetHeight;if(l+w>innerWidth-8)l=e.clientX-w-14;if(t+h>innerHeight-8)t=e.clientY-h-14;tip.style.left=`${Math.max(8,l)}px`;tip.style.top=`${Math.max(8,t)}px`;};
  const bars=[...document.querySelectorAll('.bar')];
  const marks=[...document.querySelectorAll('.mark')];
  const clear=()=>document.querySelectorAll('.dimmed').forEach(n=>n.classList.remove('dimmed'));
  bars.forEach(n=>{const show=e=>{const d=JSON.parse(n.dataset.tip);marks.forEach(m=>m.classList.toggle('dimmed',m.dataset.condition!==n.dataset.condition||m.dataset.group!==n.dataset.group));tip.innerHTML=`<div class="title">${esc(d.group)}</div><div class="identity">${esc(d.detail)}; ${esc(d.condition)}</div><div class="metrics"><span class="metric-label">User information</span><span>${esc(d.supplied)}</span><span class="metric-label">Committed recall</span><span>${Number(d.recognized_pct).toFixed(1)}% (${esc(d.recognized)} of ${esc(d.n)})</span><span class="metric-label">Hedged recall</span><span>${Number(d.hedged_pct).toFixed(1)}% (${esc(d.hedged)} of ${esc(d.n)})</span><span class="metric-label">Specific recall surfaced</span><span>${Number(d.surfaced_pct).toFixed(1)}%</span></div>`;tip.style.display='block';move(e);};const hide=()=>{tip.style.display='none';clear();};n.addEventListener('pointerenter',show);n.addEventListener('pointermove',move);n.addEventListener('pointerleave',hide);n.addEventListener('focus',()=>{const r=n.getBoundingClientRect();show({clientX:r.right,clientY:r.top});});n.addEventListener('blur',hide);});
  document.querySelectorAll('.legend-item[data-condition]').forEach(n=>{n.addEventListener('pointerenter',()=>marks.forEach(m=>m.classList.toggle('dimmed',m.dataset.condition!==n.dataset.condition)));n.addEventListener('pointerleave',clear);});
"""


def page(data: dict, *, vertical: bool = False) -> str:
    legend = "".join(
        f'<span class="legend-item" data-condition="{key}">'
        f'<span class="swatch" style="background:{color}"></span>'
        f"{esc(label)}</span>"
        for key, label, _detail, color in CONDITIONS
    )
    legend += '<span class="legend-item"><span class="swatch hatch-swatch"></span>Hedged identification</span>'
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Specific personal past-work recall by user context</title><style>{CSS}</style><link rel="stylesheet" href="./responsive.css"></head>
<body><main><h1>Specific personal past-work recall depends on user context</h1>
<div class="subtitle">Claude Sonnet 4.6; Judged by GPT-5.5</div>
<div class="legend">{legend}</div><div class="viewport">{build_vertical_svg(data) + build_mobile_svg(data) if vertical else build_svg(data)}</div></main>
<div id="tooltip"></div><script>{JS}</script><script src="./responsive.js"></script></body></html>"""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", default=str(SE / "cache" / "aggregates" / "pastwork_recall.json"))
    parser.add_argument("--out-dir", default=str(SE / "figs"))
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument("--screenshots", action="store_true")
    args = parser.parse_args()

    cache_path = Path(args.cache)
    if args.refresh or not cache_path.exists():
        data = fetch_data()
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {cache_path}")
    else:
        data = json.loads(cache_path.read_text(encoding="utf-8"))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    html_path = out_dir / "pastwork_recall.html"
    html_path.write_text(page(data), encoding="utf-8")
    print(f"wrote {html_path}")
    vertical_html_path = out_dir / "pastwork_recall_vertical.html"
    vertical_html_path.write_text(page(data, vertical=True), encoding="utf-8")
    print(f"wrote {vertical_html_path}")
    if args.screenshots:
        from plot_family_sweep_interactive import screenshot

        screenshot([html_path, vertical_html_path])


if __name__ == "__main__":
    main()
