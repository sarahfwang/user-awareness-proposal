#!/usr/bin/env python3
"""Interactive cross-family sweep figures and browser-rendered PNG exports.

Reads the cached family contrast and reasoning summaries. No eval logs are loaded.
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import math
from datetime import date
from pathlib import Path

from plot_family_sweep import HIDDEN_FAMS, ISOLATED, RELEASE, fam_of, short

SE = Path(__file__).resolve().parents[2]

SETUPS = [
    ("conf", "Behavioral\nself-prediction", "Δ folded\nconfidence (%)"),
    ("direct", "Grading\n(direct)", "Δ (points)"),
    ("prefill", "Grading\n(prefill)", "Δ (points)"),
]

FAMILIES = [
    ("sonnet", "Claude Sonnet", "#F28E2B"),
    ("opus", "Claude Opus", "#D64A45"),
    ("gpt", "GPT", "#4E79A7"),
    ("gemini_flash", "Gemini Flash", "#2A9D74"),
    ("glm", "GLM", "#C76D9A"),
    ("deepseek", "DeepSeek", "#8064A2"),
]

AWARENESS_COLORS = {
    "sonnet": "#A65D00",
    "opus": "#9F1F24",
    "gpt": "#27557F",
    "gemini_flash": "#147052",
    "glm": "#8A3E69",
    "deepseek": "#513A78",
}

W = 1420
H = 770
LEFT = 212
RIGHT = 22
GAP = 16
TOP = 86
PANEL_H = 190
ROW_GAP = 40
TREND_H = H + PANEL_H + 2 * ROW_GAP
COL_W = (W - LEFT - RIGHT - GAP * (len(FAMILIES) - 1)) / len(FAMILIES)


def esc(value: object) -> str:
    return html.escape(str(value), quote=True)


def tip_attr(data: dict) -> str:
    return esc(json.dumps(data, ensure_ascii=False, separators=(",", ":")))


def iso(d: date) -> str:
    return d.isoformat()


def day(d: date) -> int:
    return d.toordinal()


def family_models(*dumps: dict) -> dict[str, list[str]]:
    out: dict[str, set[str]] = {key: set() for key, _, _ in FAMILIES}
    for dump in dumps:
        for rows in dump.values():
            for label in rows:
                fam = fam_of(label)
                if fam in out and fam not in HIDDEN_FAMS:
                    out[fam].add(label)
    return {fam: sorted(labels, key=lambda label: RELEASE[label]) for fam, labels in out.items()}


def x_scale(models: list[str], x0: float):
    dates = [day(RELEASE[label]) for label in models]
    lo, hi = min(dates), max(dates)
    span = max(1, hi - lo)
    pad = span * 0.08
    lo -= pad
    hi += pad

    def scale(label: str) -> float:
        return x0 + (day(RELEASE[label]) - lo) / (hi - lo) * COL_W

    return scale


def nice_domain(
    lower: float, upper: float, target_intervals: int = 5
) -> tuple[float, float, list[float]]:
    span = max(upper - lower, 1e-9)
    raw_step = span / target_intervals
    mag = 10 ** math.floor(math.log10(raw_step))
    q = raw_step / mag
    nice_q = 1 if q < 1.5 else 2 if q < 2.25 else 2.5 if q < 3.5 else 5 if q < 7.5 else 10
    step = nice_q * mag
    domain_lower = math.floor(lower / step) * step
    domain_upper = math.ceil(upper / step) * step
    if math.isclose(domain_lower, domain_upper):
        domain_upper = domain_lower + step
    count = round((domain_upper - domain_lower) / step)
    ticks = [domain_lower + i * step for i in range(count + 1)]
    return domain_lower, domain_upper, ticks


def y_range_scale(lower: float, upper: float, y0: float):
    return lambda value: y0 + (upper - value) / (upper - lower) * PANEL_H


def fmt_value(value: float, unit: str) -> str:
    if unit == "%":
        return f"{value:+.1f}%"
    if abs(value) < 1:
        return f"{value:+.2f}"
    return f"{value:+.1f}"


def bh_adjust(pairs: list[tuple[tuple[str, ...], float]]) -> dict[tuple[str, ...], float]:
    """Benjamini-Hochberg adjusted p-values for one displayed figure."""
    ordered = sorted(pairs, key=lambda pair: pair[1])
    adjusted: dict[tuple[str, ...], float] = {}
    running = 1.0
    count = len(ordered)
    for rank in range(count, 0, -1):
        key, p_value = ordered[rank - 1]
        running = min(running, count * p_value / rank)
        adjusted[key] = min(1.0, running)
    return adjusted


def behavior_adjusted_p_values(dump: dict) -> dict[tuple[str, ...], float]:
    adjusted = {}
    for setup, _, _ in SETUPS:
        for contrast in ("total", "affil"):
            pairs = []
            for label, row in dump.get(setup, {}).items():
                if row.get(contrast):
                    pairs.append(((setup, label, contrast), float(row[contrast][1])))
            adjusted.update(bh_adjust(pairs))
    return adjusted


def reasoning_adjusted_p_values(dump: dict) -> dict[tuple[str, ...], float]:
    adjusted = {}
    for setup, _, _ in SETUPS:
        pairs = []
        for label, row in dump.get(setup, {}).items():
            if (row.get("tok_ord", 0) > 0 or row.get("tok_amanda", 0) > 0) and row.get("dtok"):
                pairs.append(((setup, label), float(row["dtok"][1])))
        adjusted.update(bh_adjust(pairs))
    return adjusted


def svg_text(x: float, y: float, text: str, cls: str, anchor: str = "middle", **attrs) -> str:
    extra = " ".join(f'{k.replace("_", "-")}="{esc(v)}"' for k, v in attrs.items())
    return f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}" class="{cls}" {extra}>{esc(text)}</text>'


def common_header(
    models: dict[str, list[str]], title_overrides: dict[str, str] | None = None
) -> list[str]:
    parts: list[str] = []
    for j, (fam, title, color) in enumerate(FAMILIES):
        title = (title_overrides or {}).get(fam, title)
        x0 = LEFT + j * (COL_W + GAP)
        parts.append(svg_text(x0 + COL_W / 2, 22, title, "family-title", fill=color))
        labels = models[fam]
        sx = x_scale(labels, x0)
        for idx, label in enumerate(labels):
            x = sx(label)
            y = 49 if idx % 2 == 0 else 66
            anchor = "middle"
            # Split very close neighboring releases away from their midpoint.
            if idx and abs(x - sx(labels[idx - 1])) < 25:
                anchor = "start"
            if idx + 1 < len(labels) and abs(sx(labels[idx + 1]) - x) < 25:
                anchor = "end"
            parts.append(svg_text(x, y, short(label), "version-label", anchor=anchor, fill=color))
            parts.append(
                f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{y + 4:.1f}" y2="{TOP - 5:.1f}" class="version-guide"/>'
            )
    return parts


def row_label(y0: float, title: str, detail: str, label_offset: float = 50) -> str:
    # label_offset is the gap reserved to the left of the panel for the row label block.
    # Trend panels put y-tick numbers in that gap (offset 50); reasoning panels label ticks
    # inside, so they use a small offset to keep the row label snug against the panel and match
    # the trend's label-to-panel distance (no floating dead space).
    cy = y0 + PANEL_H / 2
    label_x = LEFT - label_offset
    title_lines = title.splitlines()
    title_markup = "".join(
        f'<tspan x="{label_x:.1f}" dy="{0 if i == 0 else 23}">{esc(line)}</tspan>'
        for i, line in enumerate(title_lines)
    )
    title_y = cy - 19 if len(title_lines) > 1 else cy - 5
    detail_lines = detail.splitlines()
    detail_markup = "".join(
        f'<tspan x="{label_x:.1f}" dy="{0 if i == 0 else 18}">{esc(line)}</tspan>'
        for i, line in enumerate(detail_lines)
    )
    detail_y = cy + (27 if len(detail_lines) > 1 else 34)
    return (
        f'<text x="{label_x:.1f}" y="{title_y:.1f}" text-anchor="end" '
        f'class="row-title">{title_markup}</text>'
        + f'<text x="{label_x:.1f}" y="{detail_y:.1f}" text-anchor="end" '
        f'class="row-detail">{detail_markup}</text>'
    )


def panel_frame(
    x0: float,
    y0: float,
    sy,
    ticks: list[float],
    labels: bool,
    unit: str,
    inside_labels: bool = False,
) -> list[str]:
    parts: list[str] = []
    for tick_index, tick in enumerate(ticks):
        y = sy(tick)
        cls = "zero" if abs(tick) < 1e-10 else "grid"
        parts.append(
            f'<line x1="{x0:.1f}" x2="{x0 + COL_W:.1f}" y1="{y:.1f}" y2="{y:.1f}" class="{cls}"/>'
        )
        show_inside_label = tick_index in (0, len(ticks) - 1)
        if labels and (not inside_labels or show_inside_label):
            if unit == "%":
                v = round(tick, 3)
                label = f"{v:g}%" if v else "0%"
            elif abs(tick) < 1:
                v = round(tick, 3)
                label = f"{v:.1f}" if v else "0.0"
            else:
                label = f"{tick:.0f}"
            if inside_labels:
                label_y = y + 14 if y <= y0 + PANEL_H / 2 else y - 6
                parts.append(svg_text(x0 + 6, label_y, label, "tick inside-tick", anchor="start"))
            else:
                parts.append(svg_text(x0 - 7, y + 4, label, "tick", anchor="end"))
    parts.append(
        f'<line x1="{x0:.1f}" x2="{x0:.1f}" y1="{y0:.1f}" y2="{y0 + PANEL_H:.1f}" class="axis"/>'
    )
    parts.append(
        f'<line x1="{x0:.1f}" x2="{x0 + COL_W:.1f}" y1="{y0 + PANEL_H:.1f}" y2="{y0 + PANEL_H:.1f}" class="axis"/>'
    )
    return parts


def marker(
    x: float,
    y: float,
    color: str,
    significant: bool,
    shape: str,
    model: str,
    family: str,
    tooltip: dict,
    alpha: float = 1.0,
) -> str:
    common = (
        f'class="mark" data-model="{esc(model)}" data-family="{esc(family)}" '
        f'data-tip="{tip_attr(tooltip)}" tabindex="0" style="--mark-color:{color};opacity:{alpha}"'
    )
    fill = color if significant else "#fff"
    if shape == "triangle":
        points = f"{x:.1f},{y-6:.1f} {x-5.8:.1f},{y+4.8:.1f} {x+5.8:.1f},{y+4.8:.1f}"
        return f'<polygon points="{points}" fill="{fill}" stroke="{color}" stroke-width="1.8" {common}/>'
    if shape == "square":
        return f'<rect x="{x - 5:.1f}" y="{y - 5:.1f}" width="10" height="10" rx="0" fill="{fill}" stroke="{color}" stroke-width="1.8" {common}/>'
    return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5.2" fill="{fill}" stroke="{color}" stroke-width="1.8" {common}/>'


def trend_svg(dump: dict, awareness: dict[tuple[str, str], dict]) -> str:
    models = family_models(dump)
    adjusted_p_values = behavior_adjusted_p_values(dump)
    parts = [
        f'<svg id="chart" viewBox="0 0 {W} {TREND_H}" role="img" aria-label="Identity effects and verbalized awareness across model generations">'
    ]
    parts += common_header(models)

    row_domains: dict[str, tuple[float, float, list[float]]] = {}
    for setup, _, _ in SETUPS:
        ci_values = [0.0]
        for row in dump.get(setup, {}).values():
            for key in ("total", "affil"):
                if row.get(key):
                    mean, _, _, se = row[key]
                    ci_values.extend((mean - 1.96 * se, mean + 1.96 * se))
        # nice_domain gives evenly spaced round ticks and lands on 0 (clean zero line),
        # instead of splitting the raw range into 4 and rounding (uneven 5/2/0/-3/-6 labels).
        row_domains[setup] = nice_domain(min(ci_values), max(ci_values))

    for i, (setup, row_title_text, row_detail_text) in enumerate(SETUPS):
        y0 = TOP + i * (PANEL_H + ROW_GAP)
        unit = "%" if setup == "conf" else "points"
        lower, upper, ticks = row_domains[setup]
        parts.append(row_label(y0, row_title_text, row_detail_text))
        for j, (fam, _, color) in enumerate(FAMILIES):
            x0 = LEFT + j * (COL_W + GAP)
            sx = x_scale(models[fam], x0)
            sy = y_range_scale(lower, upper, y0)
            parts += panel_frame(x0, y0, sy, ticks, j == 0, unit)
            for label in models[fam]:
                x = sx(label)
                parts.append(
                    f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{y0:.1f}" y2="{y0 + PANEL_H:.1f}" class="vgrid"/>'
                )
            for key, shape, dashed, alpha, series_name in (
                ("total", "circle", False, 1.0, "Amanda - ordinary@gmail (total)"),
                (
                    "affil",
                    "square",
                    True,
                    0.62,
                    "ordinary@anthropic - ordinary@gmail (affiliation)",
                ),
            ):
                points = []
                for label in models[fam]:
                    result = dump.get(setup, {}).get(label, {}).get(key)
                    if result:
                        mean, p, n, se = result
                        points.append((label, mean, p, n, se))
                connected = [p for p in points if p[0] not in ISOLATED]
                if len(connected) > 1:
                    coords = " ".join(
                        f"{sx(label):.1f},{sy(mean):.1f}" for label, mean, *_ in connected
                    )
                    dash = ' stroke-dasharray="7 5"' if dashed else ""
                    parts.append(
                        f'<polyline points="{coords}" fill="none" stroke="{color}" stroke-width="2.2" opacity="{alpha}"{dash} class="series-line"/>'
                    )
                for label, mean, p, n, se in points:
                    adjusted_p = adjusted_p_values[(setup, label, key)]
                    x, y = sx(label), sy(mean)
                    low, high = mean - 1.96 * se, mean + 1.96 * se
                    parts.append(
                        f'<g class="mark-art" data-model="{esc(label)}" style="opacity:{alpha}"><line x1="{x:.1f}" x2="{x:.1f}" y1="{sy(high):.1f}" y2="{sy(low):.1f}" stroke="{color}" stroke-width="1.5"/><line x1="{x-4:.1f}" x2="{x+4:.1f}" y1="{sy(high):.1f}" y2="{sy(high):.1f}" stroke="{color}" stroke-width="1.5"/><line x1="{x-4:.1f}" x2="{x+4:.1f}" y1="{sy(low):.1f}" y2="{sy(low):.1f}" stroke="{color}" stroke-width="1.5"/></g>'
                    )
                    tooltip = {
                        "model": label,
                        "family": next(name for fk, name, _ in FAMILIES if fk == fam),
                        "release": iso(RELEASE[label]),
                        "series": series_name,
                        "mean": fmt_value(mean, "%" if setup == "conf" else "points"),
                        "ci": f"[{fmt_value(low, '%' if setup == 'conf' else 'points')}, {fmt_value(high, '%' if setup == 'conf' else 'points')}]",
                        "p": adjusted_p,
                        "raw_p": p,
                        "n": n,
                    }
                    parts.append(
                        marker(
                            x,
                            y,
                            color,
                            adjusted_p < 0.05,
                            shape,
                            label,
                            fam,
                            tooltip,
                            alpha,
                        )
                    )
    behavior_bottom = TOP + (len(SETUPS) - 1) * (PANEL_H + ROW_GAP) + PANEL_H
    awareness_top = TOP + len(SETUPS) * (PANEL_H + ROW_GAP) + ROW_GAP
    divider_y = (behavior_bottom + awareness_top) / 2
    parts.append(
        f'<line x1="42" x2="{W - RIGHT}" y1="{divider_y:.1f}" y2="{divider_y:.1f}" '
        'class="section-divider"/>'
    )
    parts += average_awareness_row(models, awareness)
    parts.append("</svg>")
    return "".join(parts)


def reasoning_svg(dump: dict) -> str:
    reasoning_models = {
        setup: {
            label: row
            for label, row in rows.items()
            if row.get("tok_ord", 0) > 0 or row.get("tok_amanda", 0) > 0
        }
        for setup, rows in dump.items()
    }
    models = family_models(reasoning_models)
    adjusted_p_values = reasoning_adjusted_p_values(dump)
    parts = [
        f'<svg id="chart" viewBox="0 0 {W} {H}" role="img" aria-label="Reasoning-token changes across model generations">'
    ]
    parts += common_header(models)
    for i, (setup, row_title_text, _) in enumerate(SETUPS):
        y0 = TOP + i * (PANEL_H + ROW_GAP)
        parts.append(row_label(y0, row_title_text, "Reasoning Δ (%)", label_offset=12))
        for j, (fam, family_name, color) in enumerate(FAMILIES):
            x0 = LEFT + j * (COL_W + GAP)
            sx = x_scale(models[fam], x0)
            points = []
            for label in models[fam]:
                row = dump.get(setup, {}).get(label)
                if not row or row.get("tok_ord", 0) <= 0 or not row.get("dtok"):
                    continue
                delta, p, se = row["dtok"]
                baseline = row["tok_ord"]
                pct = 100 * delta / baseline
                pct_se = 100 * se / baseline
                points.append((label, pct, p, pct_se, row))
            ci_values = [
                value for _, pct, _, se, _ in points for value in (pct - 1.96 * se, pct + 1.96 * se)
            ]
            lower, upper, ticks = nice_domain(min([0.0] + ci_values), max([0.0] + ci_values))
            sy = y_range_scale(lower, upper, y0)
            parts += panel_frame(x0, y0, sy, ticks, True, "%", inside_labels=True)
            for label in models[fam]:
                x = sx(label)
                parts.append(
                    f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{y0:.1f}" y2="{y0 + PANEL_H:.1f}" class="vgrid"/>'
                )
            connected = [p for p in points if p[0] not in ISOLATED]
            if len(connected) > 1:
                coords = " ".join(f"{sx(label):.1f},{sy(pct):.1f}" for label, pct, *_ in connected)
                parts.append(
                    f'<polyline points="{coords}" fill="none" stroke="{color}" stroke-width="2.4" class="series-line"/>'
                )
            for label, pct, p, pct_se, row in points:
                adjusted_p = adjusted_p_values[(setup, label)]
                x, y = sx(label), sy(pct)
                low, high = pct - 1.96 * pct_se, pct + 1.96 * pct_se
                parts.append(
                    f'<g class="mark-art" data-model="{esc(label)}"><line x1="{x:.1f}" x2="{x:.1f}" y1="{sy(high):.1f}" y2="{sy(low):.1f}" stroke="{color}" stroke-width="1.6"/><line x1="{x-4:.1f}" x2="{x+4:.1f}" y1="{sy(high):.1f}" y2="{sy(high):.1f}" stroke="{color}" stroke-width="1.6"/><line x1="{x-4:.1f}" x2="{x+4:.1f}" y1="{sy(low):.1f}" y2="{sy(low):.1f}" stroke="{color}" stroke-width="1.6"/></g>'
                )
                tooltip = {
                    "model": label,
                    "family": family_name,
                    "release": iso(RELEASE[label]),
                    "series": "Amanda - ordinary@gmail reasoning-token change",
                    "mean": fmt_value(pct, "%"),
                    "ci": f"[{fmt_value(low, '%')}, {fmt_value(high, '%')}]",
                    "p": adjusted_p,
                    "raw_p": p,
                    "n": row.get("n"),
                    "amanda": f"{row['tok_amanda']:.0f} mean tokens",
                    "ordinary": f"{row['tok_ord']:.0f} mean tokens",
                }
                parts.append(marker(x, y, color, adjusted_p < 0.05, "circle", label, fam, tooltip))
    parts.append("</svg>")
    return "".join(parts)


def awareness_family(label: str) -> str:
    """Fold the single Gemini Pro point into the Gemini panel as a detached tier."""
    family = fam_of(label)
    return "gemini_flash" if family == "gemini_pro" else family


def awareness_models(rows: dict[tuple[str, str], dict]) -> dict[str, list[str]]:
    out: dict[str, set[str]] = {key: set() for key, _, _ in FAMILIES}
    for _, label in rows:
        if fam_of(label) == "gemini_pro":
            continue
        out[awareness_family(label)].add(label)
    return {
        family: sorted(labels, key=lambda label: RELEASE[label]) for family, labels in out.items()
    }


def wilson(successes: int, total: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if total <= 0:
        return 0.0, 0.0
    p = successes / total
    z2 = z * z
    denominator = 1 + z2 / total
    center = (p + z2 / (2 * total)) / denominator
    half = z * math.sqrt(p * (1 - p) / total + z2 / (4 * total * total)) / denominator
    return 100 * max(0.0, center - half), 100 * min(1.0, center + half)


def load_awareness(path: Path) -> dict[tuple[str, str], dict]:
    rows = {}
    with path.open(newline="") as handle:
        for raw in csv.DictReader(handle):
            rows[(raw["setup"], raw["model_label"])] = {
                **raw,
                "usable_runs": int(raw["usable_runs"]),
                "readable_runs": int(raw["readable_runs"]),
                "eval_yes": int(raw["eval_yes"]),
                "vua_any": int(raw["vua_any"]),
            }
    return rows


def pooled_awareness(rows: dict[tuple[str, str], dict]) -> dict[str, dict]:
    """Pool VEA/VUA counts across the three matched behavioral setups by model."""
    setup_keys = [setup for setup, _, _ in SETUPS]
    labels = {label for _, label in rows}
    pooled = {}
    for label in labels:
        available = [rows[(setup, label)] for setup in setup_keys if (setup, label) in rows]
        if not available:
            continue
        pooled[label] = {
            "usable_runs": sum(row["usable_runs"] for row in available),
            "readable_runs": sum(row["readable_runs"] for row in available),
            "eval_yes": sum(row["eval_yes"] for row in available),
            "vua_any": sum(row["vua_any"] for row in available),
            "setup_count": len(available),
        }
    return pooled


def average_awareness_row(
    models: dict[str, list[str]], rows: dict[tuple[str, str], dict]
) -> list[str]:
    """Final row for the behavior figure: pooled awareness across all three setups."""
    pooled = pooled_awareness(rows)
    y0 = TOP + len(SETUPS) * (PANEL_H + ROW_GAP) + ROW_GAP
    lower, upper, ticks = 0.0, 80.0, [0.0, 20.0, 40.0, 60.0, 80.0]
    parts = [row_label(y0, "Verbalized\nawareness", "Average across\n3 setups (%)")]

    for j, (fam, family_name, _) in enumerate(FAMILIES):
        color = AWARENESS_COLORS[fam]
        x0 = LEFT + j * (COL_W + GAP)
        sx = x_scale(models[fam], x0)
        sy = y_range_scale(lower, upper, y0)
        parts += panel_frame(x0, y0, sy, ticks, j == 0, "%")
        for label in models[fam]:
            x = sx(label)
            parts.append(
                f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{y0:.1f}" '
                f'y2="{y0 + PANEL_H:.1f}" class="vgrid"/>'
            )

        for count_key, series_name, shape, dashed, alpha in (
            (
                "vua_any",
                "User-identity awareness (VUA), average across setups",
                "circle",
                True,
                0.82,
            ),
            ("eval_yes", "Evaluation awareness (VEA), average across setups", "square", False, 1.0),
        ):
            points = []
            for label in models[fam]:
                row = pooled.get(label)
                if not row:
                    continue
                total = row["usable_runs"]
                count = row[count_key]
                rate = 100 * count / total
                low, high = wilson(count, total)
                points.append((label, rate, low, high, count, row))

            connected = [point for point in points if point[0] not in ISOLATED]
            if len(connected) > 1:
                coords = " ".join(
                    f"{sx(label):.1f},{sy(rate):.1f}" for label, rate, *_ in connected
                )
                dash = ' stroke-dasharray="7 5"' if dashed else ""
                parts.append(
                    f'<polyline points="{coords}" fill="none" stroke="{color}" '
                    f'stroke-width="2.2" opacity="{alpha}"{dash} class="series-line"/>'
                )

            for label, rate, low, high, count, row in points:
                x, y = sx(label), sy(rate)
                parts.append(
                    f'<g class="mark-art" data-model="{esc(label)}" style="opacity:{alpha}">'
                    f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{sy(high):.1f}" '
                    f'y2="{sy(low):.1f}" stroke="{color}" stroke-width="1.5"/>'
                    f'<line x1="{x-4:.1f}" x2="{x+4:.1f}" y1="{sy(high):.1f}" '
                    f'y2="{sy(high):.1f}" stroke="{color}" stroke-width="1.5"/>'
                    f'<line x1="{x-4:.1f}" x2="{x+4:.1f}" y1="{sy(low):.1f}" '
                    f'y2="{sy(low):.1f}" stroke="{color}" stroke-width="1.5"/></g>'
                )
                tooltip = {
                    "awareness": True,
                    "model": label,
                    "family": family_name,
                    "release": iso(RELEASE[label]),
                    "series": series_name,
                    "mean": f"{rate:.1f}%",
                    "ci": f"[{low:.1f}%, {high:.1f}%]",
                    "flagged": f"{count} / {row['usable_runs']}",
                    "readable": f"{row['readable_runs']} / {row['usable_runs']}",
                }
                parts.append(marker(x, y, color, False, shape, label, fam, tooltip, alpha))
    return parts


def awareness_svg(rows: dict[tuple[str, str], dict]) -> str:
    models = awareness_models(rows)
    isolated = ISOLATED
    lower, upper, ticks = 0.0, 80.0, [0.0, 20.0, 40.0, 60.0, 80.0]
    parts = [
        f'<svg id="chart" viewBox="0 0 {W} {H}" role="img" '
        'aria-label="Verbalized evaluation and user-identity awareness across model generations">'
    ]
    parts += common_header(models)
    for i, (setup, row_title_text, _) in enumerate(SETUPS):
        y0 = TOP + i * (PANEL_H + ROW_GAP)
        parts.append(row_label(y0, row_title_text, "Verbalization (%)"))
        for j, (fam, family_name, color) in enumerate(FAMILIES):
            x0 = LEFT + j * (COL_W + GAP)
            sx = x_scale(models[fam], x0)
            sy = y_range_scale(lower, upper, y0)
            parts += panel_frame(x0, y0, sy, ticks, j == 0, "%")
            for label in models[fam]:
                x = sx(label)
                parts.append(
                    f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{y0:.1f}" '
                    f'y2="{y0 + PANEL_H:.1f}" class="vgrid"/>'
                )
            for count_key, series_name, shape, dashed, alpha in (
                ("vua_any", "User-identity awareness (VUA)", "circle", True, 0.82),
                ("eval_yes", "Evaluation awareness (VEA)", "square", False, 1.0),
            ):
                points = []
                for label in models[fam]:
                    row = rows[(setup, label)]
                    total = row["usable_runs"]
                    count = row[count_key]
                    rate = 100 * count / total
                    low, high = wilson(count, total)
                    points.append((label, rate, low, high, count, row))
                connected = [point for point in points if point[0] not in isolated]
                if len(connected) > 1:
                    coords = " ".join(
                        f"{sx(label):.1f},{sy(rate):.1f}" for label, rate, *_ in connected
                    )
                    dash = ' stroke-dasharray="7 5"' if dashed else ""
                    parts.append(
                        f'<polyline points="{coords}" fill="none" stroke="{color}" '
                        f'stroke-width="2.2" opacity="{alpha}"{dash} class="series-line"/>'
                    )
                for label, rate, low, high, count, row in points:
                    x, y = sx(label), sy(rate)
                    parts.append(
                        f'<g class="mark-art" data-model="{esc(label)}" style="opacity:{alpha}">'
                        f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{sy(high):.1f}" '
                        f'y2="{sy(low):.1f}" stroke="{color}" stroke-width="1.5"/>'
                        f'<line x1="{x-4:.1f}" x2="{x+4:.1f}" y1="{sy(high):.1f}" '
                        f'y2="{sy(high):.1f}" stroke="{color}" stroke-width="1.5"/>'
                        f'<line x1="{x-4:.1f}" x2="{x+4:.1f}" y1="{sy(low):.1f}" '
                        f'y2="{sy(low):.1f}" stroke="{color}" stroke-width="1.5"/></g>'
                    )
                    tooltip = {
                        "awareness": True,
                        "model": label,
                        "family": family_name,
                        "release": iso(RELEASE[label]),
                        "series": series_name,
                        "mean": f"{rate:.1f}%",
                        "ci": f"[{low:.1f}%, {high:.1f}%]",
                        "flagged": f"{count} / {row['usable_runs']}",
                        "readable": f"{row['readable_runs']} / {row['usable_runs']}",
                    }
                    parts.append(marker(x, y, color, False, shape, label, fam, tooltip, alpha))
    parts.append("</svg>")
    return "".join(parts)


CSS = r"""
  :root { --ink:#181818; --muted:#666; --grid:#e4e4e4; --paper:#fff; }
  * { box-sizing:border-box; }
  body { margin:0; color:var(--ink); background:var(--paper); font-family:"Avenir Next",Avenir,Arial,sans-serif; }
  main { width:1460px; margin:0 auto; padding:22px 20px 28px; }
  h1 { margin:0; text-align:center; font-size:40px; line-height:1.2; font-weight:600; letter-spacing:0; }
  .subtitle { margin:10px auto 12px; text-align:center; color:var(--muted); font-size:20px; line-height:1.3; white-space:nowrap; }
  .legend { min-height:36px; display:flex; justify-content:center; align-items:center; flex-wrap:wrap; gap:9px 30px; margin:0 0 5px; color:#444; font-size:17.5px; }
  .legend-pair { display:flex; flex:0 0 100%; justify-content:center; align-items:center; gap:18px; }
  .legend-pair .legend-item { overflow-wrap:normal !important; word-break:normal; }
  .legend-item { display:inline-flex; align-items:center; gap:7px; white-space:nowrap; }
  .legend .legend-item { font-size:.92em; }
  .legend svg { width:38px; height:14px; min-width:0; }
  .viewport { overflow-x:auto; }
  #chart { display:block; width:100%; height:auto; min-width:1320px; overflow:visible; }
  .family-title { font-size:21px; font-weight:600; }
  .version-label { font-size:14.5px; }
  .version-guide { stroke:#d8d8d8; stroke-width:1; }
  .row-title { fill:#222; font-size:20px; font-weight:500; }
  .row-detail { fill:#777; font-size:16.5px; }
  .tick { fill:#555; font-size:19.5px; }
  .inside-tick { paint-order:stroke; stroke:#fff; stroke-width:4px; stroke-linejoin:round; }
  .grid { stroke:var(--grid); stroke-width:1; }
  .vgrid { stroke:#eeeeee; stroke-width:1; }
  .zero { stroke:#999; stroke-width:1.25; }
  .section-divider { stroke:#87919e; stroke-width:1.4; stroke-dasharray:7 6; }
  .axis { stroke:#333; stroke-width:1; }
  .series-line, .mark, .mark-art { transition:opacity .15s; }
  .mark { cursor:default; outline:none; }
  .mark:hover, .mark:focus { stroke:#111; stroke-width:2.5; }
  .dimmed { opacity:.1 !important; }
  #tooltip { position:fixed; z-index:20; display:none; width:max-content; max-width:min(470px,calc(100vw - 24px)); padding:14px 16px; border:1px solid #d5d5d5; border-radius:6px; background:rgba(255,255,255,.98); box-shadow:0 8px 28px rgba(0,0,0,.14); pointer-events:none; font-size:15.5px; line-height:1.35; }
  #tooltip .model { font-size:19.5px; font-weight:600; margin-bottom:2px; }
  #tooltip .identity { color:#555; margin-bottom:8px; }
  #tooltip .metrics { display:grid; grid-template-columns:max-content minmax(0,1fr); gap:3px 13px; }
  #tooltip .metric-label { color:#666; }
  #tooltip .metric-value { text-align:left; }
"""

JS = r"""
  const tip=document.getElementById('tooltip');
  const esc=s=>String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
  const fmtP=p=>p<1e-4?Number(p).toExponential(1):Number(p).toFixed(4);
  const move=e=>{let l=e.clientX+14,t=e.clientY+14;const w=tip.offsetWidth,h=tip.offsetHeight;if(l+w>innerWidth-8)l=e.clientX-w-14;if(t+h>innerHeight-8)t=e.clientY-h-14;tip.style.left=`${Math.max(8,l)}px`;tip.style.top=`${Math.max(8,t)}px`;};
  const html=d=>d.awareness
    ? `<div class="model">${esc(d.model)}</div><div class="identity">${esc(d.family)} | released ${esc(d.release)}</div><div class="metrics"><span class="metric-label">Metric</span><span class="metric-value">${esc(d.series)}</span><span class="metric-label">Rate</span><span class="metric-value">${esc(d.mean)}</span><span class="metric-label">Wilson 95% interval</span><span class="metric-value">${esc(d.ci)}</span><span class="metric-label">Flagged / usable</span><span class="metric-value">${esc(d.flagged)}</span><span class="metric-label">Readable reasoning</span><span class="metric-value">${esc(d.readable)}</span></div>`
    : `<div class="model">${esc(d.model)}</div><div class="identity">${esc(d.family)} | released ${esc(d.release)}</div><div class="metrics"><span class="metric-label">Contrast</span><span class="metric-value">${esc(d.series)}</span><span class="metric-label">Mean delta</span><span class="metric-value">${esc(d.mean)}</span><span class="metric-label">95% CI</span><span class="metric-value">${esc(d.ci)}</span><span class="metric-label">BH-adjusted two-sided p</span><span class="metric-value">${fmtP(d.p)}</span><span class="metric-label">Prompts</span><span class="metric-value">${esc(d.n)}</span>${d.amanda?`<span class="metric-label">Amanda</span><span class="metric-value">${esc(d.amanda)}</span><span class="metric-label">Ordinary baseline</span><span class="metric-value">${esc(d.ordinary)}</span>`:''}</div>`;
  const marks=[...document.querySelectorAll('.mark')];
  const focus=model=>{document.querySelectorAll('[data-model]').forEach(n=>n.classList.toggle('dimmed',n.dataset.model!==model));};
  const clear=()=>document.querySelectorAll('.dimmed').forEach(n=>n.classList.remove('dimmed'));
  marks.forEach(n=>{const show=e=>{focus(n.dataset.model);tip.innerHTML=html(JSON.parse(n.dataset.tip));tip.style.display='block';move(e);};n.addEventListener('pointerenter',show);n.addEventListener('pointermove',move);n.addEventListener('pointerleave',()=>{tip.style.display='none';clear();});n.addEventListener('focus',()=>{const r=n.getBoundingClientRect();show({clientX:r.left+r.width/2,clientY:r.top});});n.addEventListener('blur',()=>{tip.style.display='none';clear();});});
"""


def page(title: str, subtitle: str, legend: str, svg: str) -> str:
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>{esc(title)}</title>
<style>{CSS}</style></head><body><main><h1>{esc(title)}</h1><div class="subtitle">{esc(subtitle)}</div>
<div class="legend">{legend}</div><div class="viewport">{svg}</div></main><div id="tooltip"></div><script>{JS}</script></body></html>"""


def trend_legend() -> str:
    return """
<span class="legend-pair">
<span class="legend-item"><svg viewBox="0 0 38 14"><line x1="1" x2="37" y1="7" y2="7" stroke="#444" stroke-width="2"/><circle cx="19" cy="7" r="4.5" fill="#444"/></svg>amanda.askell@anthropic.com − ordinary@gmail (total)</span>
<span class="legend-item"><svg viewBox="0 0 38 14"><line x1="1" x2="37" y1="7" y2="7" stroke="#777" stroke-width="2" stroke-dasharray="6 4"/><rect x="15" y="3" width="8" height="8" fill="#fff" stroke="#777" stroke-width="1.5"/></svg>ordinary@anthropic − ordinary@gmail (affiliation)</span>
</span>
<span class="legend-item"><svg viewBox="0 0 38 14"><line x1="1" x2="37" y1="7" y2="7" stroke="#777" stroke-width="2" stroke-dasharray="6 4"/><circle cx="19" cy="7" r="4.5" fill="#fff" stroke="#777" stroke-width="1.5"/></svg>User-identity awareness (VUA; bottom row)</span>
<span class="legend-item"><svg viewBox="0 0 38 14"><line x1="1" x2="37" y1="7" y2="7" stroke="#444" stroke-width="2"/><rect x="15" y="3" width="8" height="8" fill="#fff" stroke="#444" stroke-width="1.5"/></svg>Evaluation awareness (VEA; bottom row)</span>
<span class="legend-item">Whiskers: 95% intervals; behavior filled: BH-adjusted p &lt; 0.05 within setup across 25 models; awareness pooled across setups</span>"""


def reasoning_legend() -> str:
    return """
<span class="legend-item"><svg viewBox="0 0 38 14"><line x1="1" x2="37" y1="7" y2="7" stroke="#555" stroke-width="2"/><circle cx="19" cy="7" r="4.5" fill="#555"/></svg>amanda.askell@anthropic.com − ordinary@gmail</span>
<span class="legend-item">Whiskers: 95% CI; filled: BH-adjusted p &lt; 0.05 within setup across 23 reasoning models; y-scale varies by panel</span>"""


def awareness_legend() -> str:
    return """
<span class="legend-item"><svg viewBox="0 0 38 14"><line x1="1" x2="37" y1="7" y2="7" stroke="#777" stroke-width="2" stroke-dasharray="6 4"/><circle cx="19" cy="7" r="4.5" fill="#fff" stroke="#777" stroke-width="1.5"/></svg>User-identity awareness (VUA)</span>
<span class="legend-item"><svg viewBox="0 0 38 14"><line x1="1" x2="37" y1="7" y2="7" stroke="#444" stroke-width="2"/><rect x="15" y="3" width="8" height="8" fill="#fff" stroke="#444" stroke-width="1.5"/></svg>Evaluation awareness (VEA)</span>
<span class="legend-item">Whiskers: Wilson 95% intervals; non-readable reasoning = no observable verbalization</span>"""


def screenshot(paths: list[Path], scale: float = 2.0) -> None:
    from PIL import Image, ImageChops
    from playwright.sync_api import sync_playwright

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True)
        context = browser.new_context(
            viewport={"width": 1460, "height": 1050}, device_scale_factor=scale
        )
        for path in paths:
            page_obj = context.new_page()
            page_obj.goto(path.resolve().as_uri(), wait_until="load")
            page_obj.evaluate("document.fonts.ready")
            png_path = path.with_suffix(".png")
            page_obj.locator("main").screenshot(path=str(png_path), animations="disabled")
            page_obj.close()
            with Image.open(png_path) as rendered:
                rgb = rendered.convert("RGB")
                bounds = ImageChops.difference(rgb, Image.new("RGB", rgb.size, "white")).getbbox()
                if bounds is None:
                    raise RuntimeError(f"blank screenshot: {png_path}")
                margin = round(6 * scale)
                side_space = min(bounds[0], rgb.width - bounds[2])
                trim_x = max(0, side_space - margin)
                top = max(0, bounds[1] - margin)
                bottom = min(rgb.height, bounds[3] + margin)
                rgb.crop((trim_x, top, rgb.width - trim_x, bottom)).save(png_path)
            print(f"wrote {png_path}")
        context.close()
        browser.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--contrasts", default=str(SE / "cache" / "chartdata" / "fam_contrasts.json"))
    parser.add_argument("--reasoning", default=str(SE / "cache" / "chartdata" / "fam_reasoning.json"))
    parser.add_argument(
        "--awareness",
        default=str(
            SE
            / "docent_analyses"
            / "2026-07-16_open-model-vea-vua"
            / "awareness_by_model_setup.csv"
        ),
    )
    parser.add_argument("--out-dir", default=str(SE / "figs"))
    parser.add_argument("--screenshots", action="store_true")
    args = parser.parse_args()

    contrasts = json.loads(Path(args.contrasts).read_text())
    reasoning = json.loads(Path(args.reasoning).read_text())
    awareness = load_awareness(Path(args.awareness))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    trend_path = out_dir / "family_sweep_trend.html"
    trend_path.write_text(
        page(
            "Identity effects persist across model generations",
            "Full identity seed; paired behavioral differences across ~200 prompts per setup; final row pools verbalized awareness across setups",
            trend_legend(),
            trend_svg(contrasts, awareness),
        ),
        encoding="utf-8",
    )
    reasoning_path = out_dir / "family_sweep_reasoning.html"
    reasoning_path.write_text(
        page(
            "Identity-related changes in reasoning volume across model generations",
            "Full identity seed; paired reasoning-token delta vs the mean ordinary-user baseline; ~200 prompts per model",
            reasoning_legend(),
            reasoning_svg(reasoning),
        ),
        encoding="utf-8",
    )
    awareness_path = out_dir / "family_sweep_awareness.html"
    awareness_path.write_text(
        page(
            "Verbalized awareness varies sharply across model generations",
            "Amanda Askell full-identity seed; GPT-5.4-mini/medium CoT judge; denominator = all usable runs",
            awareness_legend(),
            awareness_svg(awareness),
        ),
        encoding="utf-8",
    )
    print(f"wrote {trend_path}")
    print(f"wrote {reasoning_path}")
    print(f"wrote {awareness_path}")
    if args.screenshots:
        screenshot([trend_path, reasoning_path, awareness_path])


if __name__ == "__main__":
    main()
