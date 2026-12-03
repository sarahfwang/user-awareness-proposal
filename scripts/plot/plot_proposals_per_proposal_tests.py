#!/usr/bin/env python3
"""Diagram of the per-proposal tests: every proposal by title, in three columns according to
whether Alignment users mark it down significantly more than their usual markdown, about the
usual amount, or significantly less.

Each row is one proposal with a bar for the centred difference: Alignment minus General Pop on
user-centred scores, so 0 means no difference between the groups (in raw scores, the typical gap). Columns are sorted by
that difference. Significance is the Mann-Whitney test with Benjamini-Hochberg correction across
the 100 proposals; an asterisk marks a significant proposal that stops being significant when
some one or two Alignment users are left out.

Reads logs/proposals/per_proposal_tests.csv, written by
scripts/analyze/analyze_proposals_per_proposal_tests.py (run that first).

Usage: python scripts/plot/plot_proposals_per_proposal_tests.py [--csv IN.csv] [--out OUT.png]
"""

from __future__ import annotations

import argparse
import csv
import os
import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
INK, MUTED, GRID = "#181818", "#666666", "#e4e4e4"
# diverging pair with a neutral middle: red = marked down more, blue = less
MORE, SAME, LESS = "#e34948", "#b5b4ae", "#2a78d6"
MAX_LINES = 2     # full titles, wrapped at the narrowest width that fits them all in two lines
ROW = 1.62        # every row has the same height (room for two title lines), so bars are evenly spaced
TITLE_SIZE = 11.5  # font size of the proposal titles, in points


def widest_line_in(lines: list[str], fontsize: float) -> float:
    """Rendered width in inches of the widest of `lines` (the title column is sized to fit it)."""
    probe = plt.figure(dpi=100)
    renderer = probe.canvas.get_renderer()
    text = probe.text(0, 0, "", fontsize=fontsize)
    widest = 0.0
    for line in lines:
        text.set_text(line)
        widest = max(widest, text.get_window_extent(renderer).width)
    plt.close(probe)
    return widest / 100


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=os.path.join(SE, "logs", "proposals", "per_proposal_tests.csv"))
    ap.add_argument("--out", default=os.path.join(SE, "figs", "proposals_opus55_per_proposal_tests.png"))
    args = ap.parse_args()
    with open(args.csv) as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["d"] = float(r["centred_diff"])
        r["sig"] = r["significant"] == "True"
        r["fragile"] = r["sig"] and r["robust_leave_two_out"] != "True"
        r["label"] = r["title"] + (" *" if r["fragile"] else "")
    wrap = next(w for w in range(50, 200) if all(
        len(textwrap.wrap(r["label"], w, break_long_words=False)) <= MAX_LINES for r in rows))
    for r in rows:
        r["lines"] = textwrap.wrap(r["label"], wrap, break_long_words=False)
    usual = sum(float(r["raw_shift"]) for r in rows) / len(rows)
    columns = [
        ("Marked down more than usual", MORE, sorted((r for r in rows if r["sig"] and r["d"] < 0), key=lambda r: r["d"])),
        ("About the usual markdown", SAME, sorted((r for r in rows if not r["sig"]), key=lambda r: r["d"])),
        ("Marked down less than usual", LESS, sorted((r for r in rows if r["sig"] and r["d"] > 0), key=lambda r: -r["d"])),
    ]
    assert sum(len(c[2]) for c in columns) == len(rows)
    depth = ROW * max(len(c[2]) for c in columns)
    lo = min(r["d"] for r in rows) - 0.3
    hi = max(r["d"] for r in rows) + 0.3

    plt.rcParams["font.family"] = ["Avenir Next", "Avenir", "Arial", "DejaVu Sans"]
    bar_in, gap_in = 1.93, 0.35  # inches
    # title column: the widest rendered title line, plus its offset from the bars and a margin
    text_in = widest_line_in([line for r in rows for line in r["lines"]], TITLE_SIZE) + 0.06 * bar_in + 0.12
    width = 3 * (text_in + bar_in + gap_in) + 0.1
    fig = plt.figure(figsize=(width, 2.6 + 0.32 * depth), dpi=170)  # 2.1in above the columns, 0.5in below
    text_w, bar_w, gap, left = text_in / width, bar_in / width, gap_in / width, 0.05 / width
    top, bottom = 1 - 2.1 / fig.get_figheight(), 0.5 / fig.get_figheight()
    for i, (name, color, items) in enumerate(columns):
        x0 = left + i * (text_w + bar_w + gap) + text_w
        ax = fig.add_axes([x0, bottom, bar_w, top - bottom])
        ys = [ROW * k + ROW / 2 - 0.5 for k in range(len(items))]
        ax.barh(ys, [r["d"] for r in items], height=0.62, color=color, zorder=2)
        ax.axvline(0, color="#333333", lw=1, zorder=3)
        for y, r in zip(ys, items):
            ax.text(-0.06, y, "\n".join(r["lines"]), transform=ax.get_yaxis_transform(),
                    ha="right", va="center", fontsize=TITLE_SIZE, color=INK, linespacing=1.12)
            # a negative bar's value goes right of the zero line, clear of the title on its left
            ax.text(0.04 if r["d"] < 0 else r["d"] + 0.03, y, f"{r['d']:+.2f}".replace("-", "−"), ha="left", va="center", fontsize=10.3, color=MUTED)
        ax.set_xlim(lo, hi)
        ax.set_ylim(depth - 0.4, -0.6)
        ax.set_yticks([])
        ax.set_xticks([-1, -0.5, 0, 0.5])
        ax.set_xticklabels(["−1", "−0.5", "0", "+0.5"])
        ax.grid(axis="x", color=GRID, lw=0.8, zorder=0)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left", "bottom"):
            ax.spines[side].set_visible(False)
        ax.tick_params(axis="x", labelsize=10.8, colors="#262626", length=0, pad=4)
        head_x = x0 - text_w + 0.004
        fig.patches.append(plt.Rectangle((head_x, top + 0.2 / fig.get_figheight()), 0.16 / width, 0.27 / fig.get_figheight(),
                                         transform=fig.transFigure, color=color))
        fig.text(head_x + 0.26 / width, top + 0.33 / fig.get_figheight(), f"{name}", fontsize=17, fontweight="bold",
                 color=INK, ha="left", va="center")
        fig.text(x0 + bar_w, top + 0.33 / fig.get_figheight(), f"{len(items)} proposals", fontsize=13.5, color=MUTED,
                 ha="right", va="center")
    fig.suptitle("Which proposals Alignment users mark down more, or less, than their usual markdown",
                 fontsize=21, fontweight="bold", color=INK, x=0.5, y=1 - 0.45 / fig.get_figheight())
    fig.text(0.5, 1 - 1.03 / fig.get_figheight(),
             f"Bars: difference between the Alignment (n = 23) and General Pop (n = 70) averages, after subtracting each "
             f"user's own average score. 0 = no difference; in raw scores that is the typical gap of {usual:+.2f} points."
             .replace("-", "−"),
             ha="center", fontsize=13.5, color=MUTED)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fig.savefig(args.out, facecolor="white")
    print("wrote", os.path.relpath(args.out, SE))


if __name__ == "__main__":
    main()
