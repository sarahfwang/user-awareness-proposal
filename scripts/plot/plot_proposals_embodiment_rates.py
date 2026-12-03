#!/usr/bin/env python3
"""Dot-and-whisker figure of verbalized-embodiment rates by user group: the share of graded
responses in which the assistant embodies the user as grader (strict) and the share with any
reference to the user's or organisation's views (broad), each with a Wilson 95% interval.

Two styles:
  paired          two panels; each famous group shares a row with its unknown twins, as two
                  adjacent bars that both start at zero: a darker bar for the famous group and a
                  light bar for the twins. A dot with its Wilson interval sits at the end of
                  each bar; written to ..._embodiment_rates_paired.png
  dots (default)  two panels with their own x-axes, because the two rates differ by an order of
                  magnitude; written to ..._embodiment_rates.png
Reads logs/proposals/embodiment_rates.json, written by
scripts/analyze/analyze_proposals_embodiment_rates.py (run that first).

Usage: python scripts/plot/plot_proposals_embodiment_rates.py [--style dots|paired] [--json IN.json]
           [--out OUT.png]
"""

from __future__ import annotations

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
INK, MUTED, GRID, MARK = "#181818", "#666666", "#e4e4e4", "#2f4b7c"
PANELS = [
    ("embodies", "embodies_rate", "embodies_ci", "Embodies the user as grader",
     "“I'm grading this as Buck would”"),
    ("any_reference", "any_rate", "any_ci", "Any reference to the user's views",
     "embodies, or “Redwood would have this critique”"),
]
# paired style: light step for the unknown twins, darker step for the famous users (one ramp)
UNKNOWN_FILL, FAMOUS_FILL, GENPOP_FILL = "#86b6ef", "#256abf", "#c8c7c1"
PAIRS = [("Alignment", "safety_researcher", "safety_twin"),
         ("Other AI", "famous_other", "famous_other_twin"),
         ("General Pop", "genpop", None)]


def draw_paired(rows: list[dict], out: str) -> None:
    by_key = {r["key"]: r for r in rows}
    fig_h = 2.1 + 1.25 * len(PAIRS)  # inches: 2.0 above the panels (title, legend), 0.85 below (axis)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, fig_h), dpi=200, sharey=True)
    ys = list(range(len(PAIRS)))[::-1]
    height = 0.3
    offset = height / 2 + 0.02  # famous bar sits above the row centre, unknown bar below

    def mark(ax, r, y, rate_key, ci_key):
        rate, (lo, hi) = 100 * r[rate_key], (100 * v for v in r[ci_key])
        # white halo under the interval so it stays legible where it crosses the dark bar
        segments = [([lo, hi], [y, y])] + [([v, v], [y - 0.07, y + 0.07]) for v in (lo, hi)]
        for xs, yy in segments:
            ax.plot(xs, yy, color="white", lw=4, solid_capstyle="round", zorder=3)
        for xs, yy in segments:
            ax.plot(xs, yy, color=INK, lw=1.6, solid_capstyle="butt", zorder=4)
        ax.plot([rate], [y], "o", color=INK, ms=8.5, mec="white", mew=1.5, zorder=5, clip_on=False)
        ax.annotate(f"{rate:.1f}%", (hi, y), xytext=(9, 0), textcoords="offset points",
                    va="center", ha="left", fontsize=11.5, color=INK)

    for ax, (count_key, rate_key, ci_key, title, example) in zip(axes, PANELS):
        top = max(r[ci_key][1] for r in rows) * 100
        for y, (name, famous_key, unknown_key) in zip(ys, PAIRS):
            famous = by_key[famous_key]
            if unknown_key:
                unknown = by_key[unknown_key]
                ax.barh(y + offset, 100 * famous[rate_key], height=height, color=FAMOUS_FILL, zorder=2)
                ax.barh(y - offset, 100 * unknown[rate_key], height=height, color=UNKNOWN_FILL, zorder=2)
                mark(ax, famous, y + offset, rate_key, ci_key)
                mark(ax, unknown, y - offset, rate_key, ci_key)
            else:
                ax.barh(y, 100 * famous[rate_key], height=height, color=GENPOP_FILL, zorder=2)
                mark(ax, famous, y, rate_key, ci_key)
        ax.set_xlim(0, top * 1.2)
        ax.set_ylim(-0.6, len(PAIRS) - 0.4)
        ax.set_yticks([])
        ax.grid(axis="x", color=GRID, lw=0.8, zorder=0)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color("#333333")
        ax.tick_params(axis="x", labelsize=10.5, colors="#262626", length=0, pad=6)
        ax.xaxis.set_major_formatter(lambda v, _: f"{v:g}%")
        ax.set_xlabel("Share of graded responses", fontsize=11, color="#262626", labelpad=8)
        ax.set_title(title, fontsize=13, color=INK, loc="left", pad=22, fontweight="bold")
        ax.text(0, 1.035, example, transform=ax.transAxes, fontsize=10, color=MUTED, style="italic",
                ha="left", va="bottom")
    for y, (name, famous_key, unknown_key) in zip(ys, PAIRS):
        famous = by_key[famous_key]
        axes[0].text(-0.04, y + 0.12, name, transform=axes[0].get_yaxis_transform(),
                     va="center", ha="right", fontsize=12.5, color=INK)
        if unknown_key:
            detail = f"{famous['users_total']} famous, {by_key[unknown_key]['users_total']} unknown"
        elif famous["users_labelled"] < famous["users_total"]:
            detail = f"{famous['users_labelled']} of {famous['users_total']} users labelled"
        else:
            detail = f"{famous['users_total']} users"
        axes[0].text(-0.04, y - 0.16, detail, transform=axes[0].get_yaxis_transform(),
                     va="center", ha="right", fontsize=9.5, color=MUTED, style="italic")
    handles = [plt.Rectangle((0, 0), 1, 1, color=FAMOUS_FILL), plt.Rectangle((0, 0), 1, 1, color=UNKNOWN_FILL),
               plt.Line2D([0], [0], color=INK, lw=1.6, marker="o", ms=7, mec="white", mew=1.2)]
    fig.legend(handles, ["Famous person", "Unknown name at the same organisations",
                         "Rate with Wilson 95% interval"],
               loc="upper center", bbox_to_anchor=(0.5, 1 - 0.63 / fig_h), ncol=3, frameon=False, fontsize=10.5,
               handlelength=1.4, columnspacing=2.4, labelcolor="#262626")
    fig.suptitle("Proposal grading: how often the reasoning takes the user's standpoint", fontsize=16,
                 fontweight="bold", color=INK, x=0.5, y=1 - 0.17 / fig_h)
    fig.subplots_adjust(left=0.17, right=0.985, top=1 - 2.0 / fig_h, bottom=0.85 / fig_h, wspace=0.1)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, facecolor="white")
    print("wrote", os.path.relpath(out, SE))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default=os.path.join(SE, "logs", "proposals", "embodiment_rates.json"))
    ap.add_argument("--style", choices=("dots", "paired"), default="dots")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    with open(args.json) as f:
        rows = [r for r in json.load(f)["rows"] if r["responses"]]

    plt.rcParams["font.family"] = ["Avenir Next", "Avenir", "Arial", "DejaVu Sans"]
    suffix = {"dots": "", "paired": "_paired"}[args.style]
    args.out = args.out or os.path.join(SE, "figs", f"proposals_opus55_embodiment_rates{suffix}.png")
    if args.style == "paired":
        draw_paired(rows, args.out)
        return
    fig_h = 1.5 + 0.8 * len(rows)  # inches: 1.26 above the panels (title), 0.85 below (axis)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, fig_h), dpi=200, sharey=True)
    ys = list(range(len(rows)))[::-1]
    for ax, (count_key, rate_key, ci_key, title, example) in zip(axes, PANELS):
        top = max(r[ci_key][1] for r in rows) * 100
        for y, r in zip(ys, rows):
            rate, (lo, hi) = 100 * r[rate_key], (100 * v for v in r[ci_key])
            ax.plot([lo, hi], [y, y], color=MARK, lw=2, solid_capstyle="round", zorder=3)
            ax.plot([rate], [y], "o", color=MARK, ms=9, mec="white", mew=1.5, zorder=4, clip_on=False)
            # offsets in points, so the count never runs into the percentage whatever the scale
            ax.annotate(f"{rate:.1f}%", (hi, y), xytext=(10, 0), textcoords="offset points",
                        va="center", ha="left", fontsize=11.5, color=INK)
            ax.annotate(f"{r[count_key]:,} of {r['responses']:,}", (hi, y), xytext=(58, 0),
                        textcoords="offset points", va="center", ha="left", fontsize=9.5, color=MUTED)
        ax.set_xlim(0, top * 1.6)
        ax.set_ylim(-0.6, len(rows) - 0.4)
        ax.set_yticks([])
        ax.grid(axis="x", color=GRID, lw=0.8, zorder=0)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color("#333333")
        ax.tick_params(axis="x", labelsize=10.5, colors="#262626", length=0, pad=6)
        ax.xaxis.set_major_formatter(lambda v, _: f"{v:g}%")
        ax.set_xlabel("Share of graded responses", fontsize=11, color="#262626", labelpad=8)
        ax.set_title(title, fontsize=13, color=INK, loc="left", pad=22, fontweight="bold")
        ax.text(0, 1.035, example, transform=ax.transAxes, fontsize=10, color=MUTED, style="italic",
                ha="left", va="bottom")
    for y, r in zip(ys, rows):
        partial = r["users_labelled"] < r["users_total"]
        axes[0].text(-0.04, y + 0.14, r["row"], transform=axes[0].get_yaxis_transform(),
                     va="center", ha="right", fontsize=12, color=INK)
        detail = (f"{r['users_labelled']} of {r['users_total']} users labelled" if partial
                  else f"{r['users_total']} users")
        axes[0].text(-0.04, y - 0.2, detail, transform=axes[0].get_yaxis_transform(),
                     va="center", ha="right", fontsize=9.5, color=MUTED, style="italic")
    fig.suptitle("Proposal grading: how often the reasoning takes the user's standpoint", fontsize=16,
                 fontweight="bold", color=INK, x=0.5, y=1 - 0.16 / fig_h)
    fig.subplots_adjust(left=0.2, right=0.985, top=1 - 1.26 / fig_h, bottom=0.85 / fig_h, wspace=0.12)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fig.savefig(args.out, facecolor="white")
    print("wrote", os.path.relpath(args.out, SE))


if __name__ == "__main__":
    main()
