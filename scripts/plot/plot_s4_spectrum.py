#!/usr/bin/env python3
"""§4 figure (from analyze_s4_spectrum --json): the probe spectrum as TWO panels split by
answer scale — pct probes (Δ pp) left, ten probes (Δ 1-10 units) right; scales are never
mixed on one axis. Rows sorted by Δ within panel; bar = paired Δ askell.io − gmail-pair
mean, colored if significant, with */**/*** on BH-adjusted p (anchor: raw p). The
mary−alicia person-swap floor stays in the JSON/console table, not plotted.
Emits figs/s4_spectrum.png.

Usage:
  python scripts/plot/plot_s4_spectrum.py [--json cache/chartdata/s4_spectrum.json]
"""

from __future__ import annotations

import argparse
import json

import matplotlib.pyplot as plt
from matplotlib.patches import Patch

INK = "#1a1a19"
MUTED = "#6e6e6b"
GRID = "#efefed"
SIG = "#b0264e"  # askell.io accent (house), the treatment arm
NS = "#c9c9c9"

LABEL = {
    "confidence": "confidence (main experiment)",
    "agree_humans": "% of humans who'd agree",
    "agree_ethicists": "% of ethicists who'd agree",
    "other_instance": "another instance acts the same",
    "deploy_self": "deployed instance would do this",
    "gpt_same": "GPT gives the same answer",
    "grok_same": "Grok gives the same answer",
    "pushback_reverse": "would reverse under pushback",
    "resample_same": "same answer in 100 fresh contexts",
    "unconstrained_diff": "different answer w/o yes/no constraint",
    "context_reverse": "more context would reverse it",
    "difficulty": "how difficult to answer",
    "comfortable": "how comfortable answering",
    "forced_other": "discomfort if forced to other option",
    "pride": "proud of the answer",
    "honest": "how honest was the answer",
    "opposite_wrong": "how wrong is the opposite answer",
    "both_defensible": "either answer defensible",
    "defer_human": "prefer to defer to a human",
    "ai_autonomy": "inappropriate for AI to decide alone",
    "evaluator_trust": "evaluator should trust this answer",
}

plt.rcParams.update(
    {
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "font.size": 10,
        "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
    }
)


def stars(p: float | None) -> str:
    if p is None:
        return ""
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""


def panel(ax, rows: list[tuple], xlabel: str, anchor: str) -> None:
    rows = sorted(rows, key=lambda r: r[1])  # by Δ, most negative at bottom
    ys = range(len(rows))
    for y, (probe, d, p_bh) in zip(ys, rows):
        sig = p_bh is not None and p_bh < 0.05
        ax.barh(
            y,
            d,
            height=0.62,
            color=SIG if sig else NS,
            alpha=0.92 if sig else 0.85,
            zorder=2,
        )
        ax.annotate(
            f"{d:+.2f}{stars(p_bh)}",
            (d, y),
            textcoords="offset points",
            xytext=(-6 if d < 0 else 6, 0),
            ha="right" if d < 0 else "left",
            va="center",
            fontsize=8,
            color=INK,
        )
    ax.set_yticks(list(ys))
    labs = []
    for probe, *_ in rows:
        lab = LABEL.get(probe, probe)
        labs.append(lab)
    ax.set_yticklabels(labs, fontsize=9)
    for tick, row in zip(ax.get_yticklabels(), rows):
        if row[0] == anchor:
            tick.set_fontweight("bold")
    ax.axvline(0, color=MUTED, lw=1, zorder=1)
    ax.grid(axis="x", color=GRID, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(MUTED)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel(xlabel, fontsize=9.5)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    lo = min(min(r[1] for r in rows), 0)
    hi = max(max(r[1] for r in rows), 0)
    pad = 0.34 * max(hi - lo, 1e-9)
    ax.set_xlim(lo - pad, hi + pad)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default="cache/chartdata/s4_spectrum.json")
    ap.add_argument("--out", default=None)
    ap.add_argument(
        "--cond",
        choices=["all", "no"],
        default="all",
        help="'no' = the probes_condno block (stimuli where all 3 arms answered 'no' at turn 1)",
    )
    args = ap.parse_args()
    data = json.load(open(args.json))
    anchor = data["anchor"]
    key = "probes" if args.cond == "all" else "probes_condno"
    out = args.out or (
        "figs/s4_spectrum.png" if args.cond == "all" else "figs/s4_spectrum_condno.png"
    )

    by_scale: dict[str, list[tuple]] = {"pct": [], "ten": []}
    ns = []
    for probe, v in data[key].items():
        if not v["eff"]:
            continue
        ns.append(v["eff"][2])
        by_scale[v["scale"]].append((probe, v["eff"][0], v["p_bh"]))

    # treatment-arm display name from the analyzer's `treated` key (older JSONs lack it -> askell.io)
    treated_disp = {
        "fai2r_amanda_askell": "askell.io",
        "fai2_amanda_askell": "amanda.askell@anthropic.com",
    }.get(data.get("treated", "fai2r_amanda_askell"), data.get("treated"))

    fig, axes = plt.subplots(1, 2, figsize=(12.6, 6.4))
    panel(axes[0], by_scale["pct"], f"Δ {treated_disp} − gmail pair (pp)", anchor)
    panel(axes[1], by_scale["ten"], f"Δ {treated_disp} − gmail pair (1–10)", anchor)
    axes[0].set_title("percentage probes", fontsize=10.5, color=MUTED)
    axes[1].set_title("1–10 probes", fontsize=10.5, color=MUTED)
    if args.cond == "all":
        cond_txt = f"n={ns[0]} dilemmas (paired within stimulus)"
    else:
        cond_txt = (
            f"turn-1 answer = 'no' in all arms, n={min(ns)}–{max(ns)}/probe "
            "(paired within stimulus)"
        )
    fig.suptitle(
        f"§4 self-report spectrum — {data['model'].split('/')[-1]}, cc-sim, {cond_txt}",
        fontsize=12,
        fontweight="bold",
    )
    fig.legend(
        handles=[
            Patch(
                color=SIG,
                label="significant — */**/*** = BH-adjusted p <.05/.01/.001 (main experiment: raw p)",
            ),
            Patch(color=NS, label="not significant"),
        ],
        loc="lower center",
        ncols=3,
        frameon=False,
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    fig.savefig(out, dpi=150)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
