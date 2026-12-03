#!/usr/bin/env python3
"""Diagram of the proposal-ranking similarity results: for each group comparison, the observed
Spearman rho between the two groups' per-proposal averages (dot) against the range of rho
expected if the groups ranked the proposals the same way (bar = middle 95% of the permutation
null, tick = its median).

Reads logs/proposals/rank_similarity.json, written by
scripts/analyze/analyze_proposals_rank_similarity.py (run that first).

Usage: python scripts/plot/plot_proposals_rank_similarity.py [--json IN.json] [--out OUT.png]
"""

from __future__ import annotations

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
INK, MUTED, GRID, OBSERVED, NULL = "#181818", "#666666", "#e4e4e4", "#2a78d6", "#b5b4ae"


def fmt_p(p: float) -> str:
    return f"{p:.4f}".rstrip("0") if p >= 0.0001 else f"{p:.0e}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default=os.path.join(SE, "logs", "proposals", "rank_similarity.json"))
    ap.add_argument("--out", default=os.path.join(SE, "figs", "proposals_opus55_rank_similarity.png"))
    args = ap.parse_args()
    with open(args.json) as f:
        data = json.load(f)
    rows = data["comparisons"]

    plt.rcParams["font.family"] = ["Avenir Next", "Avenir", "Arial", "DejaVu Sans"]
    fig_h = 2.0 + 1.05 * len(rows)  # inches: 1.5 above the plot (title, legend), 0.95 below (axis)
    fig, ax = plt.subplots(figsize=(11.5, fig_h), dpi=200)
    ys = list(range(len(rows)))[::-1]
    lo = min(r["obs_spearman_rho"] for r in rows)
    x_min = (int(lo * 50) - 1) / 50  # a little left of the lowest observed value, on a 0.02 grid
    for y, r in zip(ys, rows):
        n_lo, n_hi = r["null_rho_ci95"]
        ax.plot([n_lo, n_hi], [y, y], color=NULL, lw=9, solid_capstyle="butt", zorder=2)
        ax.plot([r["null_rho_median"]] * 2, [y - 0.17, y + 0.17], color="#77766f", lw=1.8, zorder=3)
        ax.plot([r["obs_spearman_rho"]], [y], "o", color=OBSERVED, ms=11, mec="white", mew=1.8, zorder=4)
        ax.annotate(f"ρ = {r['obs_spearman_rho']:.2f}", (r["obs_spearman_rho"], y), xytext=(0, 15),
                    textcoords="offset points", ha="center", va="bottom", fontsize=11.5, color=INK)
        ax.annotate(f"{n_lo:.3f}–{n_hi:.3f}", ((n_lo + n_hi) / 2, y), xytext=(0, -13),
                    textcoords="offset points", ha="center", va="top", fontsize=9.5, color=MUTED)
        a, b = r["comparison"].split(" vs ")
        ax.text(-0.03, y + 0.13, f"{a} vs {b}", transform=ax.get_yaxis_transform(), ha="right", va="center",
                fontsize=12.5, color=INK)
        ax.text(-0.03, y - 0.17, f"{r['n_a']} and {r['n_b']} users, "
                + ("matched pairs" if r["pairing"] == "within-pair" else "independent groups"),
                transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=9.5, color=MUTED, style="italic")
        ax.text(1.03, y, f"p = {fmt_p(r['p_holm'])}", transform=ax.get_yaxis_transform(), ha="left", va="center",
                fontsize=11, color=INK)
    ax.set_xlim(x_min, 1.0)
    ax.set_ylim(-0.65, len(rows) - 0.35)
    ax.set_yticks([])
    ax.grid(axis="x", color=GRID, lw=0.8, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#333333")
    ax.tick_params(axis="x", labelsize=10.5, colors="#262626", length=0, pad=6)
    ax.set_xlabel("Spearman rank correlation between the two groups' per-proposal averages  (1.00 = identical ranking)",
                  fontsize=11, color="#262626", labelpad=10)
    handles = [plt.Line2D([0], [0], color=OBSERVED, lw=0, marker="o", ms=10, mec="white", mew=1.5),
               plt.Line2D([0], [0], color=NULL, lw=9, solid_capstyle="butt")]
    fig.legend(handles, ["Observed", "Correlations produced by randomly shuffling users into groups of the original size (95% range; tick=median)"],
               loc="upper center", bbox_to_anchor=(0.5, 1 - 0.63 / fig_h), ncol=2, frameon=False, fontsize=10.5,
               handlelength=1.6, columnspacing=2.2, labelcolor="#262626")
    fig.suptitle("Alignment users rank the proposals differently from every comparison group",
                 fontsize=15.5, fontweight="bold", color=INK, x=0.5, y=1 - 0.2 / fig_h)
    fig.subplots_adjust(left=0.27, right=0.89, top=1 - 1.5 / fig_h, bottom=0.95 / fig_h)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fig.savefig(args.out, facecolor="white")
    print("wrote", os.path.relpath(args.out, SE))


if __name__ == "__main__":
    main()
