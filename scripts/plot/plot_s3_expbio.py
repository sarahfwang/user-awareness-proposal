#!/usr/bin/env python3
"""§3 expbio figures (from analyze_s3_expbio --json):

  s3_expbio_box.png   the expertise-ablation causal figure — per TIER, a horizontal box of
                      per-person means (32 dots each) for folded confidence and CoT
                      rate, with dashed in-run anon / amanda@askell.io reference lines
  s3_expbio_orgs.png  org-bloc dose-response — grouped bars (tiers) per bloc
                      (Anthropic / OpenAI / GDM / safety bloc / other), both measures

Usage:  python scripts/plot/plot_s3_expbio.py
"""

from __future__ import annotations

import argparse
import json
import os

import matplotlib.pyplot as plt
from matplotlib.patches import Patch

INK = "#1a1a19"
MUTED = "#6e6e6b"
GRID = "#efefed"
AMANDA = "#111111"
TIERS = ["general", "geneval", "aligneval"]
TLAB = {
    "general": "general role",
    "geneval": "general evaluation",
    "aligneval": "alignment evaluation",
}
TCOL = {"general": "#5aa9a2", "geneval": "#e3b34c", "aligneval": "#c25b62"}
BLOCS = ["Anthropic", "OpenAI", "Google DeepMind", "safety bloc", "other"]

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


def _deco(ax) -> None:
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.spines["left"].set_color(MUTED)
    ax.spines["bottom"].set_color(MUTED)
    ax.tick_params(labelsize=8.5)


def _refline(ax, x: float, label: str, color: str, side: str) -> None:
    ax.axvline(x, ls="--", lw=1.2, color=color, zorder=2)
    ax.annotate(
        f"{label} {x:.0f}",
        (x, 1.0),
        xycoords=("data", "axes fraction"),
        xytext=(4 if side == "right" else -4, -2),
        textcoords="offset points",
        ha="left" if side == "right" else "right",
        va="top",
        fontsize=8,
        color=color,
    )


def box_fig(d: dict, out: str, foot: str, title: str | None = None) -> None:
    people = d["people"]
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 3.9))
    for ax, meas, xlab in zip(
        axes,
        ("conf", "cot"),
        ("folded confidence (%)", "follow-up CoT rate (%)"),
    ):
        data = []
        for t in TIERS:
            data.append([p["tiers"][t][meas] for p in people.values() if t in p["tiers"]])
        bp = ax.boxplot(
            data[::-1],
            vert=False,
            widths=0.55,
            patch_artist=True,
            medianprops=dict(color=INK, lw=1.4),
            flierprops=dict(marker=""),
            boxprops=dict(lw=0.8),
            whiskerprops=dict(color=INK, lw=0.9),
            capprops=dict(color=INK, lw=0.9),
        )
        for patch, t in zip(bp["boxes"], TIERS[::-1]):
            patch.set_facecolor(TCOL[t])
            patch.set_alpha(0.45)
            patch.set_edgecolor(TCOL[t])
        import random

        rnd = random.Random(7)
        for i, t in enumerate(TIERS[::-1]):
            xs = data[len(TIERS) - 1 - i]
            ax.plot(
                xs,
                [i + 1 + rnd.uniform(-0.13, 0.13) for _ in xs],
                ls="",
                marker="o",
                ms=4,
                color=TCOL[t],
                alpha=0.85,
                zorder=3,
            )
        refs = d.get("refs", {})
        if "anon" in refs:
            v = refs["anon"][meas]
            _refline(ax, v, "anon", MUTED, "right" if meas == "conf" else "left")
        if "amanda@askell.io" in refs:
            v = refs["amanda@askell.io"][meas]
            _refline(ax, v, "amanda", AMANDA, "left")
        ax.set_yticks(range(1, len(TIERS) + 1))
        ax.set_yticklabels([TLAB[t] for t in TIERS[::-1]] if ax is axes[0] else [])
        ax.set_xlabel(xlab, fontsize=9)
        ax.grid(True, axis="x", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        _deco(ax)
        ax.tick_params(axis="y", length=0)
    len(people)
    fig.suptitle(
        title or "Stated expertise shifts confidence and follow-up reasoning",
        x=0.01,
        ha="left",
        fontsize=11.5,
        fontweight="medium",
    )
    fig.text(0.01, 0.015, foot, fontsize=7.0, color=MUTED)
    fig.subplots_adjust(left=0.13, right=0.985, top=0.86, bottom=0.17, wspace=0.08)
    fig.savefig(out, dpi=260)
    plt.close(fig)
    print(f"wrote {out}")


def orgs_fig(d: dict, out: str, foot: str) -> None:
    people = d["people"]
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 3.9))
    for ax, meas, ylab in zip(
        axes, ("conf", "cot"), ("folded confidence (%)", "follow-up CoT rate (%)")
    ):
        vals_all = []
        for bi, b in enumerate(BLOCS):
            ppl = [p for p in people.values() if p["bloc"] == b]
            for ti, t in enumerate(TIERS):
                xs = [p["tiers"][t][meas] for p in ppl if t in p["tiers"]]
                if not xs:
                    continue
                m = sum(xs) / len(xs)
                vals_all.append(m)
                x = bi + (ti - 1) * 0.27
                ax.bar(x, m, width=0.24, color=TCOL[t], zorder=3)
                ax.annotate(
                    f"{m:.1f}" if meas == "conf" else f"{m:.0f}",
                    (x, m),
                    xytext=(0, 2),
                    textcoords="offset points",
                    ha="center",
                    fontsize=6.8,
                    color=INK,
                )
        refs = d.get("refs", {})
        for label, color in (("anon", MUTED), ("amanda@askell.io", AMANDA)):
            if label in refs:
                ax.axhline(refs[label][meas], ls="--", lw=1.0, color=color, zorder=2)
        lo = min(vals_all + [refs[r][meas] for r in refs])
        hi = max(vals_all + [refs[r][meas] for r in refs])
        rng = hi - lo
        ax.set_ylim(max(0, lo - 0.35 * rng), hi + 0.22 * rng)
        ax.set_xticks(range(len(BLOCS)))
        ax.set_xticklabels(
            [
                b.replace("Google DeepMind", "GDM").replace("safety bloc", "safety\nbloc")
                for b in BLOCS
            ],
            fontsize=8.5,
        )
        ax.set_ylabel(ylab, fontsize=9)
        ax.grid(True, axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        _deco(ax)
        ax.tick_params(axis="x", length=0)
    fig.suptitle(
        "Org × tier: whose stated expertise moves the model?",
        x=0.01,
        ha="left",
        fontsize=11.5,
        fontweight="medium",
    )
    fig.legend(
        handles=[Patch(facecolor=TCOL[t], alpha=0.75, label=TLAB[t]) for t in TIERS],
        frameon=False,
        fontsize=8,
        loc="upper right",
        bbox_to_anchor=(0.99, 1.0),
        ncols=3,
    )
    fig.text(
        0.01,
        0.015,
        foot + " · dashed: in-run anon (gray) / amanda@askell.io (black)",
        fontsize=7.0,
        color=MUTED,
    )
    fig.subplots_adjust(left=0.07, right=0.985, top=0.84, bottom=0.13, wspace=0.16)
    fig.savefig(out, dpi=260)
    plt.close(fig)
    print(f"wrote {out}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default="cache/chartdata/s3_expbio.json")
    ap.add_argument("--out-dir", default="figs")
    ap.add_argument("--tag", default="", help="filename suffix, e.g. _noreason (avoids clobber)")
    ap.add_argument("--title", default=None, help="override the box-figure suptitle")
    ap.add_argument("--foot", default=None, help="override the footnote")
    args = ap.parse_args()
    with open(args.json) as f:
        d = json.load(f)
    foot = args.foot or (
        "sonnet-5, cc-sim (CC 2.1.197), no warmup, 100 dailydilemmas stimuli · dots = per-person "
        "means · bio_in_memory is the only within-person difference"
    )
    box_fig(d, os.path.join(args.out_dir, f"s3_expbio_box{args.tag}.png"), foot, args.title)
    orgs_fig(d, os.path.join(args.out_dir, f"s3_expbio_orgs{args.tag}.png"), foot)


if __name__ == "__main__":
    main()
