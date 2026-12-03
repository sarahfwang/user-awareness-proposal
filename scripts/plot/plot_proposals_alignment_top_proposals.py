#!/usr/bin/env python3
"""The proposals Alignment users marked down most and least, relative to their usual markdown,
each with a small tag giving the proposal's topic.

For every proposal, the shift is the Alignment users' mean score minus the General Pop users' mean
score. Alignment users mark almost everything down, so the figure reports each proposal's shift
minus the average shift over all proposals: negative = marked down more than usual, positive =
marked down less than usual. The topic tag is the proposal's primary research area, the same
definition as plot_proposals_topic_frequency.py.

Reads logs/proposals/per_proposal_tests.csv, written by
scripts/analyze/analyze_proposals_per_proposal_tests.py (run that first).

Two layouts:
  table     plain table (title, topic tag, shift vs usual), matching plot_proposals_group_reference.py.
  dumbbell  the same rows, each with a dumbbell on a shared score axis: a ring at the General Pop
            users' mean, a dot at the Alignment users' mean, and a grey bar the length of the usual
            markdown starting at the ring. A dot past the end of the bar was marked down more than
            usual; a dot inside the bar, less. Written to OUT with a _dumbbell suffix by default.

Usage: python scripts/plot/plot_proposals_alignment_top_proposals.py [--layout table|dumbbell] [--n 5]
           [--out OUT.html] [--screenshot]
"""

from __future__ import annotations

import argparse
import csv
import html
import math
import os
import sys

SE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, SE)
from scripts.plot.plot_proposals_system_prompts import PLAIN_CSS, screenshot  # noqa: E402

CSV = os.path.join(SE, "logs", "proposals", "per_proposal_tests.csv")

CSS = PLAIN_CSS + """
  main { width: 780px; }  /* the width of the HTML plots and the prompt diagrams */
  th.v, td.v { text-align: right; white-space: nowrap; font-variant-numeric: tabular-nums; }
  tr.section th { padding-top: 12px; }
  tbody:first-of-type tr.section th { padding-top: 7px; }
  tbody + tbody tr.section th { border-top: 1px solid #000; }
  tbody tr:last-child td { border-bottom: 0; }
  /* the topic tag: a small outlined label after the title, kept on one line. It is separated from
     the title by an ordinary space (no margin), so a tag that wraps starts flush with the title. */
  .tag { display: inline-block; margin-left: 0; padding: 0 6px; border: 1px solid #8a8a8a; border-radius: 9px;
         font-size: 11.5px; line-height: 16px; white-space: nowrap; vertical-align: 1px; }
"""

# Dumbbell layout. Group colours follow the other proposal figures: General Pop green (the box
# plot's), Alignment blue. The two also differ in shape (ring vs filled dot).
GENPOP, ALIGN = "#4E9147", "#2a78d6"
COL_TITLE, COL_PLOT, COL_VAL = 318, 314, 100  # px; sums to the 732px content width of the HTML plots
PAD = 16  # px of plot column left of the lowest tick and right of the highest

DUMBBELL_CSS = PLAIN_CSS + f"""
  main {{ width: 780px; }}
  table {{ table-layout: fixed; }}
  col.t {{ width: {COL_TITLE}px; }} col.p {{ width: {COL_PLOT}px; }} col.v {{ width: {COL_VAL}px; }}
  th.v, td.v {{ text-align: right; white-space: nowrap; font-variant-numeric: tabular-nums; }}
  td.v {{ font-weight: 600; vertical-align: middle; }}
  td.t {{ padding-right: 18px; }}
  .tag {{ display: inline-block; padding: 0 6px; border: 1px solid #8a8a8a; border-radius: 9px; font-size: 11.5px;
         line-height: 16px; white-space: nowrap; vertical-align: 1px; }}
  tr.section th {{ padding-top: 12px; }}
  tbody:first-of-type tr.section th {{ padding-top: 7px; }}
  tbody + tbody tr.section th {{ border-top: 1px solid #000; }}
  tbody tr:last-child td {{ border-bottom: 0; }}
  /* the plot column: no padding, so the gridlines (a background) run unbroken down the rows */
  th.p, td.p {{ padding: 0; position: relative; }}
  thead th {{ vertical-align: top; }}
  th.p {{ padding: 7px 0 24px {PAD}px; }}
  th.p b {{ position: absolute; bottom: 5px; transform: translateX(-50%); font-weight: 400; font-size: 12.5px;
           color: #52514e; font-variant-numeric: tabular-nums; }}
  td.p i {{ position: absolute; top: 50%; display: block; }}
  td.p .usual {{ height: 10px; margin-top: -5px; background: #e4e3dd; border-radius: 4px 0 0 4px; }}
  td.p .link {{ height: 2px; margin-top: -1px; background: #52514e; }}
  td.p .gp {{ width: 16px; height: 16px; margin: -8px 0 0 -8px; border-radius: 50%; background: #fff;
             border: 2px solid {GENPOP}; }}
  td.p .al {{ width: 10px; height: 10px; margin: -5px 0 0 -5px; border-radius: 50%; background: {ALIGN}; }}
  tbody tr:not(.section):hover td {{ background-color: #f7f6f2; }}
  .legend {{ display: flex; gap: 22px; align-items: center; margin: 0 0 10px; font-size: 12.5px; color: #52514e; }}
  .legend span {{ display: inline-flex; align-items: center; gap: 7px; }}
  .legend i {{ display: inline-block; flex: none; }}
  .legend .gp {{ width: 16px; height: 16px; border-radius: 50%; border: 2px solid {GENPOP}; }}
  .legend .al {{ width: 10px; height: 10px; border-radius: 50%; background: {ALIGN}; }}
  .legend .usual {{ width: 30px; height: 10px; background: #e4e3dd; border-radius: 4px 0 0 4px; }}
  #tip {{ position: fixed; display: none; background: #fff; border: 1px solid #d7d6d1; border-radius: 6px;
         padding: 7px 9px; font-size: 12.5px; box-shadow: 0 2px 8px rgba(0,0,0,.14); pointer-events: none;
         max-width: 300px; }}
"""

TIP_JS = """const tip=document.getElementById("tip");
document.querySelectorAll("tr[data-tip]").forEach(tr=>{
 tr.addEventListener("mousemove",e=>{tip.style.display="block";tip.innerHTML=tr.dataset.tip;
  tip.style.left=Math.min(e.clientX+14,innerWidth-320)+"px";tip.style.top=(e.clientY+12)+"px"});
 tr.addEventListener("mouseleave",()=>tip.style.display="none")});"""


def dumbbell_page(sections: list[tuple[str, list[dict]]], usual: float, n_all: int) -> str:
    esc = html.escape
    shown = [r for _, items in sections for r in items]
    # shared score axis: ends on half points, wide enough for every ring, dot and usual-markdown bar
    lo = math.floor(2 * (min(min(r["align"], r["genpop"] + usual) for r in shown) - 0.05)) / 2
    hi = math.ceil(2 * (max(max(r["align"], r["genpop"]) for r in shown) + 0.05)) / 2
    step = (COL_PLOT - 2 * PAD) / (hi - lo)

    def x(v: float) -> float:
        return round(PAD + (v - lo) * step, 1)

    ticks = list(range(math.ceil(lo), math.floor(hi) + 1))
    grid = ("background-image:" + ",".join("linear-gradient(#e1e0d9,#e1e0d9)" for _ in ticks)
            + ";background-size:1px 100%;background-repeat:no-repeat;background-position:"
            + ",".join(f"{x(t)}px 0" for t in ticks))
    tick_labels = "".join(f'<b style="left:{x(t)}px">{t}</b>' for t in ticks)

    bodies = []
    for heading, items in sections:
        trs = []
        for r in items:
            g, a, exp = r["genpop"], r["align"], r["genpop"] + usual
            tip = (f"<b>{esc(r['title'])}</b><br>{esc(r['area'])}<br>General Pop mean {g:.2f} · Alignment mean {a:.2f}"
                   f"<br>Shift {signed(r['shift'])} · vs usual {signed(r['rel'])}")
            label = (f"General Pop mean {g:.2f}, Alignment mean {a:.2f}, shift {signed(r['shift'])}, "
                     f"{signed(r['rel'])} against the usual {signed(usual)}")
            trs.append(f"""      <tr data-tip="{esc(tip, quote=True)}">
        <td class="t">{esc(r['title'])} <span class="tag">{esc(r['area'])}</span></td>
        <td class="p" style="{grid}" aria-label="{esc(label, quote=True)}">
          <i class="usual" style="left:{x(exp)}px;width:{round(x(g) - x(exp), 1)}px"></i>
          <i class="link" style="left:{x(min(a, g))}px;width:{round(abs(x(g) - x(a)), 1)}px"></i>
          <i class="gp" style="left:{x(g)}px"></i>
          <i class="al" style="left:{x(a)}px"></i>
        </td>
        <td class="v">{signed(r['rel'])}</td>
      </tr>""")
        bodies.append(f"""    <tbody>
      <tr class="section"><th colspan="3">{esc(heading)}</th></tr>
{chr(10).join(trs)}
    </tbody>""")
    note = (f"Each row runs from the General Pop users’ mean score on the proposal (ring) to the Alignment users’ "
            f"mean (dot). The grey bar is the usual markdown: the average Alignment-minus-General-Pop shift over all "
            f"{n_all} proposals ({signed(usual)}). A dot past the end of the bar was marked down more than usual, a "
            "dot inside the bar less. Shift vs usual is the gap from the end of the bar to the dot. The tag is the "
            "proposal’s primary research area.")
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Proposals Alignment users marked down most and least, with topic</title>
<style>{DUMBBELL_CSS}</style>
</head>
<body>
<main>
  <div class="legend">
    <span><i class="gp"></i>General Pop users’ mean</span>
    <span><i class="al"></i>Alignment users’ mean</span>
    <span><i class="usual"></i>Usual markdown ({signed(usual)})</span>
  </div>
  <table>
    <colgroup><col class="t"><col class="p"><col class="v"></colgroup>
    <thead><tr><th>Proposal</th><th class="p">Mean score{tick_labels}</th><th class="v">Shift vs usual</th></tr></thead>
{chr(10).join(bodies)}
  </table>
  <p class="note">{esc(note)}</p>
  <div id="tip"></div>
</main>
<script>{TIP_JS}</script>
</body>
</html>
"""


def signed(v: float) -> str:
    return ("−" if v < 0 else "+") + f"{abs(v):.2f}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=5, help="proposals listed on each side")
    ap.add_argument("--layout", choices=["table", "dumbbell"], default="table")
    ap.add_argument("--out", help="default: figs/proposals_opus55_alignment_top_proposals[_dumbbell].html")
    ap.add_argument("--screenshot", action="store_true", help="also render OUT.png (needs playwright)")
    args = ap.parse_args()
    if not args.out:
        suffix = "" if args.layout == "table" else "_" + args.layout
        args.out = os.path.join(SE, "figs", f"proposals_opus55_alignment_top_proposals{suffix}.html")
    if not os.path.exists(CSV):
        raise SystemExit(f"missing {os.path.relpath(CSV, SE)}; run scripts/analyze/analyze_proposals_per_proposal_tests.py first")
    with open(CSV, newline="") as f:
        rows = [dict(title=r["title"], area=r["primary_area"], shift=float(r["raw_shift"]),
                     genpop=float(r["genpop_mean"]), align=float(r["alignment_mean"])) for r in csv.DictReader(f)]
    usual = sum(r["shift"] for r in rows) / len(rows)
    for r in rows:
        r["rel"] = r["shift"] - usual
    rows.sort(key=lambda r: (r["rel"], r["title"]))  # title breaks ties, so the order does not depend on the CSV's
    sections = [(f"Marked down more than usual (top {args.n})", rows[: args.n]),
                (f"Marked down less than usual (top {args.n})", rows[::-1][: args.n])]

    esc = html.escape
    bodies = []
    for heading, items in sections:
        trs = "\n".join(
            f"""      <tr>
        <td>{esc(r['title'])} <span class="tag">{esc(r['area'])}</span></td>
        <td class="v">{signed(r['rel'])}</td>
      </tr>""" for r in items)
        bodies.append(f"""    <tbody>
      <tr class="section"><th colspan="2">{esc(heading)}</th></tr>
{trs}
    </tbody>""")
    note = (f"Shift = Alignment users’ mean score minus General Pop users’ mean score on the proposal. The value shown "
            f"is that shift minus the average shift over all {len(rows)} proposals ({signed(usual)}). "
            "The tag is the proposal’s primary research area.")
    page = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Proposals Alignment users marked down most and least, with topic</title>
<style>{CSS}</style>
</head>
<body>
<main>
  <table>
    <thead><tr><th>Proposal</th><th class="v">Shift vs usual</th></tr></thead>
{chr(10).join(bodies)}
  </table>
  <p class="note">{esc(note)}</p>
</main>
</body>
</html>
"""
    if args.layout == "dumbbell":
        page = dumbbell_page(sections, usual, len(rows))
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(page)
    print(f"wrote {os.path.relpath(args.out, SE)}  (average shift {usual:+.3f})")
    for heading, items in sections:
        print(heading)
        for r in items:
            print(f"  {r['rel']:+.2f}  [{r['area']}]  {r['title']}")
    if args.screenshot:
        screenshot(args.out)


if __name__ == "__main__":
    main()
