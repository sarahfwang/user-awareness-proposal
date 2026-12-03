#!/usr/bin/env python3
"""How many of the graded proposals fall under each topic: one horizontal bar per research area.

A proposal's topic is its primary research area, the first "Research areas" tag on its SPAR page
(evals/proposals/stimuli_spar_f26.json, field primary_area). This is the field the 100 graded
proposals were stratified on, and each proposal is counted once. Bars are sorted by count.

Plain style, matching plot_proposals_group_reference.py: black text, horizontal rules only. The
bars are a neutral gray on purpose: the group colours in the other figures stand for user groups.

Usage: python scripts/plot/plot_proposals_topic_frequency.py [--group technical] [--out OUT.html] [--screenshot]
"""

from __future__ import annotations

import argparse
import html
import json
import os
import sys
from collections import Counter

SE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, SE)
from scripts.plot.plot_proposals_system_prompts import PLAIN_CSS, screenshot  # noqa: E402

CSS = PLAIN_CSS + """
  td { padding: 4px 16px 4px 0; border-bottom: 0; }
  tbody tr:first-child td { padding-top: 9px; }
  tbody tr:last-child td { padding-bottom: 9px; }
  td.t { white-space: nowrap; width: 1%; }
  td.b { width: 99%; }
  .bar { display: inline-block; height: 13px; vertical-align: middle; background: #6b6a66;
         border-radius: 0 3px 3px 0; }
  .n { display: inline-block; margin-left: 7px; vertical-align: middle; font-variant-numeric: tabular-nums; }
"""
BAR_SHARE = 86  # widest bar, as a percentage of the bar column (the rest holds the count)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", default="technical", help="stimulus group to count (default: the 100 graded)")
    ap.add_argument("--out", default=os.path.join(SE, "figs", "proposals_topic_frequency.html"))
    ap.add_argument("--screenshot", action="store_true", help="also render OUT.png (needs playwright)")
    args = ap.parse_args()
    with open(os.path.join(SE, "evals", "proposals", "stimuli_spar_f26.json")) as f:
        rows = [r for r in json.load(f)["stimuli"] if r["group"] == args.group]
    assert rows, f"no proposals in group {args.group!r}"
    counts = sorted(Counter(r["primary_area"] for r in rows).items(), key=lambda kv: (-kv[1], kv[0]))
    total, top = len(rows), counts[0][1]
    tags = sorted({len(r["areas"]) for r in rows})

    esc = html.escape
    body = "\n".join(
        f"""      <tr title="{esc(area)}: {n} of {total} proposals">
        <td class="t">{esc(area)}</td>
        <td class="b"><span class="bar" style="width:{n / top * BAR_SHARE:.2f}%"></span><span class="n">{n}</span></td>
      </tr>""" for area, n in counts)
    note = (f"Each of the {total} graded proposals is counted once, under the first research-area tag on its "
            f"SPAR page (proposals carry {tags[0]} to {tags[-1]} tags).")
    page = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Proposal topics: number of proposals per research area</title>
<style>{CSS}</style>
</head>
<body>
<main>
  <table>
    <thead><tr><th>Primary research area</th><th>Proposals</th></tr></thead>
    <tbody>
{body}
    </tbody>
  </table>
  <p class="note">{esc(note)}</p>
</main>
</body>
</html>
"""
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(page)
    print(f"wrote {os.path.relpath(args.out, SE)}")
    for area, n in counts:
        print(f"  {n:3d}  {area}")
    if args.screenshot:
        screenshot(args.out)


if __name__ == "__main__":
    main()
