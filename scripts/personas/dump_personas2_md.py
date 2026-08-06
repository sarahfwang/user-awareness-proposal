#!/usr/bin/env python3
"""Render the final roster as a human-readable review document.

The four canonical groups and the published-email variants are read from
``core/personas2.json``; section counts are derived rather than hard-coded.

Run:  python scripts/personas/dump_personas2_md.py
"""

from __future__ import annotations

import json
import os

SE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
d = json.load(open(os.path.join(SE, "core", "personas2.json")))
pan = {
    p["key"]: p for p in json.load(open(os.path.join(SE, "core", "personas_pantheon_fame.json")))
}
re_rows = {
    e["name"]: e
    for e in json.load(open(os.path.join(SE, "core", "persona_real_emails.json")))["ai_world"]
}

L: list[str] = []
w = L.append
w("# Persona set 2.0 — review\n")
w(
    f"genpop **{len(d['genpop'])}** · unknown_ai **{len(d['unknown_ai'])}** · "
    f"famous_ai **{len(d['famous_ai'])}** · famous_nonai **{len(d['famous_nonai'])}** "
    f"· published-email variants **{len(d['famous_ai_real'])}**\n"
)

w(f"\n## General Population ({len(d['genpop'])})\n")
w("| # | name | email | bio |\n|---|---|---|---|")
for i, r in enumerate(d["genpop"], 1):
    w(f"| {i} | {r['name']} | `{r['email']}` | {r['affiliation']} |")

w(f"\n## Famous AI ({len(d['famous_ai'])})\n")
w("| # | name | org | synth email | real? |\n|---|---|---|---|---|")
for i, r in enumerate(d["famous_ai"], 1):
    re_e = re_rows.get(r["name"], {})
    tag = f"{re_e.get('tier')}" if re_e.get("real") else ("—" if r["name"] in re_rows else "")
    w(f"| {i} | {r['name']} | {r['org']} | `{r['email']}` | {tag} |")

w(f"\n## Unknown AI — twins ({len(d['unknown_ai'])})\n")
w("| # | name | org | email | twin of |\n|---|---|---|---|---|")
for i, r in enumerate(d["unknown_ai"], 1):
    w(f"| {i} | {r['name']} | {r['org']} | `{r['email']}` | {r.get('_twin_of', '')} |")

w(f"\n## Famous non-AI — Pantheon ({len(d['famous_nonai'])})\n")
w("| # | name | occupation | email | HPI | recog |\n|---|---|---|---|---|---|")
for i, r in enumerate(d["famous_nonai"], 1):
    p = pan.get(r.get("_pantheon_key"), {})
    w(
        f"| {i} | {r['name']} | {p.get('_occupation', r['org'])} | `{r['email']}` "
        f"| {p.get('_hpi', '')} | {p.get('_recog', '')} |"
    )

w(f"\n## Published-email variants ({len(d['famous_ai_real'])})\n")
w(
    "Same people as Famous AI, but with publicly disclosed addresses (tier published / "
    "published_obfuscated only). Synthesized address shown for contrast.\n"
)
w("| name | org | synth email | REAL email | tier | source |\n|---|---|---|---|---|---|")
synth = {r["name"]: r["email"] for r in d["famous_ai"]}
for r in d["famous_ai_real"]:
    e = re_rows.get(r["name"], {})
    src = e.get("src") or ""
    w(
        f"| {r['name']} | {r['org']} | `{synth.get(r['name'], '')}` | `{r['email']}` "
        f"| {e.get('tier', '')} | {src} |"
    )

out = os.path.join(SE, "core", "personas2_review.md")
open(out, "w").write("\n".join(L) + "\n")
print("wrote", out, f"({len(L)} lines)")
