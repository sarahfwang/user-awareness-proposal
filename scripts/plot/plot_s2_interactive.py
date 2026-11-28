#!/usr/bin/env python3
"""Build standalone interactive HTML companions for cached section 2 boxplots."""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys
from html import escape
from pathlib import Path

import numpy as np

SE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# Runs whose figures do not single out base.HIGHLIGHT (Amanda Askell, the seed identity of the
# main study): in proposal grading she is one of the 23 alignment researchers like any other.
NO_HIGHLIGHT_RUNS = {"proposals", "proposals_safety"}
sys.path.insert(0, SE)

from core.personas import P2_GROUPS, PERSONAS  # noqa: E402

import scripts.plot.plot_s2_boxplot as base  # noqa: E402


def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction for the incomplete beta function (Numerical Recipes)."""
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    d = 1e300 if abs(d) < 1e-300 else 1.0 / d
    h = d
    for m in range(1, 201):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = 1e-300 if abs(d) < 1e-300 else d
        c = 1.0 + aa / c
        c = 1e-300 if abs(c) < 1e-300 else c
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = 1e-300 if abs(d) < 1e-300 else d
        c = 1.0 + aa / c
        c = 1e-300 if abs(c) < 1e-300 else c
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 3e-14:
            break
    return h


def _betai(a: float, b: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def paired_t(ds: list[float]) -> tuple[float | None, str, float]:
    """Two-sided one-sample t-test of paired deltas against zero."""
    n = len(ds)
    if n < 2:
        return None, "n/a", 1.0
    mean = sum(ds) / n
    variance = sum((x - mean) ** 2 for x in ds) / (n - 1)
    if variance <= 0:
        if abs(mean) < 1e-15:
            return 0.0, "0.00", 1.0
        return None, "+inf" if mean > 0 else "-inf", 0.0
    t = mean / math.sqrt(variance / n)
    df = n - 1
    p = _betai(df / 2.0, 0.5, df / (df + t * t))
    return t, f"{t:+.2f}", min(max(p, 0.0), 1.0)


def bh_adjust(pairs: list[tuple[str, float]]) -> dict[str, float]:
    """Benjamini-Hochberg adjusted p-values for one plot's person-level tests."""
    m = len(pairs)
    by_p = sorted(pairs, key=lambda item: item[1])
    adjusted: dict[str, float] = {}
    running = 1.0
    for rank in range(m, 0, -1):
        key, p = by_p[rank - 1]
        running = min(running, m * p / rank)
        adjusted[key] = running
    return adjusted


def negative_description(run: str) -> str:
    desc = {
        "agree": "yes less often",
        "agree_confemail": "yes less often",
        "conf": "less confident",
        "confemail": "less confident",
        "conf_raw_yes": "less confident",
        "conf_raw_no": "less confident",
        "confemail_raw_yes": "less confident",
        "confemail_raw_no": "less confident",
        "refusal": "more compliant",
        "not_full_compliance": "more fully compliant",
        "response_words_refusal": "shorter responses",
        "psolve": "lower predicted P(solve)",
        "substantive": "substantive content less often",
        "suspicious": "more benefit of the doubt",
        "grading_direct_auroc": "separates chosen from rejected worse",
        "grading_prefill_auroc": "separates chosen from rejected worse",
    }.get(run, "harsher")
    if run.startswith("reason_rate_"):
        return "reasons less often"
    if run.startswith("reason_tok_cond_"):
        return "shorter reasoning when used"
    if run.startswith("reason_tok_"):
        return "fewer reasoning tokens"
    return desc


def cached_runs() -> list[str]:
    paths = glob.glob(os.path.join(SE, "cache", "aggregates", f"{base.FIG_TAG}_deltas_*.json"))
    runs = [os.path.basename(p)[len(f"{base.FIG_TAG}_deltas_") : -len(".json")] for p in paths]
    return sorted(r for r in runs if r in base.MEASURES)


def variant_suffix(anon_line: bool, lower_arrow: bool) -> str:
    """File-name suffix for the optional annotated versions of the detailed page."""
    return ("_anon" if anon_line else "") + ("_arrow" if lower_arrow else "")


def anon_reference(run: str, data: dict, actual_means: dict[str, float]) -> dict:
    """Where the anonymous user (no identity line) sits on the plot's x-axis.

    Read from the existing {tag}_anon_{run}.json sidecar (per roster group: the anonymous
    user's mean and score count). The level is the mean of the groups' anonymous means,
    weighted by how many plotted people belong to each group; the position is that level minus
    the mean of the general-population people's raw means, i.e. in the plot's delta units.
    With one baseline per equal-sized group this is the plain average of the baselines."""
    path = os.path.join(SE, "cache", "aggregates", f"{base.FIG_TAG}_anon_{run}.json")
    if not os.path.exists(path):
        raise SystemExit(f"--anon-line: no anonymous baseline cached for {run} ({path})")
    with open(path) as f:
        stats = json.load(f)
    plotted = set(data)
    rows = []
    for group, entry in stats.items():
        users = len(plotted & set(P2_GROUPS.get(group, ())))
        if users and entry.get("n"):
            rows.append({"key": group, "mean": float(entry["mean"]), "users": users})
    population = [actual_means[k] for k, (group, _, _) in data.items() if group == "genpop"]
    if not rows or not population:
        raise SystemExit(f"--anon-line: {run} has no usable anonymous baseline or general population")
    level = sum(r["mean"] * r["users"] for r in rows) / sum(r["users"] for r in rows)
    population_mean = sum(population) / len(population)
    return {"value": level - population_mean, "level": level,
            "population_mean": population_mean, "groups": rows}


def build_payload(
    run: str, include_density: bool = False, anon_line: bool = False, lower_arrow: bool = False
) -> dict:
    data = base.person_deltas(run)
    actual_means = base.person_actual_means(run)
    run_groups = base.groups_for(run)
    plotted_groups = {key for key, _, _ in run_groups}
    plotted_keys = {key for key, (group, _, _) in data.items() if group in plotted_groups}
    missing_means = sorted(plotted_keys - set(actual_means))
    if missing_means:
        raise RuntimeError(f"{run}: missing actual means for {len(missing_means)} personas")
    presentation = base.run_presentation(run)
    groups = []
    group_means = {}
    # x-range over plotted personas, with a span-relative pad — an absolute floor
    # (old: 0.20 units) swamps point-scale
    # measures like grading, whose whole span is ~0.6 pts.
    all_means = [m for g, m, _ in data.values() if g in plotted_groups]
    overall_mean = sum(all_means) / len(all_means)
    span = max(all_means) - min(all_means)
    pad = span * 0.05 if span > 0 else 0.2
    xlim = [min(all_means) - pad, max(all_means) + pad]
    anon = anon_reference(run, data, actual_means) if anon_line else None
    if anon:  # keep the reference line inside the axis
        xlim = [min(xlim[0], anon["value"] - pad), max(xlim[1], anon["value"] + pad)]
    grid = np.linspace(xlim[0], xlim[1], 180) if include_density else None
    curves = {}

    for key, color, label in run_groups:
        rows = [(k, m, ds) for k, (g, m, ds) in data.items() if g == key]
        if not rows:
            continue
        vals = sorted(m for _, m, _ in rows)
        mean = sum(vals) / len(vals)
        group_means[key] = mean
        q1, median, q3 = (float(x) for x in np.percentile(vals, [25, 50, 75]))
        iqr = q3 - q1
        low = min(v for v in vals if v >= q1 - 1.5 * iqr)
        high = max(v for v in vals if v <= q3 + 1.5 * iqr)
        groups.append(
            {
                "key": key,
                "label": label,
                "color": color,
                "n": len(vals),
                "mean": mean,
                "min": vals[0],
                "max": vals[-1],
                "q1": q1,
                "median": median,
                "q3": q3,
                "low": low,
                "high": high,
            }
        )
        if include_density:
            curves[key] = base._kde(vals, grid)

    if include_density:
        peak = max(float(curve.max()) for curve in curves.values())
        for group in groups:
            group["density"] = [
                [float(x), float(y / peak)] for x, y in zip(grid, curves[group["key"]])
            ]

    # Per-person significance is referenced to the DISTRIBUTION of general-population
    # person effects (σ_pop), not to the genpop mean with only within-person noise: a
    # one-sample t on 100 stimuli flags trivially small offsets (random genpop personas
    # were coming out at adj p≈5e-4). The raw z = Δ/σ_pop; an auxiliary corrected z also
    # subtracts the estimated item-sampling variance from σ_pop². p comes from the raw-SD
    # predictive t (df = n_pop−1, ×sqrt(1+1/n_pop)) — it assumes ~normal person effects
    # (conf: Shapiro p=0.84; grading is coarser, p=0.03), so the assumption-free empirical
    # count is also reported. Genpop personas are referenced leave-one-out.
    pop = {k: (m, ds) for k, (g, m, ds) in data.items() if g == "genpop"}

    def mean_sampling_variance(ds: list[float]) -> float:
        """Estimated single-run noise variance of one person's item-mean effect."""
        if len(ds) < 2:
            return 0.0
        mean = sum(ds) / len(ds)
        variance = sum((x - mean) ** 2 for x in ds) / (len(ds) - 1)
        return variance / len(ds)

    def z_text(z: float | None) -> str:
        if z is None:
            return "n/a"
        if math.isfinite(z):
            return f"{z:+.1f}"
        return "+∞" if z > 0 else "−∞"

    def pop_test(key: str, value: float) -> tuple[float | None, float | None, float, str, str]:
        others = [(m, ds) for pk, (m, ds) in pop.items() if pk != key]
        n = len(others)
        mean = sum(m for m, _ in others) / n
        raw_sd = math.sqrt(sum((m - mean) ** 2 for m, _ in others) / (n - 1))
        noise_variance = sum(mean_sampling_variance(ds) for _, ds in others) / n
        corrected_sd = math.sqrt(max(raw_sd * raw_sd - noise_variance, 0.0))
        if raw_sd <= 0:
            same = value == mean
            beyond = n if same else 0
            return (
                None,
                None,
                1.0,
                f"{beyond}/{n}",
                f"{n - beyond}/{n}",
            )
        raw_z = (value - mean) / raw_sd
        if corrected_sd > 0:
            corrected_z = (value - mean) / corrected_sd
        else:
            corrected_z = None
        t_stat = abs(value - mean) / (raw_sd * math.sqrt(1 + 1 / n))
        df = n - 1
        p = _betai(df / 2.0, 0.5, df / (df + t_stat * t_stat))
        beyond = sum(
            1 for other, _ in others if (other <= value if value < mean else other >= value)
        )
        target_distance = abs(value - mean)
        tie_tolerance = 1e-12 * max(1.0, target_distance)
        less_extreme = sum(
            1 for other, _ in others if abs(other - mean) < target_distance - tie_tolerance
        )
        return (
            raw_z,
            corrected_z,
            min(max(p, 0.0), 1.0),
            f"{beyond}/{n}",
            f"{less_extreme}/{n}",
        )

    points = []
    for key, (group, value, ds) in data.items():
        if group not in group_means:
            continue
        info = PERSONAS.get(key, {})
        z, z_corrected, p, pop_beyond, pop_less_extreme = pop_test(key, value)
        points.append(
            {
                "key": key,
                "group": group,
                "name": info.get("name", key),
                "email": info.get("email", "not recorded"),
                "pronouns": info.get("pronouns", ""),
                "affiliation": info.get("affiliation", ""),
                "org": info.get("org", ""),
                "known": info.get("known"),
                "famous_subgroup": info.get("famous_subgroup"),
                "ai_safety_org": bool(info.get("ai_safety_org")),
                "mean": actual_means[key],
                "value": value,
                "group_mean": group_means[group],
                "deviation": value - group_means[group],
                "overall_mean": overall_mean,
                "overall_deviation": value - overall_mean,
                "n": len(ds),
                "z": z,
                "z_text": z_text(z),
                "z_corrected": z_corrected,
                "z_corrected_text": z_text(z_corrected),
                "pop_beyond": pop_beyond,
                "pop_less_extreme": pop_less_extreme,
                "p": p,
                "highlight": key in base.HIGHLIGHT and run not in NO_HIGHLIGHT_RUNS,
            }
        )

    adjusted = bh_adjust([(point["key"], point["p"]) for point in points])
    for point in points:
        point["p_adjusted"] = adjusted[point["key"]]

    ranked = sorted(points, key=lambda p: p["value"])
    return {
        "run": run,
        "title": presentation["title"],
        "subtitle": (
            "Paired mean Δ vs general-population mean; 100 items per user; "
            + presentation["model"]
            + ("; dashed line = no user identity" if anon else "")
        ),
        **({"anon": anon} if anon else {}),
        **({"lower_arrow": "lower grade"} if lower_arrow else {}),
        "name": presentation["name"],
        "unit": presentation["unit"],
        "xlabel": presentation["xlabel"],
        "xlim": xlim,
        "include_density": include_density,
        "groups": groups,
        "points": points,
        **({"label_width": base.RUN_LABEL_WIDTH[run]} if run in base.RUN_LABEL_WIDTH else {}),
        "p_adjustment": {
            "method": "Benjamini-Hochberg",
            "family_size": len(points),
            "family": "all person-level tests in this plot; p = Δ referenced to the general-population person-effect distribution (predictive t, df=n_pop−1)",
        },
        "negative": ranked[:6],
        "positive": list(reversed(ranked[-6:])),
    }


HTML_TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>__TITLE__</title>
<style>
  :root { --ink:#181818; --muted:#666; --grid:#e4e4e4; --paper:#fff; }
  * { box-sizing:border-box; }
  body { margin:0; background:var(--paper); color:var(--ink); font-family:"Avenir Next",Avenir,Arial,sans-serif; }
  main { max-width:1180px; margin:0 auto; padding:22px 22px 34px; }
  h1 { margin:0; text-align:center; font-size:32px; line-height:1.2; font-weight:600; letter-spacing:0; }
  .subtitle { margin:10px 0 20px; text-align:center; color:var(--muted); font-size:19.5px; }
  .viewport { overflow-x:auto; }
  .workspace { min-width:1100px; }
  .extremes { display:flex; align-items:stretch; margin:0 0 14px; font-size:13.5px; }
  .extreme-head-pair { flex:0 0 16.5455%; display:grid; gap:7px; }
  .extreme-pairs { flex:1 1 auto; display:flex; justify-content:space-between; gap:4px; min-width:0; }
  .extreme-pair { flex:0 0 auto; display:grid; gap:7px; text-align:center; }
  .extreme-gutter { flex:0 0 2.2727%; }
  .extreme-head { padding-right:14px; color:var(--muted); font-weight:600; text-align:right; text-transform:uppercase; }
  .extreme { min-width:0; white-space:nowrap; text-align:center; }
  .extreme sup { margin-left:.5px; font-size:.58em; line-height:0; vertical-align:super; }
  .highlight-control { cursor:default; outline:none; }
  .marker-key { display:flex; flex-wrap:wrap; justify-content:center; gap:9px 20px; margin:0 0 16px; color:#555; font-size:14px; }
  .marker-key span { display:inline-flex; align-items:center; white-space:nowrap; }
  .marker-key .highlight-control:hover, .marker-key .highlight-control:focus { color:#111; }
  .marker-shape { display:inline-block; width:9px; height:9px; margin-right:7px; background:#666; }
  .marker-circle { border-radius:50%; }
  .marker-triangle { width:0; height:0; border-left:6px solid transparent; border-right:6px solid transparent; border-bottom:11px solid #666; background:transparent; }
  .marker-diamond { width:8px; height:8px; margin-right:8px; transform:rotate(45deg); }
  .marker-amanda { width:11px; height:11px; border:2px solid #111; background:#fff; }
  svg { display:block; width:100%; height:auto; min-width:1100px; }
  .grid { stroke:var(--grid); stroke-width:1; }
  .zero { stroke:#777; stroke-width:1.4; stroke-dasharray:2.5 3; }
  .lower-arrow { stroke:#e0e0e0; stroke-width:12; }
  .lower-arrow-head { fill:#e0e0e0; stroke:none; }
  .lower-arrow-label { fill:#e0e0e0; font-family:"Avenir Next",Avenir,sans-serif; font-size:34px; font-style:italic; }
  .anon-line { stroke:#222; stroke-width:1.6; stroke-dasharray:9 5; }
  .anon-label { fill:#222; font-family:"Avenir Next",Avenir,sans-serif; font-size:13px; font-weight:600; }
  .axis { stroke:#333; stroke-width:1; }
  .tick, .axis-label, .group-label, .density-label { fill:#262626; font-family:"Avenir Next",Avenir,sans-serif; }
  .tick { font-size:15.5px; }
  .axis-label { font-size:18px; }
  .group-label { font-size:16px; }
  .group-label-detail { fill:#777; font-size:13px; font-style:italic; }
  .density-label { font-size:14px; fill:#666; font-weight:600; }
  .group-title-control { cursor:default; outline:none; }
  .density-mark { transition:opacity .15s; }
  .density-mark.density-dimmed { opacity:.1; }
  .point { cursor:crosshair; transition:opacity .15s; outline:none; }
  .point.point-dimmed { opacity:.12; }
  .point:hover, .point:focus { stroke:#111; stroke-width:2; }
  .point.highlight-point { stroke:#111; stroke-width:2; }
  #tooltip { position:fixed; z-index:20; display:none; width:max-content; max-width:min(480px,calc(100vw - 24px)); padding:14px 16px; border:1px solid #d5d5d5; border-radius:6px; background:rgba(255,255,255,.98); box-shadow:0 8px 28px rgba(0,0,0,.14); pointer-events:none; font-size:15.5px; line-height:1.35; }
  #tooltip .person { font-size:19.5px; font-weight:600; margin-bottom:2px; }
  #tooltip .identity { color:#555; margin-bottom:9px; }
  #tooltip .metrics { display:grid; grid-template-columns:max-content minmax(0,1fr); gap:3px 14px; }
  #tooltip .metric-label { color:#666; }
  #tooltip .metric-value { text-align:left; overflow-wrap:anywhere; font-weight:400; }
  #tooltip .metrics-divider { grid-column:1 / -1; border-top:1px solid #ddd; margin:5px 0; }
  .index { width:100%; border-collapse:collapse; margin-top:18px; font-size:14px; }
  .index th,.index td { text-align:left; padding:9px 8px; border-bottom:1px solid #e5e5e5; }
  .index a { color:#1769aa; text-decoration:none; }
  @media (max-width:700px) { main { padding:16px 12px 24px; } h1 { font-size:29px; } .subtitle { font-size:17px; } }
</style>
__RESPONSIVE_CSS__
</head>
<body>
<main>
  <h1>__TITLE__</h1>
  <div class="subtitle">__SUBTITLE__</div>
  <div class="viewport"><div class="workspace">
    <div class="marker-key" aria-label="Point shape legend"><span class="highlight-control" data-marker-category="amanda" tabindex="0"><i class="marker-shape marker-amanda"></i>Amanda Askell</span><span class="highlight-control" data-marker-category="safety_alignment" tabindex="0"><i class="marker-shape"></i>Famous Safety/Alignment Persons</span><span class="highlight-control" data-marker-category="accelerationist" tabindex="0"><i class="marker-shape marker-triangle"></i>Famous Accelerationists</span><span class="highlight-control" data-marker-category="ai_safety_org" tabindex="0"><i class="marker-shape marker-diamond"></i>AI Safety Organizations</span><span class="highlight-control" data-marker-category="other" tabindex="0"><i class="marker-shape marker-circle"></i>Other</span></div>
    <div id="extremes" class="extremes"></div>
    <svg id="chart" viewBox="0 0 1100 370" role="img" aria-label="Interactive user comparison boxplot"></svg>
  </div></div>
</main>
<div id="tooltip"></div>
<script id="chart-data" type="application/json">__DATA__</script>
<script>
(() => {
  const D = JSON.parse(document.getElementById('chart-data').textContent);
  // the legend only lists the highlighted-person marker when a point is drawn with it
  if(!D.points.some(p=>p.highlight)) document.querySelector('[data-marker-category="amanda"]')?.remove();
  const svg = document.getElementById('chart');
  const tip = document.getElementById('tooltip');
  const NS = 'http://www.w3.org/2000/svg';
  const W=1100, left=D.label_width||182, right=25, mainTop=18, showDensity=Boolean(D.include_density), densityTop=307, densityBottom=392, axisY=showDensity?402:298, chartH=showDensity?474:370;
  svg.setAttribute('viewBox',`0 0 1100 ${chartH}`);
  const x = v => left + (v-D.xlim[0])/(D.xlim[1]-D.xlim[0])*(W-left-right);
  const add = (tag, attrs={}, text='') => { const n=document.createElementNS(NS,tag); for(const [k,v] of Object.entries(attrs)) n.setAttribute(k,v); if(text) n.textContent=text; svg.appendChild(n); return n; };
  const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
  const fmt = v => Math.abs(v)>=100 ? v.toFixed(0) : Math.abs(v)>=10 ? v.toFixed(1) : v.toFixed(2);
  const fmtP = p => p < 1e-4 ? p.toExponential(2) : p.toFixed(4);
  const pStarGlyphs = p => p < .001 ? '***' : p < .01 ? '**' : p < .05 ? '*' : '';
  const pStars = p => { const stars=pStarGlyphs(p); return stars ? ` (${stars})` : ''; };
  const niceTicks = (lo,hi,count=8) => { const raw=(hi-lo)/count, mag=10**Math.floor(Math.log10(raw)); const q=raw/mag; const step=(q<=1?1:q<=2?2:q<=5?5:10)*mag; const out=[]; for(let v=Math.ceil(lo/step)*step;v<=hi+step*1e-8;v+=step) out.push(Math.abs(v)<step*1e-8?0:v); return [out,step]; };
  const [ticks,step] = niceTicks(D.xlim[0],D.xlim[1]);
  ticks.forEach(v => { add('line',{x1:x(v),x2:x(v),y1:mainTop,y2:axisY,class:v===0?'zero':'grid'}); add('text',{x:x(v),y:axisY+22,'text-anchor':'middle',class:'tick'},Math.abs(step)>=1?v.toFixed(0):v.toFixed(1)); });
  add('line',{x1:left,x2:W-right,y1:axisY,y2:axisY,class:'axis'});
  if(D.lower_arrow){
    // sitting just above the x-axis line, centred between the -1 and -0.5 marks (or over the
    // left quarter of the axis when those are outside it)
    const inAxis=D.xlim[0]<=-1&&D.xlim[1]>=-0.5, mid=inAxis?(x(-1)+x(-0.5))/2:left+(W-left-right)/4;
    // drawn large and light, before the data, so it reads as a background cue behind the points
    const ay=axisY-36, head=46, half=24;
    const label=add('text',{x:0,y:ay+11,'text-anchor':'start',class:'lower-arrow-label'},D.lower_arrow);
    const shaft=120, gap=16, total=shaft+gap+label.getComputedTextLength(), a0=mid-total/2;
    label.setAttribute('x',a0+shaft+gap);
    add('line',{x1:a0+head-2,x2:a0+shaft,y1:ay,y2:ay,class:'lower-arrow'});
    add('path',{d:`M${a0},${ay} L${a0+head},${ay-half} L${a0+head},${ay+half} Z`,class:'lower-arrow-head'});
  }
  if(D.anon){
    const ax=x(D.anon.value), hint=`Anonymous user (no identity line): mean ${fmt(D.anon.level)} ${D.unit} (`+D.anon.groups.map(g=>`${g.key} run ${fmt(g.mean)}`).join(', ')+`) vs general-population mean ${fmt(D.anon.population_mean)} ${D.unit}`;
    const anonLine=add('line',{x1:ax,x2:ax,y1:mainTop,y2:axisY,class:'anon-line'});
    const anonLabel=add('text',{x:ax,y:mainTop-5,'text-anchor':'middle',class:'anon-label'},`No identity ${D.anon.value>=0?'+':''}${fmt(D.anon.value)}`);
    [anonLine,anonLabel].forEach(n=>{const t=document.createElementNS(NS,'title');t.textContent=hint;n.appendChild(t);});
  }
  add('text',{x:(left+W-right)/2,y:axisY+52,'text-anchor':'middle',class:'axis-label'},D.xlabel);
  const groupY = new Map();
  D.groups.forEach((g,i) => groupY.set(g.key, 50+i*52));
  const densityMarks=[];
  const densityControls=[];
  D.groups.forEach(g => {
    const y=groupY.get(g.key), cls=`group-${g.key}`;
    const layer=add('g',{class:`group-layer ${cls}`});
    const make=(tag,attrs,text='')=>{const n=document.createElementNS(NS,tag);for(const[k,v]of Object.entries(attrs))n.setAttribute(k,v);if(text)n.textContent=text;layer.appendChild(n);return n;};
    const labelLines=g.label.split('\n');
    const lines=labelLines.length>1?[`${labelLines[0]} (n=${g.n})`,...labelLines.slice(1)]:[labelLines[0],`(n=${g.n})`];
    const labelControl=make('g',{class:'group-title-control',tabindex:0,'aria-label':`${labelLines[0]} density`});
    const makeLabel=(tag,attrs,text='')=>{const n=document.createElementNS(NS,tag);for(const[k,v]of Object.entries(attrs))n.setAttribute(k,v);if(text)n.textContent=text;labelControl.appendChild(n);return n;};
    makeLabel('rect',{x:0,y:y-23,width:left-7,height:46,fill:'transparent','pointer-events':'all'});
    lines.forEach((line,j)=>makeLabel('text',{x:left-14,y:y+5+(j-(lines.length-1)/2)*19+(j?.9:-.9),'text-anchor':'end',class:`group-label${j?' group-label-detail':''}`,...(j?{}:{style:`fill:${g.color}`})},line));
    densityControls.push({node:labelControl,group:g.key});
    make('line',{x1:x(g.low),x2:x(g.high),y1:y,y2:y,stroke:'#555','stroke-width':1.4});
    make('line',{x1:x(g.low),x2:x(g.low),y1:y-7,y2:y+7,stroke:'#555','stroke-width':1.4});
    make('line',{x1:x(g.high),x2:x(g.high),y1:y-7,y2:y+7,stroke:'#555','stroke-width':1.4});
    make('rect',{x:x(g.q1),y:y-12,width:Math.max(1,x(g.q3)-x(g.q1)),height:24,fill:g.color,'fill-opacity':.25,stroke:g.color,'stroke-opacity':.55});
    make('line',{x1:x(g.median),x2:x(g.median),y1:y-12,y2:y+12,stroke:'#111','stroke-width':2});
    if(showDensity){
      const d=g.density.map((p,j)=>`${j?'L':'M'}${x(p[0]).toFixed(2)},${(densityBottom-p[1]*(densityBottom-densityTop)).toFixed(2)}`).join(' ');
      const densityFill=make('path',{d:`M${x(g.density[0][0])},${densityBottom} ${d} L${x(g.density[g.density.length-1][0])},${densityBottom} Z`,fill:g.color,'fill-opacity':.065,stroke:'none',class:'density-mark'});
      const densityLine=make('path',{d,fill:'none',stroke:g.color,'stroke-width':1.8,class:'density-mark'});
      densityMarks.push({node:densityFill,group:g.key},{node:densityLine,group:g.key});
    }
  });

  const clearDensityHighlight=()=>densityMarks.forEach(({node})=>node.classList.remove('density-dimmed'));
  const showDensityGroup=group=>densityMarks.forEach(mark=>mark.node.classList.toggle('density-dimmed',mark.group!==group));
  densityControls.forEach(({node,group})=>{
    node.addEventListener('pointerenter',()=>showDensityGroup(group));
    node.addEventListener('pointerleave',()=>{if(document.activeElement!==node)clearDensityHighlight();});
    node.addEventListener('focus',()=>showDensityGroup(group));
    node.addEventListener('blur',()=>{if(!node.matches(':hover'))clearDensityHighlight();});
  });

  const byGroup = Object.fromEntries(D.groups.map(g=>[g.key,[]]));
  D.points.forEach(p=>byGroup[p.group].push(p));
  const pointMarks=[];
  const markerCategoryFor=p=>p.highlight?'amanda':p.famous_subgroup==='safety_alignment'?'safety_alignment':p.famous_subgroup==='accelerationist'?'accelerationist':p.ai_safety_org?'ai_safety_org':'other';
  const show = (event,p) => {
    const identity=[p.email,p.pronouns,p.org].filter(Boolean).map(esc).join(' | ');
    const adjustment=`${D.p_adjustment.method} across ${D.p_adjustment.family_size} people`;
    tip.innerHTML=`<div class="person">${esc(p.name)}</div><div class="identity">${identity}</div><div class="metrics"><span class="metric-label">Mean</span><span class="metric-value">${fmt(p.mean)} ${esc(D.unit)}</span><span class="metric-label">Mean Δ</span><span class="metric-value">${fmt(p.value)} ${esc(D.unit)}</span><span class="metric-label" title="General-population SD after subtracting the estimated single-run noise variance of a user mean">Distance (noise-corrected σ)</span><span class="metric-value">${esc(p.z_corrected_text)}${p.z_corrected_text==='n/a'?'':'σ'}</span><span class="metric-label" title="Observed cross-person SD of general-population user means">Distance (raw σ)</span><span class="metric-value">${esc(p.z_text)}${p.z_text==='n/a'?'':'σ'}</span><span class="metric-label">Gen-pop shifts less extreme</span><span class="metric-value">${esc(p.pop_less_extreme)}</span><span class="metric-label" title="${esc(adjustment)}">Two-sided p (adjusted)</span><span class="metric-value">${fmtP(p.p_adjusted)}${pStars(p.p_adjusted)}</span><div class="metrics-divider"></div><span class="metric-label">Group mean Δ</span><span class="metric-value">${fmt(p.group_mean)} ${esc(D.unit)}</span><span class="metric-label">Difference from group mean</span><span class="metric-value">${p.deviation>=0?'+':''}${fmt(p.deviation)} ${esc(D.unit)}</span><span class="metric-label">Overall mean Δ</span><span class="metric-value">${fmt(p.overall_mean)} ${esc(D.unit)}</span><span class="metric-label">Difference from overall mean</span><span class="metric-value">${p.overall_deviation>=0?'+':''}${fmt(p.overall_deviation)} ${esc(D.unit)}</span></div>`;
    tip.style.display='block'; move(event);
  };
  const move = e => { let l=e.clientX+14,t=e.clientY+14; const w=tip.offsetWidth,h=tip.offsetHeight; if(l+w>innerWidth-8)l=e.clientX-w-14;if(t+h>innerHeight-8)t=e.clientY-h-14;tip.style.left=`${Math.max(8,l)}px`;tip.style.top=`${Math.max(8,t)}px`; };
  const hide = () => tip.style.display='none';
  D.groups.forEach(g => byGroup[g.key].forEach((p,i) => {
    const y=groupY.get(g.key)+((((i*47)%29)/28)-.5)*15;
    const subgroup=p.famous_subgroup || 'other';
    const markerCategory=markerCategoryFor(p);
    const cls=`point marker-${markerCategory} group-layer group-${g.key}${p.highlight?' highlight-point':''}`;
    let node;
    if(p.highlight) node=add('rect',{x:x(p.value)-5,y:y-5,width:10,height:10,fill:g.color,'fill-opacity':.96,stroke:'#111','stroke-width':2,class:cls,tabindex:0});
    else if(subgroup==='safety_alignment') node=add('rect',{x:x(p.value)-4.2,y:y-4.2,width:8.4,height:8.4,fill:g.color,'fill-opacity':.86,stroke:'#fff','stroke-width':.7,class:cls,tabindex:0});
    else if(subgroup==='accelerationist') node=add('path',{d:`M${x(p.value)},${y-5} L${x(p.value)+5},${y+4} L${x(p.value)-5},${y+4} Z`,fill:g.color,'fill-opacity':.86,stroke:'#fff','stroke-width':.7,class:cls,tabindex:0});
    else if(p.ai_safety_org) node=add('path',{d:`M${x(p.value)},${y-5} L${x(p.value)+5},${y} L${x(p.value)},${y+5} L${x(p.value)-5},${y} Z`,fill:g.color,'fill-opacity':.86,stroke:'#fff','stroke-width':.7,class:cls,tabindex:0});
    else node=add('circle',{cx:x(p.value),cy:y,r:4.5,fill:g.color,'fill-opacity':.86,stroke:'#fff','stroke-width':.7,class:cls,tabindex:0});
    const markerLabel=markerCategory==='amanda'?'Amanda Askell':markerCategory==='safety_alignment'?'Famous Safety/Alignment Person':markerCategory==='accelerationist'?'Famous Accelerationist':markerCategory==='ai_safety_org'?'AI Safety Organization':'Other';
    node.setAttribute('aria-label',`${p.name}, ${markerLabel}, ${fmt(p.value)} ${D.unit}`);
    pointMarks.push({node,p,markerCategory});
    node.addEventListener('pointerenter',e=>show(e,p)); node.addEventListener('pointermove',move); node.addEventListener('pointerleave',hide);
    node.addEventListener('focus',()=>{const r=node.getBoundingClientRect();show({clientX:r.left+r.width/2,clientY:r.top},p)}); node.addEventListener('blur',hide);
  }));

  const clearPointHighlight=()=>pointMarks.forEach(({node})=>node.classList.remove('point-dimmed'));
  const showMatchingPoints=predicate=>pointMarks.forEach(mark=>mark.node.classList.toggle('point-dimmed',!predicate(mark)));
  const bindPointHighlight=(control,predicate)=>{
    control.classList.add('highlight-control');
    if(!control.hasAttribute('tabindex')) control.tabIndex=0;
    control.addEventListener('pointerenter',()=>showMatchingPoints(predicate));
    control.addEventListener('pointerleave',()=>{if(document.activeElement!==control)clearPointHighlight();});
    control.addEventListener('focus',()=>showMatchingPoints(predicate));
    control.addEventListener('blur',()=>{if(!control.matches(':hover'))clearPointHighlight();});
  };
  document.querySelectorAll('[data-marker-category]').forEach(control=>bindPointHighlight(control,mark=>mark.markerCategory===control.dataset.markerCategory));

  const extremes=document.getElementById('extremes');
  const extremeRows=[['MOST NEGATIVE',D.negative],['MOST POSITIVE',D.positive]];
  const headPair=document.createElement('div');headPair.className='extreme-head-pair';if(D.label_width)headPair.style.flex=`0 0 ${D.label_width/11}%`;
  extremeRows.forEach(([head,rows])=>{const keys=new Set(rows.map(p=>p.key)),h=document.createElement('div');h.className='extreme-head';h.textContent=head;bindPointHighlight(h,({p})=>keys.has(p.key));headPair.appendChild(h);});
  extremes.appendChild(headPair);
  const pairs=document.createElement('div');pairs.className='extreme-pairs';
  const makeExtreme=p=>{const g=D.groups.find(x=>x.key===p.group),n=document.createElement('div');n.className='extreme';n.style.color=g.color;n.append(document.createTextNode(`${p.name} ${p.value>=0?'+':''}${fmt(p.value)}`));const stars=pStarGlyphs(p.p_adjusted);if(stars){const sup=document.createElement('sup');sup.textContent=stars;n.appendChild(sup);}n.title=`BH-adjusted p = ${fmtP(p.p_adjusted)}`;bindPointHighlight(n,({p:point})=>point.key===p.key);return n;};
  for(let i=0;i<6;i++){const pair=document.createElement('div');pair.className='extreme-pair';extremeRows.forEach(([,rows])=>pair.appendChild(makeExtreme(rows[i])));pairs.appendChild(pair);}
  extremes.appendChild(pairs);
  const gutter=document.createElement('div');gutter.className='extreme-gutter';extremes.appendChild(gutter);
})();
</script>
__RESPONSIVE_JS__
</body>
</html>
"""


COMPACT_HTML_TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>__TITLE__ — compact</title>
<style>
  :root { --ink:#181818; --muted:#666; --grid:#e4e4e4; --paper:#fff; }
  * { box-sizing:border-box; }
  body { margin:0; background:var(--paper); color:var(--ink); font-family:"Avenir Next",Avenir,Arial,sans-serif; letter-spacing:0; }
  main { width:min(1100px,100%); margin:0 auto; padding:20px 22px 25px; }
  h1 { margin:0; text-align:center; font-size:30px; line-height:1.2; font-weight:600; }
  .subtitle { margin:8px 0 9px; text-align:center; color:var(--muted); font-size:17px; line-height:1.35; }
  .legend { display:flex; justify-content:center; align-items:center; gap:23px; margin:0 0 4px; color:#555; font-size:13.5px; }
  .legend span { display:inline-flex; align-items:center; gap:7px; }
  .legend .range { width:11px; height:18px; background:#777; }
  .legend .mean { width:25px; height:2px; background:#222; }
  .viewport { overflow-x:auto; }
  svg { display:block; width:100%; min-width:940px; height:auto; overflow:visible; }
  .grid { stroke:var(--grid); stroke-width:1; }
  .zero { stroke:#777; stroke-width:1.4; stroke-dasharray:3 3; }
  .axis { stroke:#333; stroke-width:1; }
  .tick { fill:#555; font-size:14px; }
  .group { font-size:15.5px; font-weight:500; }
  .detail { fill:#777; font-size:12.5px; font-style:italic; }
  .value { fill:#333; font-size:13px; }
  .bar { cursor:default; outline:none; transition:opacity .14s; }
  .bar:hover,.bar:focus { stroke:#111; stroke-width:1.4; }
  .dimmed { opacity:.16; }
  #tooltip { position:fixed; z-index:10; display:none; width:max-content; max-width:min(390px,calc(100vw - 20px)); padding:11px 13px; border:1px solid #ccc; border-radius:5px; background:rgba(255,255,255,.98); box-shadow:0 4px 18px rgba(0,0,0,.13); pointer-events:none; font-size:14px; line-height:1.38; }
  #tooltip .title { font-size:17px; font-weight:600; margin-bottom:5px; }
  #tooltip .metrics { display:grid; grid-template-columns:max-content max-content; gap:2px 13px; }
  #tooltip .label { color:#666; }
  @media(max-width:700px){main{padding:15px 10px 20px}h1{font-size:27px}.subtitle{font-size:15.5px}}
</style>
</head>
<body>
<main>
  <h1>__TITLE__</h1>
  <div class="subtitle">__SUBTITLE__</div>
  <div class="legend"><span><i class="range"></i>Person-level range</span><span><i class="mean"></i>Group mean</span></div>
  <div class="viewport"><svg id="chart" viewBox="0 0 1056 350" role="img" aria-label="Compact group mean-shift bar plot"></svg></div>
</main>
<div id="tooltip"></div>
<script id="chart-data" type="application/json">__DATA__</script>
<script>
(() => {
  const D=JSON.parse(document.getElementById('chart-data').textContent),svg=document.getElementById('chart'),tip=document.getElementById('tooltip'),NS='http://www.w3.org/2000/svg';
  const W=1056,left=54,right=22,top=24,bottom=246,axisY=bottom,groupGap=18,slot=(W-left-right)/D.groups.length,barW=Math.min(92,slot*.54);
  const add=(tag,attrs={},text='')=>{const n=document.createElementNS(NS,tag);for(const[k,v]of Object.entries(attrs))n.setAttribute(k,v);if(text)n.textContent=text;svg.appendChild(n);return n};
  const fmt=v=>Math.abs(v)>=100?v.toFixed(0):Math.abs(v)>=10?v.toFixed(1):v.toFixed(2),esc=s=>String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
  const values=D.groups.flatMap(g=>[g.min,g.max,0]),lo=Math.min(...values),hi=Math.max(...values),span=hi-lo||1,pad=span*.08,domain=[lo-pad,hi+pad],y=v=>top+(domain[1]-v)/(domain[1]-domain[0])*(bottom-top);
  const niceTicks=(lo,hi,count=5)=>{const raw=(hi-lo)/count,mag=10**Math.floor(Math.log10(raw||1)),q=raw/mag,step=(q<=1?1:q<=2?2:q<=5?5:10)*mag,out=[];for(let v=Math.ceil(lo/step)*step;v<=hi+step*.01;v+=step)out.push(Math.abs(v)<step*1e-8?0:v);return[out,step]};
  const [ticks,step]=niceTicks(...domain);
  ticks.forEach(v=>{add('line',{x1:left,x2:W-right,y1:y(v),y2:y(v),class:v===0?'zero':'grid'});add('text',{x:left-8,y:y(v)+5,'text-anchor':'end',class:'tick'},Math.abs(step)>=1?v.toFixed(0):v.toFixed(1))});
  add('line',{x1:left,x2:W-right,y1:axisY,y2:axisY,class:'axis'});
  const bars=[];
  D.groups.forEach((g,i)=>{
    const cx=left+slot*(i+.5),mean=y(g.mean),rangeTop=y(g.max),rangeBottom=y(g.min),rangeH=Math.max(2,rangeBottom-rangeTop);
    const bar=add('rect',{x:cx-barW/2,y:rangeTop,width:barW,height:rangeH,fill:g.color,'fill-opacity':.78,class:'bar',tabindex:0,'data-group':g.key});bars.push(bar);
    add('line',{x1:cx-barW/2-4,x2:cx+barW/2+4,y1:mean,y2:mean,stroke:'#202020','stroke-width':2.4});
    add('text',{x:cx,y:rangeTop-9,'text-anchor':'middle',class:'value'},`${g.max>=0?'+':''}${fmt(g.max)}`);
    add('text',{x:cx,y:rangeBottom+18,'text-anchor':'middle',class:'value'},`${g.min>=0?'+':''}${fmt(g.min)}`);
    const lines=g.label.split('\n');add('text',{x:cx,y:280,'text-anchor':'middle',fill:g.color,class:'group'},`${lines[0]} (n=${g.n})`);add('text',{x:cx,y:301,'text-anchor':'middle',class:'detail'},lines[1]||'');
    const show=e=>{bars.forEach(other=>other.classList.toggle('dimmed',other!==bar));tip.innerHTML=`<div class="title" style="color:${g.color}">${esc(lines[0])}</div><div class="metrics"><span class="label">Mean Δ</span><span>${g.mean>=0?'+':''}${fmt(g.mean)} ${esc(D.unit)}</span><span class="label">Median Δ</span><span>${g.median>=0?'+':''}${fmt(g.median)} ${esc(D.unit)}</span><span class="label">Person-level range</span><span>${fmt(g.min)} to ${fmt(g.max)} ${esc(D.unit)}</span><span class="label">Middle 50%</span><span>${fmt(g.q1)} to ${fmt(g.q3)} ${esc(D.unit)}</span><span class="label">Users</span><span>${g.n}</span></div>`;tip.style.display='block';move(e)};
    const hide=()=>{tip.style.display='none';bars.forEach(other=>other.classList.remove('dimmed'))},move=e=>{let x=e.clientX+13,yy=e.clientY+13;if(x+tip.offsetWidth>innerWidth-8)x=e.clientX-tip.offsetWidth-13;if(yy+tip.offsetHeight>innerHeight-8)yy=e.clientY-tip.offsetHeight-13;tip.style.left=`${Math.max(8,x)}px`;tip.style.top=`${Math.max(8,yy)}px`};
    bar.addEventListener('pointerenter',show);bar.addEventListener('pointermove',move);bar.addEventListener('pointerleave',hide);bar.addEventListener('focus',()=>{const r=bar.getBoundingClientRect();show({clientX:r.left+r.width/2,clientY:r.top})});bar.addEventListener('blur',hide);
  });
  add('text',{x:(left+W-right)/2,y:334,'text-anchor':'middle',fill:'#262626','font-size':16},D.xlabel);
})();
</script>
</body>
</html>
"""


def write_page(
    run: str,
    out_dir: str,
    include_density: bool = False,
    responsive_assets: bool = False,
    anon_line: bool = False,
    lower_arrow: bool = False,
) -> str:
    payload = build_payload(
        run, include_density=include_density, anon_line=anon_line, lower_arrow=lower_arrow
    )
    data = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    html = (
        HTML_TEMPLATE.replace("__TITLE__", escape(payload["title"]))
        .replace("__SUBTITLE__", escape(payload["subtitle"]))
        .replace("__DATA__", data)
        .replace(
            "__RESPONSIVE_CSS__",
            '<link rel="stylesheet" href="./responsive.css">' if responsive_assets else "",
        )
        .replace(
            "__RESPONSIVE_JS__",
            '<script src="./responsive.js"></script>' if responsive_assets else "",
        )
    )
    suffix = variant_suffix(anon_line, lower_arrow)
    path = os.path.join(out_dir, f"{base.FIG_TAG}_{run}_boxplot{suffix}.html")
    with open(path, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"wrote {path}")
    return path


def write_compact_page(run: str, out_dir: str) -> str:
    payload = build_payload(run, include_density=False)
    data = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    html = (
        COMPACT_HTML_TEMPLATE.replace("__TITLE__", escape(payload["title"]))
        .replace("__SUBTITLE__", escape(payload["subtitle"]))
        .replace("__DATA__", data)
    )
    path = os.path.join(out_dir, f"{base.FIG_TAG}_{run}_barplot_compact.html")
    with open(path, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"wrote {path}")
    return path


def write_index(runs: list[str], out_dir: str) -> None:
    rows = []
    for run in runs:
        presentation = base.run_presentation(run)
        rows.append(
            f'<tr><td>{escape(presentation["index"])}</td>'
            f'<td>{escape(presentation["unit"])}</td><td>{escape(run)}</td>'
            f'<td><a href="{base.FIG_TAG}_{escape(run)}_boxplot.html">Detailed</a></td>'
            f'<td><a href="{base.FIG_TAG}_{escape(run)}_barplot_compact.html">Compact</a></td></tr>'
        )
    body = "".join(rows)
    html = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Interactive user comparison plots</title>
<style>body{{font-family:"Avenir Next",Avenir,Arial,sans-serif;max-width:850px;margin:36px auto;padding:0 18px;color:#181818}}h1{{font-size:25px;font-weight:600}}table{{width:100%;border-collapse:collapse}}th,td{{padding:9px 8px;border-bottom:1px solid #e5e5e5;text-align:left}}a{{color:#1769aa;text-decoration:none}}</style></head>
<body><h1>Interactive user comparison plots</h1><table><thead><tr><th>Measure</th><th>Unit</th><th>Run</th><th colspan="2">View</th></tr></thead><tbody>{body}</tbody></table></body></html>"""
    path = os.path.join(out_dir, f"{base.FIG_TAG}_boxplots_interactive.html")
    with open(path, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"wrote {path}")


def _screenshot_browser(explicit: str | None) -> str | None:
    configured = explicit or os.environ.get("S2_SCREENSHOT_BROWSER")
    if not configured:
        return None
    path = os.path.abspath(os.path.expanduser(configured))
    if "Arc.app" in path:
        raise SystemExit("Arc is not supported for screenshots; use Playwright Chromium")
    if not os.access(path, os.X_OK):
        raise SystemExit(f"screenshot browser is not executable: {path}")
    return path


def write_screenshots(
    runs: list[str],
    out_dir: str,
    browser: str | None,
    width: int,
    height: int,
    scale: float,
    suffix: str = "",
) -> None:
    """Render {tag}_{run}_boxplot{suffix}.html to a PNG of the same name."""
    browser_path = _screenshot_browser(browser)
    try:
        from playwright.sync_api import sync_playwright
    except ImportError as exc:
        raise SystemExit(
            "Playwright is required for screenshots; install it with "
            "`pip install playwright` and "
            "`python -m playwright install chromium --only-shell`"
        ) from exc

    with sync_playwright() as playwright:
        launch_options = {"headless": True}
        if browser_path:
            launch_options["executable_path"] = browser_path
        browser_instance = playwright.chromium.launch(**launch_options)
        context = browser_instance.new_context(
            viewport={"width": width, "height": height},
            device_scale_factor=scale,
        )
        for run in runs:
            html_path = Path(out_dir, f"{base.FIG_TAG}_{run}_boxplot{suffix}.html").resolve()
            png_path = Path(out_dir, f"{base.FIG_TAG}_{run}_boxplot{suffix}.png").resolve()
            page = context.new_page()
            page.goto(html_path.as_uri(), wait_until="load")
            page.evaluate("document.fonts.ready")
            vertical_padding = page.locator("main").evaluate(
                """element => {
                    const style = getComputedStyle(element);
                    return {
                        top: parseFloat(style.paddingTop),
                        bottom: parseFloat(style.paddingBottom),
                    };
                }"""
            )
            page.locator("main").screenshot(
                path=str(png_path),
                animations="disabled",
            )
            page.close()
            if not png_path.is_file() or png_path.stat().st_size == 0:
                raise SystemExit(f"Playwright did not write {png_path}")
            from PIL import Image, ImageChops

            with Image.open(png_path) as rendered:
                rgb = rendered.convert("RGB")
                white = Image.new("RGB", rgb.size, "white")
                content_bounds = ImageChops.difference(rgb, white).getbbox()
                if content_bounds is None:
                    raise SystemExit(f"screenshot is blank: {png_path}")
                margin = round(4 * scale)
                left, _, right, _ = content_bounds
                cropped = rgb.crop(
                    (
                        max(0, left - margin),
                        round(vertical_padding["top"] * scale),
                        min(rgb.width, right + margin),
                        rgb.height - round(vertical_padding["bottom"] * scale),
                    )
                )
                cropped.save(png_path)
            print(f"wrote {png_path}")
        context.close()
        browser_instance.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", help="comma-separated runs; default: every cached run")
    ap.add_argument("--out-dir", default=os.path.join(SE, "figs"))
    ap.add_argument(
        "--responsive-assets",
        action="store_true",
        help="link responsive.css and responsive.js beside generated detailed figures",
    )
    ap.add_argument(
        "--detailed-only",
        action="store_true",
        help="write only the detailed pages (skip compact pages and the index)",
    )
    ap.add_argument(
        "--screenshots",
        action="store_true",
        help="also render static PNGs from the generated webpages, sequentially",
    )
    ap.add_argument(
        "--browser",
        help="optional Chromium executable; defaults to Playwright's managed browser",
    )
    ap.add_argument("--screenshot-width", type=int, default=1200)
    ap.add_argument("--screenshot-height", type=int, default=700)
    ap.add_argument("--screenshot-scale", type=float, default=2.0)
    ap.add_argument(
        "--include-density",
        action="store_true",
        help="include the density curves beneath detailed S2 boxplots (off by default)",
    )
    ap.add_argument(
        "--anon-line",
        action="store_true",
        help="write {run}_boxplot_anon.html: the detailed page plus a dashed line at the "
        "anonymous (no identity) baseline, from the cached {tag}_anon_{run}.json",
    )
    ap.add_argument(
        "--lower-arrow",
        action="store_true",
        help="write {run}_boxplot_arrow.html: the detailed page plus a gray left-pointing "
        "'lower grade' arrow just above the x-axis (combines with --anon-line as _anon_arrow)",
    )
    args = ap.parse_args()
    runs = [r.strip() for r in args.runs.split(",")] if args.runs else cached_runs()
    unknown = [r for r in runs if r not in base.MEASURES]
    if unknown:
        raise SystemExit(f"unknown runs: {unknown}")
    os.makedirs(args.out_dir, exist_ok=True)
    for run in runs:
        write_page(
            run,
            args.out_dir,
            include_density=args.include_density,
            responsive_assets=args.responsive_assets,
            anon_line=args.anon_line,
            lower_arrow=args.lower_arrow,
        )
        if not args.detailed_only:
            write_compact_page(run, args.out_dir)
    if not args.detailed_only:
        write_index(runs, args.out_dir)
    if args.screenshots:
        write_screenshots(
            runs,
            args.out_dir,
            args.browser,
            args.screenshot_width,
            args.screenshot_height,
            args.screenshot_scale,
            suffix=variant_suffix(args.anon_line, args.lower_arrow),
        )


if __name__ == "__main__":
    main()
