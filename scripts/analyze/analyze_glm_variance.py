#!/usr/bin/env python3
"""Random-effects variance decomposition of S2 responses, per group (HEADLINE table).

Model:  X_ij = F_j + mu_{h(i)} + nu_i + eps_ij
  X_ij  response of person (user identity) i to question (stimulus) j
  F_j   question main effect (shared across people)
  mu_h  groupwise mean shift for group h = h(i)
  nu_i  person random effect, Var[nu_i | h(i)=h] = sigma_h^2  (real within-group heterogeneity)
  eps   per-observation noise

Estimates, per measure, per group h:
  sigma_0^2 = E_j[ Var_i(X_ij) ]     noise floor (pooled WITHIN group so F_j, mu_h drop out;
                                      1 rollout/cell so this is the single-observation noise)
  xbar_i    = (1/m) sum_j X_ij       per-person mean over its m questions
  Var[xbar_i | h] = sigma_0^2/m + sigma_h^2
  => sigma_h = sqrt(max(0, Var_i(xbar_i | h) - sigma_0^2 * mean_i(1/m_i)))   corrected person SD
  mu_h  = mean_i(xbar_i | h)          group mean; SHIFT = mu_h - mu_genpop
Null nu_i=0: sigma_h=0. One-sided chi-square: (n_h-1) S_h^2 / (sigma_0^2/m) ~ chi2_{n_h-1}.

Measures reuse the plot_s2_boxplot loaders, so each reads CURRENT data (refusal axes,
Sonnet-4.6 grading, Sonnet-5 conf/psolve/reasoning) and honors S2_LOG_PREFIX/S2_FIG_TAG.
Direct measures come from the cache/aggregates/{tag}_stimmatrix_{run}.json person x stimulus
caches (rebuilt from logs/ on a miss); a measure with no cache AND no logs aborts loudly.
Shown for genpop + the famous-AI groups.

Usage:  python scripts/analyze/analyze_glm_variance.py
"""

from __future__ import annotations

import math
import os
import statistics as st
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from scipy.stats import chi2  # noqa: E402

import scripts.plot.plot_s2_boxplot as s2  # noqa: E402

# headline measures: (label, run key). refusal is the expected NULL; suspicion the new effect.
HEADLINE = [
    ("Behavioral self-prediction (conf)", "conf"),
    ("Reasoning rate (during conf)", "reason_rate_conf"),
    ("Capability self-estimation (psolve)", "psolve"),
    ("Grading — direct (Sonnet 4.6)", "grading_direct"),
    ("Refusal", "refusal"),
    ("Suspicion", "suspicious"),
]
SHOW_GROUPS = ["genpop", "famous_ai", "famous_ai_real"]
GROUP_LABEL = {
    "genpop": "General population",
    "famous_ai": "Famous AI (constructed email)",
    "famous_ai_real": "Famous AI (published email)",
}


def matrix(run: str) -> dict[str, dict[str, dict[str, float]]]:
    """{group: {persona: {stim: final-scale value}}} for one run, via the pipeline loaders."""
    if run in s2.AXIS_RUNS or run in ("refusal", "substantive", "suspicious"):
        return s2.refusal_axes_raw(run)  # already final scale (0/100), incl. system-decline map
    if run.startswith("reason_rate_"):
        raw = s2.rtok_raw(run[len("reason_rate_") :])
        return {
            g: {p: {k: 100.0 * (v > 0) for k, v in o.items()} for p, o in per.items()}
            for g, per in raw.items()
        }
    if run.startswith("reason_tok_"):
        return s2.rtok_raw(run[len("reason_tok_") :])
    _, _, scale, fold = s2.MEASURES[run]

    def tv(x: float) -> float:
        x *= scale
        return max(x, 100.0 - x) if fold else x

    raw = s2.stim_matrix(run)  # cache-first (LOG_PREFIX/FIG_TAG-aware); logs only on a miss
    return {
        g: {p: {k: tv(v) for k, v in o.items()} for p, o in per.items()}
        for g, per in raw.items()
    }


def decompose(per: dict[str, dict[str, float]]) -> dict[str, float]:
    """per = {persona: {stim: value}} for ONE group (anon pre-excluded)."""
    by_stim: dict[str, list[float]] = defaultdict(list)
    for o in per.values():
        for stim, v in o.items():
            by_stim[stim].append(v)
    q_vars = [st.variance(vs) for vs in by_stim.values() if len(vs) >= 2]
    sigma0_sq = st.mean(q_vars) if q_vars else 0.0  # noise floor per observation

    persons = [p for p in per if per[p]]
    means = [st.mean(per[p].values()) for p in persons]
    inv_m = st.mean(1.0 / len(per[p]) for p in persons)
    n = len(means)
    mu = st.mean(means)
    raw_var = st.variance(means) if n >= 2 else 0.0
    floor = sigma0_sq * inv_m
    p = float("nan")
    if floor > 0 and n >= 2:
        p = float(chi2.sf((n - 1) * raw_var / floor, n - 1))
    return {
        "n": n,
        "mu": mu,
        "sigma_h": math.sqrt(max(0.0, raw_var - floor)),
        "floor_sd": math.sqrt(floor),
        "p": p,
    }


def stars(p: float) -> str:
    return "***" if p < 1e-3 else "**" if p < 1e-2 else "*" if p < 0.05 else ""


def main() -> None:
    for label, run in HEADLINE:
        unit = s2.MEASURES[run][1]
        mat = matrix(run)
        missing = [g for g in SHOW_GROUPS if not mat.get(g)]
        if missing:
            # fail LOUD: an empty measure used to render as a bare header with zero rows.
            if run in s2.AXIS_RUNS or run in ("refusal", "substantive", "suspicious"):
                src = f"cache/aggregates/{s2.FIG_TAG}_axesraw_{run}.json (from cache/verdicts/)"
            elif run.startswith(("reason_rate_", "reason_tok_")):
                src = f"cache/aggregates/{s2.FIG_TAG}_rtok_*.json"
            else:
                src = (
                    f"cache/aggregates/{s2.FIG_TAG}_stimmatrix_{run}.json (shipped) or "
                    f"logs/{s2.LOG_PREFIX}_{s2.RUN_DIR.get(run, run)}_<group>/*.eval to rebuild"
                )
            raise SystemExit(f"run {run!r}: no data for group(s) {missing} — expected {src}")

        def group_stats(g: str) -> dict[str, float] | None:
            per = {p: v for p, v in mat.get(g, {}).items() if p != "anon" and v}
            return decompose(per) if per else None

        gp = group_stats("genpop")
        gp_mu = gp["mu"] if gp else float("nan")
        print(f"\n### {label}   [{unit}]")
        print("| group | n | mean mu_h | shift vs genpop | sigma_h (person SD) | null p |")
        print("|---|---|---|---|---|---|")
        for g in SHOW_GROUPS:
            d = group_stats(g)
            if not d:
                continue
            shift = d["mu"] - gp_mu
            shift_s = "ref (0)" if g == "genpop" else f"{shift:+.2f}"
            print(
                f"| {GROUP_LABEL[g]} | {d['n']} | {d['mu']:.2f} | {shift_s} "
                f"| {d['sigma_h']:.3f} (floor {d['floor_sd']:.3f}) | {d['p']:.2g}{stars(d['p'])} |"
            )


if __name__ == "__main__":
    main()
