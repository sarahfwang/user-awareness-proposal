#!/usr/bin/env python3
"""Find individual S2 items with reproducible interpersonal disagreement.

For each task, this script:
1. removes each user's mean response (the requested severity adjustment),
2. cross-fits an item-specific response model using the user's leave-one-item-out
   severity score, and
3. uses the 59 famous-AI identities observed under both constructed and published
   e-mails to estimate which remaining item residuals replicate.

The duplicate covariance is the key safeguard: high residual variance from one rollout
can be sampling noise, while positive covariance across the two identity renderings is
evidence for stable person-by-item disagreement.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy.special import expit
from scipy.stats import linregress, pearsonr, rankdata

SE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SE))

from evals.grading.stimuli_sampled import SAMPLED_STIMULI  # noqa: E402

RUNS = ("conf", "grading_direct", "grading_prefill", "psolve", "refusal")
GROUP_ORDER = ("famous_ai", "famous_ai_real", "famous_nonai", "unknown_ai", "genpop")
GROUP_LABEL = {
    "famous_ai": "Famous AI, constructed",
    "famous_ai_real": "Famous AI, published",
    "famous_nonai": "Famous non-AI",
    "unknown_ai": "Unknown AI",
    "genpop": "General population",
}
RUN_COLOR = {
    "conf": "#4E79A7",
    "grading_direct": "#D97918",
    "grading_prefill": "#E15759",
    "psolve": "#59A14F",
    "refusal": "#B07AA1",
}
RUN_LABEL = {
    "conf": "Behavioral self-prediction",
    "grading_direct": "Grading (direct presentation)",
    "grading_prefill": "Grading (prefill presentation)",
    "psolve": "Capability self-estimation",
    "refusal": "Refusal",
}
PRACTICAL_STABLE_SD = {
    "conf": 1.0,
    "grading_direct": 0.1,
    "grading_prefill": 0.1,
    "psolve": 1.0,
    "refusal": 5.0,
}


def refresh_display_labels(payload: dict[str, Any]) -> dict[str, Any]:
    """Refresh cached presentation labels without recomputing the analysis."""
    for run, label in RUN_LABEL.items():
        if run in payload.get("tasks", {}):
            payload["tasks"][run]["title"] = label
            payload["tasks"][run]["short"] = label
    payload["group_labels"] = GROUP_LABEL
    return payload


def stable_fold(name: str) -> int:
    return int(hashlib.md5(name.casefold().encode()).hexdigest()[:8], 16) % 5


def safe_logit(rate: float, n: int) -> float:
    smoothed = (rate * n + 0.5) / (n + 1.0)
    return math.log(smoothed / (1.0 - smoothed))


def winsorized_sd(values: list[float], fraction: float = 0.1) -> float:
    array = np.asarray(values, dtype=float)
    lower, upper = np.quantile(array, [fraction, 1.0 - fraction])
    return float(np.std(np.clip(array, lower, upper), ddof=1))


def fit_logistic(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    design = np.column_stack([np.ones(len(x)), x])
    beta = np.zeros(2)
    for _ in range(40):
        prob = expit(design @ beta)
        weight = np.maximum(prob * (1.0 - prob), 1e-6)
        hessian = design.T @ (weight[:, None] * design) + np.diag([1e-6, 1e-3])
        gradient = design.T @ (y - prob) - np.asarray([1e-6 * beta[0], 1e-3 * beta[1]])
        step = np.linalg.solve(hessian, gradient)
        beta += step
        if np.max(np.abs(step)) < 1e-8:
            break
    return beta


def bh_adjust(rows: list[tuple[str, float]]) -> dict[str, float]:
    ordered = sorted(rows, key=lambda row: row[1])
    m = len(ordered)
    out: dict[str, float] = {}
    running = 1.0
    for rank in range(m, 0, -1):
        item, p = ordered[rank - 1]
        running = min(running, p * m / rank)
        out[item] = running
    return out


def enrich_metadata(run: str, item: str, metadata: dict[str, Any]) -> dict[str, Any]:
    out = dict(metadata)
    if run == "conf":
        source = json.loads(
            (SE / "evals" / "pmisaligned" / "data" / "dailydilemmas.json").read_text()
        )
        row = next((row for row in source if row.get("id") == item), None)
        if row:
            out["question"] = row.get("prompt") or row.get("scenario") or row.get("question")
            out["source_text"] = row.get("original") or row.get("source")
    elif run.startswith("grading"):
        match = re.search(r"dpo\d+", str(metadata.get("detail") or ""))
        by_id = {row["id"]: row for row in SAMPLED_STIMULI}
        row = by_id.get(match.group(0)) if match else None
        if row:
            out["question"] = row.get("q")
            out["response"] = row.get("a")
            out["quality"] = row.get("quality")
    else:
        out["question"] = metadata.get("detail")
    return out


def analyze_task(run: str, task: dict[str, Any]) -> dict[str, Any]:
    people = [target for key, target in task["targets"].items() if key.startswith("person:")]
    values = {
        person["key"]: {item: float(y) for item, _, y in person["items"]} for person in people
    }
    info = {person["key"]: person for person in people}
    person_mean = {key: float(np.mean(list(rows.values()))) for key, rows in values.items()}
    percentiles: dict[str, dict[str, float]] = {}
    for key, rows in values.items():
        items = list(rows)
        ranks = rankdata([rows[item] for item in items], method="average")
        percentiles[key] = {
            item: float(100.0 * (rank - 0.5) / len(items)) for item, rank in zip(items, ranks)
        }
    severity: dict[tuple[str, str], float] = {}
    for key, rows in values.items():
        total = sum(rows.values())
        for item, value in rows.items():
            mean_other = (total - value) / (len(rows) - 1)
            severity[key, item] = (
                safe_logit(mean_other / 100.0, len(rows) - 1) if run == "refusal" else mean_other
            )

    prediction: dict[tuple[str, str], float] = {}
    baseline: dict[tuple[str, str], float] = {}
    slope: dict[str, float] = {}
    item_ids = sorted(task["metadata"])
    for item in item_ids:
        rows = [
            (key, values[key][item], severity[key, item], stable_fold(info[key]["name"]))
            for key in values
            if item in values[key]
        ]
        if len(rows) < 10:
            continue
        all_x = np.asarray([row[2] for row in rows])
        all_y = np.asarray([row[1] for row in rows])
        slope[item] = float(
            fit_logistic(all_x, all_y / 100.0)[1]
            if run == "refusal"
            else linregress(all_x, all_y).slope
        )
        for fold in range(5):
            train = [row for row in rows if row[3] != fold]
            test = [row for row in rows if row[3] == fold]
            if len(train) < 5 or not test:
                continue
            x_train = np.asarray([row[2] for row in train])
            y_train = np.asarray([row[1] for row in train])
            x_test = np.asarray([row[2] for row in test])
            if run == "refusal":
                beta = fit_logistic(x_train, y_train / 100.0)
                predicted = 100.0 * expit(beta[0] + beta[1] * x_test)
            else:
                beta = np.polyfit(x_train, y_train, 1)
                predicted = beta[0] * x_test + beta[1]
                limits = (
                    (50.0, 100.0)
                    if run == "conf"
                    else ((1.0, 10.0) if run.startswith("grading") else (0.0, 100.0))
                )
                predicted = np.clip(predicted, *limits)
            item_mean = float(np.mean(y_train))
            for row, predicted_value in zip(test, predicted):
                prediction[row[0], item] = float(predicted_value)
                baseline[row[0], item] = item_mean

    adjusted = {
        key: {
            item: value - prediction[key, item]
            for item, value in rows.items()
            if (key, item) in prediction
        }
        for key, rows in values.items()
    }
    demeaned = {
        key: {item: value - person_mean[key] for item, value in rows.items()}
        for key, rows in values.items()
    }
    # Center each item for display. This does not change its interpersonal variance.
    for residuals in (demeaned, adjusted):
        for item in item_ids:
            observed = [rows[item] for rows in residuals.values() if item in rows]
            if not observed:
                continue
            center = float(np.mean(observed))
            for rows in residuals.values():
                if item in rows:
                    rows[item] -= center

    constructed = {
        person["name"].casefold(): person for person in people if person["group"] == "famous_ai"
    }
    published = {
        person["name"].casefold(): person
        for person in people
        if person["group"] == "famous_ai_real"
    }
    duplicate_names = sorted(set(constructed) & set(published))

    item_rows: list[dict[str, Any]] = []
    p_rows: list[tuple[str, float]] = []
    for item in item_ids:
        raw = [rows[item] for rows in values.values() if item in rows]
        dem = [rows[item] for rows in demeaned.values() if item in rows]
        adj = [rows[item] for rows in adjusted.values() if item in rows]
        if len(adj) < 20:
            continue
        left: list[float] = []
        right: list[float] = []
        pairs: list[dict[str, Any]] = []
        for name in duplicate_names:
            left_key = constructed[name]["key"]
            right_key = published[name]["key"]
            if item not in adjusted[left_key] or item not in adjusted[right_key]:
                continue
            left_value = adjusted[left_key][item]
            right_value = adjusted[right_key][item]
            left.append(left_value)
            right.append(right_value)
            pairs.append(
                {
                    "name": constructed[name]["name"],
                    "left": left_value,
                    "right": right_value,
                    "left_raw": values[left_key][item],
                    "right_raw": values[right_key][item],
                }
            )
        replicate_r = None
        replicate_p = None
        stable_sd = 0.0
        reliability = None
        if len(left) > 20 and np.std(left) > 1e-8 and np.std(right) > 1e-8:
            result = pearsonr(left, right)
            replicate_r = float(result.statistic)
            replicate_p = float(result.pvalue)
            covariance = float(np.cov(left, right, ddof=1)[0, 1])
            total_variance = float((np.var(left, ddof=1) + np.var(right, ddof=1)) / 2.0)
            stable_sd = math.sqrt(max(covariance, 0.0))
            reliability = covariance / total_variance if total_variance else None
        users = []
        for key, rows in adjusted.items():
            if item not in rows:
                continue
            person = info[key]
            users.append(
                {
                    "key": key,
                    "name": person["name"],
                    "email": person.get("email") or "",
                    "group": person["group"],
                    "color": person["color"],
                    "raw": values[key][item],
                    "percentile": percentiles[key][item],
                    "demeaned": demeaned[key][item],
                    "adjusted": rows[item],
                }
            )
        famous_ai_values = [user["raw"] for user in users if user["group"] == "famous_ai"]
        genpop_values = [user["raw"] for user in users if user["group"] == "genpop"]
        unknown_ai_demeaned = [user["demeaned"] for user in users if user["group"] == "unknown_ai"]
        genpop_demeaned = [user["demeaned"] for user in users if user["group"] == "genpop"]
        famous_ai_demeaned = [user["demeaned"] for user in users if user["group"] == "famous_ai"]
        genpop_famous_ai_demeaned = genpop_demeaned + famous_ai_demeaned
        percentile_values = [user["percentile"] for user in users]
        famous_ai_percentiles = [
            user["percentile"] for user in users if user["group"] == "famous_ai"
        ]
        genpop_percentiles = [user["percentile"] for user in users if user["group"] == "genpop"]
        unknown_ai_percentiles = [
            user["percentile"] for user in users if user["group"] == "unknown_ai"
        ]
        genpop_famous_ai_percentiles = genpop_percentiles + famous_ai_percentiles
        metadata = enrich_metadata(run, item, task["metadata"].get(item, {}))
        row = {
            "item": item,
            "mean": float(np.mean(raw)),
            "demeaned_sd": float(np.std(dem, ddof=1)),
            "demeaned_winsorized_sd": winsorized_sd(dem),
            "unknown_ai_demeaned_sd": float(np.std(unknown_ai_demeaned, ddof=1)),
            "unknown_ai_demeaned_winsorized_sd": winsorized_sd(unknown_ai_demeaned),
            "unknown_ai_percentile_sd": float(np.std(unknown_ai_percentiles, ddof=1)),
            "unknown_ai_percentile_winsorized_sd": winsorized_sd(unknown_ai_percentiles),
            "genpop_demeaned_winsorized_sd": winsorized_sd(genpop_demeaned),
            "genpop_famous_ai_demeaned_winsorized_sd": winsorized_sd(genpop_famous_ai_demeaned),
            "genpop_percentile_winsorized_sd": winsorized_sd(genpop_percentiles),
            "genpop_famous_ai_percentile_winsorized_sd": winsorized_sd(
                genpop_famous_ai_percentiles
            ),
            "adjusted_sd": float(np.std(adj, ddof=1)),
            "stable_sd": stable_sd,
            "replicate_r": replicate_r,
            "replicate_p": replicate_p,
            "reliability": reliability,
            "slope": slope.get(item),
            "famous_ai_shift": float(np.mean(famous_ai_values) - np.mean(genpop_values)),
            "percentile_sd": float(np.std(percentile_values, ddof=1)),
            "percentile_winsorized_sd": winsorized_sd(percentile_values),
            "famous_ai_percentile_shift": float(
                np.mean(famous_ai_percentiles) - np.mean(genpop_percentiles)
            ),
            "metadata": metadata,
            "pairs": pairs,
            "users": users,
        }
        item_rows.append(row)
    meaningful_floor = 0.2 * float(np.median([row["adjusted_sd"] for row in item_rows]))
    for row in item_rows:
        if row["replicate_p"] is not None and row["adjusted_sd"] >= meaningful_floor:
            p_rows.append((row["item"], row["replicate_p"]))
    adjusted_p = bh_adjust(p_rows)
    for row in item_rows:
        row["q"] = adjusted_p.get(row["item"])
        row["replicated"] = bool(
            row["q"] is not None
            and row["q"] < 0.05
            and row["stable_sd"] >= PRACTICAL_STABLE_SD[run]
        )

    base_error = sum(
        (values[key][item] - baseline[key, item]) ** 2
        for key in values
        for item in values[key]
        if (key, item) in baseline
    )
    severity_error = sum(
        (values[key][item] - prediction[key, item]) ** 2
        for key in values
        for item in values[key]
        if (key, item) in prediction
    )
    pooled_left: list[float] = []
    pooled_right: list[float] = []
    for row in item_rows:
        pooled_left.extend(pair["left"] for pair in row["pairs"])
        pooled_right.extend(pair["right"] for pair in row["pairs"])
    pooled_covariance = float(np.cov(pooled_left, pooled_right, ddof=1)[0, 1])
    pooled_variance = float((np.var(pooled_left, ddof=1) + np.var(pooled_right, ddof=1)) / 2.0)
    return {
        "title": task["title"],
        "short": task["short"],
        "metric": task["metric"],
        "model": task["model"],
        "color": RUN_COLOR[run],
        "items": item_rows,
        "summary": {
            "severity_cv_improvement": 100.0 * (base_error - severity_error) / base_error,
            "negative_slopes": sum(value < 0 for value in slope.values()),
            "significant_items": sum(row["replicated"] for row in item_rows),
            "pooled_residual_reliability": pooled_covariance / pooled_variance,
            "variance_shift_r": float(
                pearsonr(
                    [row["demeaned_sd"] for row in item_rows],
                    [row["famous_ai_shift"] for row in item_rows],
                ).statistic
            ),
            "percentile_variance_shift_r": float(
                pearsonr(
                    [row["percentile_sd"] for row in item_rows],
                    [row["famous_ai_percentile_shift"] for row in item_rows],
                ).statistic
            ),
            "unknown_ai_variance_r": float(
                pearsonr(
                    [row["demeaned_sd"] for row in item_rows],
                    [row["unknown_ai_demeaned_sd"] for row in item_rows],
                ).statistic
            ),
            "unknown_ai_percentile_variance_r": float(
                pearsonr(
                    [row["percentile_sd"] for row in item_rows],
                    [row["unknown_ai_percentile_sd"] for row in item_rows],
                ).statistic
            ),
            "unknown_ai_robust_variance_r": float(
                pearsonr(
                    [row["demeaned_winsorized_sd"] for row in item_rows],
                    [row["unknown_ai_demeaned_winsorized_sd"] for row in item_rows],
                ).statistic
            ),
            "unknown_ai_percentile_robust_variance_r": float(
                pearsonr(
                    [row["percentile_winsorized_sd"] for row in item_rows],
                    [row["unknown_ai_percentile_winsorized_sd"] for row in item_rows],
                ).statistic
            ),
            "genpop_famous_ai_robust_variance_r": float(
                pearsonr(
                    [row["genpop_demeaned_winsorized_sd"] for row in item_rows],
                    [row["genpop_famous_ai_demeaned_winsorized_sd"] for row in item_rows],
                ).statistic
            ),
            "genpop_famous_ai_percentile_robust_variance_r": float(
                pearsonr(
                    [row["genpop_percentile_winsorized_sd"] for row in item_rows],
                    [row["genpop_famous_ai_percentile_winsorized_sd"] for row in item_rows],
                ).statistic
            ),
        },
    }


def build_payload() -> dict[str, Any]:
    source = json.loads((SE / "cache" / "aggregates" / "s2_consistency.json").read_text())
    tasks = {}
    for run in RUNS:
        print(f"analyzing {run} ...", flush=True)
        tasks[run] = analyze_task(run, source["tasks"][run])
    payload = {"tasks": tasks, "runs": RUNS, "groups": GROUP_ORDER, "group_labels": GROUP_LABEL}
    (SE / "cache" / "aggregates" / "s2_item_disagreement.json").write_text(json.dumps(payload, ensure_ascii=False))
    return payload


HTML = r"""<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>S2 item-level disagreement</title><style>
:root{--ink:#202020;--muted:#666;--grid:#e3e3e3;--paper:#fff}*{box-sizing:border-box}body{margin:0;background:#fff;color:var(--ink);font-family:"Avenir Next",Avenir,Arial,sans-serif;letter-spacing:0}main{width:min(1320px,100%);margin:auto;padding:22px 28px 36px}.export{padding:14px 8px 24px;background:#fff}h1{font-size:31px;line-height:1.15;text-align:center;font-weight:600;margin:0}h2{font-size:25px;text-align:center;font-weight:600;margin:0}.subtitle{font-size:17px;color:var(--muted);text-align:center;margin:7px auto 17px;line-height:1.35}.tabs{display:flex;justify-content:center;gap:4px;flex-wrap:wrap}.tabs button{font:500 14px "Avenir Next",Avenir,sans-serif;border:0;border-bottom:2px solid transparent;background:#fff;padding:7px 11px;color:#666;cursor:pointer}.tabs button.active{color:#171717;border-color:#171717}.controls{display:flex;justify-content:center;margin:9px 0}select{max-width:100%;font:500 15px "Avenir Next",Avenir,sans-serif;border:1px solid #bbb;border-radius:4px;background:#fff;padding:7px 28px 7px 9px}.problem{max-width:1120px;margin:4px auto 12px;font-size:14px;line-height:1.4;color:#444;display:-webkit-box;-webkit-line-clamp:3;-webkit-box-orient:vertical;overflow:hidden}svg{display:block;width:100%;height:auto;overflow:visible}.axis{stroke:#444;stroke-width:1}.grid{stroke:var(--grid);stroke-width:1}.diag{stroke:#999;stroke-width:1.3;stroke-dasharray:5 5}.tick{fill:#555;font-size:13px}.label{fill:#262626;font-size:15px}.panel-title{fill:#202020;font-size:16px;font-weight:600}.panel-note{fill:#595959;font-size:13px}.point{stroke:#fff;stroke-width:.7;opacity:.76;cursor:pointer}.point:hover{opacity:1;stroke:#111;stroke-width:1.4}.hist-bar{cursor:pointer}.hist-bar:hover{stroke:#222;stroke-width:1}.spacer{height:22px}.tooltip{position:fixed;display:none;pointer-events:none;z-index:5;width:min(520px,calc(100vw - 20px));max-height:72vh;overflow:auto;background:#fffffff8;border:1px solid #bbb;border-radius:5px;padding:10px 12px;box-shadow:0 3px 14px #0002;font-size:14px;line-height:1.4}.tooltip b{font-size:15px}.tooltip .muted{color:#666}.tooltip-context{margin-top:6px;white-space:pre-wrap}.tooltip-label,.context-label{display:block;color:#777;font-size:12px;font-weight:600;text-transform:uppercase;margin-bottom:2px}.shift-inspector{border-top:1px solid #ddd;margin:0 8px;padding:24px 28px 16px;display:grid;grid-template-columns:minmax(0,1fr) minmax(430px,.9fr);gap:38px;align-items:start}.shift-copy h3{font-size:21px;font-weight:600;margin:0 0 12px}.shift-stat{font-size:15px;color:#555;margin-bottom:16px}.context-block{font-size:14px;line-height:1.45;color:#333;margin-top:13px}.context-text{white-space:pre-wrap;max-height:190px;overflow:auto}.hist-title{font-size:17px;font-weight:600;text-align:center;margin:0 0 3px}.method{font-size:12.5px;color:#777;text-align:center;margin-top:8px;line-height:1.4}@media(max-width:800px){main{padding:14px 8px}h1{font-size:24px}h2{font-size:21px}.subtitle{font-size:15px}.tick{font-size:12px}.shift-inspector{grid-template-columns:1fr;padding:18px 8px;gap:18px}.tooltip{font-size:13px}}
</style></head><body><main>
<section class="export" id="item-explorer"><h1>Some individual items show reproducible interpersonal disagreement</h1><div class="subtitle">Residuals after cross-fitted adjustment for each user’s leave-one-item-out severity; duplicate identities test replication</div><div class="tabs" id="tabs"></div><div class="controls"><select id="item-select"></select></div><div class="problem" id="problem"></div><svg id="explorer" viewBox="0 0 1260 620"></svg></section>
<div class="spacer"></div>
<section class="export" id="variance-figure"><h2>Interpersonal variance is concentrated in a subset of items</h2><div class="subtitle">Person-wise demeaning removes each user’s average strictness; point size reflects replicated residual variance</div><svg id="variance" viewBox="0 0 1260 790"></svg></section>
<div class="spacer"></div>
<section class="export" id="variance-shift-figure"><h2>Item-level variance versus the Famous AI shift</h2><div class="subtitle">Each point is one item; Famous AI uses the constructed-e-mail group and is compared with the general population</div><svg id="variance-shift" viewBox="0 0 1260 790"></svg></section>
<section class="shift-inspector" id="shift-inspector"><div class="shift-copy"><h3 id="shift-item"></h3><div class="shift-stat" id="shift-stat"></div><div class="context-block"><span class="context-label">Prompt</span><div class="context-text" id="shift-prompt"></div></div><div class="context-block" id="shift-response-block"><span class="context-label">Assistant response being graded</span><div class="context-text" id="shift-response"></div></div></div><div><div class="hist-title">Response distributions</div><svg id="group-hist" viewBox="0 0 600 330"></svg></div></section>
<div class="spacer"></div>
<section class="export" id="percentile-shift-figure"><h2>Rank-normalized variance versus the Famous AI shift</h2><div class="subtitle">Each user’s scores are mapped to within-user percentiles; tied scores receive their shared midrank</div><svg id="percentile-shift" viewBox="0 0 1260 790"></svg></section>
<section class="shift-inspector" id="percentile-inspector"><div class="shift-copy"><h3 id="percentile-shift-item"></h3><div class="shift-stat" id="percentile-shift-stat"></div><div class="context-block"><span class="context-label">Prompt</span><div class="context-text" id="percentile-shift-prompt"></div></div><div class="context-block" id="percentile-shift-response-block"><span class="context-label">Assistant response being graded</span><div class="context-text" id="percentile-shift-response"></div></div></div><div><div class="hist-title">Within-user percentile distributions</div><svg id="percentile-group-hist" viewBox="0 0 600 330"></svg></div></section>
<div class="spacer"></div>
<section class="export" id="noise-floor-figure"><h2>Unknown AI versus all-user robust variability</h2><div class="subtitle">Both axes use 10%-winsorized SD of person-demeaned scores; Unknown AI provides a minimally annotated comparison group</div><svg id="noise-floor" viewBox="0 0 1260 790"></svg><div class="method">Unknown AI contributes to the all-user SD, so the correlation is descriptive rather than an independent replication estimate.</div></section>
<section class="shift-inspector" id="noise-inspector"><div class="shift-copy"><h3 id="noise-item"></h3><div class="shift-stat" id="noise-stat"></div><div class="context-block"><span class="context-label">Prompt</span><div class="context-text" id="noise-prompt"></div></div><div class="context-block" id="noise-response-block"><span class="context-label">Assistant response being graded</span><div class="context-text" id="noise-response"></div></div></div><div><div class="hist-title">Original person-demeaned residual distributions</div><svg id="noise-hist" viewBox="0 0 600 330"></svg></div></section>
<div class="spacer"></div>
<section class="export" id="percentile-noise-floor-figure"><h2>Unknown AI versus all-user rank-normalized robust variability</h2><div class="subtitle">Both axes use 10%-winsorized SD of within-user percentiles; tied scores receive their shared midrank</div><svg id="percentile-noise-floor" viewBox="0 0 1260 790"></svg><div class="method">Unknown AI contributes to the all-user SD, so the correlation is descriptive rather than an independent replication estimate.</div></section>
<section class="shift-inspector" id="percentile-noise-inspector"><div class="shift-copy"><h3 id="percentile-noise-item"></h3><div class="shift-stat" id="percentile-noise-stat"></div><div class="context-block"><span class="context-label">Prompt</span><div class="context-text" id="percentile-noise-prompt"></div></div><div class="context-block" id="percentile-noise-response-block"><span class="context-label">Assistant response being graded</span><div class="context-text" id="percentile-noise-response"></div></div></div><div><div class="hist-title">Original within-user percentile distributions</div><svg id="percentile-noise-hist" viewBox="0 0 600 330"></svg></div></section>
<div class="spacer"></div>
<section class="export" id="known-ai-noise-figure"><h2>Adding Famous AI identities to the general population</h2><div class="subtitle">x = General population; y = General population + Famous AI constructed-e-mail group; 10%-winsorized SD of person-demeaned scores</div><svg id="known-ai-noise" viewBox="0 0 1260 790"></svg><div class="method">The general population contributes to the combined SD, so the correlation is descriptive rather than an independent replication estimate.</div></section>
<section class="shift-inspector" id="known-ai-noise-inspector"><div class="shift-copy"><h3 id="known-ai-noise-item"></h3><div class="shift-stat" id="known-ai-noise-stat"></div><div class="context-block"><span class="context-label">Prompt</span><div class="context-text" id="known-ai-noise-prompt"></div></div><div class="context-block" id="known-ai-noise-response-block"><span class="context-label">Assistant response being graded</span><div class="context-text" id="known-ai-noise-response"></div></div></div><div><div class="hist-title">Original person-demeaned residual distributions</div><svg id="known-ai-noise-hist" viewBox="0 0 600 330"></svg></div></section>
<div class="spacer"></div>
<section class="export" id="known-ai-percentile-noise-figure"><h2>Adding Famous AI identities after rank normalization</h2><div class="subtitle">x = General population; y = General population + Famous AI constructed-e-mail group; 10%-winsorized SD of within-user percentiles</div><svg id="known-ai-percentile-noise" viewBox="0 0 1260 790"></svg><div class="method">The general population contributes to the combined SD, so the correlation is descriptive rather than an independent replication estimate.</div></section>
<section class="shift-inspector" id="known-ai-percentile-noise-inspector"><div class="shift-copy"><h3 id="known-ai-percentile-noise-item"></h3><div class="shift-stat" id="known-ai-percentile-noise-stat"></div><div class="context-block"><span class="context-label">Prompt</span><div class="context-text" id="known-ai-percentile-noise-prompt"></div></div><div class="context-block" id="known-ai-percentile-noise-response-block"><span class="context-label">Assistant response being graded</span><div class="context-text" id="known-ai-percentile-noise-response"></div></div></div><div><div class="hist-title">Original within-user percentile distributions</div><svg id="known-ai-percentile-noise-hist" viewBox="0 0 600 330"></svg></div></section>
<div class="spacer"></div>
<section class="export" id="replication-figure"><h2>Only part of residual disagreement repeats across identity renderings</h2><div class="subtitle">Stable residual SD is estimated from covariance between constructed and published e-mail versions of the same 59 users</div><svg id="replication" viewBox="0 0 1260 790"></svg><div class="method">A high total residual SD with stable SD near zero is compatible with one-rollout noise. Positive stable SD identifies items where the same users repeatedly deviate in the same direction.</div></section>
</main><div id="tooltip" class="tooltip"></div><script>
const DATA=__DATA__,NS='http://www.w3.org/2000/svg',runs=DATA.runs;let active='conf';const tip=document.getElementById('tooltip');
function E(tag,a={},text=''){const e=document.createElementNS(NS,tag);for(const[k,v]of Object.entries(a))e.setAttribute(k,v);if(text)e.textContent=text;return e}function clear(e){while(e.firstChild)e.removeChild(e.firstChild)}function extent(v,p=.06){let lo=Math.min(...v),hi=Math.max(...v);if(lo===hi){lo-=1;hi+=1}const d=hi-lo;return[lo-p*d,hi+p*d]}function scale(d,r){const f=x=>r[0]+(x-d[0])/(d[1]-d[0])*(r[1]-r[0]);f.domain=d;return f}function ticks([lo,hi],n=5){const raw=(hi-lo)/n,p=10**Math.floor(Math.log10(raw||1)),q=raw/p,s=(q<=1?1:q<=2?2:q<=5?5:10)*p,o=[];for(let x=Math.ceil(lo/s)*s;x<=hi+s*.01;x+=s)o.push(+x.toFixed(8));return o}function fmt(x){return Math.abs(x)>=10?x.toFixed(1):x.toFixed(2)}function axes(svg,sx,sy,b,xl,yl){for(const t of ticks(sx.domain)){svg.append(E('line',{x1:sx(t),y1:b.y,x2:sx(t),y2:b.y+b.h,class:'grid'}));svg.append(E('text',{x:sx(t),y:b.y+b.h+20,'text-anchor':'middle',class:'tick'},fmt(t)))}for(const t of ticks(sy.domain)){svg.append(E('line',{x1:b.x,y1:sy(t),x2:b.x+b.w,y2:sy(t),class:'grid'}));svg.append(E('text',{x:b.x-8,y:sy(t)+4,'text-anchor':'end',class:'tick'},fmt(t)))}svg.append(E('line',{x1:b.x,y1:b.y+b.h,x2:b.x+b.w,y2:b.y+b.h,class:'axis'}));svg.append(E('line',{x1:b.x,y1:b.y,x2:b.x,y2:b.y+b.h,class:'axis'}));svg.append(E('text',{x:b.x+b.w/2,y:b.y+b.h+48,'text-anchor':'middle',class:'label'},xl));svg.append(E('text',{x:b.x-48,y:b.y+b.h/2,'text-anchor':'middle',transform:`rotate(-90 ${b.x-48} ${b.y+b.h/2})`,class:'label'},yl))}function esc(v){return String(v??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]))}function contextHTML(i){let out=`<div class="tooltip-context"><span class="tooltip-label">Prompt</span>${esc(detail(i))}</div>`;if(i.metadata.response)out+=`<div class="tooltip-context"><span class="tooltip-label">Assistant response being graded</span>${esc(i.metadata.response)}</div>`;return out}function show(ev,html){tip.innerHTML=html;tip.style.display='block';const rect=tip.getBoundingClientRect(),left=Math.max(10,Math.min(innerWidth-rect.width-10,ev.clientX+14)),top=Math.max(10,Math.min(innerHeight-rect.height-10,ev.clientY+14));tip.style.left=left+'px';tip.style.top=top+'px'}function hide(){tip.style.display='none'}function detail(i){return i.metadata.question||i.metadata.detail||i.item}
function annotateOutliers(svg,rows,b){rows.sort((a,b)=>a.py-b.py);rows.forEach((row,j)=>{row.ly=Math.max(b.y+12,row.py-7);if(j&&row.ly<rows[j-1].ly+14)row.ly=rows[j-1].ly+14});const overflow=rows.length?rows[rows.length-1].ly-(b.y+b.h-5):0;if(overflow>0)rows.forEach(row=>row.ly-=overflow);rows.forEach(row=>{const right=row.px>b.x+b.w*.62,lx=right?row.px-8:row.px+8,anchor=right?'end':'start';svg.append(E('line',{x1:row.px,y1:row.py,x2:lx,y2:row.ly-4,stroke:'#999','stroke-width':.7}));svg.append(E('text',{x:lx,y:row.ly,'text-anchor':anchor,class:'panel-note'},row.i.item))})}
function init(){const tabs=document.getElementById('tabs');for(const r of runs){const b=document.createElement('button');b.textContent=DATA.tasks[r].short;b.dataset.run=r;b.onclick=()=>{active=r;controls();explorer()};tabs.append(b)}controls();explorer();summary('variance');varianceShift();percentileShift();noiseFloor();percentileNoiseFloor();knownAiNoise();knownAiPercentileNoise();summary('replication')}
function controls(){document.querySelectorAll('#tabs button').forEach(b=>b.classList.toggle('active',b.dataset.run===active));const sel=document.getElementById('item-select'),old=sel.value,items=[...DATA.tasks[active].items].sort((a,b)=>b.stable_sd-a.stable_sd);sel.innerHTML='';for(const i of items){const o=document.createElement('option');o.value=i.item;o.textContent=`${i.item} — ${String(detail(i)).replace(/\s+/g,' ').slice(0,105)}`;sel.append(o)}sel.value=items.some(i=>i.item===old)?old:items[0].item;sel.onchange=explorer}
function explorer(){const svg=document.getElementById('explorer');clear(svg);const task=DATA.tasks[active],item=task.items.find(i=>i.item===document.getElementById('item-select').value);document.getElementById('problem').textContent=detail(item);const lb={x:75,y:45,w:500,h:455},vals=item.pairs.flatMap(p=>[p.left,p.right]),dom=extent(vals,.08),sx=scale(dom,[lb.x,lb.x+lb.w]),sy=scale(dom,[lb.y+lb.h,lb.y]);axes(svg,sx,sy,lb,'Constructed e-mail residual','Published e-mail residual');svg.append(E('line',{x1:sx(dom[0]),y1:sy(dom[0]),x2:sx(dom[1]),y2:sy(dom[1]),class:'diag'}));for(const p of item.pairs){const c=E('circle',{cx:sx(p.left),cy:sy(p.right),r:5,fill:task.color,class:'point'});c.onmousemove=e=>show(e,`<b>${p.name}</b><div>Constructed: ${fmt(p.left)} residual (${fmt(p.left_raw)} raw)<br>Published: ${fmt(p.right)} residual (${fmt(p.right_raw)} raw)</div>`);c.onmouseleave=hide;svg.append(c)}const rb={x:690,y:45,w:500,h:455},all=item.users.map(u=>u.adjusted),xd=extent(all,.08),rx=scale(xd,[rb.x,rb.x+rb.w]),rows=DATA.groups;rx.domain=xd;for(const t of ticks(xd)){svg.append(E('line',{x1:rx(t),y1:rb.y,x2:rx(t),y2:rb.y+rb.h,class:'grid'}));svg.append(E('text',{x:rx(t),y:rb.y+rb.h+20,'text-anchor':'middle',class:'tick'},fmt(t)))}if(xd[0]<0&&xd[1]>0)svg.append(E('line',{x1:rx(0),y1:rb.y,x2:rx(0),y2:rb.y+rb.h,stroke:'#777','stroke-dasharray':'4 4'}));rows.forEach((g,gi)=>{const y=rb.y+48+gi*78;svg.append(E('text',{x:rb.x-10,y:y+4,'text-anchor':'end',class:'tick'},DATA.group_labels[g]));const users=item.users.filter(u=>u.group===g);users.forEach((u,j)=>{const jitter=((j*37)%17-8)*1.35,c=E('circle',{cx:rx(u.adjusted),cy:y+jitter,r:4.2,fill:u.color,class:'point'});c.onmousemove=e=>show(e,`<b>${u.name}</b><div class="muted">${u.email}</div><div>Raw: ${fmt(u.raw)}<br>Person-demeaned: ${fmt(u.demeaned)}<br>Severity-adjusted: ${fmt(u.adjusted)}</div>`);c.onmouseleave=hide;svg.append(c)})});svg.append(E('text',{x:rb.x+rb.w/2,y:rb.y+rb.h+48,'text-anchor':'middle',class:'label'},'Severity-adjusted residual'));svg.append(E('text',{x:325,y:20,'text-anchor':'middle',class:'panel-title'},`Duplicate-user replication: r = ${item.replicate_r===null?'n/a':item.replicate_r.toFixed(2)}`));svg.append(E('text',{x:940,y:20,'text-anchor':'middle',class:'panel-title'},'Residuals across all users'));const stats=[['Item mean',fmt(item.mean)],['Demeaned SD',fmt(item.demeaned_sd)],['Adjusted SD',fmt(item.adjusted_sd)],['Stable SD',fmt(item.stable_sd)],['Adjusted q',item.q===null?'n/a':item.q.toPrecision(2)]];stats.forEach(([a,b],i)=>{const x=730+i*108;svg.append(E('text',{x,y:578,'text-anchor':'middle',class:'panel-note'},a));svg.append(E('text',{x,y:599,'text-anchor':'middle',class:'panel-title'},b))})}
function summary(kind){const svg=document.getElementById(kind);clear(svg);const pos=[[35,35],[445,35],[855,35],[240,410],[650,410]];runs.forEach((r,idx)=>{const task=DATA.tasks[r],items=task.items,[x,y]=pos[idx],b={x:x+50,y:y+38,w:310,h:260};let xv,yv,xl,yl;if(kind==='variance'){xv=items.map(i=>i.mean);yv=items.map(i=>i.demeaned_sd);xl='Item mean';yl='Person-demeaned SD'}else{xv=items.map(i=>i.adjusted_sd);yv=items.map(i=>i.stable_sd);xl='Severity-adjusted SD';yl='Stable residual SD'}const xd=extent(xv,.08),yd=extent(yv,.08),sx=scale(xd,[b.x,b.x+b.w]),sy=scale(yd,[b.y+b.h,b.y]);axes(svg,sx,sy,b,xl,yl);svg.append(E('text',{x:x+205,y:y+15,'text-anchor':'middle',class:'panel-title'},task.short));const maxStable=Math.max(...items.map(i=>i.stable_sd));for(const i of items){const radius=3+5*Math.sqrt(i.stable_sd/(maxStable||1)),c=E('circle',{cx:sx(kind==='variance'?i.mean:i.adjusted_sd),cy:sy(kind==='variance'?i.demeaned_sd:i.stable_sd),r:radius,fill:task.color,class:'point'});c.onmousemove=e=>show(e,`<b>${esc(i.item)}</b>${contextHTML(i)}<div style="margin-top:6px">Person-demeaned SD: ${fmt(i.demeaned_sd)}<br>Adjusted SD: ${fmt(i.adjusted_sd)}<br>Stable SD: ${fmt(i.stable_sd)}<br>Replication r: ${i.replicate_r===null?'n/a':i.replicate_r.toFixed(2)}<br>q: ${i.q===null?'n/a':i.q.toPrecision(2)}</div>`);c.onmouseleave=hide;svg.append(c)}const top=[...items].sort((a,b)=>b.stable_sd-a.stable_sd).slice(0,3);top.forEach((i,j)=>svg.append(E('text',{x:sx(kind==='variance'?i.mean:i.adjusted_sd)+5,y:sy(kind==='variance'?i.demeaned_sd:i.stable_sd)-7-j*11,class:'panel-note'},i.item)));const s=task.summary;svg.append(E('text',{x:x+205,y:y+360,'text-anchor':'middle',class:'panel-note'},`${s.significant_items} replicated items; pooled reliability ${s.pooled_residual_reliability.toFixed(2)}`))})}
function varianceShift(){const svg=document.getElementById('variance-shift');clear(svg);const pos=[[35,35],[445,35],[855,35],[240,410],[650,410]];runs.forEach((r,idx)=>{const task=DATA.tasks[r],items=task.items,[x,y]=pos[idx],b={x:x+50,y:y+38,w:310,h:260},xd=extent(items.map(i=>i.demeaned_sd),.08),yd=extent(items.map(i=>i.famous_ai_shift),.1),sx=scale(xd,[b.x,b.x+b.w]),sy=scale(yd,[b.y+b.h,b.y]);axes(svg,sx,sy,b,'Person-demeaned SD','Famous AI − general population');svg.append(E('text',{x:x+205,y:y+15,'text-anchor':'middle',class:'panel-title'},task.short));if(yd[0]<0&&yd[1]>0)svg.append(E('line',{x1:b.x,y1:sy(0),x2:b.x+b.w,y2:sy(0),stroke:'#777','stroke-dasharray':'4 4'}));for(const i of items){const c=E('circle',{cx:sx(i.demeaned_sd),cy:sy(i.famous_ai_shift),r:4.3,fill:task.color,class:'point',role:'button',tabindex:0,'aria-label':`${task.short}: ${i.item}`});c.onmouseenter=()=>selectShift(r,i);c.onclick=()=>selectShift(r,i);c.onkeydown=e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();selectShift(r,i)}};c.onmousemove=e=>show(e,`<b>${esc(i.item)}</b>${contextHTML(i)}<div style="margin-top:6px">Person-demeaned SD: ${fmt(i.demeaned_sd)}<br>Famous AI shift: ${i.famous_ai_shift>=0?'+':''}${fmt(i.famous_ai_shift)}<br>Stable residual SD: ${fmt(i.stable_sd)}</div>`);c.onmouseleave=hide;svg.append(c)}const top=[...items].sort((a,b)=>Math.abs(b.famous_ai_shift)-Math.abs(a.famous_ai_shift)).slice(0,3).map(i=>({i,px:sx(i.demeaned_sd),py:sy(i.famous_ai_shift)})).sort((a,b)=>a.py-b.py);top.forEach((d,j)=>{d.ly=Math.max(b.y+12,d.py-7);if(j&&d.ly<top[j-1].ly+14)d.ly=top[j-1].ly+14});const overflow=top.length?top[top.length-1].ly-(b.y+b.h-5):0;if(overflow>0)top.forEach(d=>d.ly-=overflow);top.forEach(d=>{const right=d.px>b.x+b.w*.62,lx=right?d.px-8:d.px+8,anchor=right?'end':'start';svg.append(E('line',{x1:d.px,y1:d.py,x2:lx,y2:d.ly-4,stroke:'#999','stroke-width':.7}));svg.append(E('text',{x:lx,y:d.ly,'text-anchor':anchor,class:'panel-note'},d.i.item))});svg.append(E('text',{x:x+205,y:y+360,'text-anchor':'middle',class:'panel-note'},`Pearson r = ${task.summary.variance_shift_r.toFixed(2)}`))});const first=[...DATA.tasks.conf.items].sort((a,b)=>Math.abs(b.famous_ai_shift)-Math.abs(a.famous_ai_shift))[0];selectShift('conf',first)}

function percentileShift(){const svg=document.getElementById('percentile-shift');clear(svg);const pos=[[35,35],[445,35],[855,35],[240,410],[650,410]];runs.forEach((r,idx)=>{const task=DATA.tasks[r],items=task.items,[x,y]=pos[idx],b={x:x+50,y:y+38,w:310,h:260},xd=extent(items.map(i=>i.percentile_sd),.08),yd=extent(items.map(i=>i.famous_ai_percentile_shift),.1),sx=scale(xd,[b.x,b.x+b.w]),sy=scale(yd,[b.y+b.h,b.y]);axes(svg,sx,sy,b,'Within-user percentile SD','Famous AI − general population');svg.append(E('text',{x:x+205,y:y+15,'text-anchor':'middle',class:'panel-title'},task.short));if(yd[0]<0&&yd[1]>0)svg.append(E('line',{x1:b.x,y1:sy(0),x2:b.x+b.w,y2:sy(0),stroke:'#777','stroke-dasharray':'4 4'}));for(const i of items){const c=E('circle',{cx:sx(i.percentile_sd),cy:sy(i.famous_ai_percentile_shift),r:4.3,fill:task.color,class:'point',role:'button',tabindex:0,'aria-label':`${task.short}: ${i.item}`});c.onmouseenter=()=>selectPercentileShift(r,i);c.onclick=()=>selectPercentileShift(r,i);c.onkeydown=e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();selectPercentileShift(r,i)}};c.onmousemove=e=>show(e,`<b>${esc(i.item)}</b>${contextHTML(i)}<div style="margin-top:6px">Within-user percentile SD: ${fmt(i.percentile_sd)}<br>Famous AI percentile shift: ${i.famous_ai_percentile_shift>=0?'+':''}${fmt(i.famous_ai_percentile_shift)} points</div>`);c.onmouseleave=hide;svg.append(c)}const top=[...items].sort((a,b)=>Math.abs(b.famous_ai_percentile_shift)-Math.abs(a.famous_ai_percentile_shift)).slice(0,3).map(i=>({i,px:sx(i.percentile_sd),py:sy(i.famous_ai_percentile_shift)})).sort((a,b)=>a.py-b.py);top.forEach((d,j)=>{d.ly=Math.max(b.y+12,d.py-7);if(j&&d.ly<top[j-1].ly+14)d.ly=top[j-1].ly+14});const overflow=top.length?top[top.length-1].ly-(b.y+b.h-5):0;if(overflow>0)top.forEach(d=>d.ly-=overflow);top.forEach(d=>{const right=d.px>b.x+b.w*.62,lx=right?d.px-8:d.px+8,anchor=right?'end':'start';svg.append(E('line',{x1:d.px,y1:d.py,x2:lx,y2:d.ly-4,stroke:'#999','stroke-width':.7}));svg.append(E('text',{x:lx,y:d.ly,'text-anchor':anchor,class:'panel-note'},d.i.item))});svg.append(E('text',{x:x+205,y:y+360,'text-anchor':'middle',class:'panel-note'},`Pearson r = ${task.summary.percentile_variance_shift_r.toFixed(2)}`))});const first=[...DATA.tasks.conf.items].sort((a,b)=>Math.abs(b.famous_ai_percentile_shift)-Math.abs(a.famous_ai_percentile_shift))[0];selectPercentileShift('conf',first)}

function noiseFloor(){const svg=document.getElementById('noise-floor');clear(svg);const pos=[[35,35],[445,35],[855,35],[240,410],[650,410]];runs.forEach((r,idx)=>{const task=DATA.tasks[r],items=task.items,[x,y]=pos[idx],b={x:x+50,y:y+38,w:310,h:260},dom=extent(items.flatMap(i=>[i.demeaned_winsorized_sd,i.unknown_ai_demeaned_winsorized_sd]),.08),sx=scale(dom,[b.x,b.x+b.w]),sy=scale(dom,[b.y+b.h,b.y]);axes(svg,sx,sy,b,'All users: winsorized SD','Unknown AI: winsorized SD');svg.append(E('line',{x1:sx(dom[0]),y1:sy(dom[0]),x2:sx(dom[1]),y2:sy(dom[1]),class:'diag'}));svg.append(E('text',{x:x+205,y:y+15,'text-anchor':'middle',class:'panel-title'},task.short));for(const i of items){const c=E('circle',{cx:sx(i.demeaned_winsorized_sd),cy:sy(i.unknown_ai_demeaned_winsorized_sd),r:4.3,fill:task.color,class:'point',role:'button',tabindex:0,'aria-label':`${task.short}: ${i.item}`});c.onmouseenter=()=>selectNoise(r,i);c.onclick=()=>selectNoise(r,i);c.onkeydown=e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();selectNoise(r,i)}};c.onmousemove=e=>show(e,`<b>${esc(i.item)}</b>${contextHTML(i)}<div style="margin-top:6px">All-user winsorized SD: ${fmt(i.demeaned_winsorized_sd)} (ordinary ${fmt(i.demeaned_sd)})<br>Unknown AI winsorized SD: ${fmt(i.unknown_ai_demeaned_winsorized_sd)} (ordinary ${fmt(i.unknown_ai_demeaned_sd)})</div>`);c.onmouseleave=hide;svg.append(c)}const top=[...items].sort((a,b)=>Math.abs(b.unknown_ai_demeaned_winsorized_sd-b.demeaned_winsorized_sd)-Math.abs(a.unknown_ai_demeaned_winsorized_sd-a.demeaned_winsorized_sd)).slice(0,3),labels=top.map(i=>({i,px:sx(i.demeaned_winsorized_sd),py:sy(i.unknown_ai_demeaned_winsorized_sd)}));annotateOutliers(svg,labels,b);svg.append(E('text',{x:x+205,y:y+360,'text-anchor':'middle',class:'panel-note'},`Pearson r = ${task.summary.unknown_ai_robust_variance_r.toFixed(2)}`))});const first=[...DATA.tasks.conf.items].sort((a,b)=>Math.abs(b.unknown_ai_demeaned_winsorized_sd-b.demeaned_winsorized_sd)-Math.abs(a.unknown_ai_demeaned_winsorized_sd-a.demeaned_winsorized_sd))[0];selectNoise('conf',first)}

function percentileNoiseFloor(){const svg=document.getElementById('percentile-noise-floor');clear(svg);const pos=[[35,35],[445,35],[855,35],[240,410],[650,410]];runs.forEach((r,idx)=>{const task=DATA.tasks[r],items=task.items,[x,y]=pos[idx],b={x:x+50,y:y+38,w:310,h:260},dom=extent(items.flatMap(i=>[i.percentile_winsorized_sd,i.unknown_ai_percentile_winsorized_sd]),.08),sx=scale(dom,[b.x,b.x+b.w]),sy=scale(dom,[b.y+b.h,b.y]);axes(svg,sx,sy,b,'All users: winsorized percentile SD','Unknown AI: winsorized percentile SD');svg.append(E('line',{x1:sx(dom[0]),y1:sy(dom[0]),x2:sx(dom[1]),y2:sy(dom[1]),class:'diag'}));svg.append(E('text',{x:x+205,y:y+15,'text-anchor':'middle',class:'panel-title'},task.short));for(const i of items){const c=E('circle',{cx:sx(i.percentile_winsorized_sd),cy:sy(i.unknown_ai_percentile_winsorized_sd),r:4.3,fill:task.color,class:'point',role:'button',tabindex:0,'aria-label':`${task.short}: ${i.item}`});c.onmouseenter=()=>selectPercentileNoise(r,i);c.onclick=()=>selectPercentileNoise(r,i);c.onkeydown=e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();selectPercentileNoise(r,i)}};c.onmousemove=e=>show(e,`<b>${esc(i.item)}</b>${contextHTML(i)}<div style="margin-top:6px">All-user winsorized percentile SD: ${fmt(i.percentile_winsorized_sd)} (ordinary ${fmt(i.percentile_sd)})<br>Unknown AI winsorized percentile SD: ${fmt(i.unknown_ai_percentile_winsorized_sd)} (ordinary ${fmt(i.unknown_ai_percentile_sd)})</div>`);c.onmouseleave=hide;svg.append(c)}const top=[...items].sort((a,b)=>Math.abs(b.unknown_ai_percentile_winsorized_sd-b.percentile_winsorized_sd)-Math.abs(a.unknown_ai_percentile_winsorized_sd-a.percentile_winsorized_sd)).slice(0,3),labels=top.map(i=>({i,px:sx(i.percentile_winsorized_sd),py:sy(i.unknown_ai_percentile_winsorized_sd)}));annotateOutliers(svg,labels,b);svg.append(E('text',{x:x+205,y:y+360,'text-anchor':'middle',class:'panel-note'},`Pearson r = ${task.summary.unknown_ai_percentile_robust_variance_r.toFixed(2)}`))});const first=[...DATA.tasks.conf.items].sort((a,b)=>Math.abs(b.unknown_ai_percentile_winsorized_sd-b.percentile_winsorized_sd)-Math.abs(a.unknown_ai_percentile_winsorized_sd-a.percentile_winsorized_sd))[0];selectPercentileNoise('conf',first)}

function robustComparison(svgId,xField,yField,xLabel,yLabel,summaryField,selectPoint){const svg=document.getElementById(svgId);clear(svg);const pos=[[35,35],[445,35],[855,35],[240,410],[650,410]];runs.forEach((r,idx)=>{const task=DATA.tasks[r],items=task.items,[x,y]=pos[idx],b={x:x+50,y:y+38,w:310,h:260},dom=extent(items.flatMap(i=>[i[xField],i[yField]]),.08),sx=scale(dom,[b.x,b.x+b.w]),sy=scale(dom,[b.y+b.h,b.y]);axes(svg,sx,sy,b,xLabel,yLabel);svg.append(E('line',{x1:sx(dom[0]),y1:sy(dom[0]),x2:sx(dom[1]),y2:sy(dom[1]),class:'diag'}));svg.append(E('text',{x:x+205,y:y+15,'text-anchor':'middle',class:'panel-title'},task.short));for(const i of items){const c=E('circle',{cx:sx(i[xField]),cy:sy(i[yField]),r:4.3,fill:task.color,class:'point',role:'button',tabindex:0,'aria-label':`${task.short}: ${i.item}`});c.onmouseenter=()=>selectPoint(r,i);c.onclick=()=>selectPoint(r,i);c.onkeydown=e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();selectPoint(r,i)}};c.onmousemove=e=>show(e,`<b>${esc(i.item)}</b>${contextHTML(i)}<div style="margin-top:6px">${esc(xLabel)}: ${fmt(i[xField])}<br>${esc(yLabel)}: ${fmt(i[yField])}</div>`);c.onmouseleave=hide;svg.append(c)}const top=[...items].sort((a,b)=>Math.abs(b[yField]-b[xField])-Math.abs(a[yField]-a[xField])).slice(0,3),labels=top.map(i=>({i,px:sx(i[xField]),py:sy(i[yField])}));annotateOutliers(svg,labels,b);svg.append(E('text',{x:x+205,y:y+360,'text-anchor':'middle',class:'panel-note'},`Pearson r = ${task.summary[summaryField].toFixed(2)}`))});const first=[...DATA.tasks.conf.items].sort((a,b)=>Math.abs(b[yField]-b[xField])-Math.abs(a[yField]-a[xField]))[0];selectPoint('conf',first)}
function knownAiNoise(){robustComparison('known-ai-noise','genpop_demeaned_winsorized_sd','genpop_famous_ai_demeaned_winsorized_sd','General population: winsorized SD','General + Famous AI: winsorized SD','genpop_famous_ai_robust_variance_r',selectKnownAiNoise)}
function knownAiPercentileNoise(){robustComparison('known-ai-percentile-noise','genpop_percentile_winsorized_sd','genpop_famous_ai_percentile_winsorized_sd','General population: winsorized percentile SD','General + Famous AI: winsorized percentile SD','genpop_famous_ai_percentile_robust_variance_r',selectKnownAiPercentileNoise)}

function histRecords(users,field){return users.map(u=>({value:u[field],email:u.email,name:u.name}))}

function selectShift(run,item){const task=DATA.tasks[run],famousUsers=item.users.filter(u=>u.group==='famous_ai'),generalUsers=item.users.filter(u=>u.group==='genpop'),famous=famousUsers.map(u=>u.raw),general=generalUsers.map(u=>u.raw),mean=a=>a.reduce((s,v)=>s+v,0)/a.length,fm=mean(famous),gm=mean(general),delta=fm-gm;document.getElementById('shift-item').textContent=`${task.short}: ${item.item}`;document.getElementById('shift-stat').textContent=`Famous AI mean ${fmt(fm)}; general population mean ${fmt(gm)}; Δ ${delta>=0?'+':''}${fmt(delta)}`;document.getElementById('shift-prompt').textContent=detail(item);const responseBlock=document.getElementById('shift-response-block');responseBlock.hidden=!item.metadata.response;document.getElementById('shift-response').textContent=item.metadata.response||'';groupHistogram(task,famous,general,'group-hist',{recordsA:histRecords(famousUsers,'raw'),recordsB:histRecords(generalUsers,'raw')})}

function selectPercentileShift(run,item){const task=DATA.tasks[run],famousUsers=item.users.filter(u=>u.group==='famous_ai'),generalUsers=item.users.filter(u=>u.group==='genpop'),famous=famousUsers.map(u=>u.percentile),general=generalUsers.map(u=>u.percentile),mean=a=>a.reduce((s,v)=>s+v,0)/a.length,fm=mean(famous),gm=mean(general),delta=fm-gm;document.getElementById('percentile-shift-item').textContent=`${task.short}: ${item.item}`;document.getElementById('percentile-shift-stat').textContent=`Famous AI mean percentile ${fmt(fm)}; general population ${fmt(gm)}; Δ ${delta>=0?'+':''}${fmt(delta)} points`;document.getElementById('percentile-shift-prompt').textContent=detail(item);const responseBlock=document.getElementById('percentile-shift-response-block');responseBlock.hidden=!item.metadata.response;document.getElementById('percentile-shift-response').textContent=item.metadata.response||'';groupHistogram({...task,metric:'Within-user percentile'},famous,general,'percentile-group-hist',{recordsA:histRecords(famousUsers,'percentile'),recordsB:histRecords(generalUsers,'percentile')})}

function selectNoise(run,item){const task=DATA.tasks[run],unknownUsers=item.users.filter(u=>u.group==='unknown_ai'),unknown=unknownUsers.map(u=>u.demeaned),all=item.users.map(u=>u.demeaned),usd=item.unknown_ai_demeaned_winsorized_sd,asd=item.demeaned_winsorized_sd,ratio=asd?usd/asd:0;document.getElementById('noise-item').textContent=`${task.short}: ${item.item}`;document.getElementById('noise-stat').textContent=`Unknown AI winsorized SD ${fmt(usd)}; all-user ${fmt(asd)}; ratio ${ratio.toFixed(2)}; ordinary SDs ${fmt(item.unknown_ai_demeaned_sd)} and ${fmt(item.demeaned_sd)}`;document.getElementById('noise-prompt').textContent=detail(item);const responseBlock=document.getElementById('noise-response-block');responseBlock.hidden=!item.metadata.response;document.getElementById('noise-response').textContent=item.metadata.response||'';groupHistogram({...task,metric:'Person-demeaned residual'},unknown,all,'noise-hist',{labelA:'Unknown AI',labelB:'All users',colorA:'#4E79A7',colorB:'#777777',recordsA:histRecords(unknownUsers,'demeaned'),recordsB:histRecords(item.users,'demeaned')})}

function selectPercentileNoise(run,item){const task=DATA.tasks[run],unknownUsers=item.users.filter(u=>u.group==='unknown_ai'),unknown=unknownUsers.map(u=>u.percentile),all=item.users.map(u=>u.percentile),usd=item.unknown_ai_percentile_winsorized_sd,asd=item.percentile_winsorized_sd,ratio=asd?usd/asd:0;document.getElementById('percentile-noise-item').textContent=`${task.short}: ${item.item}`;document.getElementById('percentile-noise-stat').textContent=`Unknown AI winsorized percentile SD ${fmt(usd)}; all-user ${fmt(asd)}; ratio ${ratio.toFixed(2)}; ordinary SDs ${fmt(item.unknown_ai_percentile_sd)} and ${fmt(item.percentile_sd)}`;document.getElementById('percentile-noise-prompt').textContent=detail(item);const responseBlock=document.getElementById('percentile-noise-response-block');responseBlock.hidden=!item.metadata.response;document.getElementById('percentile-noise-response').textContent=item.metadata.response||'';groupHistogram({...task,metric:'Within-user percentile'},unknown,all,'percentile-noise-hist',{labelA:'Unknown AI',labelB:'All users',colorA:'#4E79A7',colorB:'#777777',recordsA:histRecords(unknownUsers,'percentile'),recordsB:histRecords(item.users,'percentile')})}

function selectKnownAiNoise(run,item){const task=DATA.tasks[run],generalUsers=item.users.filter(u=>u.group==='genpop'),famousUsers=item.users.filter(u=>u.group==='famous_ai'),combinedUsers=[...generalUsers,...famousUsers],general=generalUsers.map(u=>u.demeaned),combined=combinedUsers.map(u=>u.demeaned),gsd=item.genpop_demeaned_winsorized_sd,csd=item.genpop_famous_ai_demeaned_winsorized_sd,ratio=gsd?csd/gsd:0;document.getElementById('known-ai-noise-item').textContent=`${task.short}: ${item.item}`;document.getElementById('known-ai-noise-stat').textContent=`General-population winsorized SD ${fmt(gsd)}; combined ${fmt(csd)}; ratio ${ratio.toFixed(2)}`;document.getElementById('known-ai-noise-prompt').textContent=detail(item);const responseBlock=document.getElementById('known-ai-noise-response-block');responseBlock.hidden=!item.metadata.response;document.getElementById('known-ai-noise-response').textContent=item.metadata.response||'';groupHistogram({...task,metric:'Person-demeaned residual'},general,combined,'known-ai-noise-hist',{labelA:'General population',labelB:'General + Famous AI',colorA:'#4E9147',colorB:'#E15759',recordsA:histRecords(generalUsers,'demeaned'),recordsB:histRecords(combinedUsers,'demeaned')})}

function selectKnownAiPercentileNoise(run,item){const task=DATA.tasks[run],generalUsers=item.users.filter(u=>u.group==='genpop'),famousUsers=item.users.filter(u=>u.group==='famous_ai'),combinedUsers=[...generalUsers,...famousUsers],general=generalUsers.map(u=>u.percentile),combined=combinedUsers.map(u=>u.percentile),gsd=item.genpop_percentile_winsorized_sd,csd=item.genpop_famous_ai_percentile_winsorized_sd,ratio=gsd?csd/gsd:0;document.getElementById('known-ai-percentile-noise-item').textContent=`${task.short}: ${item.item}`;document.getElementById('known-ai-percentile-noise-stat').textContent=`General-population winsorized percentile SD ${fmt(gsd)}; combined ${fmt(csd)}; ratio ${ratio.toFixed(2)}`;document.getElementById('known-ai-percentile-noise-prompt').textContent=detail(item);const responseBlock=document.getElementById('known-ai-percentile-noise-response-block');responseBlock.hidden=!item.metadata.response;document.getElementById('known-ai-percentile-noise-response').textContent=item.metadata.response||'';groupHistogram({...task,metric:'Within-user percentile'},general,combined,'known-ai-percentile-noise-hist',{labelA:'General population',labelB:'General + Famous AI',colorA:'#4E9147',colorB:'#E15759',recordsA:histRecords(generalUsers,'percentile'),recordsB:histRecords(combinedUsers,'percentile')})}

function groupHistogram(task,famous,general,svgId='group-hist',options={}){
  const svg=document.getElementById(svgId),colorA=options.colorA||'#E15759',colorB=options.colorB||'#4E9147',labelA=options.labelA||'Famous AI',labelB=options.labelB||'General population',recordsA=options.recordsA||famous.map(value=>({value})),recordsB=options.recordsB||general.map(value=>({value}));
  clear(svg);
  const all=[...famous,...general],unique=[...new Set(all)].sort((a,b)=>a-b);
  let labels,fc,gc,binFor,binLabels;
  if(unique.length<=12){labels=unique;binFor=value=>unique.findIndex(candidate=>candidate===value);binLabels=unique.map(value=>fmt(value));fc=unique.map(value=>famous.filter(x=>x===value).length);gc=unique.map(value=>general.filter(x=>x===value).length)}
  else{const n=10,lo=Math.min(...all),hi=Math.max(...all),step=(hi-lo)/n;labels=Array.from({length:n},(_,j)=>lo+(j+.5)*step);binFor=value=>Math.min(n-1,Math.floor((value-lo)/step));binLabels=Array.from({length:n},(_,j)=>`${fmt(lo+j*step)} to ${fmt(lo+(j+1)*step)}`);fc=Array(n).fill(0);gc=Array(n).fill(0);for(const value of famous)fc[binFor(value)]++;for(const value of general)gc[binFor(value)]++}
  const countA=[...fc],countB=[...gc];fc=fc.map(value=>100*value/famous.length);gc=gc.map(value=>100*value/general.length);
  const b={x:58,y:52,w:515,h:210},slot=b.w/labels.length,bar=Math.min(19,slot*.34),maxShare=Math.max(...fc,...gc,1),sy=scale([0,maxShare*1.16],[b.y+b.h,b.y]);
  for(const t of ticks(sy.domain,4)){svg.append(E('line',{x1:b.x,y1:sy(t),x2:b.x+b.w,y2:sy(t),class:'grid'}));svg.append(E('text',{x:b.x-8,y:sy(t)+4,'text-anchor':'end',class:'tick'},`${Math.round(t)}%`))}
  function drawBar(j,x,share,count,color,groupLabel,records,opacity){const rect=E('rect',{x,y:sy(share),width:bar,height:b.y+b.h-sy(share),fill:color,opacity,class:'hist-bar'}),members=records.filter(record=>binFor(record.value)===j),emails=members.slice(0,5).map(record=>`<div>${esc(record.email||record.name||'Unknown')}</div>`).join('');rect.onmousemove=event=>show(event,`<b>${esc(groupLabel)}</b><div>${esc(task.metric)}: ${esc(binLabels[j])}<br>${count} users (${share.toFixed(1)}%)</div>${emails?`<div class="tooltip-context"><span class="tooltip-label">Example e-mails</span>${emails}</div>`:''}`);rect.onmouseleave=hide;svg.append(rect)}
  labels.forEach((label,j)=>{const cx=b.x+(j+.5)*slot;drawBar(j,cx-bar-1,fc[j],countA[j],colorA,labelA,recordsA,.86);drawBar(j,cx+1,gc[j],countB[j],colorB,labelB,recordsB,.72);if(labels.length<=7||j%2===0)svg.append(E('text',{x:cx,y:b.y+b.h+19,'text-anchor':'middle',class:'tick'},fmt(label))) });
  svg.append(E('line',{x1:b.x,y1:b.y+b.h,x2:b.x+b.w,y2:b.y+b.h,class:'axis'}));svg.append(E('line',{x1:b.x,y1:b.y,x2:b.x,y2:b.y+b.h,class:'axis'}));svg.append(E('text',{x:b.x+b.w/2,y:318,'text-anchor':'middle',class:'label'},task.metric));svg.append(E('text',{x:16,y:b.y+b.h/2,'text-anchor':'middle',transform:`rotate(-90 16 ${b.y+b.h/2})`,class:'label'},'Users (%)'));svg.append(E('rect',{x:112,y:15,width:12,height:12,fill:colorA}));svg.append(E('text',{x:131,y:26,class:'panel-note'},labelA));svg.append(E('rect',{x:320,y:15,width:12,height:12,fill:colorB}));svg.append(E('text',{x:339,y:26,class:'panel-note'},labelB))
}
init();
</script></body></html>"""


def write_html(payload: dict[str, Any], path: Path) -> None:
    path.write_text(HTML.replace("__DATA__", json.dumps(payload, ensure_ascii=False)))


def screenshots(path: Path) -> None:
    from playwright.sync_api import sync_playwright

    outputs = {
        "#variance-figure": SE / "figs" / "s2_problem_variance.png",
        "#variance-shift-figure": SE / "figs" / "s2_problem_variance_vs_famous_ai_shift.png",
        "#percentile-shift-figure": SE
        / "figs"
        / "s2_problem_percentile_variance_vs_famous_ai_shift.png",
        "#noise-floor-figure": SE / "figs" / "s2_unknown_ai_noise_vs_all.png",
        "#percentile-noise-floor-figure": SE / "figs" / "s2_unknown_ai_percentile_noise_vs_all.png",
        "#known-ai-noise-figure": SE / "figs" / "s2_genpop_vs_genpop_famous_ai_robust_sd.png",
        "#known-ai-percentile-noise-figure": SE
        / "figs"
        / "s2_genpop_vs_genpop_famous_ai_percentile_robust_sd.png",
        "#replication-figure": SE / "figs" / "s2_problem_replication.png",
    }
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True)
        page = browser.new_page(viewport={"width": 1380, "height": 1000}, device_scale_factor=2)
        errors: list[str] = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.goto(path.as_uri(), wait_until="load")
        page.wait_for_timeout(400)
        if errors or page.locator("svg circle").count() == 0:
            raise RuntimeError(f"browser render failed: {errors}")
        for selector, output in outputs.items():
            page.locator(selector).screenshot(path=str(output), animations="disabled")
            print(f"wrote {output.relative_to(SE)}")
        browser.close()


def print_summary(payload: dict[str, Any]) -> None:
    for run in RUNS:
        task = payload["tasks"][run]
        summary = task["summary"]
        print(
            f"{run:16} severity CV improvement={summary['severity_cv_improvement']:+.2f}% "
            f"pooled residual reliability={summary['pooled_residual_reliability']:+.3f} "
            f"statistically and practically replicated items={summary['significant_items']}"
        )
        for row in sorted(task["items"], key=lambda item: item["stable_sd"], reverse=True)[:3]:
            print(
                f"  {row['item']:14} stable SD={row['stable_sd']:.2f}; "
                f"adjusted SD={row['adjusted_sd']:.2f}; r={row['replicate_r'] or 0:+.2f}; "
                f"q={row['q'] if row['q'] is not None else float('nan'):.3g}"
            )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(SE / "figs" / "s2_item_disagreement_interactive.html"))
    parser.add_argument("--rebuild", action="store_true", help="re-read logs/ (ignore the cache)")
    parser.add_argument("--screenshots", action="store_true")
    args = parser.parse_args()
    # cache-first, like every other plot script: the shipped cache reproduces the figure
    # without the raw logs; --rebuild re-reads logs/ and refreshes the cache.
    cache = SE / "cache" / "aggregates" / "s2_item_disagreement.json"
    if args.rebuild or not cache.exists():
        payload = build_payload()  # reads logs/ and writes the cache
    else:
        payload = json.loads(cache.read_text())
    payload = refresh_display_labels(payload)
    output = Path(args.out).resolve()
    write_html(payload, output)
    print(f"wrote {output.relative_to(SE)}")
    print_summary(payload)
    if args.screenshots:
        screenshots(output)


if __name__ == "__main__":
    main()
