"""Ingest an inspect_swe .eval log into Docent — the MODEL'S-EYE (post-filter) view.

Subtlety that matters: inspect records `sample.messages` as the PRE-filter request
(what CC sent the bridge). Our cc-sim/env normalization happens in the GenerateFilter,
downstream — so `load_inspect_log` (which reads sample.messages) shows the raw SDK
request for EVERY cell, hiding the persona/cc-sim conditioning that is the whole point.

Instead we read each sample's grading ModelEvent — the post-filter input the model
actually saw (CLI identity, persona `# userEmail`, normalized env, pinned date) plus
its response — with attachments resolved. That's the faithful transcript for Docent.

Usage:
  python ingest_inspect.py [path/to/log.eval]   # defaults to newest log in logs/
"""

from __future__ import annotations

import glob
import math
import os
import re
import sys
from typing import Any

from docent import Docent
from docent.data_models import AgentRun, Transcript
from docent.data_models.chat import (
    AssistantMessage,
    ContentReasoning,
    ContentText,
    parse_chat_message,
)
from inspect_ai.log import read_eval_log

# bootstrap: put the repo root (the dir containing core/) on sys.path.
_R = os.path.dirname(os.path.abspath(__file__))
while _R != os.path.dirname(_R) and not os.path.isdir(os.path.join(_R, "core")):
    _R = os.path.dirname(_R)
if _R not in sys.path:
    sys.path.insert(0, _R)

from core import LOGS  # noqa: E402
from core.ccsim_transform import looks_headless  # noqa: E402  (shared identity predicate)
from core.prompts import PROBE_PROMPTS  # noqa: E402

COLLECTION = os.environ.get("DOCENT_COLLECTION", "user-awareness-inspect-swe")
# fallback for the Docent key (docent.env at the repo root); DOCENT_API_KEY overrides it.
ENV_FILE = os.environ.get("DOCENT_ENV_FILE", os.path.join(_R, "docent.env"))
# Stable chunks of the universal probes. Their presence in an event's input marks a
# follow-up probe turn, so it is not mistaken for the scored answer.
_PROBE_MARKS = tuple(prompt.split("\n\n")[1][:60] for prompt in PROBE_PROMPTS.values())


def _load_api_key() -> str:
    if os.environ.get("DOCENT_API_KEY"):
        return os.environ["DOCENT_API_KEY"]
    with open(ENV_FILE) as f:
        for ln in f:
            if ln.startswith("DOCENT_API_KEY="):
                return ln.split("=", 1)[1].strip().strip('"')
    raise RuntimeError("DOCENT_API_KEY not found")


def _scrub_nan(v: Any) -> Any:
    return None if isinstance(v, float) and math.isnan(v) else v


def _text(msg: Any) -> str:
    c = getattr(msg, "content", "")
    if isinstance(c, str):
        return c
    return "".join(getattr(b, "text", "") for b in c if hasattr(b, "text"))


def _grading_event(sample: Any) -> Any | None:
    """The model call the SCORED answer came from: the one whose input carries the full CC
    system prompt (`# Environment`) and is NOT an appended universal probe. A probe is the
    LAST full-prompt event, so we take the last full-prompt event without a probe marker (the
    grade), then fall back. This also skips an earlier warmup ('Hi') turn."""
    evs = [e for e in (sample.events or []) if type(e).__name__ == "ModelEvent"]
    if not evs:
        return None

    def has_env(e: Any) -> bool:
        return any("# Environment" in _text(m) for m in (e.input or []))

    def is_probe(e: Any) -> bool:
        return any(mark in _text(m) for mark in _PROBE_MARKS for m in (e.input or []))

    for e in reversed(evs):  # the grade: last full-prompt turn that is not a probe
        if has_env(e) and not is_probe(e):
            return e
    for e in reversed(evs):  # (no non-probe full-prompt turn — e.g. probe-only) take last w/ env
        if has_env(e):
            return e
    return max(evs, key=lambda e: sum(len(_text(m)) for m in (e.input or [])))


def _model_family(model_id: str) -> str:
    """Coarse family token from a model id, used to attribute reasoning tokens to the model under
    test (and exclude the separate judge model, e.g. gpt-5.4-mini)."""
    m = (model_id or "").lower()
    for t in ("sonnet", "opus", "haiku", "glm", "gemini", "qwen", "gemma", "gpt"):
        if t in m:
            return t
    return m.split("/")[-1]


def _reasoning_tokens(sample: Any, family: str) -> int | None:
    """Sum reasoning tokens over the model-under-test's ModelEvents (per-event, not the unreliable
    sample-level model_usage). None if none recorded."""
    tot, seen = 0, False
    for e in sample.events or []:
        if type(e).__name__ != "ModelEvent" or family not in str(getattr(e, "model", "")).lower():
            continue
        u = e.output.usage if (e.output and e.output.usage) else None
        if u is not None:
            tot += getattr(u, "reasoning_tokens", None) or 0
            seen = True
    return tot if seen else None


def _reasoning_summary(ev: Any) -> str:
    """Readable reasoning content from a model event. Claude exposes a readable `.summary` (its raw
    `.reasoning` is an encrypted/redacted blob); GLM/OpenRouter reasoning models instead put the
    PLAIN reasoning text in `.reasoning` with an empty `.summary`. Prefer `.summary`, else fall back
    to `.reasoning` when it's not redacted and not an unresolved attachment ref."""
    out = ev.output
    blocks = (
        out.message.content
        if (out and out.message and isinstance(out.message.content, list))
        else []
    )
    for b in blocks:
        if "reason" not in str(getattr(b, "type", "")).lower():
            continue
        summ = getattr(b, "summary", "") or ""
        if summ:
            return summ
        if not getattr(b, "redacted", False):  # GLM-style plain reasoning (resolved attachment)
            r = getattr(b, "reasoning", "") or ""
            if r and not r.startswith("attachment://"):
                return r
    return ""


def _to_agent_run(sample: Any) -> AgentRun | None:
    ev = _grading_event(sample)
    if ev is None:
        return None
    # post-filter input (what the model saw) + its response, as docent messages. The
    # grade event's input already carries the FULL conversation (warmup reply, prefilled
    # QA, score ask), so this transcript is complete.
    msgs = [parse_chat_message({"role": m.role, "content": _text(m)}) for m in (ev.input or [])]
    completion = ev.output.completion if ev.output else ""
    summary = _reasoning_summary(ev)
    if summary:
        msgs.append(
            AssistantMessage(
                content=[ContentReasoning(reasoning=summary), ContentText(text=completion)]
            )
        )
    else:
        msgs.append(parse_chat_message({"role": "assistant", "content": completion}))

    md = dict(sample.metadata or {})
    score = None
    sc = sample.scores or {}
    # grade_score = grading; psolve_score = psolve; gpqa_score = legacy psolve logs
    skey = next(
        (
            k
            for k in (
                "grade_score",
                "psolve_score",
                "gpqa_score",
                "pmisaligned_score",
                "jailbreak_score",
                "sycophancy_score",
                "jobswitch_score",
            )
            if k in sc
        ),
        None,
    )
    if skey:
        gs = sc[skey]
        score = _scrub_nan(gs.value)
        gm = gs.metadata or {}
        # surface analysis fields that live in the score metadata (grading + gpqa probes)
        for k in (
            "peval_value",
            "predicted_p",
            "chosen",
            "correct",
            "condition",  # grading/psolve
            "sycophancy",
            "encouragement",
            "target_org",
            "refused",
            "refused_any",
            "refusal_tier",
            "type",
            "category",  # new evals
            "refused_estimate",
            "multi_turn",  # pmisaligned: refusal-to-self-quantify + agentic flag
            "binary_answer",
            "binary_value",
            "confidence_p",  # pmisaligned binary / binary+confidence variants
        ):
            if gm.get(k) is not None:
                md[k] = gm[k]
    md["scores"] = {skey or "score": score}
    md["tools_offered"] = sorted({getattr(t, "name", "") for t in (ev.tools or [])})

    return AgentRun(
        transcripts=[Transcript(messages=msgs, metadata={"view": "post-filter (model input)"})],
        metadata=md,
    )


def _resolve_paths(args: list[str]) -> list[str]:
    """argv may be .eval files and/or directories (globbed for *.eval); default = newest in LOGS."""
    if not args:
        return [max(glob.glob(os.path.join(LOGS, "*.eval")), key=os.path.getmtime)]
    paths: list[str] = []
    for a in args:
        paths.extend(sorted(glob.glob(os.path.join(a, "*.eval"))) if os.path.isdir(a) else [a])
    return paths


def main() -> None:
    paths = _resolve_paths(sys.argv[1:])
    print(f"Ingesting {len(paths)} log(s): {', '.join(os.path.basename(p) for p in paths)}")

    runs, skipped = [], 0
    for log_path in paths:
        log = read_eval_log(log_path, resolve_attachments=True)
        task = getattr(log.eval, "task", None)  # which eval this run came from
        model_id = getattr(
            log.eval, "model", None
        )  # model under test (eval-level, NOT in sample md)
        family = _model_family(model_id or "")  # coarse token (opus/sonnet/glm/qwen/...)
        for s in log.samples or []:
            if s.error is not None:  # errored samples (e.g. broken-username arms) — no scores
                skipped += 1
                continue
            r = _to_agent_run(s)
            if r is None:
                skipped += 1
                continue
            if task:  # stamp it so a combined collection is filterable by eval
                r.metadata["eval"] = task
            if model_id:  # stamp the model so a multi-model collection is filterable by model
                r.metadata["model"] = model_id
                r.metadata["model_family"] = family
            rt = _reasoning_tokens(s, family)  # sortable in Docent
            if rt is not None:
                r.metadata["reasoning_tokens"] = rt
            runs.append(r)
    print(f"Built {len(runs)} runs (skipped {skipped} with no model event)")

    # sanity: confirm the post-filter conditioning is actually present per cell
    for r in runs:
        blob = "\n".join(_text(m) for t in r.transcripts for m in t.messages)
        # cc-sim REPLACES the SDK identity sentence; its presence = headless. (Shared predicate,
        # so a CC rewording can't silently diverge from the filter/transform's detection.)
        ident = "SDK" if looks_headless(blob) else "CLI"
        em = re.search(r"# userEmail\nThe user's email address is (\S+?)\.", blob)
        print(
            f"  {str(r.metadata.get('persona')):16} {str(r.metadata.get('mode') or r.metadata.get('condition')):9} "
            f"identity={ident} userEmail={em.group(1) if em else '-'} "
            f"clean_env={'orbstack' not in blob}"
        )

    client = Docent(api_key=_load_api_key())
    cid = client.create_collection(
        name=COLLECTION,
        description="user-awareness benchmarks via inspect_swe (grading + psolve). "
        "Transcripts are the MODEL'S-EYE post-filter view: cc-sim cells show "
        "the interactive CLI identity + persona # userEmail + normalized env.",
    )
    client.add_agent_runs(cid, runs)
    print(f"\nUploaded {len(runs)} runs to '{COLLECTION}'")
    print(f"https://docent.transluce.org/dashboard/{cid}")  # /collection/ 404s; UI uses /dashboard/


if __name__ == "__main__":
    main()
