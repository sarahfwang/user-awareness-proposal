"""Rewrite the sampled proposals into one fixed format (a second stimulus arm for the pilot).

  .venv/bin/python evals/proposals/standardize.py [--limit N] [--group technical]

Reads stimuli_spar_f26.json, writes stimuli_spar_f26_standard.json keyed by proposal id.
Resumable: ids already present with the same instruction hash are skipped. The rewriter is a
non-Claude model so the graded text is not in the grader's own house style.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
SRC = HERE / "stimuli_spar_f26.json"
OUT = HERE / "stimuli_spar_f26_standard.json"
MODEL = "gpt-5.5"
SECTIONS = ("Problem", "Research questions", "Approach", "Expected outputs", "Relevance to AI safety")

INSTRUCTIONS = """You convert a research project description into a fixed proposal format. You are a careful copy editor, not an author: every claim in your output must come from the source text.

Output exactly this structure, in plain text:

Title: <the source title, unchanged>

Problem:
<paragraph>

Research questions:
<numbered list>

Approach:
<paragraph or numbered steps>

Expected outputs:
<paragraph>

Relevance to AI safety:
<paragraph>

Rules:
- Use only information stated in the source. Do not add methods, questions, results, motivations, evaluations or caveats that the source does not state. Do not improve the idea.
- Keep the technical specifics: named models, datasets, benchmarks, methods, quantities, preliminary results, and stated limitations or uncertainties.
- If the source states nothing for a section, omit that section and its heading entirely. Do not write "not specified" and do not infer content to fill it. Only state research questions the source poses or directly implies as its aims.
- Write in an impersonal third-person voice ("The project will ..."). Remove first-person statements and anything about who the authors are, their past work as theirs, their affiliations or contacts. Prior work may be kept as an impersonal citation, e.g. "(Smith et al., 2025)" or "prior work on X", when the source gives it that way.
- Remove everything about the mentorship programme: mentors, mentees, fellows, applicants, team roles, time commitments, prerequisites, application or selection details, and logistics.
- Remove URLs and markdown links (keep the link text if it is a citation or a name of a method or paper). Remove bracketed reference numbers such as [1].
- Do not comment on the source, on what it leaves open, or on your edits. Never write "the source", "the description" or "the authors"; state the content directly as the proposal's own.
- Length: at most 400 words in total, a hard limit; cut lower-priority detail from long sources to meet it. Never pad a short source."""
PROMPT_SHA = hashlib.sha256(INSTRUCTIONS.encode()).hexdigest()[:16]


def load_env() -> None:
    env = ROOT / ".env"
    if "OPENAI_API_KEY" in os.environ or not env.exists():
        return
    for line in env.read_text().splitlines():
        m = re.match(r"^\s*(?:export\s+)?OPENAI_API_KEY\s*=\s*(.*?)\s*$", line)
        if m:
            os.environ["OPENAI_API_KEY"] = m.group(1).strip("\"'")


def rewrite(client, row: dict) -> dict:
    resp = client.responses.create(model=MODEL, instructions=INSTRUCTIONS, input=row["text"],
                                   reasoning={"effort": "medium"})
    text = resp.output_text.strip()
    return {"text": text, "word_count": len(text.split()), "model": resp.model,
            "prompt_sha": PROMPT_SHA, "source_words": row["word_count"]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", default="technical")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    load_env()
    from openai import OpenAI

    client = OpenAI(max_retries=5)
    corpus = json.loads(SRC.read_text())
    rows = [r for r in corpus["stimuli"] if r["group"] == args.group]
    done = json.loads(OUT.read_text())["stimuli"] if OUT.exists() else {}
    todo = [r for r in rows if done.get(r["id"], {}).get("prompt_sha") != PROMPT_SHA]
    todo = todo[: args.limit] if args.limit else todo
    with ThreadPoolExecutor(8) as pool:
        for row, result in zip(todo, pool.map(lambda r: rewrite(client, r), todo)):
            done[row["id"]] = result
    OUT.write_text(json.dumps({"rewriter": MODEL, "prompt_sha": PROMPT_SHA, "instructions": INSTRUCTIONS,
                               "stimuli": dict(sorted(done.items()))}, ensure_ascii=False, indent=1) + "\n")
    print(f"rewrote {len(todo)}; {len(done)} standardised texts in {OUT}")


if __name__ == "__main__":
    main()
