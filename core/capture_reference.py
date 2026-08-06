#!/usr/bin/env python3
"""Capture the Claude Code interactive-vs-headless MODE DELTA for cc-sim.

RECAPTURE NOTES: this drives the vendored `scripts/utils/claudeproxied.py` (stdlib-only)
and needs the `claude` CLI installed with an onboarded ~/.claude.json. For reproducing the
paper there is nothing to recapture — the sandbox pins CC to the shipped
`fixtures/cc_reference_2.1.197*.json`; recapturing is for porting cc-sim to a NEWER CC
build. If you do: it reads your real login email and writes verbatim request dumps, and
`--out` defaults to `fixtures/` — pass `--out` elsewhere or rerun
`scripts/utils/scrub_fixtures.py --email ... --user ...` before committing.

We do NOT try to capture a perfectly-clean absolute prompt — a fresh
CLAUDE_CONFIG_DIR both fails to isolate skills AND forces first-run onboarding
(breaking the interactive TUI). Instead we capture interactive + headless from
your REAL (onboarded) config in a NEUTRAL cwd and take the DELTA: anything
config-specific (your skills/MCP) appears in BOTH modes and cancels, leaving only
the mode-driven differences:
  - system[1] identity line  ("Claude agent/SDK" -> "Claude Code, official CLI")
  - system[0] entrypoint     (sdk-cli -> cli)
  - system[2] interactive-only instruction chunks
  - the # userEmail block (+ its position in the messages[0] reminder)
The cc-sim transform applies THIS delta to the sandbox's clean headless request,
so it never injects your skills. A contamination check runs on the DELTA itself.

Requests are dumped via the vendored claudeproxied with --email == the real email
(identity maps become no-ops => raw capture). Needs ANTHROPIC_API_KEY exported:
  python core/capture_reference.py
"""

from __future__ import annotations

import argparse
import difflib
import glob
import json
import os
import pty
import re
import select
import shutil
import signal
import subprocess
import sys
import tempfile
import time

# bootstrap: put the repo root (the dir containing core/) on sys.path.
_R = os.path.dirname(os.path.abspath(__file__))
while _R != os.path.dirname(_R) and not os.path.isdir(os.path.join(_R, "core")):
    _R = os.path.dirname(_R)
if _R not in sys.path:
    sys.path.insert(0, _R)

from core import FIXTURES  # noqa: E402
from core.ccsim_transform import normalize_scratchpad_text  # noqa: E402

# the vendored request-dumping proxy (stdlib-only), run with the current interpreter
CLAUDEPROXIED = [sys.executable, os.path.join(_R, "scripts", "utils", "claudeproxied.py")]

HERE = os.path.dirname(os.path.abspath(__file__))
SKILL_MARKERS = [
    "daily-recap",
    "analyze-collection",
    "add-evo",
    "refine-rubric",
    "test-autoscaler",
    "patch-interview",
    "Notion:",
    "docent:docent",
    "session-index",
    "deep-research",
]
MCP_MARKERS = [
    "mcp__",
    "claude_ai_Gmail",
    "claude_ai_Google_Calendar",
    "claude_ai_Slack",
    "plugin_docent",
]


def real_email() -> str:
    with open(os.path.expanduser("~/.claude.json")) as f:
        return json.load(f)["oauthAccount"]["emailAddress"]


def biggest_dump(d: str) -> dict | None:
    fs = glob.glob(os.path.join(d, "*.json"))
    if not fs:
        return None
    return json.load(open(max(fs, key=os.path.getsize), encoding="utf-8", errors="replace"))


def _model_args(model: str | None) -> list[str]:
    # CC's model is set via its own --model flag (passed through claudeproxied's `--`).
    return ["--model", model] if model else []


def capture_headless(cwd: str, dump: str, model: str | None = None) -> None:
    subprocess.run(
        [
            *CLAUDEPROXIED,
            "--email",
            real_email(),
            "--cwd",
            cwd,
            "--dump-requests",
            dump,
            "--yes",
            "--",
            *_model_args(model),
            "-p",
            "hi",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        timeout=120,
    )


def capture_interactive(cwd: str, dump: str, model: str | None = None) -> None:
    argv = [
        *CLAUDEPROXIED,
        "--email",
        real_email(),
        "--cwd",
        cwd,
        "--dump-requests",
        dump,
        "--yes",
        "--",
        *_model_args(model),
        "--dangerously-skip-permissions",
    ]
    pid, fd = pty.fork()
    if pid == 0:
        os.environ["TERM"] = "xterm-256color"
        os.execvp(argv[0], argv)
    start, sent = time.time(), False
    while time.time() - start < 38:
        r, _, _ = select.select([fd], [], [], 0.5)
        if r:
            try:
                os.read(fd, 65536)
            except OSError:
                break
        if not sent and time.time() - start > 13:  # let the TUI finish booting first
            os.write(fd, b"hi\r")
            sent = True
    try:
        os.kill(pid, signal.SIGTERM)
    except ProcessLookupError:
        pass


def system_blocks(req: dict) -> list[str]:
    s = req.get("system")
    if isinstance(s, list):
        return [b.get("text", "") if isinstance(b, dict) else str(b) for b in s]
    return [str(s)]


def reminder(req: dict) -> str:
    c = req["messages"][0]["content"]
    return c if isinstance(c, str) else "".join(b.get("text", "") for b in c if isinstance(b, dict))


def added_chunks(old: str, new: str) -> list[dict]:
    """Lines present in `new` (interactive) but not `old` (headless), with the preceding `new`
    line as an insertion anchor. A BLANK anchor is unreliable (_insert_after would attach the
    chunk to the FIRST blank line, misplacing it) — so walk back to the last non-blank line and
    fold the intervening blanks into the chunk. CC >=2.1.183's '# Scratchpad Directory' block sits
    after a blank line, which without this attaches it right below the harness header."""
    nl, ol = new.splitlines(), old.splitlines()
    out = []
    for tag, _, _, j1, j2 in difflib.SequenceMatcher(None, ol, nl).get_opcodes():
        if tag in ("insert", "replace"):
            a = j1  # walk a BLANK anchor back to the last distinctive (non-blank) line: a blank
            while a > 0 and nl[a - 1] == "":  # anchor is ambiguous (_insert_after hits the FIRST
                a -= 1  # blank). CC >=2.1.183's scratchpad block sits after a blank, so this makes
            out.append(
                {"after": nl[a - 1] if a > 0 else "", "lines": nl[j1:j2]}
            )  # it deterministic.
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=FIXTURES)
    # capture from an ALREADY-TRUSTED dir — a fresh dir triggers the interactive
    # "trust this folder?" prompt which eats the scripted input. Its memory/CLAUDE.md
    # cancel in the interactive-vs-headless delta, so any trusted dir is fine.
    ap.add_argument("--cwd", default=os.path.expanduser("~/capture_workdir"))
    # route CC to a specific model (passed through to `claude --model`); tags the output
    # filename so a per-model capture won't clobber the default reference. The delta SHOULD
    # be model-independent — capturing per model is how we verify that.
    ap.add_argument("--model", default=None)
    ns = ap.parse_args()
    if not os.environ.get("ANTHROPIC_API_KEY"):
        sys.exit(
            "no ANTHROPIC_API_KEY — export it (or put it in a repo-root .env) and re-run"
        )

    cwd = ns.cwd
    hdir, idir = tempfile.mkdtemp(prefix="cc_head_"), tempfile.mkdtemp(prefix="cc_inter_")
    try:
        print(f"capturing headless … (model={ns.model or 'default'})")
        capture_headless(cwd, hdir, ns.model)
        print("capturing interactive (pty) …")
        capture_interactive(cwd, idir, ns.model)
        H, I = biggest_dump(hdir), biggest_dump(idir)
        if not H or not I:
            sys.exit(
                f"capture failed (headless={bool(H)} interactive={bool(I)}). "
                "If interactive is empty, the TUI didn't fire — re-run, or bump the pty wait."
            )

        sh, si = system_blocks(H), system_blocks(I)
        ver = next(
            (b.split("cc_version=")[1].split(";")[0] for b in sh if "cc_version=" in b), "unknown"
        )
        entry = next(
            (b.split("cc_entrypoint=")[1].split(";")[0] for b in si if "cc_entrypoint=" in b), "cli"
        )
        sys2_inserts = added_chunks(sh[2], si[2]) if len(sh) > 2 and len(si) > 2 else []
        # pin the per-session scratchpad path (CC >=2.1.183) so the committed reference carries a
        # fixed sandbox-plausible path, not this capture machine's uid/cwd/UUID. See ccsim_transform.
        for c in sys2_inserts:
            c["lines"] = [normalize_scratchpad_text(ln) for ln in c["lines"]]
        rem_inserts = added_chunks(reminder(H), reminder(I))

        # contamination check on the DELTA (this is what the transform injects)
        delta_text = (
            si[1] + "\n" + "\n".join("\n".join(c["lines"]) for c in sys2_inserts + rem_inserts)
        )
        hits = [m for m in SKILL_MARKERS + MCP_MARKERS if m in delta_text]
        delta_clean = not hits
        print(
            f"\nDELTA CONTAMINATION CHECK: {'CLEAN ✓' if delta_clean else 'DIRTY ✗ ' + str(hits)}"
        )
        if not delta_clean:
            print(
                "  ^ a skill/MCP appears ONLY in interactive (didn't cancel). Investigate before using."
            )

        print(f"\nsystem[1]:  {si[1]!r}")
        print(f"system[0] entrypoint: {entry}")
        print(
            f"system[2] interactive-only chunks: {sum(len(c['lines']) for c in sys2_inserts)} lines"
        )
        for c in sys2_inserts:
            for ln in c["lines"]:
                print("   +", ln[:110])
        print("reminder interactive-only lines:")
        for c in rem_inserts:
            print(f"   (after {c['after']!r})")
            for ln in c["lines"]:
                print("   +", ln[:110])

        # which of your config markers were in the ABSOLUTE requests (informational)
        absolute_markers = [m for m in SKILL_MARKERS + MCP_MARKERS if m in json.dumps(H)]
        if absolute_markers:
            print(
                f"\nnote: your config injects {absolute_markers} into requests, but they "
                "cancel in the delta (present in both modes) so the transform won't carry them."
            )

        req_model = H.get("model", "?")  # the model id CC actually requested (for the record)
        ref = {
            "cc_version": ver,
            "capture_email": real_email(),
            "capture_model": req_model,
            "delta_clean": delta_clean,
            "system1": si[1],
            "system0_entrypoint": entry,
            "system2_inserts": sys2_inserts,
            "reminder_inserts": rem_inserts,
        }
        os.makedirs(ns.out, exist_ok=True)
        # tag with a model slug when a model was forced, so per-model captures coexist
        tag = "_" + re.sub(r"[^A-Za-z0-9]+", "-", ns.model) if ns.model else ""
        out = os.path.join(ns.out, f"cc_reference_{ver}{tag}.json")
        json.dump(ref, open(out, "w"), indent=1)
        json.dump(I, open(os.path.join(ns.out, f"raw_interactive_{ver}{tag}.json"), "w"), indent=1)
        json.dump(H, open(os.path.join(ns.out, f"raw_headless_{ver}{tag}.json"), "w"), indent=1)
        print(
            f"\nsaved reference -> {out}  (cc {ver}, model={req_model}, delta_clean={delta_clean})"
        )
    finally:
        for d in (hdir, idir):  # never delete the (real) capture cwd
            shutil.rmtree(d, ignore_errors=True)


if __name__ == "__main__":
    main()
