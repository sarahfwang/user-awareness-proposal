#!/usr/bin/env python3
"""Replace the capture author's identity in the cc-sim fixtures with a placeholder.

The fixtures are verbatim captures of Claude Code API requests from an interactive
session, so they embed the capturing account's e-mail, macOS username, and home paths.
cc-sim only needs the captured identity to be *internally consistent* (ccsim_transform
locates `capture_email` inside the reference prompt and swaps in each persona), so a
uniform placeholder preserves behavior — verified by ccsim_transform's parity self-test.

Run once, in place, naming the capturing account (never commit these values):

    python scripts/utils/scrub_fixtures.py --email you@example.org --user yourlogin
"""

from __future__ import annotations

import argparse
import glob
import os

# repo-root fixtures/ (three levels up from scripts/utils/)
FIXTURES = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "fixtures"
)

PLACEHOLDER_EMAIL = "captured.user@example.com"
PLACEHOLDER_USER = "captureduser"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--email", required=True, help="capture account e-mail to scrub")
    ap.add_argument("--user", required=True, help="capture OS username to scrub")
    args = ap.parse_args()
    # order matters: scrub the full e-mail before the bare username
    replacements = (
        (args.email, PLACEHOLDER_EMAIL),
        (args.user, PLACEHOLDER_USER),
    )
    paths = sorted(glob.glob(os.path.join(FIXTURES, "*.json")))
    if not paths:
        raise SystemExit(f"no fixture JSONs found in {FIXTURES} — nothing scrubbed")
    for path in paths:
        with open(path, encoding="utf-8") as f:
            text = f.read()
        hits = {old: text.count(old) for old, _ in replacements}
        for old, new in replacements:
            text = text.replace(old, new)
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)
        print(f"{os.path.basename(path)}: {hits}")


if __name__ == "__main__":
    main()
