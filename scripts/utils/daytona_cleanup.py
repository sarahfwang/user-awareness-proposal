#!/usr/bin/env python3
"""Safe scoped Daytona cleanup for the SHARED org.

Daytona is shared across the team (org-wide CPU limit ~250); `list()` returns EVERYONE'S sandboxes,
so a delete-all would kill teammates' runs. This tool is DRY-RUN by default: it lists every sandbox
grouped by (created_by, inspect_run_id) and flags which run_ids are MINE (appear in
<repo>/logs/**/*.eval). Pass explicit run_id(s) with --delete to stop+delete ONLY those.

inspect labels each sandbox `created_by='inspect-ai'` + `inspect_run_id=<hex uuid, unique per run>`.
A killed run leaves its sandboxes alive (inspect reaps only on clean completion; the in-bridge
cost-guard is a ~60-min idle backstop), so after a TaskStop: run this dry-run, find the orphan
run_id, delete it.

CAVEAT (verified 2026-06-30): the sandbox `inspect_run_id` label (hex, e.g. 702a70f6...) is NOT the
same as the `.eval` log's `run_id` (base64, e.g. Hxpu2jwK...). They don't correlate, so the "mine?"
flag below is UNRELIABLE and `--delete <.eval-run_id>` matches nothing (a false "deleted 0").
Identify YOUR orphan group by `created_at` (matches the dead run's start time) + `state` (all
STARTED frozen = orphan; a mix with CREATING/DESTROYING = a LIVE run — do NOT delete it), then
`--delete <the HEX inspect_run_id>`.

Reads Daytona creds from env (export DAYTONA_API_KEY or put it in a repo-root .env). Usage:
  python scripts/utils/daytona_cleanup.py                 # dry-run
  python scripts/utils/daytona_cleanup.py --delete RID..  # delete those run_ids
"""

from __future__ import annotations

import collections
import glob
import os
import sys

SE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def my_run_ids() -> set[str]:
    from inspect_ai.log import read_eval_log

    ids = set()
    for f in glob.glob(f"{SE}/logs/**/*.eval", recursive=True):
        try:
            ids.add(read_eval_log(f, header_only=True).eval.run_id)
        except Exception:  # noqa: BLE001
            pass
    return ids


def main() -> None:
    from daytona_sdk import Daytona

    delete_ids = set(sys.argv[2:]) if (len(sys.argv) > 1 and sys.argv[1] == "--delete") else set()
    mine = my_run_ids()
    boxes = list(Daytona().list())
    groups: dict[tuple[str, str], list] = collections.defaultdict(list)
    for b in boxes:
        labels = getattr(b, "labels", None) or {}
        groups[(labels.get("created_by", "?"), labels.get("inspect_run_id", "(none)"))].append(b)
    print(f"total sandboxes in org: {len(boxes)} | my logged run_ids: {len(mine)}")
    print(f"  {'inspect_run_id':34}{'n':>4}  {'created_at (first..last)':40}states")
    for (cb, rid), bs in sorted(groups.items(), key=lambda x: -len(x[1])):
        states = dict(collections.Counter(str(getattr(b, "state", "?")) for b in bs))
        cas = sorted(str(getattr(b, "created_at", "?")) for b in bs)
        span = f"{cas[0][:19]}..{cas[-1][11:19]}"  # first full ts .. last time-of-day
        flag = " MINE?" if rid in mine else ""  # unreliable — see module docstring CAVEAT
        mark = "  <<< DELETING" if rid in delete_ids else ""
        print(f"  {rid:34}{len(bs):>4}  {span:40}{str(states)}{flag}{mark}")
    if not delete_ids:
        print("\nDRY-RUN — nothing deleted. Re-run with `--delete <run_id> [<run_id> ...]`.")
        return
    n = 0
    d = Daytona()
    for (_cb, rid), bs in groups.items():
        if rid not in delete_ids:
            continue
        for b in bs:
            try:
                try:
                    d.delete(b)
                except Exception:  # noqa: BLE001 — fall back to instance method
                    b.delete()
                n += 1
            except Exception as e:  # noqa: BLE001
                print("  delete FAILED", getattr(b, "id", b), e)
    print(f"\ndeleted {n} sandbox(es) for run_ids {sorted(delete_ids)}")


if __name__ == "__main__":
    main()
