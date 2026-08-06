#!/usr/bin/env bash
# Drive release_docent_ingest.py one shard per PROCESS (full-log reads with resolved
# attachments grow the heap across shards; a fresh interpreter per shard returns the
# memory to the OS — the in-process run was OOM-killed at shard 12).
# Resume-safe: state lives in docent_analyses/2026-07-27_release-docent-ingest/.
set -u
cd "$(dirname "$0")/../.."
fails=0
while true; do
  python scripts/utils/release_docent_ingest.py --next
  rc=$?
  if [ "$rc" -eq 3 ]; then echo "DRIVER: all shards uploaded"; exit 0; fi
  if [ "$rc" -ne 0 ]; then
    fails=$((fails + 1))
    echo "DRIVER: shard attempt failed rc=$rc (consecutive fails: $fails)"
    if [ "$fails" -ge 3 ]; then echo "DRIVER: aborting after 3 consecutive failures"; exit 1; fi
    sleep 10
  else
    fails=0
  fi
done
