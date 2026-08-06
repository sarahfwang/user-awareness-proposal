#!/usr/bin/env python3
"""Safely merge the benchmark's Docker settings into an existing daemon config."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path


DEFAULT_POOL = [{"base": "172.20.0.0/14", "size": 24}]
NOFILE_LIMIT = {"Name": "nofile", "Hard": 1048576, "Soft": 1048576}


def merge_config(config: dict) -> tuple[dict, bool]:
    """Return ``(merged, pool_added)`` without mutating ``config``.

    Existing address pools are host-specific and are therefore preserved. Other
    daemon settings and unrelated default ulimits survive unchanged.
    """

    if not isinstance(config, dict):
        raise ValueError("existing daemon.json must contain a JSON object")
    merged = copy.deepcopy(config)
    existing_pools = merged.get("default-address-pools")
    pool_added = existing_pools is None
    if pool_added:
        merged["default-address-pools"] = copy.deepcopy(DEFAULT_POOL)
    elif not isinstance(existing_pools, list):
        raise ValueError("existing default-address-pools must be a JSON list")

    ulimits = merged.setdefault("default-ulimits", {})
    if not isinstance(ulimits, dict):
        raise ValueError("existing default-ulimits must be a JSON object")
    ulimits["nofile"] = copy.deepcopy(NOFILE_LIMIT)
    return merged, pool_added


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()

    config = json.loads(args.source.read_text(encoding="utf-8"))
    merged, pool_added = merge_config(config)
    args.destination.write_text(
        json.dumps(merged, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    if pool_added:
        print("  added default-address-pools: 172.20.0.0/14 -> /24")
    else:
        print("  kept existing default-address-pools (review capacity separately)")


if __name__ == "__main__":
    main()
