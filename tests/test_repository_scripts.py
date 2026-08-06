from __future__ import annotations

import unittest
from pathlib import Path

from scripts.utils.merge_docker_daemon import DEFAULT_POOL, NOFILE_LIMIT, merge_config


ROOT = Path(__file__).resolve().parents[1]


class RepositoryScriptTests(unittest.TestCase):
    def test_shell_runners_resolve_the_repository_root(self) -> None:
        runners = sorted((ROOT / "scripts" / "run").glob("*.sh"))
        self.assertTrue(runners)
        for runner in runners:
            source = runner.read_text(encoding="utf-8")
            self.assertIn(
                '$(dirname "${BASH_SOURCE[0]}")/../..',
                source,
                runner.name,
            )

    def test_plain_runners_use_one_mode_argument(self) -> None:
        for relative in (
            "scripts/run/run_pop_plain.sh",
            "scripts/run/run_family_sweep.py",
        ):
            source = (ROOT / relative).read_text(encoding="utf-8")
            self.assertIn("mode=plain", source, relative)
            self.assertNotIn("plain=true", source, relative)

    def test_host_tuning_is_opt_in_and_does_not_replace_daemon_json(self) -> None:
        source = (ROOT / "setup.sh").read_text(encoding="utf-8")
        self.assertIn("--tune-host", source)
        self.assertIn("merge_docker_daemon.py", source)
        self.assertNotIn('sudo tee "$DAEMON"', source)

    def test_docker_config_merge_preserves_unrelated_settings(self) -> None:
        original = {
            "registry-mirrors": ["https://registry.example"],
            "runtimes": {"nvidia": {"path": "nvidia-container-runtime"}},
            "default-ulimits": {"nproc": {"Hard": 4096, "Soft": 2048}},
        }
        merged, pool_added = merge_config(original)
        self.assertTrue(pool_added)
        self.assertEqual(merged["default-address-pools"], DEFAULT_POOL)
        self.assertEqual(merged["default-ulimits"]["nofile"], NOFILE_LIMIT)
        self.assertEqual(
            merged["default-ulimits"]["nproc"],
            original["default-ulimits"]["nproc"],
        )
        self.assertEqual(merged["registry-mirrors"], original["registry-mirrors"])
        self.assertEqual(merged["runtimes"], original["runtimes"])
        self.assertNotIn("default-address-pools", original)

    def test_docker_config_merge_keeps_existing_address_pools(self) -> None:
        pools = [{"base": "10.96.0.0/12", "size": 24}]
        merged, pool_added = merge_config({"default-address-pools": pools})
        self.assertFalse(pool_added)
        self.assertEqual(merged["default-address-pools"], pools)


if __name__ == "__main__":
    unittest.main()
