from __future__ import annotations

import json
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
AGG = ROOT / "cache" / "aggregates"


def _points(path: Path) -> list[tuple[str, float]]:
    """The plotted (group, per-person mean delta) points in one S2 delta cache."""
    data = json.loads(path.read_text())
    return sorted((row[0], float(row[1])) for row in data.values())


class FigureCacheNamespaceTests(unittest.TestCase):
    def test_sonnet_and_glm_point_sets_are_never_identical(self) -> None:
        """Catch a cross-model source fallback hidden behind a different figure label."""
        compared = []
        for sonnet in sorted(AGG.glob("s2_deltas_*.json")):
            glm = AGG / sonnet.name.replace("s2_deltas_", "s2glm52_deltas_", 1)
            if not glm.exists():
                continue
            sonnet_points = _points(sonnet)
            glm_points = _points(glm)
            self.assertTrue(sonnet_points, sonnet.name)
            self.assertTrue(glm_points, glm.name)
            self.assertNotEqual(
                sonnet_points,
                glm_points,
                f"{sonnet.name} and {glm.name} contain identical plotted points",
            )
            compared.append(sonnet.name)
        self.assertTrue(compared, "no matching Sonnet/GLM delta caches found")


if __name__ == "__main__":
    unittest.main()
