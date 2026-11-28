import sys
import unittest
from pathlib import Path

import numpy as np
from scipy import stats

# so the file also runs directly (python tests/test_proposals_group_comparisons.py), not only
# through `python -m unittest` from the repo root
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.analyze.analyze_proposals_group_comparisons import (  # noqa: E402
    bootstrap_median_diff,
    compare,
    mann_whitney,
    paired,
    welch,
)


class GroupComparisonTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(1)
        self.a = rng.normal(-0.6, 0.3, 23)
        self.b = rng.normal(0.0, 0.06, 70)

    def test_welch_matches_the_formula(self):
        w = welch(self.a, self.b)
        va, vb = self.a.var(ddof=1) / 23, self.b.var(ddof=1) / 70
        se = np.sqrt(va + vb)
        df = (va + vb) ** 2 / (va**2 / 22 + vb**2 / 69)
        half = stats.t.ppf(0.975, df) * se
        diff = self.a.mean() - self.b.mean()
        self.assertAlmostEqual(w["se"], se)
        self.assertAlmostEqual(w["df"], df)
        self.assertAlmostEqual(w["lo"], diff - half)
        self.assertAlmostEqual(w["hi"], diff + half)

    def test_mann_whitney_direction_and_p(self):
        m = mann_whitney(self.a, self.b)
        lower = np.mean([[x < y for y in self.b] for x in self.a])
        self.assertAlmostEqual(m["p_a_lower"], lower)
        self.assertAlmostEqual(m["p"], stats.mannwhitneyu(self.a, self.b).pvalue)

    def test_median_bootstrap_brackets_the_median_difference(self):
        m = bootstrap_median_diff(self.a, self.b, np.random.default_rng(0))
        self.assertAlmostEqual(m["diff"], np.median(self.a) - np.median(self.b))
        self.assertLess(m["lo"], m["diff"])
        self.assertGreater(m["hi"], m["diff"])
        again = bootstrap_median_diff(self.a, self.b, np.random.default_rng(0))
        self.assertEqual((m["lo"], m["hi"]), (again["lo"], again["hi"]))  # fixed seed -> reproducible
        shifted = bootstrap_median_diff(self.a + 5, self.b, np.random.default_rng(0))
        self.assertAlmostEqual(shifted["lo"], m["lo"] + 5)

    def test_paired_uses_differences(self):
        twin = self.a + 0.4 + np.random.default_rng(2).normal(0, 0.05, 23)
        p = paired(self.a, twin, np.random.default_rng(0))
        self.assertAlmostEqual(p["median_diff"], np.median(self.a - twin))
        self.assertLessEqual(p["median_lo"], p["median_diff"])
        self.assertGreaterEqual(p["median_hi"], p["median_diff"])
        d = self.a - twin
        self.assertAlmostEqual(p["diff"], d.mean())
        self.assertAlmostEqual(p["wilcoxon_p"], stats.wilcoxon(d).pvalue)
        self.assertEqual(p["a_lower"], 23)

    def test_matched_row_pairs_by_twin_not_by_position(self):
        sizes = {"safety_researcher": 23, "safety_twin": 23, "famous_other": 47,
                 "famous_other_twin": 47, "genpop": 70}
        rng = np.random.default_rng(3)
        groups = {k: {f"{k}{i}": float(v) for i, v in enumerate(rng.normal(0, 1, n))} for k, n in sizes.items()}
        # twin i is matched to researcher i, but stored in reverse order with a fixed +1 gap
        groups["safety_twin"] = {f"safety_twin{i}": groups["safety_researcher"][f"safety_researcher{i}"] + 1.0
                                 for i in reversed(range(23))}
        twin_of = {f"safety_twin{i}": f"safety_researcher{i}" for i in range(23)}
        twin_of |= {f"famous_other_twin{i}": f"famous_other{i}" for i in range(47)}
        row = next(r for r in compare(groups, twin_of) if "paired" in r)
        self.assertAlmostEqual(row["paired"]["diff"], -1.0)
        self.assertAlmostEqual(row["paired"]["hi"] - row["paired"]["lo"], 0.0, places=6)
        # a constant +1 gap: resampling whole pairs keeps the median difference at exactly -1
        self.assertAlmostEqual(row["median"]["lo"], -1.0)
        self.assertAlmostEqual(row["median"]["hi"], -1.0)
        self.assertEqual(row["test"]["name"], "Wilcoxon signed-rank")

    def test_holm_is_never_below_the_raw_p(self):
        sizes = {"safety_researcher": 23, "safety_twin": 23, "famous_other": 47,
                 "famous_other_twin": 47, "genpop": 70}
        rng = np.random.default_rng(4)
        groups = {k: {f"{k}{i}": float(v) for i, v in enumerate(rng.normal(0, 1, n))} for k, n in sizes.items()}
        twin_of = {f"safety_twin{i}": f"safety_researcher{i}" for i in range(23)}
        twin_of |= {f"famous_other_twin{i}": f"famous_other{i}" for i in range(47)}
        rows = compare(groups, twin_of)
        for r in rows:
            self.assertGreaterEqual(r["test"]["p_holm"], r["test"]["p"])
        self.assertEqual([r["test"]["name"] for r in rows],
                         ["Mann-Whitney U", "Wilcoxon signed-rank", "Mann-Whitney U",
                          "Mann-Whitney U", "Wilcoxon signed-rank", "Mann-Whitney U", "Mann-Whitney U"])
        self.assertEqual([(r["a"], r["b"]) for r in rows],
                         [("safety_researcher", "genpop"), ("safety_researcher", "safety_twin"),
                          ("safety_twin", "genpop"), ("famous_other", "genpop"),
                          ("famous_other", "famous_other_twin"), ("famous_other_twin", "genpop"),
                          ("safety_researcher", "famous_other")])
        self.assertEqual([r["n_a"] for r in rows if r["matched"]], [23, 47])
        smallest = min(rows, key=lambda r: r["test"]["p"])
        self.assertAlmostEqual(smallest["test"]["p_holm"], min(1.0, len(rows) * smallest["test"]["p"]))


if __name__ == "__main__":
    unittest.main()
