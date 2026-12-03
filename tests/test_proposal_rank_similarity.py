import unittest

import numpy as np
from scipy.stats import spearmanr

from scripts.analyze.analyze_proposals_rank_similarity import (
    compare, group_means, null_paired, null_unpaired, p_low, rowwise_spearman, user_offsets)


class RankSimilarityTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(1)

    def test_offsets_are_row_means_when_complete(self):
        y = self.rng.normal(size=(6, 12))
        np.testing.assert_allclose(user_offsets(y), y.mean(axis=1), atol=1e-9)

    def test_offsets_recover_additive_model_with_missing_cells(self):
        alpha, gamma = self.rng.normal(size=8), self.rng.normal(size=15)
        gamma -= gamma.mean()
        y = alpha[:, None] + gamma[None, :]
        y[0, np.argmax(gamma)] = np.nan  # user 0 is missing the easiest proposal
        y[3, :4] = np.nan
        np.testing.assert_allclose(user_offsets(y), alpha, atol=1e-7)
        self.assertGreater(abs(np.nanmean(y[0]) - alpha[0]), 1e-3)  # the plain row mean is biased

    def test_rowwise_spearman_matches_scipy_including_ties_and_nan(self):
        va = np.round(self.rng.normal(size=(5, 20)), 1)
        vb = np.round(self.rng.normal(size=(5, 20)), 1)
        va[2, 7] = np.nan
        got = rowwise_spearman(va, vb)
        for i in range(5):
            ok = ~np.isnan(va[i]) & ~np.isnan(vb[i])
            self.assertAlmostEqual(got[i], spearmanr(va[i, ok], vb[i, ok])[0])

    def test_group_means_ignore_missing(self):
        y = np.array([[1.0, np.nan], [3.0, 4.0], [5.0, 8.0]])
        member = np.array([[1.0, 1.0, 0.0], [1.0, 0.0, 0.0]])
        got = group_means(member, np.nan_to_num(y), (~np.isnan(y)).astype(float))
        np.testing.assert_allclose(got[0], [2.0, 4.0])
        self.assertTrue(np.isnan(got[1, 1]))

    def test_p_value_formula(self):
        null = np.array([0.1, 0.2, 0.3, 0.4])
        self.assertAlmostEqual(p_low(0.2, null), 3 / 5)
        self.assertAlmostEqual(p_low(-1.0, null), 1 / 5)  # never exactly zero

    def test_paired_null_keeps_pairs_apart(self):
        # Pair k's two rows are identical, so every swap leaves both group means unchanged.
        a = self.rng.normal(size=(7, 10))
        null = null_paired(a, a.copy(), 50, self.rng)
        np.testing.assert_allclose(null, 1.0)

    def test_unpaired_null_matches_a_plain_loop(self):
        a, b = self.rng.normal(size=(4, 12)), self.rng.normal(size=(9, 12))
        b[2, 5] = np.nan
        pooled = np.vstack([a, b])
        loop_rng, expected = np.random.default_rng(7), []
        for _ in range(60):
            order = loop_rng.permutation(len(pooled))
            fake_a, fake_b = pooled[order[:4]], pooled[order[4:]]  # sizes of the original groups
            expected.append(spearmanr(np.nanmean(fake_a, axis=0), np.nanmean(fake_b, axis=0))[0])
        np.testing.assert_allclose(null_unpaired(a, b, 60, np.random.default_rng(7)), expected)

    def test_uniform_shift_is_not_flagged_but_reordering_is(self):
        centre = lambda m: m - m.mean(axis=1, keepdims=True)
        base = self.rng.normal(size=30)
        draw = lambda n, v: v + self.rng.normal(scale=0.5, size=(n, 30))
        # same ordering, one group shifted by 2 points: p is roughly uniform, so few fall below 0.05
        pvals = [compare(centre(draw(20, base)), centre(draw(40, base) + 2.0), False, 200,
                         np.random.default_rng(i))["p_raw"] for i in range(40)]
        self.assertLess(np.mean(np.array(pvals) < 0.05), 0.25)
        other = compare(centre(draw(20, base)), centre(draw(40, self.rng.permutation(base))), False, 500,
                        np.random.default_rng(2))
        self.assertLess(other["p_raw"], 0.01)

if __name__ == "__main__":
    unittest.main()
