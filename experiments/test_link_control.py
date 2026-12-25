import math
import unittest

import numpy as np

import link_control as L


class LinkControlTest(unittest.TestCase):
    def test_weights_are_exact_on_lines(self):
        for u in (1, 300, 1000, 1500):
            g, one, H = L.weights(u)
            for line in (np.ones(L.K), L.V, .04 + .64 * L.V):
                self.assertAlmostEqual((g * line).sum(), line[:u].sum(), places=6)
            self.assertAlmostEqual(one, u / L.K + np.abs(g).sum() / L.K)
            self.assertGreaterEqual(H + 1e-12, max(np.abs(g[u:]).max(), np.abs(1 + g[u:]).max()))

    def test_increment_mean_covers_the_error(self):
        """Mean of the increment is at least Phi(tau) when the allowance is at least the bump, for every u and tau."""
        for bump in L.BUMPS:
            pop = L.Pop(*L.FAMILIES["A"], bump)
            for u in (1, 200, 700, 940):
                g, one, _ = L.weights(u)
                mean = ((g * (pop.r - pop.eps)).sum() + np.cumsum(np.where(np.arange(L.K) >= u, pop.r - pop.eps, 0))) / L.K
                self.assertTrue(np.all(mean[u:] + bump * one >= pop.phi[u + 1:] - 1e-12))

    def test_same_deferred_tail(self):
        pops = [L.Pop(*L.FAMILIES["C"], b) for b in L.BUMPS]
        for p in pops:
            np.testing.assert_allclose(p.r[L.V > .3], pops[0].r[L.V > .3])
        self.assertEqual([p.kstar for p in pops], sorted((p.kstar for p in pops), reverse=True))

    def test_factors_are_positive(self):
        for u in (1, 1000, 1600):
            g, one, H = L.weights(u)
            for h in (g[u:], 1 + g[u:]):
                self.assertGreater((1 - .5 * (.03 * one + .9 * h) / H).min(), 0)

    def test_blocks_cover_horizons(self):
        b = L.blocks((1000, 5000))
        self.assertEqual(sum(n for _, n in b), 5000)
        self.assertIn(1000, [s + n for s, n in b])

    def test_simulation_bookkeeping(self):
        pop = L.Pop(*L.FAMILIES["A"])
        r = L.simulate(pop, "ac", 0., 3, (100,), [1, 2])[100]
        np.testing.assert_allclose(r[0], 100 * pop.kstar / L.K)          # 100 log(1.1) < log(K/delta): nothing can be certified yet
        self.assertEqual(r[1].sum(), 0)
        self.assertFalse(r[2].any())
        self.assertEqual(L.certify(np.full((1, L.J, 2), math.log(3)), math.log(3) - 1e-9).all(), True)

    def test_stored_summary_and_tables_match_the_records(self):
        self.assertTrue(L.check())


if __name__ == "__main__":
    unittest.main()
