"""Tests of plan_policy.py against known answers and against the inequalities that the proof uses."""
import unittest

import numpy as np

import link_control as L
import plan_policy as P


class PlanPolicyTest(unittest.TestCase):
    def test_targets(self):
        for u in (0, 1, 7, 200, 613, 1024, 1990):
            t = np.array(P.targets(u)) - u
            for d in range(2, P.K - u + 1):
                self.assertTrue(((t >= d / 2) & (t <= .75 * d)).any(), (u, d))
            self.assertLessEqual(len(t), 4 * np.log2(P.K) + 4)

    def test_epochs(self):
        e = P.epochs(P.HORIZONS)
        self.assertEqual([s for s, _ in e], [0] + list(np.cumsum([n for _, n in e]))[:-1])
        self.assertTrue(set(P.HORIZONS) <= set(np.cumsum([n for _, n in e])))
        self.assertGreaterEqual(min(n / (s + n) for s, n in e), .06)
        self.assertLessEqual(max(n / s for s, n in e[1:]), 1.)

    def test_line_known_answer(self):
        """For lines without a purchase, the open slack is that of least squares: sqrt(c' M^-1 c / n), if no other inequality binds."""
        curves, u, tau, n = P.Curves(.2, 0.), 700, 900, 10 ** 8
        F = curves.Q[u:]
        want = np.sqrt(curves.cum[tau] @ np.linalg.solve(F.T @ F / P.K, curves.cum[tau]) / n)
        o = P.Planner(curves, u, n).solve(tau, 0., .01)
        self.assertGreaterEqual(o["x"], want * (1 - 1e-6))
        self.assertLessEqual(o["x"], want * 1.01 * (1 + 1e-6))

    def test_plan_inequalities(self):
        """|w| <= A mu, int w^2/mu <= A^2, and z - <w, r> >= slack - (x - A) for every member."""
        for xi, B in ((0., 0.), (.003, 200.), (.01, 5e3), (None, 5e3)):
            curves = P.Curves(.2, xi)
            d = P.Planner(curves, 600, 10 ** 6)
            for tau in (640, 1000):
                o = d.solve(tau, B)
                mu, w, A = o["mu"], o["w"], o["A"]
                self.assertLessEqual(np.max(np.abs(w) - A * mu), 1e-9 * A * mu.max())
                self.assertLessEqual((w ** 2 / np.maximum(mu, 1e-300)).sum() / P.K, A ** 2 * (1 + 1e-9))
                self.assertLessEqual(mu[:600].sum() / P.K, B * (1 + 1e-9))
                z = d.level(tau, w)
                # smallest z - <w, r> - slack over all members, by one more program
                r = P.program(-(w @ curves.Q) / P.K + curves.cum[tau], curves.A, curves.b, curves.bounds)
                self.assertGreaterEqual(z + r[2] - curves.eps * tau / P.K, -(o["x"] - A) - 1e-7)

    def test_members(self):
        """The populations of the study lie in the sets that the contract says contain them."""
        for f, (eps, a, b) in L.FAMILIES.items():
            for bump, i in ((0, 0), (0, 5), (2, 3), (3, 4), (3, 5)):
                c, r = P.Curves(eps, P.SETS[i]), L.Pop(eps, a, b, L.BUMPS[bump]).r
                eye = np.zeros(c.p)
                sol = P.linprog(eye, A_ub=c.A, b_ub=c.b, A_eq=c.Q[::20], b_eq=r[::20], bounds=c.bounds, method="highs")
                self.assertEqual(sol.status, 0, (f, bump, i))

    def test_small_run(self):
        pop = L.Pop(.2, .04, .64)
        x = P.simulate(pop, P.Curves(.2, .01), 2, (2000, 20000), [1])
        y = P.simulate(pop, P.Curves(.2, .01), 2, (2000, 20000), [1])
        self.assertEqual(x, y)
        self.assertGreater(min(x[20000]["k"]), 200)
        self.assertEqual(sum(x[20000]["unsafe"]), 0)

    def test_clear_targets(self):
        """Weak duality calls a target clear only if the program finds no member without slack there, and a known limit keeps every larger target from it."""
        for xi in (0., .01, None):
            d = P.Planner(P.Curves(.2, xi), 0, 10 ** 4)
            clear = [d.free(t) for t in (100, 200, 1000, 2000)]
            self.assertEqual(clear, [d.solve(t, 0.) is None for t in (100, 200, 1000, 2000)])
            self.assertEqual(clear[0::3], [True, False])
            self.assertLessEqual(P.Planner(P.Curves(.2, xi, .6), 0, 10 ** 4).solve(1300, 0.)["x"], 1e-9)      # no member has slack above its limit

    def test_stored_summary_and_table_match_the_records(self):
        self.assertTrue(P.check())


if __name__ == "__main__":
    unittest.main()
