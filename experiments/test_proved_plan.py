"""Tests of proved_scale.py, plan_example.py, plan_small.py, matched_pilot.py, bet_and_start.py, cost_parts.py and of the comparison with an equal pilot in runnable_rules.py."""
import contextlib
import io
import json
import math
import os
import unittest

import numpy as np

import link_control as L
import plan_policy as P


class MatchedPilot(unittest.TestCase):
    def test_first_order_ratio(self):
        """prop:gammaH(b): fees 1.5 c g T^(2/3) and shortfall sqrt(3 e l / g) T^(2/3) / k, against c n + T sqrt(2 e l / n) / k."""
        for e, l, c, k, T in ((.05, 3., .3, .2, 1e6), (.03, 10.6, 1., .1, 3e6)):
            g, n = (math.sqrt(l * e / 3) / (c * k)) ** (2 / 3), (T * math.sqrt(2 * e * l) / (2 * c * k)) ** (2 / 3)
            audits = lambda g: (1.5 * c * g + math.sqrt(3 * e * l / g) / k) * T ** (2 / 3)
            batch = lambda n: c * n + T * math.sqrt(2 * e * l / n) / k
            self.assertLess(audits(g), min(audits(.99 * g), audits(1.01 * g)))
            self.assertLess(batch(n), min(batch(.99 * n), batch(1.01 * n)))
            self.assertAlmostEqual(audits(g) / batch(n), 1.5 ** (2 / 3), places=9)

    def test_same_pilot_and_stored_summary(self):
        import matched_pilot as M
        import runnable_rules as R
        self.assertEqual((M.PILOT, M.K, M.CELLS, len(M.CELLS)), (R.PILOT, R.K, R.MAIN, 17))
        self.assertNotIn(M.SEED, (R.SEED, R.LP.SEED))
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            M.cmd_check(None)
        self.assertIn("PASS", out.getvalue())


class BetsAndStarts(unittest.TestCase):
    def test_plug_in_rule_equals_the_slow_form(self):
        import bet_and_start as M
        keep = M.AP.SEED
        M.AP.SEED = M.SEED + 1
        try:
            pop, S = M.AP.Population(91), 2
            g = M.RR.scale(pop.eps, .3, np.full(S, .2), False, M.DELTA)
            for fs in (False, True):
                r = M.Run(pop, g, S, fs, plug=True)
                for idx, loss, unif in M.AP.stream(91, 0, pop, S, 10_000):
                    r.advance(pop.cell(M.K)[idx], loss, unif)
                k, paid = M.slow_bet(pop, g, S, fs, 10_000, 91, 0)
                self.assertEqual((r.k.tolist(), r.audits.tolist()), (k.tolist(), paid.tolist()))
        finally:
            M.AP.SEED = keep

    def test_same_cells_and_stored_summary(self):
        import bet_and_start as M
        self.assertEqual((M.CELLS, M.PILOT, M.K), (M.MP.CELLS, M.MP.PILOT, M.MP.K))
        self.assertNotIn(M.SEED, (M.MP.SEED, M.RR.SEED, M.LP.SEED, M.AP.SEED))
        self.assertIn(M.FIXED, M.SIZES)
        # section 7: with FS and the plug-in bet, audits are clearly dearer exactly at c = .1 and clearly cheaper exactly at c = 1
        ci = {x: z["1000000"]["pairs"]["same_F"]["ci"] for x, z in M.R2.read_json(M.os.path.join(M.OUT, "summary.json"))["cells"].items()}
        self.assertEqual({x for x in ci if ci[x][0] > 1}, {x for x in ci if x.endswith("|0.1")})
        self.assertEqual({x for x in ci if ci[x][1] < 1}, {x for x in ci if x.endswith("|1")})
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            M.cmd_check(None)
        self.assertIn("PASS", out.getvalue())


class CostParts(unittest.TestCase):
    def test_a_third_goes_to_fees(self):
        """prop:gammaH(b): at gamma_H the audit fees 1.5 c g T^(2/3) are half of the shortfall."""
        for e, l, c, k in ((.05, 3., .3, .2), (.03, 10.6, 1., .1)):
            g = (math.sqrt(l * e / 3) / (c * k)) ** (2 / 3)
            self.assertAlmostEqual(1.5 * c * g / (1.5 * c * g + math.sqrt(3 * e * l / g) / k), 1 / 3, places=9)

    def test_parts_add_up_to_the_stored_costs(self):
        import cost_parts as M
        s, r = (M.R2.read_json(os.path.join(d, "summary.json")) for d in (M.OUT, M.RR.OUT))
        self.assertEqual(sorted(s["cells"]), sorted(f"{j}|{c:g}" for j, c in M.RR.MAIN))
        for k, x in s["cells"].items():
            for T, rules in x.items():
                for m, v in rules.items():
                    self.assertAlmostEqual(v["fee"] + v["lost"], r["cells"][k][T][m]["points"], places=9)
                    self.assertLessEqual(v.get("start", 0.), v["lost"] + 1e-9)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            M.cmd_check()
        self.assertIn("PASS", out.getvalue())


class EveryRule(unittest.TestCase):
    """lem:rules, cor:modulus(ii), the constant of cor:modulus(iv), thm:full with bought labels, and app:plan for c > 1."""
    N = 300

    def risk(self, rng, lo, hi):
        x = np.sort(rng.random(self.N) ** rng.uniform(.3, 3))
        return lo + (hi - lo) * (x - x[0]) / (x[-1] - x[0])

    def phi(self, r, eps):
        return np.r_[0., np.cumsum(r - eps)] / self.N

    def test_no_rule_wins_back_what_it_defers(self):
        rng, n, seen = np.random.default_rng(5), self.N, 0
        for _ in range(1500):
            eps = rng.uniform(.1, .5)
            r = self.risk(rng, rng.uniform(.01, .9 * eps), rng.uniform(1.05 * eps, .99))
            f = self.phi(r, eps)
            if f[-1] <= 0 or not 0 < (k := int(np.flatnonzero(f[1:] >= 0)[0]) + 1) < n:
                continue
            a = rng.random(n) ** rng.uniform(.1, 4)
            for i in range(n - 1, -1, -1):                 # give up the riskiest items until the rule is safe
                over = (a * (r - eps)).sum()
                if over <= 0 or r[i] <= eps:
                    break
                a[i] = max(0., a[i] - over / (r[i] - eps))
            if (a * (r - eps)).sum() > 1e-9:
                continue
            seen += 1
            self.assertLessEqual(a.sum(), k - ((1 - a[:k]) * (r[k] - r[:k])).sum() + 1e-9)
        self.assertGreater(seen, 500)

    def test_a_mixture_with_a_member_that_can_automate_all(self):
        rng, n, eps, seen = np.random.default_rng(6), self.N, .2, 0
        for _ in range(1500):
            best = self.risk(rng, .05, .5)
            best += eps - best.mean()
            other = best + self.risk(rng, 0, .2) * rng.random()
            if best[0] <= 0 or other[-1] >= 1:
                continue
            k0, h = n // 10, rng.random()
            m, s = -max(self.phi(best, eps)[k0], self.phi(other, eps)[k0]), self.phi(other, eps)[-1]
            if m <= 0 or s <= 0:
                continue
            seen += 1
            k = int(np.flatnonzero(self.phi((1 - h) * best + h * other, eps) <= 1e-15)[-1])
            self.assertGreaterEqual(1 - k / n, h * s - 1e-9)
            self.assertLessEqual(1 - (k + 1) / n, h * s / m + 1e-9)
            self.assertGreaterEqual(-self.phi(best, eps)[k], m * (1 - k / n) - 1e-9)
        self.assertGreater(seen, 500)

    def test_constants(self):
        for d in (.1, .5, .9, .99):
            for t in np.linspace(0, math.pi, 181):
                p, q = math.cos(t), 20 * math.sin(t)
                top = max(abs(p - q * (1 + d) / 2), abs(p + q * (1 - d) / 2))
                self.assertLessEqual(top, 5 * (1 - d) ** -1.5 * math.sqrt(p * p * (1 - d) + q * q * (1 - d) ** 3 / 12))
        self.assertGreater(math.sqrt(3 / 32) / 4, 1 / 14)
        self.assertLessEqual((4 / 14) ** 2, 1 / 10)                     # c T / 4 against sqrt(eps l T) / (14 kappa)

    def test_a_lower_threshold_makes_the_automated_items_safe(self):
        rng, n, eps, seen = np.random.default_rng(7), self.N, .2, 0
        for _ in range(1500):
            r = self.risk(rng, .02, .6)
            f, k0 = self.phi(r, eps), n // 8
            top = int(np.flatnonzero(f <= 0)[-1])
            if top <= k0:
                continue
            u, pick = int(rng.integers(k0, top + 1)), rng.random(n) ** rng.uniform(.2, 9) * rng.random()
            q, m = pick[:u].sum() / n, -f[k0]
            if eps * q > m:
                continue
            seen += 1
            low = max(k0, math.floor(u - n * eps * q / m))
            self.assertLessEqual(((1 - pick[:low]) * (r[:low] - eps)).sum(), 1e-9)
        self.assertGreater(seen, 300)


class LinkBelowTheTail(unittest.TestCase):
    """prop:sharp-link(c): labels above the candidate threshold fix the slack, labels above every safe limit do not."""

    @staticmethod
    def phi(a, b, t, eps=.2):
        return sum((r - eps) * max(0., min(t, hi) - lo) for r, lo, hi in ((.1 + a - b, 0., .25), (.3 + a + b, .25, .5), (.4 + a, .5, 1.)))

    def test_constant_and_conditions(self):
        g, near = np.linspace(0, .02, 9), 0.
        for a in g:
            for b in g:
                self.assertLessEqual(self.phi(a, b, .25), -.02 + 1e-12)
                self.assertGreaterEqual(self.phi(a, b, .5), -1e-12)
                for a2 in g:
                    for b2 in g:
                        for t in np.linspace(.25, .5, 26):
                            x = -self.phi(a, b, t)
                            if x > 1e-9 and self.phi(a2, b2, t) >= -1e-12:
                                d = math.sqrt((.5 - t) * (a - a2 + b - b2) ** 2 + .5 * (a - a2) ** 2)
                                near = max(near, x / d if d else math.inf)
        self.assertLessEqual(near, 1 + math.sqrt(2))
        self.assertAlmostEqual(self.phi(.01, 0., .25) - self.phi(.01, .02, .25), .005, places=12)


class ProvedScale(unittest.TestCase):
    def test_scale_is_that_of_the_theorem(self):
        import proved_scale as S
        N, K, J, delta = S.CAP, S.K, S.J, S.DELTA
        self.assertTrue(N >= max(S.T_GRID) and K >= math.sqrt(N) and J >= .5 * math.log2(N) and (K, J, delta) == (2000, 20, .05))
        lbar = math.log(4 * K * N ** 3 * J / delta)
        for eps, c, k in ((.05, .3, .2), (.03, 1., .07)):
            g = S.proved(eps, c, k)
            self.assertAlmostEqual(g, (3.5 * (eps * lbar) ** .5 / (c * k)) ** (2 / 3), places=9)
            # fees 1.5 c g T^(2/3) and shortfall 3 (7/6) sqrt(eps l / g) T^(2/3) / k: g is where the sum is smallest
            cost = lambda x: 1.5 * c * x + 2 * 1.5 * 3.5 * math.sqrt(eps * lbar / x) / k
            self.assertLess(cost(g), min(cost(.9 * g), cost(1.1 * g)))

    def test_guesses(self):
        import proved_scale as S
        self.assertEqual({n: m for n, (_, m) in S.RULES.items()}, dict(small=1., right=1., low=.1, high=10.))

    def test_stored_summary_matches_the_records(self):
        import proved_scale as S
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            S.cmd_check(None)
        self.assertIn("PASS", out.getvalue())


class PlanExample(unittest.TestCase):
    def test_figure_and_text(self):
        import plan_example as X
        s = X.full()
        with open(X.OUT, encoding="utf-8") as fh:
            self.assertEqual(json.load(fh), s)
        with io.open(X.FIG, encoding="utf-8", newline="") as fh:
            fig = fh.read()
        self.assertEqual(X.render(fig, s), fig)
        left = [s["open_slack"][str(B)] for B in X.BUDGETS]
        self.assertEqual(left, sorted(left, reverse=True))
        # the line .04 + .64 v with eps = .2 has the slack that the text states, and its safe limit is above .45
        self.assertAlmostEqual(s["slack"], 1000 * (.16 * .45 - .32 * .45 ** 2), delta=.05)
        self.assertGreater(s["safe_limit"], .45)
        self.assertTrue(left[0] > s["slack"] > s["open_slack"]["10000"])


class PlanSmall(unittest.TestCase):
    def test_distance_from_a_line(self):
        from scipy.optimize import linprog
        v = (np.arange(P.K) + .5) / P.K
        for b, s in enumerate(L.BUMPS):
            r = L.Pop(*L.FAMILIES["A"], s).r
            one = np.ones_like(v)
            A = np.vstack([np.c_[one, v, -one], np.c_[-one, -v, -one]])
            x = linprog([0, 0, 1], A, np.r_[r, -r], bounds=[(None, None), (None, None), (0, None)])
            self.assertAlmostEqual(x.fun, .35 * s, delta=.01 * s + 1e-9)

    def test_no_set_holds_its_population(self):
        import plan_small as S
        self.assertEqual(len(S.CELLS), 9)
        for b, i in S.CELLS:
            self.assertLess(S.XI[i], .35 * L.BUMPS[b])

    def test_counts_in_the_text(self):
        import plan_small as S
        with open(os.path.join(S.OUT, "summary.json"), encoding="utf-8") as fh:
            s = json.load(fh)
        bad = {n: u[3] for n, u in s["unsafe"].items() if u[3]}
        self.assertEqual({n for n in bad if n.endswith("|1")}, {"B2|1", "B3|1"})      # one family only
        self.assertEqual((bad["B2|1"], bad["B3|1"]), (1, 94))
        self.assertTrue(all(n.endswith(("|0", "|1")) for n in bad))
        self.assertEqual(s["predictions"], dict(R1=False, R2=True, R3=True))

    def test_stored_summary_and_table_match_the_records(self):
        import plan_small as S
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertTrue(S.check())


class EqualPilot(unittest.TestCase):
    def test_counts(self):
        import main_table as MT
        s = MT.load("runnable-rules-20261223")
        for q, T in zip("ABCD", ("100000", "300000", "1000000", "3000000")):
            z = [s["cells"][k][T] for k in MT.CELLS]
            won = sum(all(x["nhp"]["points"] < x[m]["points"] for m in ("run_U", "run_F", "start_U", "start_F", "bpac")) for x in z)
            self.assertEqual(int(s["macros"][f"RrPilotWon{q}"]), won)


if __name__ == "__main__":
    unittest.main()
