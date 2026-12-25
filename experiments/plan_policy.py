"""A computable policy for a set of risk curves given by linear inequalities.

The learner knows that the risk is one of the curves r = Q theta with A theta <= b, non-decreasing in the score. At threshold u it plans a
test of each target tau > u by linear programs (cutting planes):
  maximise the slack of a member P at tau, while some member P' has no slack at tau and the labels do not tell P from P'.
The duals give what the policy needs: where to buy labels, a weight for each label, and the level that no unsafe member stays under.
Safety holds for any weights, any plan and any lower bound of that level, so an error of the solver costs coverage or fees, but not safety.

  python3 experiments/plan_policy.py run --procs 28     # raw/, about an hour
  python3 experiments/plan_policy.py limits --procs 28  # raw/, the cost of the sets if every safe limit is at most .6, .8 or .9 (after the run)
  python3 experiments/plan_policy.py pack | summary | check
"""
import argparse
import hashlib
import json
import math
import os
from multiprocessing import Pool

import numpy as np
from scipy.optimize import linprog

import link_control as L

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "results", "plan-policy-20261224")
SEED, K, J, DELTA, V = 2026122429, L.K, 27, L.DELTA, L.V          # 2^J >= T, as the theorem asks
LAM = .5 ** np.arange(1, J + 1)
FIRST, GROW, ETA = 100, .3, .25                 # first epoch, length of an epoch over the rounds before it, tolerance of the cutting planes
SAFE_AT, SLACK = .1, .003                       # every member has slack SLACK at threshold SAFE_AT


class Curves:
    """Risk within xi of a line, or (xi None) with slope at most one, and linear between the multiples of .1. With limit, no safe limit above it."""

    def __init__(self, eps, xi, limit=None):
        self.eps, nodes = eps, np.linspace(0, 1, 11)
        hat = np.stack([np.interp(V, nodes, e) for e in np.eye(11)], 1)
        line, at = np.stack([np.ones(K), V], 1), np.stack([np.ones(11), nodes], 1)
        if xi is None:
            self.Q, N, self.bounds = hat, np.eye(11), [(0, 1)] * 11
        elif xi == 0:
            self.Q, N, self.bounds = line, at[[0, 10]], [(-1, 1), (0, 2)]
        else:
            self.Q, N, self.bounds = np.hstack([line, hat]), np.hstack([at, np.eye(11)]), [(-1, 1), (0, 2)] + [(-xi, xi)] * 11
        self.p = self.Q.shape[1]
        self.cum = np.concatenate([np.zeros((1, self.p)), np.cumsum(self.Q, 0) / K])      # integral of r up to grid point k
        step = np.diff(N, axis=0)
        rows, rhs = [-step, -N[:1], N[-1:], self.cum[[round(SAFE_AT * K)]], -self.cum[[K]]], [np.zeros(len(step)), [0], [1], [eps * SAFE_AT - SLACK], [-eps]]
        if xi is None:
            rows, rhs = rows + [step], rhs + [np.full(len(step), .1)]
        if limit is not None:
            rows, rhs = rows + [-self.cum[[round(limit * K)]]], rhs + [[-eps * limit]]
        self.A, self.b = np.concatenate(rows), np.concatenate(rhs)


def program(c, A, b, bounds):
    """min c x with A x <= b in a box. Returns the solution, the multipliers, and a lower bound of the value that needs only their sign."""
    r = linprog(c, A_ub=A, b_ub=b, bounds=bounds, method="highs")
    if r.status == 2:
        return None
    assert r.status == 0, r.message
    y = np.maximum(-r.ineqlin.marginals, 0)
    rest, box = c + y @ A, np.array(bounds, float)
    return r.x, y, float(-(y @ b) + np.minimum(rest * box[:, 0], rest * box[:, 1]).sum())


class Planner:
    """Tests at threshold u with n rounds of free labels above u. The cuts serve every target and every larger budget."""

    def __init__(self, curves, u, n):
        self.c, self.u, self.n, self.cuts, self.parts, self.calls = curves, u, n, [], [], 0

    def spread(self, g, B):
        """Label density that separates the pair with difference g best: n above u, and up to B labels where g^2 is largest below it."""
        N = np.zeros(K)
        N[self.u:] = self.n
        if B > 0 and self.u > 0:
            full, order = min(B * K / self.n, self.u), np.argsort(-g[:self.u] ** 2, kind="stable")
            q = int(full)
            N[order[:q]] = self.n
            if q < self.u:
                N[order[q]] = self.n * (full - q)
        return N

    def solve(self, tau, B, eta=ETA):
        """Largest slack at tau that the labels leave open (up to 1 + eta), label density mu, weights w, and A, the sum of the multipliers.
        None if the solver finds no member without slack at tau."""
        c, p = self.c, self.c.p
        zero, target = np.zeros_like(c.A), c.eps * tau / K
        A = np.concatenate([np.hstack([c.A, zero]), np.hstack([zero, c.A]), np.concatenate([np.zeros(p), -c.cum[tau]])[None]])
        b = np.concatenate([c.b, c.b, [-target]])
        for _ in range(500):
            k = len(self.cuts)
            r = program(np.concatenate([c.cum[tau], np.zeros(p)]), np.concatenate([A] + ([np.array(self.cuts)] if k else [])), np.concatenate([b, np.ones(k)]), c.bounds * 2)
            self.calls += 1
            if r is None:
                return None
            x, g = target - r[2], c.Q @ (r[0][:p] - r[0][p:])
            if x <= 1e-12:
                return dict(x=0., A=0., mu=None, w=None)
            N = self.spread(g, B)
            norm = math.sqrt((N * g * g).sum() / K)
            if norm <= 1 + eta:
                break
            cut = (N * g) @ c.Q / K / norm
            self.cuts.append(np.concatenate([cut, -cut]))
            self.parts.append((N, N * g / norm))
        else:
            raise RuntimeError("cutting planes did not stop")
        a = r[1][len(b):]
        s = a.sum()
        if s <= 0:                                        # these labels do not lower the largest slack of all, so no test
            return dict(x=x, A=0., mu=None, w=None)
        return dict(x=x, A=s, mu=sum(v * m[0] for v, m in zip(a, self.parts) if v) / s, w=-sum(v * m[1] for v, m in zip(a, self.parts) if v), norm=norm)

    def free(self, tau):
        """Whether weak duality shows that every member has slack at tau."""
        c = self.c
        return -program(-c.cum[tau], c.A, c.b, c.bounds)[2] < c.eps * tau / K

    def level(self, tau, w):
        """Lower bound of the integral of w r over the members that are not safe at tau."""
        c = self.c
        return program(w @ c.Q / K, np.concatenate([c.A, -c.cum[[tau]]]), np.append(c.b, -c.eps * tau / K), c.bounds)[2] - 1e-9 * np.abs(w).sum() / K


def targets(u):
    """Grid points above u, four in each doubling of the distance: from half to three quarters of any distance d >= 2 there is one."""
    out, i = [], 0
    while u + 2 ** i <= K:
        step = 2 ** max(i - 2, 0)
        first = -(-(u + 2 ** i) // step) * step
        out += [t for t in range(first, u + 2 ** (i + 1), step) if t <= K]
        i += 1
    return sorted(set(out))


def epochs(horizons):
    s, out = 0, []
    for t in horizons:
        while s < t:
            n = max(FIRST, math.ceil(GROW * s))
            if t - s - n < .25 * GROW * s:
                n = t - s
            out.append((s, n))
            s += n
    return out


def plan(curves, u, n, rho, price):
    """All tests at threshold u, planned as if n rounds were new. Each target takes, from 0 and n u / 4^i, the budget B with the smallest
    price B + rho n x."""
    d, best, free = Planner(curves, u, n), {}, u
    budgets = [n * u / K / 4 ** i for i in range(40) if i == 0 < u or n * u / K / 4 ** i >= 1 / price]
    for B in [0.] + budgets[::-1]:
        for t in targets(u):
            if t <= free or t in best and price * B >= best[t][0]:        # a price at least that high cannot win
                continue
            o = d.solve(t, B)
            if o is None:
                assert d.free(t)                          # checked without trust in the solver
                free = t                                  # every member is safe at t
            elif t not in best or price * B + rho * n * o["x"] < best[t][0]:
                best[t] = (price * B + rho * n * o["x"], o)
    mu = np.zeros(K)
    mu[u:] = n
    use = {t: o for t, (_, o) in best.items() if t > free and o["w"] is not None}
    for o in use.values():
        mu = np.maximum(mu, np.minimum(o["mu"], n))
    tests = []
    for t, o in use.items():
        h = np.divide(o["w"], mu, out=np.zeros(K), where=mu > 0).astype(np.float32).astype(float)     # the weights that are used
        z = d.level(t, h * mu) / n
        R = max(np.abs(h - z).max(), abs(z))
        if R > 0:
            tests.append((t, h.astype(np.float32), z, R))
    return dict(free=free, mu=mu, tests=tests)


class Stream:
    def __init__(self, seed):
        self.rng, self.u, self.logs, self.lost, self.paid, self.bad = np.random.default_rng(seed), 0, {}, 0., 0., False

    def epoch(self, j, n, P, q, r):
        """Run n rounds with the tests in P, then move to the largest certified target."""
        seen = self.rng.binomial(self.rng.multinomial(n, np.full(K, 1 / K)), q)
        self.paid += int(seen[:self.u].sum())
        ones = self.rng.binomial(seen, r)
        at, new, prior = np.nonzero(ones)[0], max(self.u, P["free"]), lambda e: math.log(2 * J * ((e + 1) * (e + 2) if e >= 0 else 1))
        for t, h, z, R in P["tests"]:
            gain = ones[at] @ np.log1p(-(h[at].astype(float) - z)[:, None] * LAM / R) + (n - ones.sum()) * np.log1p(LAM * z / R)
            old = self.logs.get(t, {-1: 0.})              # -1: the product over every epoch that tested t; e: from epoch e on
            self.logs[t] = {**{e: v + gain for e, v in old.items()}, j: gain}
            v = np.concatenate([x - prior(e) for e, x in self.logs[t].items()])
            if v.max() + math.log(np.exp(v - v.max()).sum()) >= math.log(K / DELTA):
                new = max(new, t)
        self.u = new
        self.logs = {t: v for t, v in self.logs.items() if t > new}


def simulate(pop, curves, S, horizons, seed, c=1.):
    st, rec, rho = [Stream(seed + [i]) for i in range(S)], {}, 1 / pop.slope
    for j, (s, n) in enumerate(epochs(horizons)):
        plans = {u: plan(curves, u, s + n, rho, min(c, 1.)) for u in {x.u for x in st} if u < K}
        for x in st:
            x.lost += n * max(pop.kstar - x.u, 0) / K
            x.bad |= bool(pop.phi[x.u] > 1e-15)
            if x.u < K:
                x.epoch(j, n, plans[x.u], np.minimum(plans[x.u]["mu"] / (s + n), 1.), pop.r)
        if s + n in horizons:
            rec[s + n] = dict(lost=[x.lost for x in st], paid=[x.paid for x in st], unsafe=[x.bad for x in st], k=[x.u for x in st])
    return rec


SETS = (0., .001, .003, .01, .03, None)
LIMITS = (.6, .8, .9)
HORIZONS, STREAMS = L.HORIZONS, 100
CELLS = [(b, i) for b, i in [(0, i) for i in range(6)] + [(2, 3), (3, 0), (3, 4), (3, 5)]]      # bump index of link_control, index in SETS


def jobs():
    return [(f, b, i) for b, i in reversed(CELLS) for f in L.FAMILIES]


def path(job):
    return os.path.join(OUT, "raw", "-".join(map(str, job)) + ".json")


def work(job):
    f, b, i = job
    if not os.path.exists(path(job)):
        rec = simulate(L.Pop(*L.FAMILIES[f], L.BUMPS[b]), Curves(L.FAMILIES[f][0], SETS[i]), STREAMS, HORIZONS, [SEED, list(L.FAMILIES).index(f), b, i])
        with open(path(job) + ".tmp", "w") as fh:
            json.dump({str(t): r for t, r in rec.items()}, fh)
        os.replace(path(job) + ".tmp", path(job))
    return job


def cost_of_set(f, i, T, price=1., limit=None):
    """R_P(T): price B + T Omega_T(B) at its smallest over a grid of B, with Omega_T(B) over the thresholds .05, .1, ..., 1, up to 1.1."""
    curves, best = Curves(L.FAMILIES[f][0], SETS[i], limit), math.inf
    plans = [Planner(curves, u, T) for u in range(K // 20, K, K // 20)]
    for B in [0.] + [T ** (2 / 3) * 2. ** e for e in range(-8, 3)]:
        x = max((o["x"] for d in plans for o in [d.solve(d.u, min(B, T * d.u / K), .1)] if o), default=0.)
        best = min(best, price * B + T * x)
    return best


def value(job):
    return job, cost_of_set(*job)


def limited(job):
    d, f, i, T = job
    return job, cost_of_set(f, i, T, limit=d)


def limits(procs):
    with Pool(procs) as p:
        r = dict(("|".join(map(str, j)), v) for j, v in p.imap_unordered(limited, [(d, f, i, T) for d in LIMITS for f in L.FAMILIES for i in range(6) for T in HORIZONS]))
    with open(os.path.join(OUT, "raw", "cost-with-limit.json"), "w") as fh:
        json.dump(dict(sorted(r.items())), fh, indent=1)


def run(procs):
    os.makedirs(os.path.join(OUT, "raw"), exist_ok=True)
    todo = [j for j in jobs() if not os.path.exists(path(j))]
    with Pool(procs) as p:
        for i, j in enumerate(p.imap_unordered(work, todo), 1):
            print(i, len(todo), *j, flush=True)
        r = dict((f"{f}|{i}|{T}", v) for (f, i, T), v in p.imap_unordered(value, [(f, i, T) for f in L.FAMILIES for i in range(6) for T in HORIZONS]))
    with open(os.path.join(OUT, "raw", "cost-of-set.json"), "w") as fh:
        json.dump(dict(sorted(r.items())), fh, indent=1)


def name(b, i):
    return f"{b}|plan{i}"


def pack():
    """One compressed file with every record of the run, from raw/."""
    a = {}
    for f, b, i in jobs():
        r = json.load(open(path((f, b, i))))
        for q, kind in (("lost", np.float32), ("paid", np.float32), ("unsafe", bool), ("k", np.int16)):
            a[f"{f}{name(b, i)}|{q}"] = np.array([r[str(t)][q] for t in HORIZONS]).astype(kind)
    v = json.load(open(os.path.join(OUT, "raw", "cost-of-set.json")))
    a["cost_of_set"] = np.array([[[v[f"{f}|{i}|{T}"] for T in HORIZONS] for i in range(6)] for f in L.FAMILIES])
    w = json.load(open(os.path.join(OUT, "raw", "cost-with-limit.json")))
    a["cost_with_limit"] = np.array([[[[w[f"{d}|{f}|{i}|{T}"] for T in HORIZONS] for i in range(6)] for f in L.FAMILIES] for d in LIMITS])
    np.savez_compressed(os.path.join(OUT, "records.npz"), **a)


def excess(pop, k):
    """Risk above the budget at the last threshold, in points, for the streams whose last threshold is unsafe."""
    risk = np.concatenate([[0.], np.cumsum(pop.r) / np.arange(1, K + 1)])[k.astype(int)]
    return 100 * (risk - pop.eps)[pop.phi[k.astype(int)] > 1e-15]


def summarise():
    a, ref = np.load(os.path.join(OUT, "records.npz")), json.load(open(os.path.join(L.OUT, "summary.json"), encoding="utf-8"))
    old = np.load(os.path.join(L.OUT, "records.npz"))
    fams, T = list(L.FAMILIES), np.array(HORIZONS)
    cost, se, paid, unsafe, over = {}, {}, {}, {}, {}
    for f, b, i in sorted(jobs()):
        n = f + name(b, i)
        y = 100 * (a[n + "|lost"] + a[n + "|paid"]) / T[:, None]
        cost[n], se[n] = y.mean(1).tolist(), (y.std(1, ddof=1) / math.sqrt(STREAMS)).tolist()
        paid[n], unsafe[n] = (100 * a[n + "|paid"].mean(1) / T).tolist(), a[n + "|unsafe"].sum(1).tolist()
    for f in fams:
        for b in (1, 2, 3):
            pop = L.Pop(*L.FAMILIES[f], L.BUMPS[b])
            for n, k in [(f"{f}{b}|link0", old[f"{f}{b}|link0|k"][3])] + ([(f"{f}{b}|plan0", a[f"{f}{b}|plan0|k"][3])] if b == 3 else []):
                e = excess(pop, k)
                over[n] = [len(e), float(e.mean()) if len(e) else 0., float(e.max()) if len(e) else 0.]
    ratio = {f"{f}|{i}": [cost[f + name(0, i)][h] / min(ref["cost"][f"{f}0|link{i}"][h], ref["cost"][f"{f}0|ac1"][h]) for h in range(4)] for f in fams for i in range(5)}
    ac = {f"{f}|{i}": [cost[f + name(0, i)][h] / ref["cost"][f"{f}0|ac1"][h] for h in range(4)] for f in fams for i in range(6)}
    link = {f"{f}|{i}": [cost[f + name(0, i)][h] / ref["cost"][f"{f}0|link{i}"][h] for h in range(4)] for f in fams for i in range(5)}
    inside = [(0, i) for i in range(6)] + [(2, 3), (3, 4), (3, 5)]
    low = [(f + name(b, i), HORIZONS[h]) for f in fams for b, i in inside for h in range(4) if L.interval(unsafe[f + name(b, i)][h], STREAMS)[0] > DELTA]
    pred = dict(P1=all(ratio[f"{f}|{i}"][h] <= 2 for f in fams for i in range(5) for h in (1, 2, 3)),
                P2=all(link[f"{f}|{i}"][3] <= .5 for f in fams for i in (3, 4)),
                P3=all(ac[f"{f}|0"][3] < 1 for f in fams),
                P4=all(ac[f"{f}|5"][h] <= 1.5 for f in fams for h in (1, 2, 3)),
                P5=not low,
                P6=all(unsafe[f"{f}3|plan0"][2] >= 95 for f in "AB"))
    v = a["cost_of_set"]
    sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
    return dict(source={"results/plan-policy-20261224/records.npz": sha(os.path.join(OUT, "records.npz")), "results/link-control-20261223/summary.json": sha(os.path.join(L.OUT, "summary.json")),
                        "results/link-control-20261223/records.npz": sha(os.path.join(L.OUT, "records.npz"))},
                horizons=list(HORIZONS), streams=STREAMS, cost=cost, se=se, paid=paid, unsafe=unsafe, over_budget_at_the_end=over, over_cheaper_of_link_and_ac=ratio, over_ac=ac, over_link=link,
                cost_of_set={f"{f}|{i}": v[j, i].tolist() for j, f in enumerate(fams) for i in range(6)},
                cost_of_set_slope=[math.log10(v[:, i, 3].mean() / v[:, i, 2].mean()) for i in range(6)],
                cost_with_limit_slope={str(d): [math.log10(w[:, i, 3].mean() / w[:, i, 2].mean()) for i in range(6)] for d, w in zip(LIMITS, a["cost_with_limit"])},
                cost_slope=[1 + math.log10(sum(cost[f + name(0, i)][3] for f in fams) / sum(cost[f + name(0, i)][2] for f in fams)) for i in range(6)],
                over_cost_of_set={f"{f}|{i}": [cost[f + name(0, i)][h] * T[h] / 100 / v[j, i, h] for h in range(4)] for j, f in enumerate(fams) for i in range(6)}, too_unsafe=low, predictions={k: bool(x) for k, x in pred.items()})


def span(v, digits=1):
    return f"{min(v):.{digits}f} to {max(v):.{digits}f}"


def tables(s, folder):
    ref, fams = json.load(open(os.path.join(L.OUT, "summary.json"), encoding="utf-8")), list(L.FAMILIES)
    label = [f"$\\xi={x}$".replace("0.", ".") for x in ("0", "0.001", "0.003", "0.01", "0.03")] + ["Slope at most $1$"]
    rows = []
    for i in range(6):
        row = [label[i]] + [span([s["cost"][f + name(0, i)][h] for f in fams]) for h in range(4)]
        row += [span([ref["cost"][f"{f}0|link{i}"][3] for f in fams]) if i < 5 else "none", f"{s['cost_slope'][i]:.2f}".lstrip("0")]
        rows.append(" & ".join(row) + r"\\")
    rows += [r"\midrule", " & ".join([r"\cref{alg:ac}"] + [span([ref["cost"][f"{f}0|ac1"][h] for f in fams]) for h in range(4)] + ["", ""]) + r"\\"]
    with open(os.path.join(folder, "pl_main.tex"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(rows) + "\n")


def macros(s):
    fams, out = list(L.FAMILIES), {}

    def put(key, v, digits=1):
        out["Pl" + key + "Lo"], out["Pl" + key + "Hi"] = f"{min(v):.{digits}f}", f"{max(v):.{digits}f}"
    put("Track", [s["over_cheaper_of_link_and_ac"][f"{f}|{i}"][3] for f in fams for i in range(5)])
    put("TrackAll", [s["over_cheaper_of_link_and_ac"][f"{f}|{i}"][h] for f in fams for i in range(5) for h in range(4)])
    put("Save", [1 / s["over_link"][f"{f}|{i}"][3] for f in fams for i in (3, 4)], 1)
    put("LineAc", [1 / s["over_ac"][f"{f}|0"][3] for f in fams])
    put("LineLink", [s["over_link"][f"{f}|0"][3] for f in fams])
    put("Wide", [s["over_ac"][f"{f}|{i}"][3] for f in fams for i in range(1, 6)])
    put("OverSet", [s["over_cost_of_set"][f"{f}|{i}"][3] for f in fams for i in range(6)])
    out["PlWideCells"] = str(sum(s["over_ac"][f"{f}|{i}"][3] > 1 for f in fams for i in range(1, 6)))
    out["PlWideOf"] = str(5 * len(fams))
    out["PlBadC"], out["PlBadD"] = (str(sum(s["unsafe"][f"{f}3|plan0"][h] for f in fams)) for h in (2, 3))
    out["PlStreams"], out["PlCellStreams"] = str(STREAMS * len(fams)), str(STREAMS)
    inside = [x for f in fams for b, i in [(0, i) for i in range(6)] + [(2, 3), (3, 4), (3, 5)] for x in s["unsafe"][f + name(b, i)]]
    assert max(inside) == 0, "the paper says that no stream was unsafe in these cells"
    out["PlSafeHi"] = f"{100 * L.interval(max(inside), STREAMS)[1]:.1f}"
    over = s["over_budget_at_the_end"]
    for b, key in ((1, "One"), (2, "Two"), (3, "Three")):
        put("Over" + key, [over[f"{f}{b}|link0"][1] for f in fams], 2)
    out["PlOverMax"] = f"{max(v[2] for k, v in over.items() if k.endswith('link0')):.1f}"
    put("SetSlope", s["cost_of_set_slope"], 2)
    put("Lim", s["cost_with_limit_slope"]["0.8"][1:], 2)
    put("Six", s["cost_with_limit_slope"]["0.6"][1:], 2)
    out["PlLimZero"], out["PlSixZero"], out["PlLimNine"] = (f"{s['cost_with_limit_slope'][d][0]:.2f}" for d in ("0.8", "0.6", "0.9"))
    put("Grow", s["cost_slope"][1:], 2)
    out["PlGrowZero"] = f"{s['cost_slope'][0]:.2f}"
    out.update({k: v.lstrip("0") for k, v in out.items() if k.startswith(("PlSetSlope", "PlGrow", "PlLim", "PlSix"))})
    out["PlHeld"], out["PlPredictions"] = str(sum(s["predictions"].values())), str(len(s["predictions"]))
    return out


def write(folder, target):
    s = summarise()
    s["macros"] = macros(s)
    os.makedirs(folder, exist_ok=True)
    tables(s, folder)
    with open(target, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(s, fh, indent=1)
    return s


def check():
    """Recompute summary.json and the table from the stored records and compare."""
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        write(d, os.path.join(d, "summary.json"))
        same = lambda a, b: open(a, encoding="utf-8").read() == open(b, encoding="utf-8").read()
        ok = same(os.path.join(d, "summary.json"), os.path.join(OUT, "summary.json")) and same(os.path.join(d, "pl_main.tex"), os.path.join(OUT, "..", "tables", "pl_main.tex"))
    print("PASS" if ok else "FAIL")
    return ok


def show(s):
    for k in s["cost"]:
        print(f"{k:10s}", *(f"{c:7.2f}({e:.2f}) p{q:5.2f} u{u:3d}" for c, e, q, u in zip(s["cost"][k], s["se"][k], s["paid"][k], s["unsafe"][k])))
    print(json.dumps({k: s[k] for k in ("over_cheaper_of_link_and_ac", "over_ac", "over_budget_at_the_end", "over_cost_of_set", "cost_of_set_slope", "cost_with_limit_slope", "cost_slope", "too_unsafe", "predictions", "macros")}, indent=0))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["run", "limits", "pack", "summary", "check"])
    ap.add_argument("--procs", type=int, default=8)
    a = ap.parse_args()
    if a.what == "run":
        run(a.procs)
    elif a.what == "limits":
        limits(a.procs)
    elif a.what == "pack":
        pack()
    elif a.what == "check":
        raise SystemExit(0 if check() else 1)
    else:
        show(write(os.path.join(OUT, "..", "tables"), os.path.join(OUT, "summary.json")))
