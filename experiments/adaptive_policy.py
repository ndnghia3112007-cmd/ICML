"""The policy that knows neither T nor kappa (alg:restart), against batches and full feedback, by a design fixed first.

    python3 experiments/adaptive_policy.py dev                        # development pool: machine time only
    python3 experiments/adaptive_policy.py run --out DIR [--part a|b]  # JEV_PROCS workers, default 6
    python3 experiments/adaptive_policy.py summary                    # summary.json and the tables
    python3 experiments/adaptive_policy.py check                      # recomputes them from raw/ and compares

The design, the predictions and the sentence for each outcome are in README.md of results/adaptive-policy-20261223,
committed before any evaluation run (Markdown notes are not part of the archive).

Part (a). Every audit policy runs on the streams of label_price.simulate, called with the seed below, which gives full
feedback and the batches on the same items. The policies:
    thm7  alg:restart as stated;
    fo    the same epochs, certificates and slope reading with first-order constants, and weight one while all is deferred;
    ac    one epoch of unlimited length, K = 2000, scale gamma_H with kappa-hat = 0.2, weight q;
    ac1   the same with weight one while all is deferred.
Thresholds are recomputed every 100 rounds in epochs shorter than 2^17 and every 1000 rounds in longer ones.

Part (b). Full feedback and the best batch on the instances of thm:lower up to T = 10^8. The risk is constant on every
grid cell, so counts per cell are drawn directly.
"""
import argparse
import math
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import engine as E
import label_price as LP
import run_e2 as R2
import run_experiments as RX

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "results", "adaptive-policy-20261223")
SEED, SEED_B = 2026122310, 2026122311
T_GRID, CHUNK, STREAMS, DELTA, B = LP.T_GRID, 50, 200, .05, 100
POOLS = (1, 2, 3, 4, 5, 6, LP.CONTROL)
KINDS = ("thm7", "fo", "ac", "ac1")
LONG, B_LONG, K_AC, KAPPA0 = 2 ** 17, 1000, 2000, .2


class Population:
    """Exact quantities of a finite pool: grid cells of its scores, lost coverage and safety of a threshold."""

    def __init__(self, j):
        name, self.eps = {**LP.POOLS, **LP.DEV}[j]
        pop = RX.pop(name, self.eps)
        self.Phi, self.tau_star = RX.P.truth(pop, self.eps)
        self.v, self.has_r = pop["v"], "r" in pop
        self.L, self.N = pop["r"] if self.has_r else pop["L"], len(pop["v"])
        self.sorted, self.cells = np.sort(self.v), {}
        self.best = self.coverage(self.tau_star)

    def coverage(self, tau):
        return np.searchsorted(self.sorted, tau, side="right") / self.N

    def cell(self, K):
        if K not in self.cells:
            self.cells[K] = E.grid_bins(self.v, K).astype(np.int32)
        return self.cells[K]


def epoch(j, eps, fbar=1.):
    """Length, grid, number of bets, log(1/level) of a grid point and lbar of epoch j (eq:epoch)."""
    H = 2 ** (j + 1)
    K, J = math.ceil(fbar * math.sqrt(H / eps)), math.ceil((j + 1) / 2)
    lev = math.log(K * (j + 1) * (j + 2) / DELTA)
    return H, K, J, lev, math.log(2 * K * H * H * J * (j + 1) * (j + 2) / DELTA)


class Policy:
    """One audit policy on S parallel streams at one price."""

    def __init__(self, pop, kind, c, S):
        self.pop, self.kind, self.c, self.S = pop, kind, c, S
        self.tau, self.kh = np.zeros(S), np.full(S, .5)
        self.short, self.audits, self.unsafe = np.zeros(S), np.zeros(S), np.zeros(S, bool)
        self.log, self.j, self.open = [], -1, False
        self.start()

    def start(self):
        eps, self.j, self.s = self.pop.eps, self.j + 1, 0
        if self.kind in ("ac", "ac1"):
            self.H, self.K, self.J = math.inf, K_AC, E.J_FIX
            self.need = math.log(K_AC / DELTA)
            self.gam = np.full(self.S, (math.sqrt(self.need * eps / 3) / (self.c * KAPPA0)) ** (2 / 3))
        else:
            self.H, self.K, self.J, self.need, self.lbar = epoch(self.j, eps)
            root = 4.5 * math.sqrt(eps * self.lbar) if self.kind == "thm7" else math.sqrt(self.need * eps / 3)
            self.gam = (root / (self.c * self.kh)) ** (2 / 3)
        self.lam = .5 ** np.arange(1, self.J + 1)
        self.W, self.Z, self.Q = np.zeros((self.S, self.J, self.K + 1)), np.zeros((self.S, self.K + 1)), np.zeros(self.S)

    def next_check(self):
        """Rounds until the threshold is recomputed: the block length, or the end of the epoch if that is nearer."""
        b = B_LONG if (self.s if self.H == math.inf else self.H) >= LONG else B
        return int(min(b - self.s % b, self.H - self.s))

    def play(self, idx, loss, unif):
        """Rounds with one threshold and one audit rate per stream; loss and unif have one row per stream."""
        n, eps, S, K = idx.shape[1], self.pop.eps, self.S, self.K
        q = np.minimum(1, self.gam * (self.s_block + 1) ** (-1 / 3))
        w = np.where(self.tau == 0, 1., q) if self.kind in ("fo", "ac1") else q
        auto = (self.pop.v[idx] <= self.tau[:, None]) & (self.tau[:, None] > 0)
        paid = auto & (unif < q[:, None])
        self.audits += paid.sum(1)
        self.short += n * np.maximum(self.pop.best - self.pop.coverage(self.tau), 0)
        self.unsafe |= self.pop.Phi(self.tau) > 1e-12
        self.Q += n * w
        r, i = np.nonzero(~auto | paid)
        z = (loss[r, i] - eps) * np.where(auto[r, i], 1., w[r])
        at = r * (K + 1) + self.pop.cell(K)[idx[r, i]]
        for l, lam in enumerate(self.lam):
            self.W[:, l] += np.bincount(at, np.log1p(-lam * z), S * (K + 1)).reshape(S, K + 1)
        self.Z += np.bincount(at, z, S * (K + 1)).reshape(S, K + 1)
        self.s += n

    def certify(self):
        lw = np.cumsum(self.W, 2)
        top = lw.max(1)
        s, k = np.nonzero((top >= self.need) & (np.arange(self.K + 1) / self.K > self.tau[:, None]))
        if len(s):
            m = top[s, k]
            ok = m + np.log(np.exp(lw[s, :, k] - m[:, None]).mean(1)) >= self.need
            np.maximum.at(self.tau, s[ok], k[ok] / self.K)

    def end(self):
        """Slope of the epoch, read at the resolution of its certificates."""
        eps, K, S = self.pop.eps, self.K, np.cumsum(self.Z, 1)
        if self.kind == "thm7":
            g = 7 * np.sqrt(eps * self.lbar / self.Q) + 13 * self.lbar / self.Q
        else:
            g = np.sqrt(2 * eps * self.need / self.Q)
        last = lambda ok: np.where(ok.any(1), K - np.argmax(ok[:, ::-1], 1), 0)
        up, lo = last(S <= 1e-9), last(S <= 1e-9 - (g * self.Q)[:, None])          # sums that are zero up to rounding
        self.kh = np.clip(g / ((up - lo + 1) / K), 1 / (self.j + 2) ** 2, .5)
        self.log.append((self.tau.mean(), self.kh.mean()))
        self.start()

    def advance(self, idx, loss, unif):
        """Any number of rounds, cut at the checks. The audit rate is held at its value at the start of a block."""
        a = 0
        while a < idx.shape[1]:
            left = self.next_check()
            if not self.open:
                self.s_block, self.open = self.s, True
            n = min(left, idx.shape[1] - a)
            cut = slice(a, a + n)
            self.play(idx[:, cut], loss[:, cut], unif[:, cut])
            a += n
            if n == left:
                self.open = False
                self.certify()
                if self.s == self.H:
                    self.end()


def stream(j, h, pop, S, t_max, size=5000):
    """The items of label_price.simulate, in pieces of the given size (a multiple of its block)."""
    rng, aud = np.random.default_rng([SEED, j, h, 0]), np.random.default_rng([SEED, j, h, 1])
    for _ in range(t_max // size):
        parts = []
        for _ in range(size // LP.B):
            idx = rng.integers(0, pop.N, size=(S, LP.B))
            loss = (rng.random(idx.shape) < pop.L[idx]).astype(float) if pop.has_r else pop.L[idx]
            parts.append((idx, loss, aud.random((S, LP.B))))
        yield tuple(np.concatenate(x, 1) for x in zip(*parts))


def policies(j, h, c, S=CHUNK, horizons=T_GRID, kinds=KINDS):
    pop = Population(j)
    ps, out, t = {k: Policy(pop, k, c, S) for k in kinds}, {}, 0
    for idx, loss, unif in stream(j, h, pop, S, max(horizons)):
        t += idx.shape[1]
        for k, p in ps.items():
            p.advance(idx, loss, unif)
        if t in horizons:
            out[str(t)] = {k: dict(short=np.round(p.short, 3).tolist(), audits=p.audits.astype(int).tolist(),
                                   unsafe=p.unsafe.astype(int).tolist(), tau=np.round(p.tau, 5).tolist())
                           for k, p in ps.items()}
    return dict(online=out, epochs={k: np.round(p.log, 5).tolist() for k, p in ps.items()})


# ---------------------------------------------------------------- part (b)

EPS_B, KAPPA_B, K_B, S_B = .1, .2, 10_000, 100
SHAPES = [(g, s) for g in (1 / 4, 1 / 16, 1 / 64) for s in (1, -1)]
PRICES_B = (.1, .3, 1.)
T_B = tuple(int(round(10 ** (5 + i / 4))) for i in range(13))


def look_times(t_max, ratio=1.05):
    out = [500]
    while out[-1] < t_max:
        out.append(min(int(math.ceil(out[-1] * ratio)), t_max))
    return np.array(out)


def growth(i, S=S_B, t_max=T_B[-1], K=K_B):
    """Thresholds of the e-process with union at every look, for one instance of thm:lower: one row per look."""
    g, sign = SHAPES[i]
    rng = np.random.default_rng([SEED_B, i])
    v = (np.arange(1, K + 1) - .5) / K
    r = np.where(v <= .25, EPS_B / 2 + sign * g * EPS_B, np.where(v <= .5, EPS_B, EPS_B + KAPPA_B))
    n0, n1, seen, out = np.zeros((S, K), np.int64), np.zeros((S, K), np.int64), 0, []
    for t in look_times(t_max):
        new = rng.multinomial(t - seen, np.full(K, 1 / K), size=S)
        bad = rng.binomial(new, r)
        n0, n1, seen = n0 + new - bad, n1 + bad, t
        c0, c1 = np.cumsum(n0, 1), np.cumsum(n1, 1)
        s, k = np.nonzero(c1 < EPS_B * (c0 + c1))
        ev = np.full((S, K), -np.inf)
        ev[s, k] = LP.evidence(c0[s, k], c1[s, k], EPS_B)
        ok = ev >= math.log(K / DELTA)
        out.append(np.where(ok.any(1), K - np.argmax(ok[:, ::-1], 1), 0))
    tau_star = .5 + (EPS_B / 8 - sign * g * EPS_B / 4) / KAPPA_B
    return dict(gap=g, sign=sign, tau_star=tau_star, K=K, looks=look_times(t_max).tolist(), k=[x.tolist() for x in out])


# ---------------------------------------------------------------- run

def work(a):
    task, out = a
    t = time.time()
    if task[0] == "ref":
        LP.SEED = SEED                              # in this worker only: the streams of this study
        x = LP.simulate(task[1], task[2], S=CHUNK, grids=(K_AC,), rhos=())
        g = x["grids"][K_AC]
        rec = dict(sizes=x["sizes"], batch=[v.tolist() for v in g["batch"]["U"]],
                   full={str(T): dict(short=np.round(m["U"]["short"], 3).tolist(), unsafe=m["U"]["unsafe"].astype(int).tolist())
                         for T, m in g["online"].items()})
    elif task[0] == "pol":
        rec = policies(*task[1:])
    else:
        rec = growth(task[1])
    R2.write_json(path(out, task), dict(task=list(task), seed=SEED_B if task[0] == "pair" else SEED, **rec))
    return task, time.time() - t


def path(out, task):
    return os.path.join(out, "raw", "-".join(str(x) for x in task) + ".json")


def tasks(part):
    n = range(STREAMS // CHUNK)
    a = [("pol", j, h, c) for h in n for j in POOLS for c in LP.PRICES[j]] + [("ref", j, h) for h in n for j in POOLS]
    return dict(a=a, b=[("pair", i) for i in range(len(SHAPES))]).get(part) or a + [("pair", i) for i in range(len(SHAPES))]


def cmd_run(a):
    os.makedirs(os.path.join(a.out, "raw"), exist_ok=True)
    todo = [x for x in tasks(a.part) if not os.path.exists(path(a.out, x))]
    start, t, secs, state = R2.utc_now(), time.time(), {}, R2.git_state()          # the code that the workers run
    procs = int(os.environ.get("JEV_PROCS", 6))
    with Pool(procs, maxtasksperchild=1) as pool:
        for x, s in pool.imap_unordered(work, [(x, a.out) for x in todo]):
            secs["-".join(map(str, x))] = round(s, 1)
            print(f"{x}: {s:.0f}s", flush=True)
    R2.write_json(os.path.join(a.out, f"run-{a.part or 'all'}.json"), dict(
        start_utc=start, end_utc=R2.utc_now(), procs=procs, wall_seconds=round(time.time() - t, 1),
        task_seconds=dict(sorted(secs.items())), git=state, environment=R2.environment()), indent=1)


def cmd_dev(a):
    """Development pool only (LinearRisk, eps = 5%): that every method runs, and how long it takes."""
    for kind in KINDS:
        t = time.time()
        x = policies(91, 0, .3, S=a.streams, horizons=(a.horizon,), kinds=(kind,))["online"][str(a.horizon)][kind]
        print(kind, f"{time.time() - t:.0f}s lost {100 * np.mean(x['short']) / a.horizon:.2f} audits "
              f"{100 * np.mean(x['audits']) / a.horizon:.2f} unsafe {sum(x['unsafe'])}", flush=True)


# ---------------------------------------------------------------- analysis: written before any result was read

REPS, FACTOR = 10_000, 2.
ROWS = KINDS + ("nh",)
MAIN = [(j, c) for j in POOLS if j not in (LP.SAFE_POOL, LP.CONTROL) for c in LP.PRICES[j]]
ALL = [(j, c) for j in POOLS for c in LP.PRICES[j]]
SHOWN = MAIN + [(j, c) for j in (LP.SAFE_POOL, LP.CONTROL) for c in LP.PRICES[j]]


def read(out, *task):
    x = R2.read_json(path(out, task))
    if x["task"] != list(task) or x["seed"] != (SEED_B if task[0] == "pair" else SEED):
        raise SystemExit(f"{task}: not the design")
    return x


def clopper(k, n):
    from safety_tables import cp
    return [float(v) for v in cp(k, n)]


def cell(out, j, c, ph, refs):
    """All costs of one pool at one price. The best batch size is chosen on the first half of the streams and every cost,
    ratio and interval comes from the other half; unsafe streams are counted on all of them."""
    n_chunks, half = STREAMS // CHUNK, STREAMS // 2
    gap = np.maximum(ph["oracle_coverage"] - ph["coverage"], 0.)
    pol = [read(out, "pol", j, h, c) for h in range(n_chunks)]
    ns, ks = np.array(refs[0]["sizes"]), np.concatenate([np.array(r["batch"]) for r in refs], 1)
    ell, eps, res = math.log(K_AC / DELTA), {**LP.POOLS, **LP.DEV}[j][1], {}
    draw = np.random.default_rng([SEED, 99]).integers(0, half, size=(REPS, half))
    for T in T_GRID:
        t = str(T)
        fit = ns <= T // 2
        cost = c * ns[fit, None] + T * gap[ks[fit]]
        best = int(np.argmin(cost[:, :half].mean(1)))
        nh = LP.nearest(ns[fit], (T * math.sqrt(2 * eps * ell) / (2 * c * KAPPA0)) ** (2 / 3))
        col = lambda k, f: np.concatenate([np.array(x["online"][t][k][f], float) for x in pol])
        full = np.concatenate([np.array(r["full"][t]["short"]) for r in refs])
        tot = {k: col(k, "short") + c * col(k, "audits") for k in KINDS}
        tot.update(nh=cost[nh], batch=cost[best], full=full)
        bad = {k: int(col(k, "unsafe").sum()) for k in KINDS}
        bad.update(nh=int(ph["unsafe"][ks[nh]].sum()), batch=int(ph["unsafe"][ks[best]].sum()),
                   full=int(sum(sum(r["full"][t]["unsafe"]) for r in refs)))
        ev = {k: v[half:] for k, v in tot.items()}
        mean = {k: v[draw].mean(1) for k, v in ev.items()}
        x = {k: dict(points=float(100 * v.mean() / T), unsafe=bad[k], unsafe_ci=clopper(bad[k], STREAMS)) for k, v in ev.items()}
        for k in ROWS:
            for base in ("batch", "full"):
                x[k]["per_" + base] = dict(ratio=float(ev[k].mean() / ev[base].mean()),
                                           ci=np.percentile(mean[k] / mean[base], [2.5, 97.5]).tolist())
        x["batch"]["n"], x["nh"]["n"] = int(ns[best]), int(ns[nh])
        for k in KINDS:
            x[k]["fee"] = float(100 * c * col(k, "audits")[half:].mean() / T)
        res[t] = x
    return res


def slopes(out):
    """Part (b): largest cost over the six instances, its slopes by decade, and the same for the ratio."""
    rec = [read(out, "pair", i) for i in range(len(SHAPES))]
    t = np.array(rec[0]["looks"])
    gap = np.stack([np.maximum(r["tau_star"] - np.array(r["k"]) / r["K"], 0.) for r in rec])          # instance, look, stream
    bad = max(int((np.array(r["k"]) / r["K"] > r["tau_star"] + 1e-12).any(0).sum()) for r in rec)
    held = np.maximum.accumulate(np.stack([np.array(r["k"]) for r in rec]), 1) / K_B                   # full feedback keeps thresholds
    lost = np.maximum(np.array([r["tau_star"] for r in rec])[:, None, None] - held, 0.)
    star = np.array([r["tau_star"] for r in rec])
    a, b = slice(0, S_B // 2), slice(S_B // 2, None)
    full = {}
    for T in T_B:
        width = np.minimum(np.r_[t[1:], t[-1]], T) - np.minimum(t, T)
        full[T] = float((star[:, None] * min(t[0], T) + (lost * width[None, :, None]).sum(1))[:, b].mean(1).max())
    res = dict(unsafe=bad, full=[full[T] for T in T_B], batch={}, slope={})
    for c in PRICES_B:
        row = []
        for T in T_B:
            ok = t <= T // 2
            cost = c * t[None, ok] + T * gap[:, ok][:, :, a].mean(2)
            i = int(np.argmin(cost.max(0)))
            row.append(float((c * t[ok][i] + T * gap[:, i, b].mean(1)).max()))
        res["batch"][f"{c:g}"] = row
    fit = lambda y, lo: float(np.polyfit(np.log([T for T in T_B if lo <= T <= 10 * lo]),
                                         np.log([v for T, v in zip(T_B, y) if lo <= T <= 10 * lo]), 1)[0])
    for lo in (10 ** 5, 10 ** 6, 10 ** 7):
        res["slope"][str(lo)] = dict(full=fit(res["full"], lo), **{f"batch|{c}": fit(y, lo) for c, y in res["batch"].items()},
                                     **{f"ratio|{c}": fit(np.array(y) / res["full"], lo) for c, y in res["batch"].items()})
    return res


def verdict(cells):
    T, first = str(T_GRID[-1]), str(T_GRID[0])
    at = lambda j, c, t: cells[f"{j}|{c:g}"][t]
    r = lambda k, t: [at(j, c, t)[k]["per_batch"]["ratio"] for j, c in MAIN]
    v = dict(cells=len(MAIN), within={k: {str(t): int(sum(x <= FACTOR for x in r(k, str(t)))) for t in T_GRID} for k in ROWS},
             falls=int(sum(at(j, c, T)["thm7"]["points"] < at(j, c, first)["thm7"]["points"] for j, c in MAIN)))
    v["predictions"] = dict(
        P1=all(x > 1 for t in T_GRID for x in r("thm7", str(t))),
        P2=all(a < b for a, b in zip(r("fo", T), r("thm7", T))),
        P3=v["within"]["thm7"][T] <= 4,
        P4=v["falls"] == len(MAIN),
        P5=all(x["unsafe_ci"][0] <= DELTA for z in cells.values() for y in z.values() for x in y.values()))
    return v


def summarise(out):
    cells = {}
    for j in POOLS:
        ph = LP.setup(j, K_AC)[0]
        refs = [read(out, "ref", j, h) for h in range(STREAMS // CHUNK)]
        for c in LP.PRICES[j]:
            cells[f"{j}|{c:g}"] = cell(out, j, c, ph, refs)
    s, v = slopes(out), verdict(cells)
    near = lambda x, y: abs(x - y) <= .05
    last, early = s["slope"][str(10 ** 7)], s["slope"][str(10 ** 5)]
    v["predictions"].update(P6=near(last["full"], .5), P7=all(near(last[f"batch|{c:g}"], 2 / 3) for c in PRICES_B),
                            P8=all(near(last[f"ratio|{c:g}"], 1 / 6) for c in PRICES_B),
                            P9=all(early[f"ratio|{c:g}"] > 1 / 6 for c in PRICES_B))
    v["predictions"] = {k: bool(x) for k, x in v["predictions"].items()}
    return dict(cells=cells, growth=s, verdict=v)


NAMES = dict(thm7=r"Policy of \cref{thm:main-upper}", fo="Same, first-order constants", ac=r"\AC, one epoch",
             ac1=r"\AC, weight one before automation", nh=r"Batch of $n_H$, $\hat\kappa=0.2$ (knows $T$)",
             batch="Best batch (knows $T$)", full="Full feedback")
BRIEF = dict(thm7=r"\cref{thm:main-upper}", fo="First-order", ac=r"\AC", ac1=r"\AC, weight 1", nh="$n_H$ batch",
             batch="Best batch", full="Full feedback")


def tables(s, folder):
    span = lambda k, t: [s["cells"][f"{j}|{c:g}"][str(t)][k]["per_batch"]["ratio"] for j, c in MAIN]
    main = [" & ".join([NAMES[k]] + [f"{min(span(k, t)):.1f} to {max(span(k, t)):.1f} ({s['verdict']['within'][k][str(t)]})"
                                      for t in T_GRID]) + r"\\" for k in ROWS]
    R2_write(os.path.join(folder, "ap_main.tex"), main)
    for name, t in (("ap_first", T_GRID[0]), ("ap_last", T_GRID[-1])):
        rows = []
        for k in ("full", "batch", "nh") + KINDS:
            x = [s["cells"][f"{j}|{c:g}"][str(t)][k] for j, c in SHOWN]
            rows.append(" & ".join([BRIEF[k]] + [f"{y['points']:.1f}" + (rf"\,\textcolor{{cBad}}{{[{y['unsafe']}]}}" if y["unsafe"] else "")
                                                 for y in x]) + r"\\")
        R2_write(os.path.join(folder, name + ".tex"), rows)
    rows = []
    for d, lo in ((5, 10 ** 5), (6, 10 ** 6), (7, 10 ** 7)):
        y = s["growth"]["slope"][str(lo)]
        rows.append(" & ".join([f"$10^{d}$ to $10^{d + 1}$", f"{y['full']:.2f}"]
                               + [f"{y[f'{k}|{c:g}']:.2f}" for k in ("batch", "ratio") for c in PRICES_B]) + r"\\")
    R2_write(os.path.join(folder, "ap_growth.tex"), rows)


def R2_write(file, rows):
    with open(file, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(rows) + "\n")


def macros(s):
    """Values of the \\Ap... macros over the cells with an unsafe threshold. A and D: the smallest and the largest horizon."""
    out, at = {}, lambda j, c, t: s["cells"][f"{j}|{c:g}"][str(t)]
    span = lambda name, x, d=1: out.update({name + "Lo": f"{min(x):.{d}f}", name + "Hi": f"{max(x):.{d}f}"})
    short = dict(thm7="Thm", fo="Fo", ac="Ac", ac1="Aw", nh="Nh", batch="Batch", full="Full")
    for q, t in (("A", T_GRID[0]), ("D", T_GRID[-1])):
        for k in ROWS:
            span(f"Ap{short[k]}{q}", [at(j, c, t)[k]["per_batch"]["ratio"] for j, c in MAIN])
            out[f"Ap{short[k]}{q}In"] = s["verdict"]["within"][k][str(t)]
        for k in ("thm7", "fo", "batch", "full"):
            span(f"ApPts{short[k]}{q}", [at(j, c, t)[k]["points"] for j, c in MAIN])
    for k in ("thm7", "fo"):
        span(f"Ap{short[k]}Safe", [at(j, c, T_GRID[-1])[k]["points"] for j, c in ALL if j == LP.SAFE_POOL])
    top = max((y for z in s["cells"].values() for w in z.values() for y in w.values()), key=lambda y: y["unsafe"])
    out.update(ApUnsafeMax=top["unsafe"], ApUnsafeLo=f"{100 * top['unsafe_ci'][0]:.1f}",
               ApUnsafeHi=f"{100 * top['unsafe_ci'][1]:.1f}")
    for q, lo in zip("ABC", (10 ** 5, 10 ** 6, 10 ** 7)):
        y = s["growth"]["slope"][str(lo)]
        out[f"ApGrowFull{q}"] = f"{y['full']:.2f}"
        for part in ("batch", "ratio"):
            span(f"ApGrow{part.capitalize()}{q}", [v for k, v in y.items() if k.startswith(part)], 2)
    out.update(ApHeld=sum(s["verdict"]["predictions"].values()), ApPredictions=len(s["verdict"]["predictions"]),
               ApFalls=s["verdict"]["falls"])
    return out


def full_summary():
    s = summarise(OUT)
    raw = os.path.join(OUT, "raw")
    s["raw_sha256"] = {f: R2.sha256_file(os.path.join(raw, f)) for f in sorted(os.listdir(raw))}
    s["macros"] = macros(s)
    return s


def cmd_summary(a):
    s = full_summary()
    R2.write_json(os.path.join(OUT, "summary.json"), s, indent=1)
    tables(s, os.path.join(LP.RES, "tables"))
    print(s["verdict"], s["growth"]["slope"])


def cmd_check(a):
    """Recompute the summary and the tables from raw/ and compare with the stored ones."""
    import json
    import tempfile
    s = json.loads(json.dumps(full_summary()))
    if s != R2.read_json(os.path.join(OUT, "summary.json")):
        raise SystemExit("summary.json differs from the records")
    with tempfile.TemporaryDirectory() as d:
        tables(s, d)
        for f in os.listdir(d):
            with open(os.path.join(d, f), "rb") as x, open(os.path.join(LP.RES, "tables", f), "rb") as y:
                if x.read() != y.read():
                    raise SystemExit(f"{f} differs from the records")
    print("PASS: summary and tables match the records")


if __name__ == "__main__":
    q = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = q.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--out", required=True)
    r.add_argument("--part", choices=("a", "b"))
    d = sub.add_parser("dev")
    d.add_argument("--streams", type=int, default=50)
    d.add_argument("--horizon", type=int, default=300_000)
    sub.add_parser("summary")
    sub.add_parser("check")
    a = q.parse_args()
    dict(run=cmd_run, dev=cmd_dev, summary=cmd_summary, check=cmd_check)[a.cmd](a)
