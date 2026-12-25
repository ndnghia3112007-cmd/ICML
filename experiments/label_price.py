"""What hidden labels cost at a finite horizon, by a design fixed before the run.

    python3 experiments/label_price.py dev --pool 91 --streams 100    # development pool, used to fix the design
    python3 experiments/label_price.py run --out DIR [--tasks 1:0,3:7]  # JEV_PROCS workers, default 6
    python3 experiments/label_price.py summary                        # summary.json and the tables
    python3 experiments/label_price.py check                          # recomputes them from raw/ and compares

The questions, the design, the predictions and the sentence for each outcome are in README.md of
results/label-price-20261222, committed before any evaluation run (Markdown notes are not part of the archive).

One pass over a stream of 3 x 10^6 items gives every method on that stream, so all comparisons are paired.

Full feedback sees every loss at no charge and recomputes its threshold every 100 rounds:
    U  dyadic e-process of engine.EProc, threshold K/delta;       F  the same process, threshold 1/delta, fixed sequence;
    B  exact binomial tests, fixed sequence, at rounds 500 * 2^(i/LOOKS_PER_DOUBLING), level delta/((i+1)(i+2)) at look i;
    A  one adaptive bet per threshold, fixed sequence (the rule of "constant rate" below at audit rate one).
Batch: the first n items of the stream are labelled before deployment and the threshold is fixed. Tests U, F (the
e-process) and B (binomial at level delta, one look). Sizes n = 500 * 2^(i/4), up to T/2.
    Cost = c n + T max(C* - F(tau), 0), as engine.run charges a committed batch.
Constant rate, in the manner of B-PAC (Yu et al., 2026, Eqs. 3 and 5 to 9): deferred items reveal their loss, automated
items are audited with probability 0.7 in the first 200 rounds and rho afterwards; increment
D = (eps - L O/pi) 1{V <= tau}, bet min{max{sum D/(sum D^2 + 1), 0}, 0.9/M} with M = max{eps, 1/pi_min - eps}, fixed
sequence. Changes against that paper: the budget is on the risk of the automated items, so the factor 1 - rho_min is
absent and the sequence starts at k0; bets and thresholds change every 100 rounds; a certified threshold stays certified.

Every pool has binary losses, so each process is a function of the counts of losses and non-losses in each score bin.
Random numbers: chunk h of pool j (50 streams) draws items from default_rng([SEED, j, h, 0]) as engine.run does, and the
uniforms that decide audits from default_rng([SEED, j, h, 1]); all rates share these uniforms.
"""
import argparse
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
from scipy.stats import binom

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import engine as E
import run_e2 as R2
import run_e3 as R3
import run_experiments as RX

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
OUT = os.path.join(RES, "label-price-20261222")
SEED = 2026122220
POOLS = {1: ("banking77:tfidf", .03), 2: ("banking77:bge", .03), 3: ("clinc150:tfidf", .03), 4: ("clinc150:bge", .03),
         5: ("civil:tfidf", .03), 6: ("router", .05)}
DEV = {90: ("linear", .03), 91: ("linear", .05)}
T_GRID = (100_000, 300_000, 1_000_000, 3_000_000)
GRIDS = (2000, 200)                              # 2000 >= sqrt(T) at every horizon (thm:upper); 200 is the P1 default
B, CHUNK, STREAMS, DELTA = E.B_FIX, 50, 400, .05
PRICES = {**{j: (.1, .3, 1.) for j in (1, 2, 3, 4, 5, 90, 91)}, 6: (.1,)}      # TicketRouter at c = .3 and 1 is a cell of E3
SAFE_POOL = 4                                    # CLINC150/BGE: every threshold is safe
CONTROL = 90                                     # LinearRisk, eps = 3%: linear margin, on streams that no development run used
CHUNKS = {**{j: range(STREAMS // CHUNK) for j in POOLS}, CONTROL: range(STREAMS // CHUNK, 2 * STREAMS // CHUNK)}
REPS = 10_000
LOOKS_PER_DOUBLING = 1
RHO_PAPER = .05
RHOS = tuple(RHO_PAPER * 2. ** i for i in range(-2, 5))
WARM, RHO_WARM, BET_CAP = 200, .7, .9


def sizes(t_max):
    """500 * 2^(i/4), rounded to blocks, up to t_max: the looks of reference B, and the batch sizes (used up to T/2)."""
    out, i = [], 0
    while True:
        n = int(round(500 * 2 ** (i / 4) / B)) * B
        if n > t_max:
            return out
        out.append(n)
        i += 1


def setup(j, K):
    name, eps = {**POOLS, **DEV}[j]
    pop = RX.pop(name, eps)
    Phi, ts = RX.P.truth(pop, eps)
    ph = E._phase_setup(pop, eps, K, Phi, ts)
    if not ("r" in pop or np.all((pop["L"] == 0) | (pop["L"] == 1))):
        raise SystemExit(f"{name}: the count form needs binary losses")
    return ph, eps, float(ts), R2.pool_kappa(Phi, ts)


def bets(eps):
    lam = E.lambdas()
    return np.log1p(lam * eps), np.log1p(-lam * (1 - eps))        # factor of a non-loss, of a loss


def evidence(n0, n1, eps):
    """log of the dyadic mixture for counts of non-losses n0 and losses n1 (1-d arrays)."""
    a, b = bets(eps)
    lw = n0[:, None] * a + n1[:, None] * b
    m = lw.max(1)
    return m + np.log(np.exp(lw - m[:, None]).sum(1)) - np.log(len(a))


def reach(counts, fac, gain, goal):
    """Largest log-wealth of the bets (the mixture is at most this), and how many blocks must pass before one of them can
    reach goal, when a block adds at most gain[l] to bet l. counts and fac: one array per value of the increment."""
    top, wait = np.full(len(goal), -np.inf), np.full(len(goal), np.inf)
    for q, g in enumerate(gain):
        lw = sum(x * f[q] for x, f in zip(counts, fac))
        np.maximum(top, lw, out=top)
        np.minimum(wait, (goal - lw) / g, out=wait)
    return top, np.maximum(np.floor(wait - 1e-6), 1)


def last_in_sequence(ok, k0):
    """Largest certified grid point of a fixed sequence that starts at k0; ok has one column per grid point from k0 on."""
    last = np.where(ok.all(1), k0 + ok.shape[1] - 1, k0 + np.argmin(ok, 1) - 1)
    return np.where(last >= k0, last, 0)


class Counts:
    """Losses and non-losses seen so far by score bin, and their running sums from grid point lo upwards."""

    def __init__(self, S, K, parts):
        self.S, self.K = S, K
        self.H = np.zeros((parts, S, K + 1))
        self.lo, self.base = 0, np.zeros((parts, S))

    def add(self, part, s, b, w=None):
        np.add.at(self.H[part], (s, b), 1. if w is None else w)
        low = b < self.lo
        if low.any():
            self.base[part] += np.bincount(s[low], minlength=self.S)

    def raise_lo(self, lo):
        if lo > self.lo:
            self.base += self.H[:, :, self.lo:lo].sum(2)
            self.lo = lo

    def window(self, rows, lo):
        """Counts with score at most each grid point from lo on, for some of the streams."""
        return (self.base[:, rows, None] + np.cumsum(self.H[:, rows, self.lo:], axis=2))[:, :, lo - self.lo:]

    def full(self):
        return np.cumsum(self.H, axis=2)


class Reference:
    """Full feedback with the e-process: U and F on the same counts. Matches engine.EProc fed with every item."""

    def __init__(self, S, K, eps):
        self.K, self.k0, self.eps = K, K // 4, eps
        self.thr = dict(U=np.log(K / DELTA), F=np.log(1 / DELTA))
        self.cert = np.zeros((S, K + 1), bool)                       # crossed 1/delta at some block
        self.k = dict(U=np.zeros(S, int), F=np.zeros(S, int))
        self.gain, self.due, self.next = B * np.log1p(E.lambdas() * eps), np.zeros((S, K + 1)), np.zeros(S)

    def lowest_open(self, rows=slice(None)):
        """Smallest grid point that can still change U or F in these streams."""
        f = self.k["F"][rows]
        return int(min(self.k["U"][rows].min() + 1, np.where(f > 0, f + 1, self.k0).min(), self.K))

    def update(self, counts, block):
        """A block adds at most gain to any log-wealth, so a grid point is looked at again only when it could cross."""
        rows = np.flatnonzero(self.next <= block)
        if not len(rows):
            return
        lo, K, eps = self.lowest_open(rows), self.K, self.eps
        n0, n1 = counts.window(rows, lo)
        k = np.arange(lo, K + 1)
        live = lambda: (~self.cert[rows, lo:] & (k >= self.k0)) | (k > self.k["U"][rows, None])
        r, i = np.nonzero(live() & (self.due[rows, lo:] <= block))
        x0, x1, s, i = n0[r, i], n1[r, i], rows[r], lo + i
        top, wait = reach((x0, x1), bets(eps), self.gain, np.where(self.cert[s, i], self.thr["U"], self.thr["F"]))
        hit = np.flatnonzero(top >= self.thr["F"] - 1e-9)
        if len(hit):
            ev = evidence(x0[hit], x1[hit], eps)
            f, u = hit[ev >= self.thr["F"]], hit[ev >= self.thr["U"]]
            self.cert[s[f], i[f]] = True
            np.maximum.at(self.k["U"], s[u], i[u])
            self.k["F"][rows] = last_in_sequence(self.cert[rows, self.k0:], self.k0)
        self.due[s, i] = block + wait
        self.next[rows] = np.where(live(), self.due[rows, lo:], np.inf).min(1)


def one_look(counts, eps):
    """Thresholds of a batch made of the counted items, for tests U, F and B, and the binomial p-values from k0 on."""
    n0, n1 = counts.full()
    S, K = counts.S, counts.K
    k0 = K // 4
    ev = np.full((S, K + 1), -np.inf)
    s, i = np.nonzero(n1 < eps * (n0 + n1))
    ev[s, i] = evidence(n0[s, i], n1[s, i], eps)
    u = ev >= np.log(K / DELTA)
    u[:, 0] = True
    n = n0 + n1
    p = np.where(n[:, k0:] > 0, binom.cdf(n1[:, k0:], np.maximum(n[:, k0:], 1), eps), 1.)
    return dict(U=K - np.argmax(u[:, ::-1], 1), F=last_in_sequence(ev[:, k0:] >= np.log(1 / DELTA), k0),
                B=last_in_sequence(p <= DELTA, k0)), p


class Audited:
    """Constant audit rate rho, thresholds by a fixed sequence. An increment is D = (eps - L O/pi) 1{V <= tau}: eps for
    an item with no observed loss, eps - 1 for a loss of a deferred item, eps - 1/pi for an audited loss."""

    def __init__(self, S, K, eps, rho):
        self.S, self.K, self.k0, self.eps, self.rho = S, K, K // 4, eps, rho
        self.lo, self.k, self.audits = self.k0, np.zeros(S, int), np.zeros(S)
        self.cert = np.zeros((S, K + 1), bool)

    def observe(self, bins, loss, unif, pi):
        """Audits of one block, and the bins of the losses seen without and with an audit."""
        below = bins <= self.k[:, None]
        audit = below & (unif < pi)
        self.audits += audit.sum(1)
        return np.nonzero(loss & ~below), np.nonzero(loss & audit)

    def settle(self, rows=slice(None)):
        self.k[rows] = last_in_sequence(self.cert[rows, self.k0:], self.k0)
        self.lo = int(np.where(self.k > 0, self.k + 1, self.k0).min())


class Mixture(Audited):
    """The e-process of reference F on these increments: the mixture of the bets 2^-l rho, l = 1..J. While everything
    is deferred no item can be audited, so the warm-up rate of the paper that we follow would change nothing."""

    def __init__(self, S, K, eps, rho):
        super().__init__(S, K, eps, rho)
        self.counts = Counts(S, K, 2)
        self.fac = [np.log1p(E.lambdas() * rho * d) for d in (eps, eps - 1, eps - 1 / rho)]
        self.gain, self.due, self.next = B * self.fac[0], np.zeros((S, K + 1)), np.zeros(S)

    def update(self, bins, loss, unif, block, items):
        """items: the Counts of all items of the stream. Waiting times as in Reference."""
        for part, at in enumerate(self.observe(bins, loss, unif, self.rho)):
            self.counts.add(part, at[0], bins[at])
        rows = np.flatnonzero(self.next <= block)
        if not len(rows):
            return
        self.counts.raise_lo(self.lo)
        lo, thr = int(min(np.where(self.k[rows] > 0, self.k[rows] + 1, self.k0).min(), self.K)), np.log(1 / DELTA)
        r, i = np.nonzero(~self.cert[rows, lo:] & (self.due[rows, lo:] <= block))
        n = items.window(rows, lo).sum(0)[r, i]
        dl, al = self.counts.window(rows, lo)[:, r, i]
        x, s, i = (n - dl - al, dl, al), rows[r], lo + i
        top, wait = reach(x, self.fac, self.gain, np.full(len(s), thr))
        hit = np.flatnonzero(top >= thr - 1e-9)
        if len(hit):
            lw = sum(y[hit][:, None] * f for y, f in zip(x, self.fac))
            m = lw.max(1)
            ok = hit[m + np.log(np.exp(lw - m[:, None]).sum(1)) - np.log(E.J_FIX) >= thr]
            self.cert[s[ok], i[ok]] = True
            self.settle(rows)
        self.due[s, i] = block + wait
        self.next[rows] = np.where(self.cert[rows, lo:], np.inf, self.due[rows, lo:]).min(1)


class OneBet(Audited):
    """The bets and the audit schedule of B-PAC: one bet per threshold, min{max{sum D/(sum D^2 + 1), 0}, 0.9/M}."""

    def __init__(self, S, K, eps, rho):
        super().__init__(S, K, eps, rho)
        self.logw, self.d1, self.d2 = (np.zeros((S, K + 1)) for _ in range(3))

    def update(self, bins, loss, unif, block, items):
        pi = RHO_WARM if block * B < WARM else self.rho
        seen = self.observe(bins, loss, unif, pi)
        if self.lo > self.K:
            return

        def cum(s, b):
            h = np.zeros((self.S, self.K + 1 - self.lo))
            np.add.at(h, (s, np.maximum(b - self.lo, 0)), b <= self.K)
            return np.cumsum(h, 1)

        eps, o = self.eps, slice(self.lo, None)
        dl, al = (cum(at[0], bins[at]) for at in seen)
        none = cum(np.repeat(np.arange(self.S), bins.shape[1]), bins.ravel()) - dl - al
        lam = np.minimum(np.maximum(self.d1[:, o] / (self.d2[:, o] + 1), 0.), BET_CAP / max(eps, 1 / pi - eps))
        for n, d in ((none, eps), (dl, eps - 1), (al, eps - 1 / pi)):
            self.logw[:, o] += n * np.log1p(lam * d)
            self.d1[:, o] += n * d
            self.d2[:, o] += n * d * d
        new = (self.logw[:, o] >= np.log(1 / DELTA)) & ~self.cert[:, o]
        if new.any():
            self.cert[:, o] |= new
            self.settle()


def looks(n_sizes, per_doubling):
    step = 4 // per_doubling
    return {i: j for j, i in enumerate(range(0, n_sizes, step))}


def simulate(j, h, S=CHUNK, grids=GRIDS, horizons=T_GRID, rhos=RHOS, per_doubling=(LOOKS_PER_DOUBLING,)):
    """All methods on chunk h of pool j. The binomial reference may be run with several look schedules (development)."""
    rng, aud = np.random.default_rng([SEED, j, h, 0]), np.random.default_rng([SEED, j, h, 1])
    setups = {K: setup(j, K)[0] for K in grids}
    eps, first = setup(j, grids[0])[1], setups[grids[0]]
    ns = sizes(max(horizons))
    st = {}
    for K, ph in setups.items():
        m = {f"B{q}" if len(per_doubling) > 1 else "B": q for q in per_doubling}
        rate = {f"rho{r:g}": Mixture(S, K, eps, r) for r in rhos}
        if RHO_PAPER in rhos:
            rate["onebet"] = OneBet(S, K, eps, RHO_PAPER)
        names = ["U", "F", *m, *rate]
        st[K] = dict(ph=ph, gap=np.maximum(ph["oracle_coverage"] - ph["coverage"], 0.), counts=Counts(S, K, 2),
                     ref=Reference(S, K, eps), looks={name: looks(len(ns), q) for name, q in m.items()},
                     kB={name: np.zeros(S, int) for name in m},
                     rate=rate,
                     short={x: np.zeros(S) for x in names}, unsafe={x: np.zeros(S, bool) for x in names},
                     batch=dict(U=[], F=[], B=[]), out={})
    rows = np.repeat(np.arange(S), B)
    t0, i_n = 0, 0
    while t0 < max(horizons):
        idx = rng.integers(0, first["N"], size=(S, B))
        L = (rng.random(idx.shape) < first["L"][idx]).astype(float) if first["has_r"] else first["L"][idx]
        unif = aud.random((S, B))
        hit = L > 0
        loss = hit.ravel()
        t1 = t0 + B
        for K, x in st.items():
            bins = x["ph"]["bins"][idx]
            ks = {**x["ref"].k, **x["kB"], **{m: r.k for m, r in x["rate"].items()}}
            for m, k in ks.items():
                x["short"][m] += B * x["gap"][k]
                x["unsafe"][m] |= x["ph"]["unsafe"][k]
            b = bins.ravel()
            x["counts"].add(0, rows[~loss], b[~loss])
            x["counts"].add(1, rows[loss], b[loss])
            x["counts"].raise_lo(min([x["ref"].lowest_open(), K] + [r.lo for r in x["rate"].values()]))
            x["ref"].update(x["counts"], t0 // B)
            for r in x["rate"].values():
                r.update(bins, hit, unif, t0 // B, x["counts"])
            if i_n < len(ns) and t1 == ns[i_n]:
                k, p = one_look(x["counts"], eps)
                for cert, v in k.items():
                    x["batch"][cert].append(v)
                for m, lk in x["looks"].items():
                    if i_n in lk:
                        level = DELTA / ((lk[i_n] + 1) * (lk[i_n] + 2))
                        x["kB"][m] = np.maximum(x["kB"][m], last_in_sequence(p <= level, K // 4))
            if t1 in horizons:
                x["out"][t1] = {m: dict(short=x["short"][m].copy(), unsafe=x["unsafe"][m].copy(),
                                        audits=x["rate"][m].audits.copy() if m in x["rate"] else np.zeros(S)) for m in x["short"]}
        if i_n < len(ns) and t1 == ns[i_n]:
            i_n += 1
        t0 = t1
    return dict(sizes=ns, grids={K: dict(online=x["out"], batch=x["batch"]) for K, x in st.items()})


def record(j, h, **kw):
    """The raw record of one chunk: integers, and lost coverage in rounds to three decimals."""
    x = simulate(j, h, **kw)
    name, eps = {**POOLS, **DEV}[j]
    return dict(pool_id=j, pool=name, eps=eps, chunk=h, seed=[SEED, j, h], streams=CHUNK, sizes=x["sizes"], grids={
        str(K): dict(batch={c: [v.tolist() for v in ks] for c, ks in g["batch"].items()},
                     online={str(T): {m: dict(short=np.round(v["short"], 3).tolist(), unsafe=v["unsafe"].astype(int).tolist(),
                                              **(dict(audits=v["audits"].astype(int).tolist()) if m in ("onebet",) or m.startswith("rho") else {}))
                                      for m, v in ms.items()} for T, ms in g["online"].items()})
        for K, g in x["grids"].items()})


def work(a):
    (j, h), out = a
    t = time.time()
    R2.write_json(os.path.join(out, "raw", f"pool-{j}-chunk-{h}.json"), record(j, h))
    return j, h, time.time() - t


def cmd_run(a):
    tasks = [(j, CHUNKS[j][i]) for i in range(STREAMS // CHUNK) for j in CHUNKS]
    if a.tasks:
        tasks = [tuple(map(int, x.split(":"))) for x in a.tasks.split(",")]
    os.makedirs(os.path.join(a.out, "raw"), exist_ok=True)
    tasks = [x for x in tasks if not os.path.exists(os.path.join(a.out, "raw", "pool-{}-chunk-{}.json".format(*x)))]
    start, t, secs = R2.utc_now(), time.time(), {}
    procs = min(int(os.environ.get("JEV_PROCS", 6)), 6)
    with Pool(procs) as pool:
        for j, h, s in pool.imap_unordered(work, [(x, a.out) for x in tasks]):
            secs[f"{j}:{h}"] = round(s, 1)
            print(f"pool {j} chunk {h}: {s:.0f}s", flush=True)
    R2.write_json(os.path.join(a.out, "run.json"), dict(
        start_utc=start, end_utc=R2.utc_now(), procs=procs, wall_seconds=round(time.time() - t, 1),
        task_seconds=dict(sorted(secs.items())), git=R2.git_state(), environment=R2.environment()), indent=1)


def cmd_dev(a):
    """Development pools only: machine time, and the look schedule of the binomial reference."""
    if a.pool not in DEV:
        raise SystemExit("development pools only")
    t = time.time()
    x = simulate(a.pool, a.chunk, S=a.streams, horizons=tuple(T for T in T_GRID if T <= a.horizon), per_doubling=(1, 2, 4),
                 grids=GRIDS if a.grid is None else (a.grid,), rhos=RHOS if a.rates else ())
    print(f"{time.time() - t:.0f} s")
    for K, g in x["grids"].items():
        for T, ms in g["online"].items():
            print(K, T, {m: f"{100 * v['short'].mean() / T:.3f}+{100 * v['audits'].mean() / T:.3f}c u{int(v['unsafe'].sum())}"
                         for m, v in ms.items()})


# ---------------------------------------------------------------- analysis

LOG = {"U": lambda K: np.log(K / DELTA), "F": lambda K: np.log(1 / DELTA), "B": lambda K: np.log(1 / DELTA)}
PAIRS = ("U", "F", "B", "BF", "best", "U_nh", "F_nh", "rate05", "rate", "onebet")


def load(folder, j, chunks):
    recs = [R2.read_json(os.path.join(folder, "raw", f"pool-{j}-chunk-{h}.json")) for h in chunks]
    for h, r in zip(chunks, recs):
        if (r["pool"], r["eps"]) != {**POOLS, **DEV}[j] or r["seed"] != [SEED, j, h] or r["streams"] != CHUNK:
            raise SystemExit(f"pool {j} chunk {h}: not the design")
    return recs


def first_order(eps, c, kappa, ell, T):
    """Best batch over full feedback when a test with log-evidence ell leaves the coverage gap sqrt(2 eps ell/n)/kappa."""
    return 1.5 * 2 ** (-2 / 3) * (c * kappa / np.sqrt(2 * eps * ell)) ** (1 / 3) * T ** (1 / 6)


def nearest(ns, n):
    return int(np.argmin(np.abs(np.log(np.asarray(ns) / n))))


def analyse_pool(j, recs, K, reps=REPS):
    """Every ratio of pool j on grid K. Sizes, rates and tests are chosen on the first half of the streams and every
    number below comes from the other half; one bootstrap of whole streams serves all methods, prices and horizons."""
    from safety_tables import cp
    ph, eps, ts, kappa = setup(j, K)
    gap = np.maximum(ph["oracle_coverage"] - ph["coverage"], 0.)
    ns, half = recs[0]["sizes"], len(recs) * CHUNK // 2
    grids = [r["grids"][str(K)] for r in recs]
    kb = {x: np.concatenate([np.asarray(g["batch"][x]) for g in grids], 1) for x in "UFB"}          # sizes x streams
    on = lambda T, m, f: np.concatenate([np.asarray(g["online"][str(T)][m][f], float) for g in grids])
    horizons = sorted(map(int, grids[0]["online"]))
    rates = [m for m in grids[0]["online"][str(horizons[0])] if m.startswith("rho")]
    sel, ev = slice(0, half), slice(half, None)
    W = np.random.default_rng([SEED, j, K, 9]).multinomial(half, np.full(half, 1 / half), size=reps) / half
    out, slopes, boots = {}, {}, {}
    for c in PRICES[j]:
        for T in horizons:
            short = {m: on(T, m, "short") for m in ("U", "F", "B", "onebet", *rates)}
            unsafe = {m: on(T, m, "unsafe") > 0 for m in short}
            allowed = [i for i, n in enumerate(ns) if n <= T // 2]
            lost = {x: T * gap[kb[x]] for x in "UFB"}
            mean = {x: np.array([c * ns[i] + lost[x][i, sel].mean() for i in allowed]) for x in "UFB"}
            pick = {x: int(np.argmin(mean[x])) for x in "UFB"}
            xb = min("UFB", key=lambda x: mean[x].min())
            rb = min("UFB", key=lambda x: short[x][sel].mean())
            fee = {m: c * on(T, m, "audits") for m in ("onebet", *rates)}
            mb = min(rates, key=lambda m: (short[m] + fee[m])[sel].mean())

            def batch(x, i, ref):
                return dict(cov=lost[x][i], fee=np.full(2 * half, c * ns[i]), ref=ref, n=ns[i], test=x,
                            edge=bool(i in (allowed[0], allowed[-1])), bad=ph["unsafe"][kb[x][i]])

            def online(m):
                return dict(cov=short[m], fee=fee[m], ref="F", rate=m, edge=bool(m in (rates[0], rates[-1])), bad=unsafe[m])

            nh = {x: nearest([ns[i] for i in allowed], R3.n_h(T, eps, c, LOG[x](K))) for x in "UF"}
            arms = {"U": batch("U", pick["U"], "U"), "F": batch("F", pick["F"], "F"), "B": batch("B", pick["B"], "B"),
                    "BF": batch("B", pick["B"], "F"), "best": batch(xb, pick[xb], rb),
                    "U_nh": batch("U", nh["U"], "U"), "F_nh": batch("F", nh["F"], "F"),
                    "rate05": online(f"rho{RHO_PAPER:g}"), "rate": online(mb), "onebet": online("onebet")}
            for p, a in arms.items():
                den = short[a["ref"]][ev]
                x, f = a["cov"][ev], a["fee"][ev]
                bd, bx, bf = W @ den, W @ x, W @ f
                boots[p, c, T] = (bx + bf, bd)
                r = dict(ref=a["ref"], cost=100 * float((x + f).mean()) / T, ref_cost=100 * float(den.mean()) / T,
                         ratio=float((x + f).mean() / den.mean()), ci=ci((bx + bf) / bd),
                         fee=float(f.mean() / den.mean()), fee_ci=ci(bf / bd), cov=float(x.mean() / den.mean()), cov_ci=ci(bx / bd),
                         fee_share=float(f.mean() / (x + f).mean()), extra=100 * float((x + f - den).mean()) / T,
                         extra_ci=ci(100 * (bx + bf - bd) / T), unsafe=int(a["bad"][ev].sum()), ref_unsafe=int(unsafe[a["ref"]][ev].sum()))
                r.update({q: a[q] for q in ("n", "test", "rate", "edge") if q in a})
                if p in "UF" and kappa is not None:
                    r["first_order"] = float(first_order(eps, c, kappa, LOG[p](K), T))
                out[f"{j}|{c:g}|{T}|{p}"] = r
        t = np.log(horizons)
        t = (t - t.mean()) / ((t - t.mean()) ** 2).sum()
        for p in PAIRS:
            num, den = (np.array([[out[f"{j}|{c:g}|{T}|{p}"][q] * T for T in horizons]]) for q in ("cost", "ref_cost"))
            bn, bd = (np.stack([boots[p, c, T][q] for T in horizons], 1) for q in (0, 1))
            slope = lambda x: np.log(x) @ t
            slopes[f"{j}|{c:g}|{p}"] = {q: dict(value=float(slope(x)[0]), ci=ci(slope(y))) for q, x, y in
                                        (("ratio", num / den, bn / bd), ("cost", num, bn), ("ref", den, bd))}
            slopes[f"{j}|{c:g}|{p}"]["last_over_first"] = dict(
                value=float((num[0, -1] / den[0, -1]) / (num[0, 0] / den[0, 0])), ci=ci((bn[:, -1] / bd[:, -1]) / (bn[:, 0] / bd[:, 0])))
    refs = {f"{j}|{T}|{m}": dict(cost=100 * float(on(T, m, "short").mean()) / T, unsafe=int(on(T, m, "unsafe").sum()),
                                 unsafe_cp95=cp(int(on(T, m, "unsafe").sum()), 2 * half)) for T in horizons for m in "UFB"}
    return dict(cells=out, slopes=slopes, refs=refs, pool={str(j): dict(
        pool={**POOLS, **DEV}[j][0], eps=eps, tau_star=ts, kappa=kappa, grid_loss=float(gap[~ph["unsafe"]].min()))})


def ci(x):
    return np.percentile(x, [2.5, 97.5]).tolist()


def analyse(raw, K, reps=REPS):
    out = {}
    for j, recs in raw.items():
        for q, v in analyse_pool(j, recs, K, reps).items():
            out.setdefault(q, {}).update(v)
    return out


def verdict(an, pools=tuple(POOLS)):
    """The two questions of the design, on the cells with an unsafe threshold and the pairs with the same e-process."""
    cells = [(j, c) for j in pools if j != SAFE_POOL for c in PRICES[j]]
    above = {T: sum(an["cells"][f"{j}|{c:g}|{T}|{p}"]["ci"][0] > 1 for j, c in cells for p in "UF") for T in T_GRID}
    sl = [an["slopes"][f"{j}|{c:g}|{p}"]["ratio"]["ci"] for j, c in cells for p in "UF"]
    n = 2 * len(cells)
    full = [T for T in T_GRID if all(above[t] == n for t in T_GRID if t >= T)]
    return dict(comparisons=n, above_one={str(T): v for T, v in above.items()}, price_from=min(full) if full else None,
                rising=sum(x[0] > 0 for x in sl), falling=sum(x[1] < 0 for x in sl),
                price="everywhere" if full and min(full) == T_GRID[0] else "from a horizon" if full else "not everywhere",
                growth="everywhere" if all(x[0] > 0 for x in sl) else "not everywhere")


def show(an):
    for q, r in an["cells"].items():
        print(f"{q:22s} n={r.get('n', r.get('rate'))!s:8} {r.get('test', '')}/{r['ref']} cost {r['cost']:6.2f} ref {r['ref_cost']:5.2f} ratio {r['ratio']:5.2f} "
              f"[{r['ci'][0]:.2f},{r['ci'][1]:.2f}] fee {r['fee']:.2f} cov {r['cov']:.2f} share {r['fee_share']:.2f} "
              f"pred {r.get('first_order', float('nan')):.2f} unsafe {r['unsafe']}/{r['ref_unsafe']}{' EDGE' if r['edge'] else ''}")
    for q, r in an["slopes"].items():
        print(q, " ".join(f"{m} {v['value']:.3f} [{v['ci'][0]:.3f},{v['ci'][1]:.3f}]" for m, v in r.items()))


def cmd_devsummary(a):
    pools = [int(x) for x in a.tasks.split(",")]
    if not set(pools) <= set(DEV):
        raise SystemExit("development pools only")
    for K in GRIDS:
        print("grid", K)
        an = analyse({j: load(a.out, j, range(a.chunks)) for j in pools}, K, 2000)
        show(an)
        for q, r in an["refs"].items():
            print(q, f"{r['cost']:.3f} unsafe {r['unsafe']}")


# ---------------------------------------------------------------- summary of the evaluation run

NAMES = {1: "Banking77/TF-IDF", 2: "Banking77/BGE", 3: "CLINC150/TF-IDF", 4: "CLINC150/BGE", 5: "Civil/TF-IDF", 6: "TicketRouter", 90: "LinearRisk"}
CELLS = [(j, c) for j in POOLS for c in PRICES[j]]
MAIN = [(j, c) for j, c in CELLS if j != SAFE_POOL]
SHOWN = MAIN + [(j, c) for j in (SAFE_POOL, CONTROL) for c in PRICES[j]]
ENDS = (T_GRID[0], T_GRID[-1])


def gate(raw):
    """References U and F on the grid of 200 against the run of matched_reference.py (other seeds): 24 comparisons."""
    import matched_reference as M
    rows = []
    for j in POOLS:
        recs = raw[j]
        old = R2.read_json(os.path.join(M.OUT, "raw", f"column-{j}.json"))
        if (old["pool"], old["eps"]) != POOLS[j]:
            raise SystemExit(f"pool {j} is not column {j} of matched_reference.py")
        for T in M.T_GRID:
            for m, o in (("U", "full_union"), ("F", "full_fs")):
                x = np.concatenate([r["grids"]["200"]["online"][str(T)][m]["short"] for r in recs])
                y = np.asarray(old["methods"][str(T)][o]["short"])
                z = (x.mean() - y.mean()) / np.sqrt(x.var(ddof=1) / len(x) + y.var(ddof=1) / len(y))
                rows.append(dict(pool=j, T=T, method=m, new=float(x.mean()), stored=float(y.mean()), z=float(z)))
    worst = max(abs(r["z"]) for r in rows)
    if len(rows) != 24 or not worst <= 4:
        raise SystemExit(f"the references disagree with matched_reference.py: {len(rows)} comparisons, largest |z| {worst:.2f}")
    return dict(rows=rows, max_abs_z=worst)


def rounded(x):
    if isinstance(x, dict):
        return {k: rounded(v) for k, v in x.items()}
    if isinstance(x, list):
        return [rounded(v) for v in x]
    return float(f"{x:.6g}") if isinstance(x, float) else x


def cell(an, j, c, T, p):
    return an["cells"][f"{j}|{c:g}|{T}|{p}"]


def num(x, d):
    s = f"{x:.{d}f}"
    return s.lstrip("-") if float(s) == 0 else s.replace("-", "$-$")


def span(v, d=1):
    return f"{num(min(v), d)} to {num(max(v), d)}"


def table_main(an):
    """Smallest and largest value over the 13 cells, with the number of cells whose interval lies above 1."""
    rows = []
    for p, name in (("F", "FS, e-process on both sides"), ("U", "Union, e-process on both sides"), ("B", "FS, binomial on both sides"),
                    ("best", "Best test on each side"), ("BF", "FS, binomial batch, e-process reference")):
        ent = [[cell(an, j, c, T, p) for j, c in MAIN] for T in T_GRID]
        rows.append(f"{name} & " + " & ".join(f"{span([x['ratio'] for x in e])} ({sum(x['ci'][0] > 1 for x in e)})" for e in ent)
                    + " & " + span([an["slopes"][f"{j}|{c:g}|{p}"]["ratio"]["value"] for j, c in MAIN], 2) + "\\\\")
    rows.append("\\midrule")
    for p, name in (("rate05", "Constant audit rate $.05$"), ("rate", "Best constant audit rate")):
        ent = [[cell(an, j, c, T, p) for j, c in MAIN] for T in T_GRID]
        rows.append(f"{name} & " + " & ".join(f"{span([x['ratio'] for x in e])} ({sum(x['ci'][0] > 1 for x in e)})" for e in ent)
                    + " & " + span([an["slopes"][f"{j}|{c:g}|{p}"]["ratio"]["value"] for j, c in MAIN], 2) + "\\\\")
    return "\n".join(rows) + "\n"


def label(j, c, prev):
    return (NAMES[j] if j != prev else "") + f" & ${c:g}$".replace("0.", ".")


def interval(x, d=2):
    return f"[{num(x[0], d)}, {num(x[1], d)}]"


def table_ratio(an):
    rows = []
    for p in "FU":
        prev = None
        for j, c in SHOWN:
            sl = an["slopes"][f"{j}|{c:g}|{p}"]["ratio"]
            rows.append(label(j, c, prev) + "".join(f" & {x['ratio']:.2f} {interval(x['ci'])}" for x in (cell(an, j, c, T, p) for T in T_GRID))
                        + f" & {num(sl['value'], 2)} {interval(sl['ci'])}\\\\")
            prev = j
        rows.append("\\midrule" if p == "F" else "")
    return "\n".join(rows[:-1]) + "\n"


def table_split(an):
    rows, prev = [], None
    for j, c in SHOWN:
        r = label(j, c, prev)
        for p in "FU":
            for T in ENDS:
                x = cell(an, j, c, T, p)
                n = f"{x['n']:,}".replace(",", "{,}")
                r += f" & ${n}$ & {x['fee']:.2f} & {x['cov']:.2f}"
        rows.append(r + "\\\\")
        prev = j
    return "\n".join(rows) + "\n"


def parts(an, j, c, T, p):
    """The cost of the batch in points of 100 Reg_T/T: label fee, coverage lost to certification, coverage lost to the
    grid (best safe point of the interval minus best safe point of the grid, the same for full feedback), and the paired
    difference to full feedback. Added after the design was committed, before any number was read (KET_QUA.md)."""
    x, grid = cell(an, j, c, T, p), 100 * an["pool"][str(j)]["grid_loss"]
    lost = x["cov"] * x["ref_cost"]
    return dict(n=x["n"], fee=x["fee"] * x["ref_cost"], cert=lost - grid, grid=grid, ref=x["ref_cost"], ref_cert=x["ref_cost"] - grid,
                extra=x["extra"], extra_ci=x["extra_ci"], net_ratio=(x["cost"] - grid) / (x["ref_cost"] - grid))


def table_points(an):
    rows = []
    for p in "FU":
        prev = None
        for j, c in SHOWN:
            q = [parts(an, j, c, T, p) for T in ENDS]
            rows.append(label(j, c, prev) + f" & {q[0]['grid']:.2f}" + "".join(
                f" & ${x['n']:,}$".replace(",", "{,}") + f" & {x['fee']:.2f} & {num(x['cert'], 2)} & {x['ref']:.2f} & {num(x['extra'], 2)} {interval(x['extra_ci'])}"
                for x in q) + "\\\\")
            prev = j
        rows.append("\\midrule" if p == "F" else "")
    return "\n".join(rows[:-1]) + "\n"


def table_other(an, an200):
    rows, prev = [], None
    for j, c in SHOWN:
        r = label(j, c, prev)
        for a, p in ((an, "B"), (an, "best"), (an, "BF"), (an, "rate05"), (an, "rate"), (an, "onebet"), (an200, "F"), (an200, "U")):
            for T in ENDS:
                x = cell(a, j, c, T, p)
                r += f" & {x['ratio']:.1f}" + ("" if x["ci"][0] > 1 else "$^{\\circ}$")
        rows.append(r + "\\\\")
        prev = j
    return "\n".join(rows) + "\n"


def predictions(an, an200):
    """D1 to D9 of the README on the grid of 2000: for each, whether it held and the numbers behind it."""
    pairs = [(j, c, p) for j, c in MAIN for p in "UF"]
    every = [cell(an, j, c, T, p) for j, c, p in pairs for T in T_GRID]
    slope = lambda a, j, c, p: a["slopes"][f"{j}|{c:g}|{p}"]["ratio"]
    last, first = T_GRID[-1], T_GRID[0]
    clear = sum(x["ci"][0] > 1 for x in every)
    sl = [slope(an, *q) for q in pairs]
    rising, med = sum(x["ci"][0] > 0 for x in sl), float(np.median([x["value"] for x in sl]))
    rel = [x["ratio"] / x["first_order"] for x in every]
    near = sum(.7 <= x <= 1.5 for x in rel)
    price = [cell(an, j, 1., last, p)["ratio"] / cell(an, j, .1, last, p)["ratio"] for j in (1, 2, 3, 5) for p in "UF"]
    share = [x["fee_share"] for x in every]
    third = sum(.25 <= x <= .45 for x in share)
    lower = sum(cell(an, j, c, T, "best")["ratio"] < cell(an, j, c, T, "F")["ratio"] for j, c in MAIN for T in T_GRID)
    best = {T: sum(cell(an, j, c, T, "best")["ci"][0] > 1 for j, c in MAIN) for T in (first, last)}
    safe = [slope(an, SAFE_POOL, c, "F")["value"] for c in PRICES[SAFE_POOL]]
    main_f = [slope(an, j, c, "F")["value"] for j, c in MAIN]
    dearer = sum(cell(an, j, c, last, "rate05")["cost"] > cell(an, j, c, last, "F")["cost"] for j, c in MAIN)
    flatter = sum(slope(an200, *q)["value"] < slope(an, *q)["value"] for q in pairs)
    n, m = len(pairs), len(MAIN)
    return {
        "D1": dict(held=clear == 4 * n, clear=clear, of=4 * n),
        "D2": dict(held=rising == n and .12 <= med <= .20, rising=rising, of=n, median=med),
        "D3": dict(held=near >= 83, near=near, of=4 * n, lo=min(rel), hi=max(rel)),
        "D4": dict(held=all(1.7 <= x <= 2.6 for x in price), lo=min(price), hi=max(price)),
        "D5": dict(held=third >= 83, inside=third, of=4 * n, lo=min(share), hi=max(share)),
        "D6": dict(held=lower == 4 * m and best[last] == m and best[first] < m, lower=lower, of=4 * m, clear_first=best[first], clear_last=best[last]),
        "D7": dict(held=max(safe) < min(main_f), safe=safe, main_lo=min(main_f)),
        "D8": dict(held=dearer == m, dearer=dearer, of=m),
        "D9": dict(held=flatter == n, flatter=flatter, of=n)}


def macros(an, an200, pred, z):
    """Name -> (value, meaning) for the numbers of the text. Lo and Hi: smallest and largest over the 13 cells with an
    unsafe threshold, on the grid of 2000 unless stated. A to D: the four horizons."""
    from safety_tables import cp
    out = {}
    names = dict(zip(T_GRID, "ABCD"))
    word = {T: f"T = {T:,}" for T in T_GRID}

    def lohi(name, v, d, what):
        out[f"Lp{name}Lo"] = (f"{min(v):.{d}f}".replace("-0.00", "0.00"), f"{what}, smallest")
        out[f"Lp{name}Hi"] = (f"{max(v):.{d}f}".replace("-0.00", "0.00"), "same, largest")

    def ratios(name, a, families, horizons, what, clear=False):
        for T in horizons:
            v = [cell(a, j, c, T, p) for j, c in MAIN for p in families]
            lohi(name + names[T], [x["ratio"] for x in v], 1, f"{what}, {word[T]}: ratio to full feedback")
            if clear:
                out[f"Lp{name}{names[T]}Clear"] = (str(sum(x["ci"][0] > 1 for x in v)), "same, intervals above 1")

    slope = lambda a, families, cells=MAIN: [a["slopes"][f"{j}|{c:g}|{p}"]["ratio"] for j, c in cells for p in families]
    n = len(MAIN)
    out.update(LpCells=(str(n), "cells with an unsafe threshold"), LpPairs=(str(2 * n), "cells times the two families, FS and union"),
               LpAll=(str(2 * n * len(T_GRID)), "the same times the four horizons"))
    ratios("Both", an, "FU", T_GRID, "best batch, same e-process on both sides, FS and union", True)
    lohi("BothSlope", [x["value"] for x in slope(an, "FU")], 2, "slope of the log ratio in log T, same comparisons")
    out["LpBothRising"] = (str(sum(x["ci"][0] > 0 for x in slope(an, "FU"))), "same, intervals above 0")
    ratios("Best", an, ("best",), T_GRID, "cheapest test on each side", True)
    first = [cell(an, j, c, T_GRID[0], "best") for j, c in MAIN]
    out["LpBestBelow"] = (str(sum(x["ci"][1] < 1 for x in first)), "cheapest test on each side, T = 100,000: intervals below 1")
    ratios("Coarse", an200, "FU", ENDS, "same e-process on both sides, grid of 200")
    ratios("Rate", an, ("rate05",), ENDS, "constant audit rate 0.05")
    ratios("RateBest", an, ("rate",), ENDS, "best constant audit rate")
    ratios("Bet", an, ("onebet",), ENDS, "schedule and bets of B-PAC")
    every = [cell(an, j, c, T, p) for j, c in MAIN for T in T_GRID for p in "FU"]
    lohi("Share", [100 * x["fee_share"] for x in every], 0, "label fee in percent of the cost of the batch")
    out["LpCovAlone"] = (str(sum(x["cov_ci"][0] > 1 for x in every)), "comparisons in which the lost coverage alone clearly exceeds the cost of full feedback")
    diff = {T: [parts(an, j, c, T, p) for j, c in MAIN for p in "FU"] for T in ENDS}
    for T in ENDS:
        lohi(f"Diff{names[T]}", [x["extra"] for x in diff[T]], 1, f"batch minus full feedback, points, {word[T]}")
        out[f"LpDiff{names[T]}Clear"] = (str(sum(x["extra_ci"][0] > 0 for x in diff[T])), "same, intervals above 0")
    out["LpDiffFalls"] = (str(sum(y["extra"] < x["extra"] for x, y in zip(*diff.values()))), "comparisons with a smaller difference at the largest horizon than at the smallest")
    out["LpGridHi"] = (f"{max(100 * x['grid_loss'] for x in an['pool'].values()):.2f}", "largest coverage lost to the grid of 2000, points")
    out["LpGridCoarseHi"] = (f"{max(100 * x['grid_loss'] for x in an200['pool'].values()):.2f}", "same, grid of 200")
    safe = {T: [parts(an, SAFE_POOL, c, T, p) | dict(ratio=cell(an, SAFE_POOL, c, T, p)["ratio"]) for c in PRICES[SAFE_POOL] for p in "FU"] for T in T_GRID}
    lohi("Safe", [x["ratio"] for v in safe.values() for x in v], 1, "CLINC150/BGE, all horizons: ratio to full feedback")
    out["LpSafeDiff"] = (f"{max(x['extra'] for x in safe[T_GRID[-1]]):.2f}", "CLINC150/BGE, largest horizon: largest difference, points")
    worst = max(x[q] for a in (an, an200) for x in a["cells"].values() for q in ("unsafe", "ref_unsafe"))
    ends = [f"{100 * x:.1f}" for x in cp(worst, STREAMS // 2)]
    out.update(LpUnsafeMax=(str(worst), "most unsafe streams of 200, any method, grid, cell and horizon"),
               LpUnsafePct=(f"{100 * worst / (STREAMS // 2):.1f}", "the same in percent"), LpUnsafeLo=(ends[0], "same, lower end of the 95% interval"),
               LpUnsafeHi=(ends[1], "same, upper end"), LpHeld=(str(sum(x["held"] for x in pred.values())), "predictions that held"),
               LpPredictions=(str(len(pred)), "predictions"), LpSlopeMed=(f"{pred['D2']['median']:.2f}", "median slope, the prediction that failed"),
               LpNear=(str(pred["D3"]["near"]), "ratios between 0.7 and 1.5 times the first-order formula"))
    lohi("Rel", [x["ratio"] / x["first_order"] for x in every], 2, "ratio over the first-order formula")
    lohi("RelD", [x["ratio"] / x["first_order"] for x in (cell(an, j, c, T_GRID[-1], p) for j, c in MAIN for p in "FU")], 2, "same, T = 3,000,000")
    control = [(CONTROL, c) for c in PRICES[CONTROL]]
    lohi("Ctrl", [x["value"] for x in slope(an, "FU", control)], 2, "LinearRisk: slope of the log ratio")
    lohi("CtrlRel", [x["ratio"] / x["first_order"] for x in (cell(an, *q, T, p) for q in control for T in T_GRID for p in "FU")], 2, "LinearRisk: ratio over the first-order formula")
    out["LpZ"] = (f"{np.ceil(10 * z) / 10:.1f}", "largest |z| in 24 comparisons with matched_reference.py, rounded up")
    return out


def results(folder=OUT):
    raw = {j: load(folder, j, h) for j, h in CHUNKS.items()}
    an = {K: analyse(raw, K) for K in GRIDS}
    sm = dict(design="README.md, committed before the run", verdict={str(K): verdict(a) for K, a in an.items()}, gate=gate(raw),
              grids={str(K): a for K, a in an.items()},
              raw_sha256={f"pool-{j}-chunk-{h}.json": R2.sha256_file(os.path.join(folder, "raw", f"pool-{j}-chunk-{h}.json"))
                          for j in CHUNKS for h in CHUNKS[j]})
    main, other = an[GRIDS[0]], an[GRIDS[1]]
    sm["predictions"] = predictions(main, other)
    sm["parts"] = {str(K): {f"{j}|{c:g}|{T}|{p}": parts(a, j, c, T, p) for j, c in SHOWN for T in T_GRID for p in "UF"} for K, a in an.items()}
    sm["macros"] = {k: v for k, (v, _) in macros(main, other, sm["predictions"], sm["gate"]["max_abs_z"]).items()}
    tables = {"lp_main.tex": table_main(main), "lp_main_200.tex": table_main(other), "lp_ratio.tex": table_ratio(main),
              "lp_split.tex": table_split(main), "lp_points.tex": table_points(main), "lp_other.tex": table_other(main, other)}
    return rounded(sm), tables


def cmd_summary(a):
    sm, tables = results()
    R2.write_json(os.path.join(OUT, "summary.json"), sm, indent=1)
    for name, rows in tables.items():
        with open(os.path.join(RES, "tables", name), "w", encoding="utf-8", newline="\n") as f:
            f.write(rows)
    for K in map(str, GRIDS):
        print("grid", K, json.dumps(sm["verdict"][K]))
    show(sm["grids"][str(GRIDS[0])])
    for d, r in sm["predictions"].items():
        print(d, json.dumps(r))
    print("largest |z| against matched_reference.py", sm["gate"]["max_abs_z"])


def cmd_check(a):
    import validate_results as V
    sm, tables = results()
    V.same(R2.read_json(os.path.join(OUT, "summary.json")), json.loads(json.dumps(sm)), "summary.json")
    for name, rows in tables.items():
        with open(os.path.join(RES, "tables", name), encoding="utf-8") as f:
            if f.read() != rows:
                raise SystemExit(f"{name} is out of date")
    print("PASS")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["dev", "devsummary", "run", "summary", "check"])
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--tasks")
    ap.add_argument("--chunks", type=int, default=2)
    ap.add_argument("--pool", type=int, default=91)
    ap.add_argument("--chunk", type=int, default=0)
    ap.add_argument("--streams", type=int, default=CHUNK)
    ap.add_argument("--horizon", type=int, default=max(T_GRID))
    ap.add_argument("--grid", type=int)
    ap.add_argument("--rates", action="store_true")
    a = ap.parse_args()
    dict(dev=cmd_dev, devsummary=cmd_devsummary, run=cmd_run, summary=cmd_summary, check=cmd_check)[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
