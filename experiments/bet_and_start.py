"""How much the bets, the start of the fixed sequence, the order of ties and the source of the first labels matter.

    python3 experiments/bet_and_start.py dev                # development pool: checks against other code, and time
    python3 experiments/bet_and_start.py run --out DIR      # JEV_PROCS workers, default 6
    python3 experiments/bet_and_start.py summary            # summary.json and the tables
    python3 experiments/bet_and_start.py check              # recomputes them from raw/ and compares

Cells, pilot, audit rule and batch sizes are those of matched_pilot.py. New here:
    plug_U, plug_F     alg:ac with one plug-in bet per threshold (the bet of AC+, app:algorithm) in place of the mixture of J bets
    bplug_U, bplug_F   the batch of n_H labels with the same plug-in bet, updated every 100 labels
    fixed              a batch of exactly 5000 labels, binomial fixed sequence, no pilot
    ..@8, ..@2         a fixed sequence that starts at K/8 or K/2 instead of K/4
    ties               TicketRouter at 3% with ten other random orders of the items that have the same raw score
At c = 1 a batch can also come from the first rounds, by deferring every item; its cost follows from the same records.
The design and the predictions are in README.md of results/bet-start-20261225 (Markdown notes are not part of the archive).
"""
import argparse
import json
import math
import os
import sys
import tempfile
import time
from multiprocessing import Pool

import numpy as np
from scipy.stats import binom

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import adaptive_policy as AP
import hard_pools as HP
import label_price as LP
import matched_pilot as MP
import run_e2 as R2
import run_e3 as R3
import run_experiments as RX
import runnable_rules as RR

OUT = os.path.join(LP.RES, "bet-start-20261225")
SEED, K, DELTA, PILOT, T_GRID, CELLS, POOLS = 2026122570, MP.K, MP.DELTA, MP.PILOT, MP.T_GRID, MP.CELLS, MP.POOLS
CHUNK, STREAMS, REPS, FIXED, N0, CAP = 50, 400, 10_000, 5000, 100, .5
STARTS, HARD, ORDERS = {"8": K // 8, "4": K // 4, "2": K // 2}, 7, 10
SIZES = sorted({*[n for n in LP.sizes(max(T_GRID)) if n <= 500_000], FIXED})
AUDIT = dict(audit_U="U", audit_F="F", plug_U="U", plug_F="F", **{"audit_F@8": "F", "audit_F@2": "F"})
BATCH = dict(batch_U=("U", K / DELTA), batch_F=("F4", 1 / DELTA), batch_B=("B4", 1 / DELTA), bplug_U=("PU", K / DELTA), bplug_F=("PF4", 1 / DELTA),
             **{"batch_B@8": ("B8", 1 / DELTA), "batch_B@2": ("B2", 1 / DELTA)})
FIX = {"fixed": "B4", "fixed@8": "B8", "fixed@2": "B2"}
TIED = ("audit_U", "audit_F")
RULES = (*AUDIT, *BATCH, *FIX)


# ---------------------------------------------------------------- one plug-in bet per threshold

class Bet:
    """Log-wealth of one bet per grid point, bet = clip(-sum z / (sum z^2 + 100 eps), 0, 1/2) from the increments of earlier blocks."""

    def __init__(self, S, eps):
        self.eps = eps
        self.lw, self.s1, self.s2, self.lam = (np.zeros((S, K + 1)) for _ in range(4))

    def add(self, n0, n1, w=1.):
        """Counts with score at most each grid point, losses 0 and 1, of weight w (one number or one per stream)."""
        w, e = np.broadcast_to(np.asarray(w, float), len(n0))[:, None], self.eps
        self.lw += n0 * np.log1p(self.lam * w * e) + n1 * np.log1p(-self.lam * w * (1 - e))
        self.d1 += w * (n1 * (1 - e) - n0 * e)
        self.d2 += w * w * (n1 * (1 - e) ** 2 + n0 * e * e)

    def block(self, parts):
        self.d1, self.d2 = np.zeros_like(self.s1), np.zeros_like(self.s2)
        for p in parts:
            self.add(*p)
        self.s1 += self.d1
        self.s2 += self.d2
        self.lam = np.clip(-self.s1 / (self.s2 + N0 * self.eps), 0., CAP)

    def cut(self, d):
        self.lw, self.s1, self.s2, self.lam = (x[:, d:] for x in (self.lw, self.s1, self.s2, self.lam))


class Run(RR.Run):
    """The rule of runnable_rules.Run, with any start of the fixed sequence and with the mixture or one plug-in bet."""

    def __init__(self, pop, gamma, S, fs, k0=K // 4, plug=False):
        super().__init__(pop, gamma, S, fs)
        self.k0, self.lo, self.bet = k0, 0, Bet(S, pop.eps) if plug else None
        self.full, self.W = np.zeros((2, S, K + 1)), np.zeros_like(self.W) if plug else np.zeros((RR.J, S, K + 1))
        self.part, self.q = np.zeros((2, S, K + 1)), np.ones(S)

    def play(self, cell, loss, unif):
        if self.bet is None:
            return super().play(cell, loss, unif)
        n, S, lo = cell.shape[1], self.S, self.lo
        self.q = q = np.minimum(1., self.gamma * (self.s_block + 1) ** (-1 / 3))
        auto = (cell <= self.k[:, None]) & (self.k > 0)[:, None]
        paid = auto & (unif < q[:, None])
        self.audits += paid.sum(1)
        self.short += n * self.gap[self.k]
        self.unsafe |= self.bad[self.k]
        width = K + 1 - lo
        at = np.arange(S)[:, None] * width + np.maximum(cell, lo) - lo
        one = paid | (~auto & (self.k == 0)[:, None])
        for y in (0, 1):
            self.full[y] += np.bincount(at[one & (loss == y)], minlength=S * width).reshape(S, width)
            self.part[y] += np.bincount(at[~auto & ~one & (loss == y)], minlength=S * width).reshape(S, width)
        self.s += n

    def certify(self):
        if getattr(self, "bet", None) is None:
            return super().certify()
        self.bet.block([(*np.cumsum(self.full, 2), 1.), (*np.cumsum(self.part, 2), self.q)])
        self.full[:], self.part[:] = 0, 0
        grid = np.arange(self.lo, K + 1)
        self.cert[:, self.lo:] |= (self.bet.lw >= self.need) & (grid >= (self.k0 if self.fs else 1))
        if self.fs:
            self.k = np.maximum(self.k, LP.last_in_sequence(self.cert[:, self.k0:], self.k0))
        else:
            self.k = np.maximum(self.k, np.where(self.cert.any(1), K - np.argmax(self.cert[:, ::-1], 1), 0))
        self.began[(self.began < 0) & (self.k > 0)] = self.s
        d = int(np.where(self.k > 0, self.k, self.k0 if self.fs else 0).min()) - self.lo
        if d > 0:                                          # points below every open one are dropped, and so are their cells
            self.bet.cut(d)
            self.full, self.part, self.lo = self.full[:, :, d:].copy(), self.part[:, :, d:].copy(), self.lo + d


def look(n0, n1, eps):
    """Thresholds that a batch admits: mixture with union (U), mixture or binomial with a fixed sequence from each start (F, B)."""
    n = n0 + n1
    ev = np.full(n.shape, -np.inf)
    s, i = np.nonzero(n1 < eps * n)
    ev[s, i] = LP.evidence(n0[s, i], n1[s, i], eps)
    lo = min(STARTS.values())
    p = np.ones(n.shape)
    p[:, lo:] = np.where(n[:, lo:] > 0, binom.cdf(n1[:, lo:], np.maximum(n[:, lo:], 1), eps), 1.)
    out = dict(U=last(ev >= math.log(K / DELTA)))
    for a, k0 in STARTS.items():
        out["F" + a] = LP.last_in_sequence(ev[:, k0:] >= math.log(1 / DELTA), k0)
        out["B" + a] = LP.last_in_sequence(p[:, k0:] <= DELTA, k0)
    return out


def last(ok):
    return np.where(ok[:, 1:].any(1), K - np.argmax(ok[:, ::-1], 1), 0)


def batches(j, h, pop, S=CHUNK, sizes=SIZES, plug=True):
    out, t = {}, 0
    c, bet, eps = np.zeros((2, S, K + 1)), Bet(S, pop.eps), pop.eps
    rows, cells = np.arange(S)[:, None] * (K + 1), pop.cell(K)
    for idx, loss, _ in AP.stream(j, h, pop, S, math.ceil(max(sizes) / 5000) * 5000):
        at = rows + cells[idx]
        for a in range(0, idx.shape[1], LP.B):
            b = np.stack([np.bincount(at[:, a:a + LP.B][loss[:, a:a + LP.B] == y], minlength=S * (K + 1)).reshape(S, K + 1) for y in (0, 1)])
            c += b
            t += LP.B
            if plug:
                bet.block([(*np.cumsum(b, 2), 1.)])
            if t in sizes:
                x = look(*np.cumsum(c, 2), eps)
                if plug:
                    x.update(PU=last(bet.lw >= math.log(K / DELTA)), PF4=LP.last_in_sequence(bet.lw[:, K // 4:] >= math.log(1 / DELTA), K // 4))
                for m, v in x.items():
                    out.setdefault(m, []).append(v.tolist())
    return out


def rule(pop, name, c, slope, S):
    fs, k0 = AUDIT[name] == "F", STARTS[name[-1]] if "@" in name else K // 4
    return Run(pop, RR.scale(pop.eps, c, slope, fs, DELTA), S, fs, k0, name.startswith("plug"))


def audits(j, h, c, pop, S=CHUNK, horizons=T_GRID, rules=tuple(AUDIT)):
    out, t = {}, 0
    v, y, _ = RR.bought(pop, j, h, S)
    slope = R2.kappa_hat(v[:, :PILOT], y[:, :PILOT], pop.eps)
    runs, cells = {m: rule(pop, m, c, slope, S) for m in rules}, pop.cell(K)
    for idx, loss, unif in AP.stream(j, h, pop, S, max(horizons)):
        t += idx.shape[1]
        cell = cells[idx]
        for r in runs.values():
            r.advance(cell, loss, unif)
        if t in horizons:
            out[str(t)] = {m: dict(short=np.round(r.short, 3).tolist(), audits=r.audits.astype(int).tolist(),
                                   unsafe=r.unsafe.astype(int).tolist(), k=r.k.tolist()) for m, r in runs.items()}
    return dict(slope=np.round(slope, 6).tolist(), online=out)


def reorder(name, order):
    """The pool with another random order of the items that share a raw score: the scores stay, the losses move within each tie."""
    pop = RX.pop(name)
    rng = np.random.default_rng([SEED, 5, order])
    at = np.argsort(pop["v"], kind="stable")
    raw, L = pop["rhat"][at], pop["L"][at].copy()
    if np.any(np.diff(raw) < 0):
        raise SystemExit("the scores do not follow the raw scores")
    for a, b in zip(*(lambda e: (e[:-1], e[1:]))(np.r_[0, np.flatnonzero(np.diff(raw)) + 1, len(raw)])):
        if b - a > 1:
            L[a:b] = L[a:b][rng.permutation(b - a)]
    new = pop["L"].copy()
    new[at] = L
    return dict(pop, L=new)


# ---------------------------------------------------------------- run

def tasks():
    n = range(STREAMS // CHUNK)
    return ([("run", j, h, c) for h in n for j, c in CELLS] + [("ties", HARD, o, c) for o in range(ORDERS) for c in (.1, 1.)]
            + [("ref", j, h) for h in n for j in POOLS])


def work(a):
    task, out = a
    t, kind, j, h = time.time(), *task[:3]
    AP.SEED = LP.SEED = RR.SEED = SEED                     # in this worker only: the streams of this study
    with HP.registered():
        if kind == "ref":
            rec = dict(sizes=SIZES, batch=batches(j, h, AP.Population(j)))
        elif kind == "run":
            rec = audits(j, h, task[3], AP.Population(j))
        else:                                              # one worker per task, so the changed pool is seen by this task only
            name = LP.POOLS[j][0]
            RX._POPS[(name, None)] = reorder(name, h)
            pop = AP.Population(j)
            gate = {a: float(pop.Phi(k / K)) for a, k in STARTS.items()}
            rec = dict(gate=gate, best=float(pop.best), sizes=SIZES, batch=batches(j, 1000 + h, pop, plug=False),
                       gap=np.round(Run(pop, np.ones(1), 1, False).gap, 9).tolist(), **audits(j, 1000 + h, task[3], pop, rules=TIED))
    R2.write_json(RR.path(out, task), dict(task=list(task), seed=SEED, **rec))
    return task, time.time() - t


def cmd_run(a):
    os.makedirs(os.path.join(a.out, "raw"), exist_ok=True)
    todo = [x for x in tasks() if not os.path.exists(RR.path(a.out, x))]
    start, t, secs, state = R2.utc_now(), time.time(), {}, R2.git_state()
    procs = int(os.environ.get("JEV_PROCS", 6))
    with Pool(procs, maxtasksperchild=1) as pool:
        for x, s in pool.imap_unordered(work, [(x, a.out) for x in todo]):
            secs["-".join(map(str, x))] = round(s, 1)
            print(f"{x}: {s:.0f}s", flush=True)
    R2.write_json(os.path.join(a.out, "run.json"), dict(
        start_utc=start, end_utc=R2.utc_now(), procs=procs, wall_seconds=round(time.time() - t, 1),
        task_seconds=dict(sorted(secs.items())), git=state, environment=R2.environment()), indent=1)


def slow_bet(pop, gamma, S, fs, horizon, j, h):
    """The plug-in rule written item by item, for the check."""
    need, eps, k0 = math.log((1 if fs else K) / DELTA), pop.eps, K // 4
    grid, k = np.arange(K + 1), np.zeros(S, int)
    lw, s1, s2, lam, seen = (np.zeros((S, K + 1)) for _ in range(5))
    paid = np.zeros(S)
    t = 0
    for idx, loss, unif in AP.stream(j, h, pop, S, horizon):
        cell = pop.cell(K)[idx]
        for i in range(cell.shape[1]):
            if t % 100 == 0:
                q = np.minimum(1, gamma * (t + 1) ** (-1 / 3))
            for s in range(S):
                auto = k[s] > 0 and cell[s, i] <= k[s]
                hit = auto and unif[s, i] < q[s]
                paid[s] += hit
                if not auto or hit:
                    z = (loss[s, i] - eps) * (1. if hit or k[s] == 0 else q[s]) * (grid >= cell[s, i])
                    lw[s] += np.log1p(-lam[s] * z)
                    s1[s] += z
                    s2[s] += z * z
            t += 1
            if t % 100 == 0:
                lam = np.clip(-s1 / (s2 + 100 * eps), 0, .5)
                seen = np.maximum(seen, lw >= need)
                for s in range(S):
                    if fs:
                        x = k0
                        while x <= K and seen[s, x]:
                            x += 1
                        k[s] = max(k[s], x - 1 if x > k0 else 0)
                    elif seen[s, 1:].any():
                        k[s] = max(k[s], np.flatnonzero(seen[s]).max())
    return k, paid


def cmd_dev(a):
    AP.SEED = LP.SEED = RR.SEED = SEED + 1
    pop, S = AP.Population(91), 4
    g = RR.scale(pop.eps, .3, np.full(S, .2), False, DELTA)
    for fs in (False, True):
        r = Run(pop, g, S, fs, plug=True)
        for idx, loss, unif in AP.stream(91, 0, pop, S, 20_000):
            r.advance(pop.cell(K)[idx], loss, unif)
        k, paid = slow_bet(pop, g, S, fs, 20_000, 91, 0)
        print("plug-in rule equals the slow form:", bool((r.k == k).all() and (r.audits == paid).all()), r.k.tolist())
    for fs in (False, True):
        x, y = Run(pop, g, S, fs), RR.Run(pop, g, S, fs)
        for idx, loss, unif in AP.stream(91, 1, pop, S, 200_000):
            cell = pop.cell(K)[idx]
            x.advance(cell, loss, unif), y.advance(cell, loss, unif)
        print("mixture rule equals runnable_rules.Run:", bool((x.k == y.k).all() and (x.audits == y.audits).all()), x.k.tolist())
    own = [n for n in SIZES if n <= 50_000 and n != FIXED]
    b = batches(91, 2, pop, sizes=own)
    ref = LP.simulate(91, 2, S=CHUNK, grids=(K,), horizons=(100_000,), rhos=())["grids"][K]["batch"]
    print("batches equal label_price.simulate:", all(b[m][i] == ref[r][i].tolist() for m, r in (("U", "U"), ("F4", "F"), ("B4", "B")) for i in range(len(own))))
    print("batch, plug-in minus mixture, mean threshold:", [round(float(np.mean(b["PU"][i]) - np.mean(b["U"][i])) / K, 3) for i in range(0, len(own), 5)])
    t = time.time()
    x = audits(91, 3, .3, pop, horizons=(100_000, 300_000))
    for T, m in x["online"].items():
        print(T, {k: f"{100 * np.mean(v['short']) / int(T):.2f}+{100 * np.mean(v['audits']) / int(T):.2f}c u{sum(v['unsafe'])}" for k, v in m.items()})
    print(f"six audit rules, 50 streams, 3e5 rounds: {time.time() - t:.0f}s")
    t = time.time()
    batches(91, 4, pop, sizes=own)
    print(f"batches up to 5e4: {time.time() - t:.0f}s")


# ---------------------------------------------------------------- analysis: written before any result was read

PAIRS = dict(bet_U=("plug_U", "audit_U"), bet_F=("plug_F", "audit_F"), bbet_U=("bplug_U", "batch_U"), bbet_F=("bplug_F", "batch_F"),
             mix_U=("audit_U", "batch_U"), mix_F=("audit_F", "batch_F"), same_U=("plug_U", "bplug_U"), same_F=("plug_F", "bplug_F"),
             bin_U=("plug_U", "batch_B"), bin_F=("plug_F", "batch_B"),
             low=("batch_B@8", "batch_B"), high=("batch_B@2", "batch_B"), alow=("audit_F@8", "audit_F"), ahigh=("audit_F@2", "audit_F"),
             own_F=("plug_F", "batch_F"), old_F=("audit_F", "batch_B"), old_U=("audit_U", "batch_B"),
             flow=("fixed@8", "fixed"), fhigh=("fixed@2", "fixed"))          # the last five were added after the run
FIRST = dict(first_B="batch_B", first_U="batch_U", first_F="batch_F", first_fixed="fixed")          # at c = 1: rounds of full deferral instead of a purchase
FIRST_PAIRS = dict(first_mix_U=("audit_U", "batch_U"), first_mix_F=("audit_F", "batch_F"), first_bin=("audit_U", "batch_B"))


def read(*task):
    x = R2.read_json(RR.path(OUT, task))
    if x["task"] != list(task) or x["seed"] != SEED:
        raise SystemExit(f"{task}: not the design")
    return x


def costs(T, c, eps, best, gap, runs, refs, ks, slope):
    """Lost coverage and fees of every rule, one entry per stream. first: the cost if the pilot and the batch, or the pilot of an
    audit rule, come from rounds in which every item is deferred, each at the price of the best safe coverage."""
    t, s, ns = str(T), np.arange(len(slope)), np.array(refs[0]["sizes"])
    fit, x = ns[ns <= T // 2], {}
    for m in runs[0]["online"][t]:
        z = [r["online"][t][m] for r in runs]
        cov, n, bad, k = (np.concatenate([np.array(y[f], float) for y in z]) for f in ("short", "audits", "unsafe", "k"))
        x[m] = dict(cov=cov, fee=c * (n + PILOT), bad=bad, none=k == 0, first=cov + c * n + best * PILOT)
    grid = {m: (test, math.log(odds)) for m, (test, odds) in BATCH.items()} | {m: (test, None) for m, test in FIX.items()}
    for m, (test, ell) in grid.items():
        if test not in ks:
            continue
        pilot = 0 if ell is None else PILOT
        i = np.full(len(s), int(np.flatnonzero(fit == FIXED)[0])) if ell is None else np.array([LP.nearest(fit, R3.n_h(T, eps, c, ell, q)) for q in slope])
        k, n = ks[test][i, s], fit[i] + pilot
        x[m] = dict(cov=T * gap[k], fee=c * n, k=k, none=k == 0, n=float(np.median(fit[i])), first=best * n + (T - n) * gap[k])
    return x


def joined(refs):
    return {m: np.concatenate([np.array(r["batch"][m]) for r in refs], 1) for m in refs[0]["batch"]}


def analyse_cell(j, c, pop, refs):
    ph, eps = LP.setup(j, K)[:2]
    gap = np.maximum(ph["oracle_coverage"] - ph["coverage"], 0.)
    runs = [read("run", j, h, c) for h in range(STREAMS // CHUNK)]
    slope, ks, res = np.concatenate([r["slope"] for r in runs]), joined(refs), {}
    draw = np.random.default_rng([SEED, 99]).integers(0, STREAMS, size=(REPS, STREAMS))
    ratio = lambda a, b: dict(ratio=float(a.mean() / b.mean()), ci=np.percentile(a[draw].mean(1) / b[draw].mean(1), [2.5, 97.5]).tolist())
    for T in T_GRID:
        x = costs(T, c, eps, float(ph["oracle_coverage"]), gap, runs, refs, ks, slope)
        tot = {m: v["cov"] + v["fee"] for m, v in x.items()}
        bad = {m: v["bad"] if "bad" in v else ph["unsafe"][v["k"]] for m, v in x.items()}
        res[str(T)] = dict(
            rules={m: dict(points=float(100 * tot[m].mean() / T), coverage=float(100 * x[m]["cov"].mean() / T), fee=float(100 * x[m]["fee"].mean() / T),
                           none=int(x[m]["none"].sum()), unsafe=int(bad[m].sum()), unsafe_ci=AP.clopper(int(bad[m].sum()), STREAMS),
                           **({"n": x[m]["n"]} if "n" in x[m] else {})) for m in RULES},
            pairs={p: ratio(tot[a], tot[b]) for p, (a, b) in PAIRS.items()},
            first={} if c < 1 else {**{p: ratio(x[m]["first"], tot[m]) for p, m in FIRST.items()},
                                    **{p: ratio(x[a]["first"], x[b]["first"]) for p, (a, b) in FIRST_PAIRS.items()}})
    return res


def analyse_ties():
    """Ten orders of the ties, 50 streams each: mean cost of four rules, streams that certify nothing, and Phi at the starts."""
    eps, out = LP.POOLS[HARD][1], {}
    for c in (.1, 1.):
        rows = []
        for o in range(ORDERS):
            r = read("ties", HARD, o, c)
            gap, slope, ks = np.array(r["gap"]), np.array(r["slope"]), joined([r])
            row = dict(gate=r["gate"], best=r["best"], T={})
            for T in T_GRID:
                x = costs(T, c, eps, r["best"], gap, [r], [r], ks, slope)
                row["T"][str(T)] = {m: dict(points=float(100 * (v["cov"] + v["fee"]).mean() / T), none=int(v["none"].sum())) for m, v in x.items()}
            rows.append(row)
        out[f"{c:g}"] = rows
    return out


def first_rounds(j, c, refs):
    """Added after the run. Best batch from the first rounds (full deferral, each at the price of the best safe coverage) against the
    best paid batch: test and size chosen on the first half of the streams, costs from the second half. No pilot on either side."""
    ph = LP.setup(j, K)[0]
    gap, star = np.maximum(ph["oracle_coverage"] - ph["coverage"], 0.), float(ph["oracle_coverage"])
    ks, ns, half, out = joined(refs), np.array(refs[0]["sizes"]), STREAMS // 2, dict(coverage=star)
    for T in T_GRID:
        fit = ns[ns <= T // 2][:, None]
        lost = {m: gap[ks[m][:len(fit)]] for m in ("U", "F4", "B4")}

        def best(cost):
            m = min(cost, key=lambda m: cost[m][:, :half].mean(1).min())
            i = int(np.argmin(cost[m][:, :half].mean(1)))
            return float(cost[m][i, half:].mean()), int(fit[i, 0])
        paid, first = best({m: c * fit + T * d for m, d in lost.items()}), best({m: star * fit + (T - fit) * d for m, d in lost.items()})
        out[str(T)] = dict(ratio=first[0] / paid[0], n_paid=paid[1], n_first=first[1])
    return out


def link_error():
    """Added after the run. Largest standard error of a mean cost in the link study, relative to the mean, in percent."""
    s = R2.read_json(os.path.join(LP.RES, "link-control-20261223", "summary.json"))
    return max(100 * b / a for m in s["cost"] for a, b in zip(s["cost"][m], s["se"][m]))


def over(cells, p, T, part="pairs", what="ratio"):
    return [z[str(T)][part][p][what] for z in cells.values() if p in z[str(T)][part]]


def same_order(ties):
    """Orders of ties, out of ten and for each price, that rank three rules at T = 10^6 as the first order does."""
    order = lambda row: sorted(("fixed", "audit_U", "batch_B"), key=lambda m: row["T"][str(T_GRID[2])][m]["points"])
    return [sum(order(r) == order(rows[0]) for r in rows) for rows in ties.values()]


def predictions(cells, ties):
    C, D = T_GRID[2:]
    med = lambda p, T: float(np.median(over(cells, p, T)))
    above, below = (lambda p, T: sum(ci[0] > 1 for ci in over(cells, p, T, what="ci"))), (lambda p, T: sum(ci[1] < 1 for ci in over(cells, p, T, what="ci")))
    none = lambda m: max(cells[f"{HARD}|{c:g}"][str(D)]["rules"][m]["none"] for c in (.1, 1.)) / STREAMS
    return dict(N1=.80 <= med("bet_U", C) <= .97 and below("bet_U", C) >= 9, N2=1.1 <= med("same_U", D) <= 1.5 and above("same_U", C) >= 13,
                N3=min(above("bin_U", C), above("bin_U", D)) >= 13, N4=none("fixed@2") < .1 and none("fixed@8") > none("fixed") > .2,
                N5=min(same_order(ties)) >= 8, N6=all(r["unsafe_ci"][0] <= DELTA for z in cells.values() for w in z.values() for r in w["rules"].values()))


def summarise():
    cells, first = {}, {}
    with HP.registered():
        for j in POOLS:
            refs, pop = [read("ref", j, h) for h in range(STREAMS // CHUNK)], AP.Population(j)
            for c in [c for i, c in CELLS if i == j]:
                cells[f"{j}|{c:g}"], first[f"{j}|{c:g}"] = analyse_cell(j, c, pop, refs), first_rounds(j, c, refs)
        ties, pop = analyse_ties(), AP.Population(HARD)
        slack = {a: -1000 * float(pop.Phi(k / K)) for a, k in STARTS.items()}          # per 1000 items, the order of ties in use
    return dict(cells=cells, ties=ties, first_best=first, link_error=link_error(), slack=slack, predictions={k: bool(v) for k, v in predictions(cells, ties).items()})


LABEL = dict(mix_U="Audits / batch, both mixture and union", mix_F="Audits / batch, both mixture and FS",
             same_U="Audits / batch, both plug-in bet and union", same_F="Audits / batch, both plug-in bet and FS",
             own_F="Audits, plug-in bet / batch, mixture, both FS", bet_U="Audits, plug-in bet / mixture, union", bet_F="Audits, plug-in bet / mixture, FS", bbet_U="Batch, plug-in bet / mixture, union",
             bbet_F="Batch, plug-in bet / mixture, FS",
             bin_U="Audits, plug-in bet and union / binomial batch", bin_F="Audits, plug-in bet and FS / binomial batch")
MOVE = dict(low="Binomial batch, FS from $\\frac18$ / from $\\frac14$", high="Binomial batch, FS from $\\frac12$ / from $\\frac14$",
            alow="Audits, FS from $\\frac18$ / from $\\frac14$", ahigh="Audits, FS from $\\frac12$ / from $\\frac14$",
            flow="$5{,}000$ labels, binomial FS from $\\frac18$ / from $\\frac14$", fhigh="$5{,}000$ labels, binomial FS from $\\frac12$ / from $\\frac14$")


def tables(s, folder):
    for name, rows in (("bt_bets", LABEL), ("bt_starts", MOVE)):
        out = []
        for p, text in rows.items():
            row = [text]
            for T in T_GRID:
                v, ci = over(s["cells"], p, T), over(s["cells"], p, T, what="ci")
                row.append(f"{min(v):.2f} to {max(v):.2f} ({np.median(v):.2f}) [{sum(x[0] > 1 for x in ci)}, {sum(x[1] < 1 for x in ci)}]")
            out.append(" & ".join(row) + r"\\")
        AP.R2_write(os.path.join(folder, name + ".tex"), out)


def full_summary():
    s = summarise()
    raw = os.path.join(OUT, "raw")
    s["raw_sha256"] = {f: R2.sha256_file(os.path.join(raw, f)) for f in sorted(os.listdir(raw))}
    s["macros"] = macros(s)
    return json.loads(json.dumps(s))


def macros(s):
    """Ranges over the 17 cells. A to D: the four horizons."""
    out, cells = {}, s["cells"]
    for q, T in zip("ABCD", T_GRID):
        for tag, p in (("BetU", "bet_U"), ("BetF", "bet_F"), ("SameU", "same_U"), ("SameF", "same_F"), ("BinU", "bin_U"), ("BinF", "bin_F")):
            v, ci = over(cells, p, T), over(cells, p, T, what="ci")
            out.update({f"Bt{tag}{q}Lo": f"{min(v):.2f}", f"Bt{tag}{q}Hi": f"{max(v):.2f}", f"Bt{tag}{q}Med": f"{np.median(v):.2f}",
                        f"Bt{tag}{q}Above": str(sum(x[0] > 1 for x in ci)), f"Bt{tag}{q}Below": str(sum(x[1] < 1 for x in ci))})
    # the rest was added after the run
    two = lambda tag, v: out.update({f"Bt{tag}Lo": f"{min(v):.2f}", f"Bt{tag}Hi": f"{max(v):.2f}"})
    for tag, one in (("FirstOne", True), ("FirstLow", False)):
        two(tag, [z[str(T)]["ratio"] for x, z in s["first_best"].items() if (x.split("|")[1] == "1") == one for T in T_GRID])
    for q, T in zip("CD", T_GRID[2:]):
        v, ci = over(cells, "own_F", T), over(cells, "own_F", T, what="ci")
        two("OwnF" + q, v)
        out.update({f"BtOwnF{q}Med": f"{np.median(v):.2f}", f"BtOwnF{q}Above": str(sum(x[0] > 1 for x in ci)), f"BtOwnF{q}Below": str(sum(x[1] < 1 for x in ci))})
    med = {p: float(np.median(over(cells, p, T_GRID[2]))) for p in ("mix_U", "mix_F", "same_U", "same_F")}
    out.update(BtMixUCMed=f"{med['mix_U']:.2f}", BtMixFCMed=f"{med['mix_F']:.2f}", BtMixFDMed=f"{np.median(over(cells, 'mix_F', T_GRID[3])):.2f}",
               BtMedLo=f"{min(med.values()):.1f}", BtMedHi=f"{max(med.values()):.1f}")
    out["BtBinWonC"] = str(sum(all(z[str(T_GRID[2])]["pairs"][p]["ci"][0] > 1 for p in ("bin_U", "bin_F", "old_U", "old_F")) for z in cells.values()))
    late = [(x.split("|")[0] == str(HARD), p, z[str(T)]["pairs"][p]["ratio"]) for x, z in cells.items() for T in T_GRID[2:] for p in MOVE]
    out["BtStartOther"] = str(math.ceil(100 * max(abs(r - 1) for h, p, r in late if not h and p in ("low", "high", "alow", "ahigh"))))
    out["BtFixOther"] = f"{max(r for h, p, r in late if not h and p == 'flow'):.1f}"
    two("FixTwo", [z[str(T)]["pairs"]["fhigh"]["ratio"] for x, z in cells.items() if x.split("|")[0] == str(HARD) for T in T_GRID])
    two("FirstTests", [x for T in T_GRID for p in FIRST for x in over(cells, p, T, "first")])
    two("FirstMixF", [x for T in T_GRID for x in over(cells, "first_mix_F", T, "first")])
    two("FirstBin", [x for T in T_GRID for x in over(cells, "first_bin", T, "first")])
    none = [r["T"][str(T_GRID[2])]["fixed"]["none"] for rows in s["ties"].values() for r in rows]
    out.update(BtTiesNoneLo=str(min(none)), BtTiesNoneHi=str(max(none)))
    two("Star", [z["coverage"] for z in s["first_best"].values()])
    for tag, p in (("FirstForm", "first_B"), ("FirstMix", "first_mix_U")):
        two(tag, [x for T in T_GRID for x in over(cells, p, T, "first")])
    hard = [cells[f"{HARD}|{c:g}"][str(T_GRID[3])]["rules"] for c in (.1, 1.)]
    for tag, m in (("NoneFour", "fixed"), ("NoneEight", "fixed@8"), ("NoneTwo", "fixed@2")):
        out["Bt" + tag] = str(max(r[m]["none"] for r in hard))
    out.update({f"BtSlack{tag}": f"{s['slack'][a]:.1f}" for tag, a in (("Eight", "8"), ("Four", "4"), ("Two", "2"))})
    kept = same_order(s["ties"])
    out.update(BtTiesLow=str(kept[0]), BtTiesOne=str(kept[1]))
    for tag, group in (("Audit", AUDIT), ("Batch", {**BATCH, **FIX})):
        out["BtUnsafe" + tag] = str(max(w["rules"][m]["unsafe"] for z in cells.values() for w in z.values() for m in group))
    out["BtLinkSe"] = f"{math.ceil(10 * s['link_error']) / 10:.1f}"
    out.update(BtHeld=str(sum(s["predictions"].values())), BtPredictions=str(len(s["predictions"])))
    return out


def cmd_summary(a):
    s = full_summary()
    R2.write_json(os.path.join(OUT, "summary.json"), s, indent=1)
    tables(s, os.path.join(LP.RES, "tables"))
    print(json.dumps(dict(predictions=s["predictions"], macros=s["macros"]), indent=0))


def cmd_check(a):
    s = full_summary()
    if s != R2.read_json(os.path.join(OUT, "summary.json")):
        raise SystemExit("FAIL: summary.json differs from the records")
    with tempfile.TemporaryDirectory() as d:
        tables(s, d)
        for f in os.listdir(d):
            with open(os.path.join(d, f), "rb") as x, open(os.path.join(LP.RES, "tables", f), "rb") as y:
                if x.read() != y.read():
                    raise SystemExit(f"FAIL: {f} differs from the records")
    print("PASS: summary and tables match the records")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("dev", "run", "summary", "check"))
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    dict(dev=cmd_dev, run=cmd_run, summary=cmd_summary, check=cmd_check)[a.cmd](a)
