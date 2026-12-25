"""Rules that a deployed learner can run, against the best batch of each cell, by a design fixed first.

    python3 experiments/runnable_rules.py dev                # development pool: same path as guess_slope.py, and time
    python3 experiments/runnable_rules.py run --out DIR      # JEV_PROCS workers, default 6
    python3 experiments/runnable_rules.py summary            # summary.json and the tables
    python3 experiments/runnable_rules.py check              # recomputes them from raw/ and compares

The design, the predictions and the sentence for each outcome are in README.md of results/runnable-rules-20261223, committed
before any evaluation run (Markdown notes are not part of the archive).

No rule here reads a number of the pool. A slope comes from purchased labels, by kappa_hat of run_e2.py, and is paid for.
    run_U, run_F      alg:ac with union or a fixed sequence, scale gamma_H at the slope of a pilot of 1000 labels, then discarded
    start_U, start_F  buy 5000 labels; a binomial fixed-sequence test at delta/2 gives the first threshold; the same labels are
                      the first evidence of alg:ac, run at delta/2, and give its slope
    fixed             a batch of 5000 labels, binomial fixed sequence (rounded to the list of sizes)
    bpac              audit schedule and bets of B-PAC as in label_price.OneBet
These rules know neither T nor the slope. Two more know T: nh2 and nhp, a binomial batch of n_H labels (prop:gammaH) with
slope .2 or the slope of the pilot. References: the cheapest batch over tests and sizes, and full feedback.
"""
import argparse
import contextlib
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
import engine as E
import guess_slope as GS
import hard_pools as HP
import label_price as LP
import run_e2 as R2
import run_e3 as R3

OUT = os.path.join(LP.RES, "runnable-rules-20261223")
SEED, K, J, DELTA = 2026122340, GS.K, E.J_FIX, LP.DELTA
K0, T_GRID, CHUNK, STREAMS, REPS = K // 4, LP.T_GRID, 50, 200, 10_000
PILOT, START, RHO = 1000, 5000, LP.RHO_PAPER
LATER = 19_000                                              # a batch size looked at only after the run; exploratory, not in the contract
NEW = {11: ("banking77:tfidf", .04), 12: ("banking77:bge", .04), 13: ("clinc150:tfidf", .04), 15: ("civil:tfidf", .04), 16: ("router", .04)}
MAIN, FRESH = GS.CELLS, [(j, c) for j in NEW for c in (.1, 1.)]
CELLS = MAIN + FRESH
POOLS = sorted({j for j, _ in CELLS})
RUNS = {"run_U": ("U", False), "run_F": ("F", False), "start_U": ("U", True), "start_F": ("F", True)}
NO_T, WITH_T = (*RUNS, "fixed", "bpac"), ("nh2", "nhp")


@contextlib.contextmanager
def registered():
    with HP.registered():
        LP.POOLS.update(NEW)
        try:
            yield
        finally:
            for j in NEW:
                del LP.POOLS[j]


class Run:
    """alg:ac on S parallel streams, each with its own audit scale. fs: fixed sequence from K0 instead of the union bound.
    first: counts of losses 0 and 1 bought before the start, and the threshold they give, as evidence of weight one."""

    def __init__(self, pop, gamma, S, fs, level=DELTA, first=None, k=K):
        self.pop, self.gamma, self.S, self.fs, self.K, self.k0 = pop, np.asarray(gamma, float), S, fs, k, k // 4
        self.need = math.log((1 if fs else k) / level)
        self.lam = .5 ** np.arange(1, J + 1)
        self.h0, self.h1 = np.log1p(self.lam * pop.eps), np.log1p(-self.lam * (1 - pop.eps))
        self.full, self.W = np.zeros((2, S, k + 1)), np.zeros((J, S, k + 1))
        self.cert, self.base = np.zeros((S, k + 1), bool), np.zeros(S, int)
        self.lo, self.s, self.open = 0, 0, False
        if first is not None:
            self.full += first[0]
            self.base = first[1].copy()
        self.k = self.base.copy()
        self.short, self.audits, self.unsafe, self.began = np.zeros(S), np.zeros(S), np.zeros(S, bool), np.where(self.k > 0, 0, -1)
        grid = np.arange(k + 1) / k
        self.gap = np.maximum(pop.best - np.array([pop.coverage(x) for x in grid]), 0.)
        self.bad = pop.Phi(grid) > GS.KAPPA_MIN_GAIN
        self.certify()

    def play(self, cell, loss, unif):
        n, S, lo = cell.shape[1], self.S, self.lo
        q = np.minimum(1., self.gamma * (self.s_block + 1) ** (-1 / 3))
        auto = (cell <= self.k[:, None]) & (self.k > 0)[:, None]
        paid = auto & (unif < q[:, None])
        self.audits += paid.sum(1)
        self.short += n * self.gap[self.k]
        self.unsafe |= self.bad[self.k]
        width = self.K + 1 - lo
        at = np.arange(S)[:, None] * width + np.maximum(cell, lo) - lo
        one = paid | (~auto & ((self.k == 0) | (q == 1.))[:, None])
        part = ~auto & ~one
        count = lambda m: np.bincount(at[m], minlength=S * width).reshape(S, width)
        for y in (0, 1):
            self.full[y] += count(one & (loss == y))
        if part.any():
            n0, n1 = count(part & (loss == 0)), count(part & (loss == 1))
            for l, lam in enumerate(self.lam):
                self.W[l] += np.log1p(lam * q * self.pop.eps)[:, None] * n0 + np.log1p(-lam * q * (1 - self.pop.eps))[:, None] * n1
        self.s += n

    def certify(self):
        lw = np.empty_like(self.W)
        for l in range(J):
            np.cumsum(self.W[l] + self.h0[l] * self.full[0] + self.h1[l] * self.full[1], 1, out=lw[l])
        top, grid = lw.max(0), np.arange(self.lo, self.K + 1)
        s, i = np.nonzero((top >= self.need) & (grid > self.k[:, None]) & (grid >= (self.k0 if self.fs else 1)) & ~self.cert[:, self.lo:])
        if len(s):
            m = top[s, i]
            ok = m + np.log(np.exp(lw[:, s, i] - m).mean(0)) >= self.need
            self.cert[s[ok], i[ok] + self.lo] = True
        if self.fs:                                        # points up to the first threshold count as certified by the batch
            seq = self.cert[:, self.k0:] | (np.arange(self.k0, self.K + 1) <= self.base[:, None])
            self.k = np.maximum(self.k, LP.last_in_sequence(seq, self.k0))
        elif len(s):
            np.maximum.at(self.k, s[ok], i[ok] + self.lo)
        self.began[(self.began < 0) & (self.k > 0)] = self.s
        open_from = np.where(self.k > 0, self.k, self.k0 if self.fs else 0)
        cut = int(open_from.min()) - self.lo
        if cut > 0:                                        # cells below every open grid point are pooled into one
            merge = lambda a: np.concatenate([a[..., :cut + 1].sum(-1, keepdims=True), a[..., cut + 1:]], -1)
            self.W, self.full, self.lo = merge(self.W), merge(self.full), self.lo + cut

    advance = GS.OneRun.advance


def bought(pop, j, h, S, size=START, k=K):
    """Labels bought before the start, on items of their own: grid cells and losses, one row per stream."""
    rng = np.random.default_rng([SEED, j, h, 2])
    idx = rng.integers(0, pop.N, size=(S, size))
    loss = (rng.random(idx.shape) < pop.L[idx]).astype(float) if pop.has_r else pop.L[idx]
    counts = np.stack([np.bincount((np.arange(S)[:, None] * (k + 1) + pop.cell(k)[idx])[loss == y], minlength=S * (k + 1)).reshape(S, k + 1)
                       for y in (0, 1)]).astype(float)
    return pop.v[idx], loss, counts


def binomial(counts, eps, level, k=K):
    n0, n1 = (np.cumsum(x, 1)[:, k // 4:] for x in counts)
    return LP.last_in_sequence(np.where(n0 + n1 > 0, binom.cdf(n1, np.maximum(n0 + n1, 1), eps), 1.) <= level, k // 4)


def scale(eps, c, slope, fs, level):
    return (np.sqrt(math.log((1 if fs else K) / level) * eps / 3) / (c * slope)) ** (2 / 3)


def policies(j, h, c, S=CHUNK, horizons=T_GRID):
    pop = AP.Population(j)
    v, y, counts = bought(pop, j, h, S)
    small, large = R2.kappa_hat(v[:, :PILOT], y[:, :PILOT], pop.eps), R2.kappa_hat(v, y, pop.eps)
    first = binomial(counts, pop.eps, DELTA / 2)
    runs = {}
    for name, (test, start) in RUNS.items():
        level, slope = (DELTA / 2, large) if start else (DELTA, small)
        runs[name] = Run(pop, scale(pop.eps, c, slope, test == "F", level), S, test == "F", level, (counts, first) if start else None)
    out, t, cells = {}, 0, pop.cell(K)
    for idx, loss, unif in AP.stream(j, h, pop, S, max(horizons)):
        t += idx.shape[1]
        cell = cells[idx]
        for r in runs.values():
            r.advance(cell, loss, unif)
        if t in horizons:
            out[str(t)] = {m: dict(short=np.round(r.short, 3).tolist(), audits=r.audits.astype(int).tolist(),
                                   unsafe=r.unsafe.astype(int).tolist(), k=r.k.tolist()) for m, r in runs.items()}
    return dict(slope_pilot=np.round(small, 5).tolist(), slope_start=np.round(large, 5).tolist(), first=first.tolist(),
                began={m: r.began.tolist() for m, r in runs.items()}, online=out)


# ---------------------------------------------------------------- run

path = GS.path


def tasks():
    n = range(STREAMS // CHUNK)
    return [("ref", j, h) for h in n for j in POOLS] + [("run", j, h, c) for h in n for j, c in CELLS]


def work(a):
    task, out = a
    t = time.time()
    AP.SEED = LP.SEED = SEED                               # in this worker only: the streams of this study
    with registered():
        if task[0] == "ref":
            x = LP.simulate(task[1], task[2], S=CHUNK, grids=(K,), rhos=(RHO,))
            g = x["grids"][K]
            rec = dict(sizes=x["sizes"], batch={m: [v.tolist() for v in g["batch"][m]] for m in "UFB"},
                       online={str(T): {m: dict(short=np.round(x[m]["short"], 3).tolist(), audits=x[m]["audits"].astype(int).tolist(),
                                                unsafe=x[m]["unsafe"].astype(int).tolist()) for m in ("U", "F", "B", "onebet")}
                               for T, x in g["online"].items()})
        else:
            rec = policies(*task[1:])
    R2.write_json(path(out, task), dict(task=list(task), seed=SEED, **rec))
    return task, time.time() - t


def cmd_run(a):
    os.makedirs(os.path.join(a.out, "raw"), exist_ok=True)
    todo = [x for x in tasks() if not os.path.exists(path(a.out, x))]
    start, t, secs, state = R2.utc_now(), time.time(), {}, R2.git_state()
    procs = int(os.environ.get("JEV_PROCS", 6))
    with Pool(procs, maxtasksperchild=1) as pool:
        for x, s in pool.imap_unordered(work, [(x, a.out) for x in todo]):
            secs["-".join(map(str, x))] = round(s, 1)
            print(f"{x}: {s:.0f}s", flush=True)
    R2.write_json(os.path.join(a.out, "run.json"), dict(
        start_utc=start, end_utc=R2.utc_now(), procs=procs, wall_seconds=round(time.time() - t, 1),
        task_seconds=dict(sorted(secs.items())), git=state, environment=R2.environment()), indent=1)


def same_path(S=6, horizon=200_000):
    """Union with one scale for all streams must follow guess_slope.OneRun exactly (development pool)."""
    AP.SEED = SEED + 1
    pop = AP.Population(91)
    g = GS.scale(pop.eps, .3, AP.KAPPA0)
    a, b = GS.OneRun(pop, g, S), Run(pop, np.full(S, g), S, False)
    for idx, loss, unif in AP.stream(91, 0, pop, S, horizon):
        cell = pop.cell(K)[idx]
        a.advance(cell, loss, unif), b.advance(cell, loss, unif)
    return dict(audits=bool((a.audits == b.audits).all()), threshold=bool((a.k == b.k).all()), short=bool(np.allclose(a.short, b.short)),
                unsafe=bool((a.unsafe == b.unsafe).all()), moved=bool(b.k.max() > 0))


def cmd_dev(a):
    print(same_path())
    t = time.time()
    x = policies(91, 1, .3, horizons=(100_000, 300_000))
    for T, m in x["online"].items():
        print(T, {k: f"{100 * np.mean(v['short']) / int(T):.2f}+{100 * np.mean(v['audits']) / int(T):.2f}c u{sum(v['unsafe'])}" for k, v in m.items()})
    print({k: int(np.median(v)) for k, v in x["began"].items()}, f"first {np.median(x['first']) / K:.3f}", f"four rules, 50 streams, 3e5 rounds: {time.time() - t:.0f}s")
    t = time.time()
    LP.SEED = SEED + 1
    LP.simulate(91, 1, S=CHUNK, grids=(K,), horizons=(300_000,), rhos=(RHO,))
    print(f"references: {time.time() - t:.0f}s")


# ---------------------------------------------------------------- analysis: written before any result was read

BASES = ("best", "fixed", "nh2", "bpac", "run_U")


def read(out, *task):
    x = R2.read_json(path(out, task))
    if x["task"] != list(task) or x["seed"] != SEED:
        raise SystemExit(f"{task}: not the design")
    return x


def analyse_cell(out, j, c, ph, eps, refs):
    """Costs of one cell, split into lost coverage and fees. The best batch (test and size) comes from the first half of the
    streams; costs, ratios and paired intervals from the other half; unsafe streams are counted on all."""
    half, n = STREAMS // 2, range(STREAMS // CHUNK)
    gap = np.maximum(ph["oracle_coverage"] - ph["coverage"], 0.)
    runs = [read(out, "run", j, h, c) for h in n]
    ns, ks = np.array(refs[0]["sizes"]), {m: np.concatenate([np.array(r["batch"][m]) for r in refs], 1) for m in "UFB"}
    slope = np.concatenate([r["slope_pilot"] for r in runs])
    draw, res = np.random.default_rng([SEED, 99]).integers(0, half, size=(REPS, half)), {}
    for T in T_GRID:
        t, fit = str(T), ns[ns <= T // 2]
        lost = {m: T * gap[ks[m][:len(fit)]] for m in "UFB"}
        mean = {m: c * fit + lost[m][:, :half].mean(1) for m in "UFB"}
        test = min("UFB", key=lambda m: mean[m].min())
        size = int(np.argmin(mean[test]))
        cov, fee, bad = {}, {}, {}

        def batch(name, m, i, paid=0):
            i = np.broadcast_to(i, STREAMS)
            s = np.arange(STREAMS)
            cov[name], fee[name], bad[name] = lost[m][i, s], c * (fit[i] + paid), ph["unsafe"][ks[m][i, s]]

        batch("best", test, size)
        batch("fixed", "B", LP.nearest(fit, START))
        batch("later", "B", LP.nearest(fit, LATER))
        batch("nh2", "B", LP.nearest(fit, R3.n_h(T, eps, c, math.log(1 / DELTA))))
        batch("nhp", "B", [LP.nearest(fit, R3.n_h(T, eps, c, math.log(1 / DELTA), k)) for k in slope], PILOT)
        for m in RUNS:
            z = [r["online"][t][m] for r in runs]
            cov[m], fee[m], bad[m] = (np.concatenate([np.array(x[f], float) for x in z]) for f in ("short", "audits", "unsafe"))
            fee[m] = c * (fee[m] + (START if RUNS[m][1] else PILOT))
        on = lambda m, f: np.concatenate([np.array(r["online"][t][m][f], float) for r in refs])
        cov["bpac"], fee["bpac"], bad["bpac"] = on("onebet", "short"), c * on("onebet", "audits"), on("onebet", "unsafe")
        full = min("UFB", key=lambda m: on(m, "short")[:half].mean())
        cov["full"], fee["full"], bad["full"] = on(full, "short"), np.zeros(STREAMS), on(full, "unsafe")
        ev = {m: (cov[m] + fee[m])[half:] for m in cov}
        boot = {m: v[draw].mean(1) for m, v in ev.items()}
        res[t] = {m: dict(points=float(100 * ev[m].mean() / T), coverage=float(100 * cov[m][half:].mean() / T),
                          fee=float(100 * fee[m][half:].mean() / T), unsafe=int(bad[m].sum()), unsafe_ci=AP.clopper(int(bad[m].sum()), STREAMS),
                          **{"per_" + b: dict(ratio=float(ev[m].mean() / ev[b].mean()), ci=np.percentile(boot[m] / boot[b], [2.5, 97.5]).tolist())
                             for b in BASES if b != m}) for m in ev}
        res[t]["best"].update(n=int(fit[size]), test=test)
        res[t]["sizes"] = dict(zip(map(int, fit), ((c * fit + lost["B"][:, half:].mean(1)) / ev["best"].mean()).tolist()))
        res[t]["nh2"]["n"] = int(fit[LP.nearest(fit, R3.n_h(T, eps, c, math.log(1 / DELTA)))])
    last = {m: np.concatenate([r["online"][str(T_GRID[-1])][m]["k"] for r in runs]) for m in RUNS}
    began = {m: np.concatenate([r["began"][m] for r in runs]) for m in RUNS}
    never = lambda x: np.where(x < 0, np.inf, x)
    res["start"] = dict(began={m: float(np.median(never(b))) if (b >= 0).mean() > .5 else None for m, b in began.items()},
                        fs_later=int((never(began["run_F"]) > never(began["run_U"])).sum()), fs_lower=int((last["run_F"] < last["run_U"]).sum()),
                        fixed_none=int((ks["B"][LP.nearest(ns, START)] == 0).sum()),
                        no_first=int(sum(sum(x == 0 for x in r["first"]) for r in runs)), slope=np.percentile(slope, [10, 50, 90]).tolist())
    return res


def predictions(cells):
    """The predictions of the contract. Points are compared, not intervals."""
    key = lambda q: [cells[f"{j}|{c:g}"] for j, c in q]
    r = lambda z, m, b, T: z[str(T)][m]["per_" + b]["ratio"]
    first, late = T_GRID[0], T_GRID[-1]
    main, cheap = key(MAIN), key([x for x in CELLS if x[1] == .1])
    return dict(
        R1=max(r(z, "start_F", "best", late) for z in main) <= 2.5,
        R2=all(z[str(T)]["run_F"]["points"] < z[str(T)]["run_U"]["points"] for z in main for T in T_GRID[2:]),
        R3=sum(r(z, "start_F", "fixed", late) < 1 for z in main) >= 9,
        R4=sum(r(z, "start_F", "fixed", first) > 1 for z in main) >= 12,
        R5=all(z[str(first)]["start_F"]["points"] < z[str(first)]["run_F"]["points"] for z in cheap),
        R6=sum(r(z, "run_U", "bpac", late) < 1 for z in main) >= 15,
        R7=max(r(z, "start_F", "best", late) for z in key(FRESH)) <= 2.5,
        R8=all(z[str(T)][m]["unsafe_ci"][0] <= DELTA for z in cells.values() for T in T_GRID for m in (*RUNS, "bpac")))


def verdict(cells):
    """What the contract makes the body say: (b) the fixed batch is cheaper than run_U and start_F in most of the 17 cells at every
    T up to 1e6; (c) start_F is never above 1.5 times the fixed batch and cheaper in most cells at 3e6; (e) n_H(.2) is within 1.25 of the
    best batch in every cell from 1e6 on."""
    main = [cells[f"{j}|{c:g}"] for j, c in MAIN]
    r = lambda z, m, b, T: z[str(T)][m]["per_" + b]["ratio"]
    return dict(b=all(sum(r(z, "run_U", "fixed", T) > 1 and r(z, "start_F", "fixed", T) > 1 for z in main) >= 9 for T in T_GRID[:3]),
                c=max(r(z, "start_F", "fixed", T) for z in main for T in T_GRID) <= 1.5
                and sum(r(z, "start_F", "fixed", T_GRID[-1]) < 1 for z in main) >= 9,
                e=max(r(z, "nh2", "best", T) for z in main for T in T_GRID[2:]) <= 1.25)


def summarise(out):
    cells, kappa = {}, {}
    with registered():
        for j in POOLS:
            ph, eps, _, kappa[str(j)] = LP.setup(j, K)
            refs = [read(out, "ref", j, h) for h in range(STREAMS // CHUNK)]
            for c in [c for i, c in CELLS if i == j]:
                cells[f"{j}|{c:g}"] = analyse_cell(out, j, c, ph, eps, refs)
    plain = lambda d: {k: bool(v) for k, v in d.items()}
    return dict(kappa=kappa, cells=cells, predictions=plain(predictions(cells)), verdict=plain(verdict(cells)))


ROWS = [("fixed", "Batch of 5{,}000 labels"), ("run_U", r"\cref{alg:ac}, pilot"), ("run_F", r"Same, FS"),
        ("start_U", r"Batch first, then \cref{alg:ac}"), ("start_F", "Same, FS"), ("bpac", "B-PAC schedule"),
        ("nh2", r"Batch of $n_H(.2)$ labels"), ("nhp", r"Batch of $n_H$ labels, pilot")]
POOL_NAME = {**GS.POOL_NAME, 11: r"Banking77/TF-IDF, 4\%", 12: r"Banking77/BGE, 4\%", 13: r"CLINC150/TF-IDF, 4\%",
             15: r"CivilComments, 4\%", 16: r"TicketRouter, 4\%"}


def spans(s, group, m, base, T):
    return [s["cells"][f"{j}|{c:g}"][str(T)][m]["per_" + base]["ratio"] for j, c in group]


def tables(s, folder):
    for name, group in (("rr_main", MAIN), ("rr_fresh", FRESH)):
        rows = []
        for m, label in ROWS:
            row = [label]
            for T in T_GRID:
                v = spans(s, group, m, "best", T)
                wins = "" if m == "fixed" else f" ({sum(x < 1 for x in spans(s, group, m, 'fixed', T))})"
                row.append(f"{min(v):.1f} to {max(v):.1f}{wins}")
            rows += ([r"\midrule"] if m == "nh2" else []) + [" & ".join(row) + r"\\"]
        AP.R2_write(os.path.join(folder, name + ".tex"), rows)
    AP.R2_write(os.path.join(folder, "rr_body.tex"), [" & ".join([label] + [f"{min(v):.1f} to {max(v):.1f}" for v in (
        spans(s, MAIN, m, "best", T) for T in T_GRID)]) + r"\\" for m, label in (
        ("fixed", "Batch of 5{,}000 labels"), ("run_U", "One run, paid pilot, union"), ("start_F", "Batch first, then a run, FS"))])
    for name, T in (("rr_cells_short", T_GRID[0]), ("rr_cells_long", T_GRID[-1])):
        rows, prev = [], None
        for j, c in CELLS:
            z = s["cells"][f"{j}|{c:g}"][str(T)]
            head = POOL_NAME[j] if j != prev else ""
            rows += ([r"\midrule"] if (j, c) == FRESH[0] else []) + [" & ".join(
                [head, f"${c:g}$".replace("0.", "."), f"{z['full']['points']:.1f}"]
                + [f"{z[m]['points']:.1f} ({z[m]['fee']:.1f})" for m in ("best", *(m for m, _ in ROWS))]) + r"\\"]
            prev = j
        AP.R2_write(os.path.join(folder, name + ".tex"), rows)


def all_horizons(s, group=CELLS):
    """Exploratory, after the run. The largest factor over the best batch that one rule reaches over the four horizons and the
    cells of the group: start_F, the batch size that does best by this measure, and the horizon T_0 for which a batch of
    n_H(T_0) labels with slope .2 does best. The last two are picked with hindsight."""
    z = {(j, c): s["cells"][f"{j}|{c:g}"] for j, c in group}
    ratio = lambda x, T, n: list(x[str(T)]["sizes"].values())[LP.nearest(np.array([int(i) for i in x[str(T)]["sizes"]]), n)]
    eps = lambda j: NEW[j][1] if j in NEW else LP.setup(j, K)[1]
    worst = lambda x, n: max(ratio(x, T, n) for T in T_GRID)
    with registered():
        e = {j: eps(j) for j, _ in group}
    own = [max(x[str(T)]["start_F"]["per_best"]["ratio"] for T in T_GRID) for x in z.values()]
    by_size = {int(n): [worst(x, int(n)) for x in z.values()] for n in next(iter(z.values()))[str(T_GRID[0])]["sizes"]}
    by_t0 = {int(t): [worst(x, R3.n_h(t, e[j], c, math.log(1 / DELTA))) for (j, c), x in z.items()] for t in np.geomspace(T_GRID[0], 10 * T_GRID[-1], 100)}
    pick = lambda d: min(d, key=lambda k: max(d[k]))
    a, b = pick(by_size), pick(by_t0)
    return dict(start_F=dict(worst=max(own), median=float(np.median(own))), size=dict(n=a, worst=max(by_size[a]), median=float(np.median(by_size[a]))),
                t0=dict(T0=b, worst=max(by_t0[b]), median=float(np.median(by_t0[b]))))


def macros(s):
    """Values of the \\Rr... macros. Ratios to the best batch over the 17 cells (M) and the 10 cells at 4% (N), smallest and
    largest, at the horizons A to D. FixBoth: cells of the 17 where the batch of 5000 labels is cheaper than every other rule
    that does not know T, which are the same cells as those where it is cheaper than run_U and start_F."""
    cells, main, out = s["cells"], [f"{j}|{c:g}" for j, c in MAIN], {}
    for tag, m, group, where in (("FixM", "fixed", MAIN, "ABCD"), ("RunM", "run_U", MAIN, "ABCD"), ("StartM", "start_F", MAIN, "ABCD"),
                                 ("BpacM", "bpac", MAIN, "D"), ("NhM", "nh2", MAIN, "BCD"), ("NhN", "nh2", FRESH, "CD"),
                                 ("Later", "later", CELLS, "ACD"), ("FixN", "fixed", FRESH, "AD"),
                                 ("RunN", "run_U", FRESH, "AD"), ("StartN", "start_F", FRESH, "AD")):
        for q, T in zip("ABCD", T_GRID):
            if q in where:
                v = spans(s, group, m, "best", T)
                out[f"Rr{tag}{q}Lo"], out[f"Rr{tag}{q}Hi"] = f"{min(v):.1f}", f"{max(v):.1f}"
    for q, T in zip("ABCD", T_GRID):
        out[f"RrFixBoth{q}"] = sum(all(cells[k][str(T)][m]["per_fixed"]["ratio"] > 1 for m in (*RUNS, "bpac")) for k in main)
    won = lambda group, m="start_F": sum(x < 1 for x in spans(s, group, m, "fixed", T_GRID[-1]))
    low, one = [x for x in MAIN if x[1] < 1], [x for x in MAIN if x[1] == 1]
    out.update(RrStartWonD=won(MAIN), RrStartWonLow=won(low), RrLow=len(low), RrStartWonOne=won(one), RrOne=len(one), RrStartWonNew=won(FRESH),
               RrStartUWonD=won(MAIN, "start_U"), RrStartFixM=f"{max(max(spans(s, MAIN, 'start_F', 'fixed', T)) for T in T_GRID):.1f}",
               RrLaterSize=f"{LATER:,}".replace(",", "{,}"), RrAll=len(CELLS), RrFixNone=cells["7|0.1"]["start"]["fixed_none"])
    out["RrSizes"] = len(cells["1|0.1"][str(T_GRID[-1])]["sizes"])
    for q, T in zip("ABCD", T_GRID):
        out[f"RrLaterWon{q}"] = sum(all(z[str(T)]["later"]["points"] < z[str(T)][m]["points"] for m in (*RUNS, "bpac")) for z in cells.values())
        out[f"RrNhWon{q}"] = sum(all(cells[k][str(T)]["nh2"]["points"] < cells[k][str(T)][m]["points"] for m in (*RUNS, "bpac")) for k in main)
    for q, T in zip("ABCD", T_GRID):
        out[f"RrPilotWon{q}"] = sum(all(cells[k][str(T)]["nhp"]["points"] < cells[k][str(T)][m]["points"] for m in (*RUNS, "bpac")) for k in main)
    late = [cells[k][str(T)][m]["points"] / cells[k][str(T)]["nhp"]["points"] for m in ("run_U", "run_F") for k in main for T in T_GRID[2:]]
    out["RrPilotLo"], out["RrPilotHi"] = f"{min(late):.1f}", f"{max(late):.1f}"
    out["RrPilotShort"], out["RrPilotLate"] = (f"{max(x for T in Ts for x in spans(s, MAIN, 'nhp', 'best', T)):.1f}" for Ts in (T_GRID[:2], T_GRID[2:]))
    h = s["all_horizons"]
    out.update(RrAllStart=f"{h['start_F']['worst']:.1f}", RrAllSize=f"{h['size']['worst']:.1f}", RrAllForm=f"{h['t0']['worst']:.1f}",
               RrAllMedLo=f"{min(x['median'] for x in h.values()):.1f}", RrAllMedHi=f"{max(x['median'] for x in h.values()):.1f}")
    worst = lambda *ms: max(z[str(T)][m]["unsafe"] for z in cells.values() for T in T_GRID for m in ms)
    pools = [next(z for k, z in cells.items() if k.split("|")[0] == str(j))["start"] for j in POOLS]     # the same for every price
    share = lambda m: [100 * z[str(T_GRID[-1])][m]["fee"] / z[str(T_GRID[-1])][m]["points"] for z in (cells[k] for k in main)]
    begin = [b["began"][m] for b in pools for m in ("run_U", "run_F")]
    count = lambda x: f"{x:,.0f}".replace(",", "{,}")
    out.update(RrCells=len(MAIN), RrNew=len(FRESH), RrHeld=sum(s["predictions"].values()), RrPredictions=len(s["predictions"]),
               RrUnsafeOwn=worst(*RUNS), RrUnsafeBpac=worst("bpac"), RrUnsafeBatch=worst("best", "fixed", "later", "nh2", "nhp"),
               RrNoFirst=cells["7|0.1"]["start"]["no_first"], RrFsLater=count(sum(b["fs_later"] for b in pools)),
               RrFsStreams=count(len(pools) * STREAMS), RrFsLower=sum(z["start"]["fs_lower"] for z in cells.values()),
               RrFsRuns=count(len(cells) * STREAMS), RrBeganLo=count(min(begin)), RrBeganHi=count(max(begin)),
               RrFeeStartLo=f"{min(share('start_F')):.0f}", RrFeeStartHi=f"{max(share('start_F')):.0f}", RrFeeFixHi=f"{max(share('fixed')):.0f}")
    return out


def full_summary():
    s = summarise(OUT)
    raw = os.path.join(OUT, "raw")
    s["raw_sha256"] = {f: R2.sha256_file(os.path.join(raw, f)) for f in sorted(os.listdir(raw))}
    s["all_horizons"] = all_horizons(s)
    s["macros"] = macros(s)
    return json.loads(json.dumps(s))


def cmd_summary(a):
    s = full_summary()
    R2.write_json(os.path.join(OUT, "summary.json"), s, indent=1)
    tables(s, os.path.join(LP.RES, "tables"))
    print(json.dumps(dict(predictions=s["predictions"], verdict=s["verdict"], macros=s["macros"]), indent=0))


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
