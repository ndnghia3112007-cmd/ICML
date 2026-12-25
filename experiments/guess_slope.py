"""One run of the audit rule when the guess of the slope kappa is wrong, by a design fixed first.

    python3 experiments/guess_slope.py dev                # development pool: same path as adaptive_policy.py, and time
    python3 experiments/guess_slope.py run --out DIR      # JEV_PROCS workers, default 6
    python3 experiments/guess_slope.py summary            # summary.json and the tables
    python3 experiments/guess_slope.py check              # recomputes them from raw/ and compares

The design, the predictions and the sentence for each outcome are in README.md of results/guess-slope-20261223, committed
before any evaluation run (Markdown notes are not part of the archive).

The rule is the row ac1 of adaptive_policy.py: one run of AC with K = 2000 thresholds, union bound, scale gamma_H, weight one
while every item is deferred and weight q afterwards. The guess is m times the slope of the pool, m = .1, .2, 1, 5, 10. The
cells are the 17 of the main comparison. Full feedback and the batches see the same items. A run of 3e6 rounds gives the cost
at every smaller horizon, because the rule does not use T.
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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import adaptive_policy as AP
import engine as E
import hard_pools as HP
import label_price as LP
import run_e2 as R2

OUT = os.path.join(LP.RES, "guess-slope-20261223")
SEED, K, J, DELTA = 2026122330, AP.K_AC, E.J_FIX, AP.DELTA
T_GRID, CHUNK, STREAMS, REPS = LP.T_GRID, 50, 200, 10_000
FACTORS = (.1, .2, 1., 5., 10.)
NEED = math.log(K / DELTA)
CELLS = [(j, c) for j in (1, 2, 3, 5) for c in (.1, .3, 1.)] + [(6, .1)] + HP.CELLS
POOLS = sorted({j for j, _ in CELLS})
KAPPA_MIN_GAIN = 1e-12


def scale(eps, c, guess):
    return (math.sqrt(NEED * eps / 3) / (c * guess)) ** (2 / 3)


class OneRun:
    """The rule on S parallel streams with one audit scale. Evidence is kept only for cells above the lowest threshold in use."""

    def __init__(self, pop, gamma, S):
        self.pop, self.gamma, self.S = pop, gamma, S
        self.k, self.lo, self.s, self.open = np.zeros(S, int), 0, 0, False
        self.short, self.audits, self.unsafe = np.zeros(S), np.zeros(S), np.zeros(S, bool)
        self.lam = .5 ** np.arange(1, J + 1)
        eps = pop.eps
        self.h0, self.h1 = np.log1p(self.lam * eps), np.log1p(-self.lam * (1 - eps))
        self.full = np.zeros((2, S, K + 1))                # observations of weight one: loss 0 and loss 1
        self.W = np.zeros((J, S, K + 1))                   # log factors of the deferral labels of weight q
        grid = np.arange(K + 1) / K
        self.gap = np.maximum(pop.best - np.array([pop.coverage(x) for x in grid]), 0.)
        self.bad = pop.Phi(grid) > KAPPA_MIN_GAIN

    def play(self, cell, loss, unif):
        n, S, lo = cell.shape[1], self.S, self.lo
        q = min(1., self.gamma * (self.s_block + 1) ** (-1 / 3))
        auto = cell <= self.k[:, None]
        auto &= (self.k > 0)[:, None]
        paid = auto & (unif < q)
        self.audits += paid.sum(1)
        self.short += n * self.gap[self.k]
        self.unsafe |= self.bad[self.k]
        width = K + 1 - lo
        at = np.arange(S)[:, None] * width + np.maximum(cell, lo) - lo
        one = paid | ((~auto) & ((self.k == 0) | (q == 1.))[:, None])          # weight one: audits, and all labels at first
        part = ~auto & ~one
        for y in (0, 1):
            hit = loss == y
            self.full[y] += np.bincount(at[one & hit], minlength=S * width).reshape(S, width)
        if part.any():
            n0, n1 = (np.bincount(at[part & (loss == y)], minlength=S * width).reshape(S, width) for y in (0, 1))
            g0, g1 = np.log1p(self.lam * q * self.pop.eps), np.log1p(-self.lam * q * (1 - self.pop.eps))
            for l in range(J):
                self.W[l] += g0[l] * n0 + g1[l] * n1
        self.s += n

    def certify(self):
        lw = np.empty_like(self.W)
        for l in range(J):
            np.cumsum(self.W[l] + self.h0[l] * self.full[0] + self.h1[l] * self.full[1], 1, out=lw[l])
        top = lw.max(0)
        s, i = np.nonzero((top >= NEED) & (np.arange(self.lo, K + 1) > self.k[:, None]))
        if len(s):
            m = top[s, i]
            ok = m + np.log(np.exp(lw[:, s, i] - m).mean(0)) >= NEED
            np.maximum.at(self.k, s[ok], i[ok] + self.lo)
            cut = int(self.k.min()) - self.lo
            if cut > 0:                                    # cells below every threshold in use are pooled into one
                merge = lambda a: np.concatenate([a[..., :cut + 1].sum(-1, keepdims=True), a[..., cut + 1:]], -1)
                self.W, self.full, self.lo = merge(self.W), merge(self.full), self.lo + cut

    def advance(self, cell, loss, unif):
        """Any number of rounds, cut at the checks of adaptive_policy.py. The audit rate is held at its value at the block start."""
        a = 0
        while a < cell.shape[1]:
            b = AP.B_LONG if self.s >= AP.LONG else AP.B
            left = b - self.s % b
            if not self.open:
                self.s_block, self.open = self.s, True
            n = min(left, cell.shape[1] - a)
            cut = slice(a, a + n)
            self.play(cell[:, cut], loss[:, cut], unif[:, cut])
            a += n
            if n == left:
                self.open = False
                self.certify()


def policies(j, h, prices, factors=FACTORS, S=CHUNK, horizons=T_GRID, kappa=None):
    pop = AP.Population(j)
    kappa = kappa or LP.setup(j, K)[3]
    runs, out, t = {(c, m): OneRun(pop, scale(pop.eps, c, m * kappa), S) for c in prices for m in factors}, {}, 0
    cells = pop.cell(K)
    for idx, loss, unif in AP.stream(j, h, pop, S, max(horizons)):
        t += idx.shape[1]
        cell = cells[idx]
        for r in runs.values():
            r.advance(cell, loss, unif)
        if t in horizons:
            out[str(t)] = {f"{c:g}|{m:g}": dict(short=np.round(r.short, 3).tolist(), audits=r.audits.astype(int).tolist(),
                                                unsafe=r.unsafe.astype(int).tolist(), k=r.k.tolist())
                           for (c, m), r in runs.items()}
    return dict(kappa=kappa, online=out)


# ---------------------------------------------------------------- run

def path(out, task):
    return os.path.join(out, "raw", "-".join(str(x) for x in task) + ".json")


def tasks():
    n = range(STREAMS // CHUNK)
    return [("ref", j, h) for h in n for j in POOLS] + [("one", j, h, c) for h in n for j, c in CELLS]


def work(a):
    task, out = a
    t = time.time()
    AP.SEED = LP.SEED = SEED                               # in this worker only: the streams of this study
    with HP.registered():
        if task[0] == "ref":
            x = LP.simulate(task[1], task[2], S=CHUNK, grids=(K,), rhos=())
            g = x["grids"][K]
            rec = dict(sizes=x["sizes"], batch=[v.tolist() for v in g["batch"]["U"]],
                       full={str(T): dict(short=np.round(m["U"]["short"], 3).tolist(), unsafe=m["U"]["unsafe"].astype(int).tolist())
                             for T, m in g["online"].items()})
        else:
            rec = policies(task[1], task[2], (task[3],))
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
    """The faster code here against Policy of adaptive_policy.py, on the development pool."""
    AP.SEED = SEED + 1
    ref = AP.policies(91, 0, .3, S=S, horizons=(horizon,), kinds=("ac1",))["online"][str(horizon)]["ac1"]
    new = policies(91, 0, (.3,), (1.,), S=S, horizons=(horizon,), kappa=AP.KAPPA0)["online"][str(horizon)]["0.3|1"]
    return dict(audits=ref["audits"] == new["audits"], unsafe=ref["unsafe"] == new["unsafe"],
                short=bool(np.allclose(ref["short"], new["short"], atol=2e-3)),
                threshold=ref["tau"] == np.round(np.array(new["k"]) / K, 5).tolist(), moved=max(new["k"]) > 0)


def cmd_dev(a):
    t = time.time()
    print(same_path(), f"{time.time() - t:.0f}s")
    t = time.time()
    policies(91, 1, (.3,), S=CHUNK, horizons=(300_000,))
    print(f"five guesses, 50 streams, 3e5 rounds: {time.time() - t:.0f}s")


# ---------------------------------------------------------------- analysis: written before any result was read

def read(out, *task):
    x = R2.read_json(path(out, task))
    if x["task"] != list(task) or x["seed"] != SEED:
        raise SystemExit(f"{task}: not the design")
    return x


def analyse_cell(out, j, c, ph, refs):
    """Costs of one cell. The best batch size comes from the first half of the streams; every cost, ratio and paired interval
    from the other half; unsafe streams are counted on all."""
    half, n = STREAMS // 2, range(STREAMS // CHUNK)
    gap = np.maximum(ph["oracle_coverage"] - ph["coverage"], 0.)
    one = [read(out, "one", j, h, c)["online"] for h in n]
    ns, ks = np.array(refs[0]["sizes"]), np.concatenate([np.array(r["batch"]) for r in refs], 1)
    draw, res = np.random.default_rng([SEED, 99]).integers(0, half, size=(REPS, half)), {}
    for T in T_GRID:
        t = str(T)
        fit = ns <= T // 2
        cost = c * ns[fit, None] + T * gap[ks[fit]]
        best = int(np.argmin(cost[:, :half].mean(1)))
        col = lambda m, f: np.concatenate([np.array(x[t][f"{c:g}|{m:g}"][f], float) for x in one])
        tot = {f"{m:g}": col(m, "short") + c * col(m, "audits") for m in FACTORS}
        bad = {f"{m:g}": int(col(m, "unsafe").sum()) for m in FACTORS}
        tot.update(batch=cost[best], full=np.concatenate([np.array(r["full"][t]["short"]) for r in refs]))
        bad.update(batch=int(ph["unsafe"][ks[best]].sum()), full=int(sum(sum(r["full"][t]["unsafe"]) for r in refs)))
        ev = {k: v[half:] for k, v in tot.items()}
        mean = {k: v[draw].mean(1) for k, v in ev.items()}
        x = {k: dict(points=float(100 * v.mean() / T), unsafe=bad[k], unsafe_ci=AP.clopper(bad[k], STREAMS)) for k, v in ev.items()}
        for k in (*(f"{m:g}" for m in FACTORS), "batch"):
            for base in ("batch", "full", "1"):
                x[k]["per_" + base] = dict(ratio=float(ev[k].mean() / ev[base].mean()),
                                           ci=np.percentile(mean[k] / mean[base], [2.5, 97.5]).tolist())
        x["batch"]["n"] = int(ns[best])
        res[t] = x
    return res


def predictions(cells):
    """G1: right slope, at most twice the best batch in every cell from T = 3e5 on. G2: a guess off by 5 costs at most 1.5
    times the right one in every cell at the two largest horizons. G3: off by 10, at most twice. G4: with every guess at most
    three times the best batch in every cell at the largest horizon. G5: no unsafe rate is significantly above delta."""
    r = lambda m, base, Ts: [z[str(T)][f"{m:g}"]["per_" + base]["ratio"] for z in cells.values() for T in Ts]
    late = T_GRID[2:]
    return dict(G1=max(r(1., "batch", T_GRID[1:])) <= 2, G2=max(r(.2, "1", late) + r(5., "1", late)) <= 1.5,
                G3=max(r(.1, "1", late) + r(10., "1", late)) <= 2, G4=max(sum((r(m, "batch", T_GRID[3:]) for m in FACTORS), [])) <= 3,
                G5=all(x["unsafe_ci"][0] <= DELTA for z in cells.values() for y in z.values() for x in y.values()))


def summarise(out):
    cells, kappa = {}, {}
    with HP.registered():
        for j in POOLS:
            ph, _, _, kappa[str(j)] = LP.setup(j, K)
            refs = [read(out, "ref", j, h) for h in range(STREAMS // CHUNK)]
            for c in [c for i, c in CELLS if i == j]:
                cells[f"{j}|{c:g}"] = analyse_cell(out, j, c, ph, refs)
    return dict(kappa=kappa, cells=cells, predictions=predictions(cells))


LABEL = {.1: r"$\hat\kappa=\kappa/10$", .2: r"$\hat\kappa=\kappa/5$", 1.: r"$\hat\kappa=\kappa$", 5.: r"$\hat\kappa=5\kappa$",
         10.: r"$\hat\kappa=10\kappa$"}
POOL_NAME = {1: "Banking77/TF-IDF", 2: "Banking77/BGE", 3: "CLINC150/TF-IDF", 5: "CivilComments", 6: r"TicketRouter, 5\%", **HP.NAMES}


def spans(s, m, base, T):
    return [z[str(T)][m]["per_" + base]["ratio"] for z in s["cells"].values()]


def tables(s, folder):
    row = lambda name, m, base: " & ".join([name] + [f"{min(v):.1f} to {max(v):.1f}" for v in (spans(s, m, base, T) for T in T_GRID)]) + r"\\"
    AP.R2_write(os.path.join(folder, "gs_main.tex"), [row(LABEL[m], f"{m:g}", "batch") for m in FACTORS])
    with open(os.path.join(LP.RES, "tables", "lh_main.tex"), encoding="utf-8") as f:       # Table 1: best batch over full feedback,
        price = [x for x in f.read().split("\n") if x.count("&") == 4][:3]                 # then one run over the best batch
    clear = lambda T: sum(z[str(T)]["1"]["per_batch"]["ci"][0] > 1 for z in s["cells"].values())
    own = [(min(v), max(v), clear(T)) for T in T_GRID for v in [spans(s, "1", "batch", T)]]
    every = [(min(v), max(v)) for T in T_GRID for v in [sum((spans(s, f"{m:g}", "batch", T) for m in FACTORS), [])]]
    AP.R2_write(os.path.join(folder, "gs_body.tex"), price + [r"\midrule"]
                + [" & ".join([r"One run, $\hat\kappa=\kappa$"] + [f"{a:.1f} to {b:.1f} ({n})" for a, b, n in own]) + r"\\",
                   " & ".join([r"One run, $\hat\kappa$ off by up to $10$"] + [f"{a:.1f} to {b:.1f}" for a, b in every]) + r"\\"])
    AP.R2_write(os.path.join(folder, "gs_full.tex"), [row(LABEL[m], f"{m:g}", "full") for m in FACTORS])
    rows, prev = [], None
    for j, c in CELLS:
        z = s["cells"][f"{j}|{c:g}"]
        head = f"{POOL_NAME[j]} (${s['kappa'][str(j)]:.2f}$)".replace("$0.", "$.") if j != prev else ""
        rows.append(" & ".join([head, f"${c:g}$".replace("0.", ".")]
                               + [f"{z[str(T)][m]['points']:.1f}" for T in (T_GRID[0], T_GRID[2], T_GRID[3])
                                  for m in ("full", "batch", *(f"{x:g}" for x in FACTORS))]) + r"\\")
        prev = j
    AP.R2_write(os.path.join(folder, "gs_cells.tex"), rows)


def macros(s):
    """Values of the \\Gs... macros over the 17 cells: ratios to the best batch (B), to full feedback (F) and to the right guess
    (R), for the right slope (One), a guess off by 5 (Five), by 10 (Ten) and any guess (Any). A to D: the four horizons."""
    out = {}
    group = dict(One=("1",), Five=("0.2", "5"), Ten=("0.1", "10"), Any=tuple(f"{m:g}" for m in FACTORS))
    for q, T in zip("ABCD", T_GRID):
        for name, ms in group.items():
            for tag, base in (("B", "batch"), ("F", "full"), ("R", "1")):
                v = sum((spans(s, m, base, T) for m in ms), [])
                out[f"Gs{name}{tag}{q}Lo"], out[f"Gs{name}{tag}{q}Hi"] = f"{min(v):.1f}", f"{max(v):.1f}"
    for name, m in (("LowTen", "0.1"), ("LowFive", "0.2"), ("HighFive", "5"), ("HighTen", "10")):   # cost over the right guess, last horizon
        v = spans(s, m, "1", T_GRID[-1])
        out[f"Gs{name}Lo"], out[f"Gs{name}Hi"] = f"{min(v):.2f}", f"{max(v):.2f}"
    last = [z[str(T_GRID[-1])] for z in s["cells"].values()]
    out.update(GsMiss=sum(max(z["0.1"]["per_1"]["ratio"], z["10"]["per_1"]["ratio"]) > 2 for z in last),
               GsLowDearer=sum(z["0.1"]["points"] > z["10"]["points"] for z in last),
               GsCheaper=sum(z[str(T)]["1"]["per_batch"]["ci"][1] < 1 for z in s["cells"].values() for T in T_GRID))
    every = [w[k] for z in s["cells"].values() for w in z.values() for k in group["Any"]]
    out.update(GsCells=len(s["cells"]), GsUnsafeMax=max(x["unsafe"] for x in every), GsHeld=sum(s["predictions"].values()),
               GsPredictions=len(s["predictions"]), GsKappaLo=f"{min(s['kappa'].values()):.2f}", GsKappaHi=f"{max(s['kappa'].values()):.2f}")
    return out


def full_summary():
    s = summarise(OUT)
    raw = os.path.join(OUT, "raw")
    s["raw_sha256"] = {f: R2.sha256_file(os.path.join(raw, f)) for f in sorted(os.listdir(raw))}
    s["predictions"] = {k: bool(v) for k, v in s["predictions"].items()}
    s["macros"] = macros(s)
    return json.loads(json.dumps(s))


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
