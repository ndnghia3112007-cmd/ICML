"""One run of the audit rule with exactly the audit scale of the upper bound (thm:body-upper(a), thm:one-run).

    python3 experiments/proved_scale.py run --out DIR      # JEV_PROCS workers, default 6
    python3 experiments/proved_scale.py summary            # summary.json and the table
    python3 experiments/proved_scale.py check              # recomputes them from raw/ and compares

Every other run of the rule in the paper uses the smaller scale gamma_H. Here K = 2000 >= sqrt(N), J = 20 >= log2(N)/2 and
gamma = (3.5 sqrt(eps l) / (c guess))^(2/3) with l = log(4 K N^3 J / delta) and the cap N = 4e6, as the theorem asks, with a guess
equal to the slope of the pool, a tenth of it and ten times it. The rule with gamma_H and the right guess, the batches and full
feedback see the same items. The design and the predictions are in README.md of results/proved-scale-20261224 (Markdown notes are
not part of the archive).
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
import guess_slope as GS
import hard_pools as HP
import label_price as LP
import run_e2 as R2

OUT = os.path.join(LP.RES, "proved-scale-20261224")
SEED, K, J, DELTA, CAP = 2026122460, GS.K, GS.J, GS.DELTA, 4_000_000
T_GRID, CHUNK, STREAMS, REPS, CELLS, POOLS = GS.T_GRID, GS.CHUNK, GS.STREAMS, GS.REPS, GS.CELLS, GS.POOLS
LBAR = math.log(4 * K * CAP ** 3 * J / DELTA)


def proved(eps, c, guess):
    return (3.5 * math.sqrt(eps * LBAR) / (c * guess)) ** (2 / 3)


RULES = dict(small=(GS.scale, 1.), right=(proved, 1.), low=(proved, .1), high=(proved, 10.))


def one_run(j, h, c, S=CHUNK, horizons=T_GRID):
    pop, kappa, out, t = AP.Population(j), LP.setup(j, K)[3], {}, 0
    runs, cells = {n: GS.OneRun(pop, f(pop.eps, c, m * kappa), S) for n, (f, m) in RULES.items()}, pop.cell(K)
    for idx, loss, unif in AP.stream(j, h, pop, S, max(horizons)):
        t += idx.shape[1]
        cell = cells[idx]
        for r in runs.values():
            r.advance(cell, loss, unif)
        if t in horizons:
            out[str(t)] = {n: dict(short=np.round(r.short, 3).tolist(), audits=r.audits.astype(int).tolist(),
                                   unsafe=r.unsafe.astype(int).tolist(), k=r.k.tolist()) for n, r in runs.items()}
    return dict(kappa=kappa, gamma={n: r.gamma for n, r in runs.items()}, online=out)


# ---------------------------------------------------------------- run

def path(out, task):
    return os.path.join(out, "raw", "-".join(str(x) for x in task) + ".json")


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
            rec = one_run(*task[1:])
    R2.write_json(path(out, task), dict(task=list(task), seed=SEED, **rec))
    return task, time.time() - t


def cmd_run(a):
    os.makedirs(os.path.join(a.out, "raw"), exist_ok=True)
    todo = [x for x in GS.tasks() if not os.path.exists(path(a.out, x))]
    start, t, secs, state = R2.utc_now(), time.time(), {}, R2.git_state()
    procs = int(os.environ.get("JEV_PROCS", 6))
    with Pool(procs, maxtasksperchild=1) as pool:
        for x, s in pool.imap_unordered(work, [(x, a.out) for x in todo]):
            secs["-".join(map(str, x))] = round(s, 1)
            print(f"{x}: {s:.0f}s", flush=True)
    R2.write_json(os.path.join(a.out, "run.json"), dict(
        start_utc=start, end_utc=R2.utc_now(), procs=procs, wall_seconds=round(time.time() - t, 1),
        task_seconds=dict(sorted(secs.items())), git=state, environment=R2.environment()), indent=1)


# ---------------------------------------------------------------- analysis: written before any result was read

def read(*task):
    x = R2.read_json(path(OUT, task))
    if x["task"] != list(task) or x["seed"] != SEED:
        raise SystemExit(f"{task}: not the design")
    return x


def analyse_cell(j, c, ph, refs):
    """The best batch size comes from the first half of the streams, every cost and ratio from the other half. Unsafe streams are
    counted on all."""
    half, n = STREAMS // 2, range(STREAMS // CHUNK)
    gap = np.maximum(ph["oracle_coverage"] - ph["coverage"], 0.)
    one = [read("one", j, h, c)["online"] for h in n]
    ns, ks = np.array(refs[0]["sizes"]), np.concatenate([np.array(r["batch"]) for r in refs], 1)
    draw, res = np.random.default_rng([SEED, 99]).integers(0, half, size=(REPS, half)), {}
    for T in T_GRID:
        t = str(T)
        fit = ns <= T // 2
        cost = c * ns[fit, None] + T * gap[ks[fit]]
        best = int(np.argmin(cost[:, :half].mean(1)))
        col = lambda r, f: np.concatenate([np.array(x[t][r][f], float) for x in one])
        tot = {r: col(r, "short") + c * col(r, "audits") for r in RULES}
        bad = {r: int(col(r, "unsafe").sum()) for r in RULES}
        tot.update(batch=cost[best], full=np.concatenate([np.array(r["full"][t]["short"]) for r in refs]))
        bad.update(batch=int(ph["unsafe"][ks[best]].sum()), full=int(sum(sum(r["full"][t]["unsafe"]) for r in refs)))
        ev = {k: v[half:] for k, v in tot.items()}
        mean = {k: v[draw].mean(1) for k, v in ev.items()}
        x = {k: dict(points=float(100 * v.mean() / T), unsafe=bad[k], unsafe_ci=AP.clopper(bad[k], STREAMS)) for k, v in ev.items()}
        for r in RULES:
            x[r]["fees"] = float(100 * c * col(r, "audits")[half:].mean() / T)
            for base in ("batch", "full", "small"):
                x[r]["per_" + base] = dict(ratio=float(ev[r].mean() / ev[base].mean()), ci=np.percentile(mean[r] / mean[base], [2.5, 97.5]).tolist())
        x["batch"]["n"] = int(ns[best])
        res[t] = x
    return res


def values(cells, rule, base, T):
    return [z[str(T)][rule]["per_" + base]["ratio"] for z in cells.values()]


def predictions(cells, defer):
    """S1: with the right guess, at most three times the cost with the small scale in every cell at 3e6. S2: with the right guess,
    dearer than the best batch in every cell at 1e6 and 3e6. S3: with the right guess, cheaper than deferring every item in every
    cell at 3e6. S4: no unsafe rate is significantly above delta."""
    last = T_GRID[-1]
    return dict(S1=max(values(cells, "right", "small", last)) <= 3,
                S2=min(values(cells, "right", "batch", T_GRID[2]) + values(cells, "right", "batch", last)) > 1,
                S3=all(z[str(last)]["right"]["points"] < defer[x] for x, z in cells.items()),
                S4=all(y["unsafe_ci"][0] <= DELTA for z in cells.values() for w in z.values() for y in w.values()))


def summarise():
    cells, defer, gamma = {}, {}, {}
    with HP.registered():
        for j in POOLS:
            ph = LP.setup(j, K)[0]
            refs = [read("ref", j, h) for h in range(STREAMS // CHUNK)]
            for c in [c for i, c in CELLS if i == j]:
                x = f"{j}|{c:g}"
                cells[x], defer[x], gamma[x] = analyse_cell(j, c, ph, refs), float(100 * ph["oracle_coverage"]), read("one", j, 0, c)["gamma"]
    return dict(cells=cells, cost_of_full_deferral=defer, gamma=gamma, predictions=predictions(cells, defer))


LABEL = dict(small=r"$\gamma_H$, $\hat\kappa=\kappa$", right=r"As proved, $\hat\kappa=\kappa$", low=r"As proved, $\hat\kappa=\kappa/10$", high=r"As proved, $\hat\kappa=10\kappa$")


def tables(s, folder):
    rows = [" & ".join([LABEL[r]] + [f"{min(v):.1f} to {max(v):.1f}" for v in (values(s["cells"], r, "batch", T) for T in T_GRID)]) + r"\\" for r in RULES]
    AP.R2_write(os.path.join(folder, "ps_main.tex"), rows)


def macros(s):
    """Ranges over the 17 cells for the right guess: over the best batch (B), over the small scale (H). A to D: the four horizons."""
    out, cells = {}, s["cells"]
    for q, T in zip("ABCD", T_GRID):
        for tag, base in (("B", "batch"), ("H", "small")):
            v = values(cells, "right", base, T)
            out[f"Ps{tag}{q}Lo"], out[f"Ps{tag}{q}Hi"] = f"{min(v):.1f}", f"{max(v):.1f}"
    v = [g["right"] / g["small"] for g in s["gamma"].values()]
    out.update(PsScaleLo=f"{min(v):.1f}", PsScaleHi=f"{max(v):.1f}", PsHeld=str(sum(s["predictions"].values())), PsPredictions=str(len(s["predictions"])))
    out["PsUnsafeMax"] = str(max(w[r]["unsafe"] for z in cells.values() for w in z.values() for r in RULES))
    last = str(T_GRID[-1])
    v = [100 * z[last]["right"]["fees"] / z[last]["right"]["points"] for z in cells.values()]
    out["PsFeeLo"], out["PsFeeHi"] = f"{min(v):.0f}", f"{max(v):.0f}"
    for q, T in zip("ABCD", T_GRID):
        out[f"PsDeferWorse{q}"] = str(sum(z[str(T)]["right"]["points"] >= s["cost_of_full_deferral"][x] for x, z in cells.items()))
        out[f"PsLowDeferWorse{q}"] = str(sum(z[str(T)]["low"]["points"] >= s["cost_of_full_deferral"][x] for x, z in cells.items()))
    for tag, r in (("Low", "low"), ("High", "high")):
        v = values(cells, r, "batch", T_GRID[-1])
        out[f"Ps{tag}DLo"], out[f"Ps{tag}DHi"] = f"{min(v):.1f}", f"{max(v):.1f}"
    out["PsSafeHi"] = f"{100 * max(w[r]['unsafe_ci'][1] for z in cells.values() for w in z.values() for r in RULES):.1f}"
    return out


def full_summary():
    s = summarise()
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
    print("PASS: summary and table match the records")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("run", "summary", "check"))
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    dict(run=cmd_run, summary=cmd_summary, check=cmd_check)[a.cmd](a)
