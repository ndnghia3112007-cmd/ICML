"""Audits and a formula-sized batch after the same paid pilot, with the same e-process on both sides.

    python3 experiments/matched_pilot.py run --out DIR      # JEV_PROCS workers, default 6
    python3 experiments/matched_pilot.py summary            # summary.json and the tables
    python3 experiments/matched_pilot.py check              # recomputes them from raw/ and compares

Five rules pay for the same pilot of 1000 labels, which gives the slope: alg:ac with union or a fixed sequence (audit_U, audit_F),
a batch of n_H labels (prop:gammaH, uses T) with the same e-process and union or a fixed sequence (batch_U, batch_F), and the same
batch rule with a binomial fixed sequence (batch_B). The audit rule and the pilot are those of runnable_rules.py, the batches those
of label_price.py. The design and the predictions are in README.md of results/matched-pilot-20261224 (Markdown notes are not part of
the archive).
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
import hard_pools as HP
import label_price as LP
import run_e2 as R2
import run_e3 as R3
import runnable_rules as RR

OUT = os.path.join(LP.RES, "matched-pilot-20261224")
SEED, K, DELTA, PILOT, T_GRID, CELLS = 2026122470, RR.K, RR.DELTA, RR.PILOT, RR.T_GRID, RR.MAIN
CHUNK, STREAMS, REPS = 50, 400, 10_000
POOLS = sorted({j for j, _ in CELLS})
AUDIT = dict(audit_U="U", audit_F="F")
BATCH = dict(batch_U=("U", K / DELTA), batch_F=("F", 1 / DELTA), batch_B=("B", 1 / DELTA))
RULES = (*AUDIT, *BATCH)
PAIRS = dict(union=("audit_U", "batch_U"), fs=("audit_F", "batch_F"), test=("batch_U", "batch_B"), test_fs=("batch_F", "batch_B"),
             all=("audit_U", "batch_B"))


def audits(j, h, c, S=CHUNK, horizons=T_GRID):
    pop, out, t = AP.Population(j), {}, 0
    v, y, _ = RR.bought(pop, j, h, S)
    slope = R2.kappa_hat(v[:, :PILOT], y[:, :PILOT], pop.eps)
    runs = {m: RR.Run(pop, RR.scale(pop.eps, c, slope, x == "F", DELTA), S, x == "F") for m, x in AUDIT.items()}
    cells = pop.cell(K)
    for idx, loss, unif in AP.stream(j, h, pop, S, max(horizons)):
        t += idx.shape[1]
        cell = cells[idx]
        for r in runs.values():
            r.advance(cell, loss, unif)
        if t in horizons:
            out[str(t)] = {m: dict(short=np.round(r.short, 3).tolist(), audits=r.audits.astype(int).tolist(),
                                   unsafe=r.unsafe.astype(int).tolist(), k=r.k.tolist()) for m, r in runs.items()}
    return dict(slope=np.round(slope, 6).tolist(), online=out)


# ---------------------------------------------------------------- run

def tasks():
    n = range(STREAMS // CHUNK)
    return [("ref", j, h) for h in n for j in POOLS] + [("run", j, h, c) for h in n for j, c in CELLS]


def work(a):
    task, out = a
    t = time.time()
    AP.SEED = LP.SEED = RR.SEED = SEED                     # in this worker only: the streams of this study
    with HP.registered():
        if task[0] == "ref":
            x = LP.simulate(task[1], task[2], S=CHUNK, grids=(K,), rhos=())
            rec = dict(sizes=x["sizes"], batch={m: [v.tolist() for v in x["grids"][K]["batch"][m]] for m in "UFB"})
        else:
            rec = audits(*task[1:])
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


# ---------------------------------------------------------------- analysis: written before any result was read

def read(*task):
    x = R2.read_json(RR.path(OUT, task))
    if x["task"] != list(task) or x["seed"] != SEED:
        raise SystemExit(f"{task}: not the design")
    return x


def analyse_cell(j, c, ph, eps, refs):
    """Ratios between the five rules use all streams, since nothing is chosen. The best batch (test and size) comes from the first
    half of the streams, and ratios to it from the other half."""
    half, s = STREAMS // 2, np.arange(STREAMS)
    gap = np.maximum(ph["oracle_coverage"] - ph["coverage"], 0.)
    runs = [read("run", j, h, c) for h in range(STREAMS // CHUNK)]
    ns, ks = np.array(refs[0]["sizes"]), {m: np.concatenate([np.array(r["batch"][m]) for r in refs], 1) for m in "UFB"}
    slope = np.concatenate([r["slope"] for r in runs])
    rng = np.random.default_rng([SEED, 99])
    draw, draw2, res = rng.integers(0, STREAMS, size=(REPS, STREAMS)), rng.integers(half, STREAMS, size=(REPS, half)), {}
    ratio = lambda a, b, d, on: dict(ratio=float(a[on].mean() / b[on].mean()), ci=np.percentile(a[d].mean(1) / b[d].mean(1), [2.5, 97.5]).tolist())
    for T in T_GRID:
        t, fit, cov, fee, bad, none, size = str(T), ns[ns <= T // 2], {}, {}, {}, {}, {}
        for m in AUDIT:
            z = [r["online"][t][m] for r in runs]
            cov[m], fee[m], bad[m], k = (np.concatenate([np.array(x[f], float) for x in z]) for f in ("short", "audits", "unsafe", "k"))
            fee[m], none[m] = c * (fee[m] + PILOT), k == 0
        for m, (test, odds) in BATCH.items():
            i = np.array([LP.nearest(fit, R3.n_h(T, eps, c, math.log(odds), q)) for q in slope])
            k = ks[test][i, s]
            cov[m], fee[m], bad[m], none[m], size[m] = T * gap[k], c * (fit[i] + PILOT), ph["unsafe"][k], k == 0, float(np.median(fit[i]))
        cost = {x: c * fit[:, None] + T * gap[ks[x][:len(fit)]] for x in "UFB"}
        x = min("UFB", key=lambda x: cost[x][:, :half].mean(1).min())
        i = int(np.argmin(cost[x][:, :half].mean(1)))
        best, tot = cost[x][i], {m: cov[m] + fee[m] for m in RULES}
        res[t] = dict(
            rules={m: dict(points=float(100 * tot[m].mean() / T), coverage=float(100 * cov[m].mean() / T), fee=float(100 * fee[m].mean() / T),
                           none=int(none[m].sum()), unsafe=int(bad[m].sum()), unsafe_ci=AP.clopper(int(bad[m].sum()), STREAMS),
                           per_best=ratio(tot[m], best, draw2, slice(half, None)), **({"n": size[m]} if m in size else {})) for m in RULES},
            pairs={p: ratio(tot[a], tot[b], draw, slice(None)) for p, (a, b) in PAIRS.items()}, best=dict(test=x, n=int(fit[i])))
    return res


def pair(cells, p, T, what="ratio"):
    return [z[str(T)]["pairs"][p][what] for z in cells.values()]


def predictions(cells):
    late, last = T_GRID[2:], T_GRID[-1]
    med = lambda p: float(np.median(pair(cells, p, last)))
    return dict(M1=min(sum(ci[0] > 1 for ci in pair(cells, "union", T, "ci")) for T in late) >= 13,
                M2=1.1 <= med("union") <= 1.5, M3=1.1 <= med("fs") <= 1.5,
                M4=sum(a > b for a, b in zip(pair(cells, "test", last), pair(cells, "union", last))) >= 13,
                M5=all(r["unsafe_ci"][0] <= DELTA for z in cells.values() for w in z.values() for r in w["rules"].values()))


def summarise():
    cells = {}
    with HP.registered():
        for j in POOLS:
            ph, eps = LP.setup(j, K)[:2]
            refs = [read("ref", j, h) for h in range(STREAMS // CHUNK)]
            for c in [c for i, c in CELLS if i == j]:
                cells[f"{j}|{c:g}"] = analyse_cell(j, c, ph, eps, refs)
    return dict(cells=cells, predictions={k: bool(v) for k, v in predictions(cells).items()})


LABEL = dict(union="Audits / batch, both e-process and union", fs="Audits / batch, both e-process and FS",
             test="Batch, e-process with union / binomial with FS", test_fs="Batch, e-process / binomial, both FS",
             all="Audits with union / binomial batch")

RULE = dict(audit_U="Audits, e-process and union", audit_F="Audits, e-process and FS", batch_U="Batch, e-process and union",
            batch_F="Batch, e-process and FS", batch_B="Batch, binomial and FS")


def tables(s, folder):
    rows = []
    for p, name in LABEL.items():
        row = [name]
        for T in T_GRID:
            v, ci = pair(s["cells"], p, T), pair(s["cells"], p, T, "ci")
            row.append(f"{min(v):.1f} to {max(v):.1f} ({np.median(v):.2f}) [{sum(x[0] > 1 for x in ci)}, {sum(x[1] < 1 for x in ci)}]")
        rows.append(" & ".join(row) + r"\\")
    AP.R2_write(os.path.join(folder, "mp_main.tex"), rows)
    rows = []                                              # added after the run: medians and counts that the contract lists for the appendix
    for m, name in RULE.items():
        row = [name]
        for T in T_GRID:
            r = [z[str(T)]["rules"][m] for z in s["cells"].values()]
            row.append(f"{np.median([x['fee'] for x in r]):.2f} + {np.median([x['coverage'] for x in r]):.2f} ({max(x['none'] for x in r)}, {max(x['unsafe'] for x in r)})")
        rows.append(" & ".join(row) + r"\\")
    AP.R2_write(os.path.join(folder, "mp_rules.tex"), rows)


def macros(s):
    """Ranges over the 17 cells. U, F: audits over the batch with the same e-process, union or FS. B: e-process batch with union over
    the binomial batch. A to D: the four horizons."""
    out, cells = {}, s["cells"]
    for q, T in zip("ABCD", T_GRID):
        for tag, p in (("U", "union"), ("F", "fs"), ("B", "test")):
            v = pair(cells, p, T)
            out[f"Mp{tag}{q}Lo"], out[f"Mp{tag}{q}Hi"], out[f"Mp{tag}{q}Med"] = f"{min(v):.1f}", f"{max(v):.1f}", f"{np.median(v):.1f}"
            out[f"Mp{tag}{q}Won"] = str(sum(x[0] > 1 for x in pair(cells, p, T, "ci")))
    top = lambda what, *ms: str(max(w["rules"][m][what] for z in cells.values() for w in z.values() for m in ms))      # added after the run
    out.update(MpNoneU=top("none", "batch_U"), MpNoneF=top("none", "batch_F"), MpNoneB=top("none", "batch_B"), MpNoneAudit=top("none", "audit_U", "audit_F"),
               MpUnsafeAudit=top("unsafe", "audit_U", "audit_F"), MpUnsafeSame=top("unsafe", "batch_U", "batch_F"), MpUnsafeB=top("unsafe", "batch_B"))
    below = lambda p, T: str(sum(x[1] < 1 for x in pair(cells, p, T, "ci")))
    out.update(MpUABelow=below("union", T_GRID[0]), MpFABelow=below("fs", T_GRID[0]), MpFCBelow=below("fs", T_GRID[2]), MpFDBelow=below("fs", T_GRID[3]),
               MpSCMed=f"{np.median(pair(cells, 'test_fs', T_GRID[2])):.2f}",
               MpBestC=f"{max(z[str(T_GRID[2])]['rules']['batch_B']['per_best']['ratio'] for z in cells.values()):.1f}",
               MpOddNone=str(cells["7|1"][str(T_GRID[2])]["rules"]["batch_F"]["none"]))
    odd = [cells["7|1"][str(T)]["pairs"]["union"]["ratio"] for T in T_GRID]        # TicketRouter at 3% with c = 1, the cell that goes the other way
    out.update({f"MpOdd{q}": f"{x:.1f}" for q, x in zip("ABCD", odd)})
    out.update(MpHeld=str(sum(s["predictions"].values())), MpPredictions=str(len(s["predictions"])))
    return out


def full_summary():
    s = summarise()
    raw = os.path.join(OUT, "raw")
    s["raw_sha256"] = {f: R2.sha256_file(os.path.join(raw, f)) for f in sorted(os.listdir(raw))}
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
    ap.add_argument("cmd", choices=("run", "summary", "check"))
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    dict(run=cmd_run, summary=cmd_summary, check=cmd_check)[a.cmd](a)
