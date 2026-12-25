"""Regression check of the merged engine against the stored result files.

Re-runs one cell of every result file produced by the three later extensions (baselines /
doubling, AC+, noise) through the SAME driver code paths that wrote them
(run_experiments.one / one2, run_adaptive.one) and compares cost, short, audits and
unsafe_any per stream to the stored rows (tolerance 1e-6).  Prints PASS / FAIL per item.

Usage (from paper/):   JEV_PROCS=6 python3 experiments/merge_check.py
"""
import json, os, sys, time
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(__file__))
import run_experiments as RE
import run_adaptive as RA
import populations as P

RES = RE.OUT
TOL = 1e-6
FIELDS = ("cost", "short", "audits", "unsafe_any")


def load(n):
    return json.load(open(f"{RES}/{n}.json"))


def find(rows, **kw):
    out = []
    for r in rows:
        ok = True
        for k, v in kw.items():
            x = r.get(k)
            if isinstance(v, float):
                ok &= x is not None and abs(float(x) - v) < 1e-9
            else:
                ok &= x == v
            if not ok: break
        if ok: out.append(r)
    return out


def compare(name, got, rows, **key):
    cand = find(rows, **key)
    if len(cand) != 1:
        return (name, False, f"{len(cand)} matching stored rows for {key}")
    row = cand[0]
    worst = 0.0; detail = []
    for f in FIELDS:
        a = np.asarray(got[f], dtype=float); b = np.asarray(row[f], dtype=float)
        if a.shape != b.shape:
            return (name, False, f"shape mismatch in {f}: {a.shape} vs {b.shape}")
        d = float(np.max(np.abs(a - b))) if a.size else 0.0
        worst = max(worst, d); detail.append(f"{f}={d:.1e}")
    return (name, worst <= TOL, "max|diff| " + ", ".join(detail) + f"  (S={len(row['cost'])}, mean cost {np.mean(row['cost']):.1f})")


# ---------------------------------------------------------------------------------------------
# job table: (item id, worker, worker args, result file, row key)
# ---------------------------------------------------------------------------------------------
def jobs():
    J = []
    T = 100_000
    # (a) main.json, P1, TicketRouter eps=.05 c=.3  (run_experiments.evaluate -> one)
    pn, eps, c = "router", 0.05, 0.3
    seed = 20_000 + int(eps * 1000) + int(c * 10)
    for m in ["ac", "ac_fs", "ltt", "ltt_fs", "etc", "xu", "naive_rb"]:
        J.append((f"a main.json {m}", "one",
                  (pn, eps, T, RE.S_EVAL, m, c, RE.K_DEF, seed, RE.defaults(m, eps, c, 1.0, None),
                   {"protocol": "P1", "mult": [1.0, None]}),
                  "main", dict(pop=pn, eps=eps, c=c, T=T, method=m, protocol="P1")))
    # (b) delta_naive.json (delta stress cells) and real_naive.json (real P1 cells)
    g = RE.gamma_star(0.05, 0.3)
    for m in ["naive_pt", "naive_fs"]:
        Td = 10_000
        J.append((f"b delta_naive.json {m}", "one",
                  ("router", 0.05, Td, 1000, m, 0.3, RE.K_DEF, 70_000 + Td % 991, {"gamma": g}, {"delta": 0.05, "gmult": 1.0}),
                  "delta_naive", dict(pop="router", eps=0.05, T=Td, method=m, delta=0.05, gmult=1.0)))
        pr, er, cr = "banking77:tfidf", 0.03, 0.3
        sr = 90_000 + int(er * 1000) + int(cr * 10) + 7
        J.append((f"b real_naive.json {m}", "one",
                  (pr, er, T, RE.S_EVAL, m, cr, RE.K_DEF, sr, RE.defaults(m, er, cr, 1.0, None),
                   {"protocol": "P1", "mult": [1.0, None]}),
                  "real_naive", dict(pop=pr, eps=er, c=cr, T=T, method=m, protocol="P1")))
    # (c) horizon_dbl.json (router eps.05 c.3 T=1e5) and real_dbl.json (banking77:tfidf): pooled/capped
    for m in ["ltt_dbl", "ltt_fs_dbl", "ltt_cap", "ltt_fs_cap"]:
        J.append((f"c horizon_dbl.json {m}", "one",
                  (pn, eps, T, RE.S_EVAL, m, c, RE.K_DEF, 80_000 + T % 991, RE.defaults(m, eps, c, 1.0, None),
                   {"protocol": "P1", "mult": [1.0, None]}),
                  "horizon_dbl", dict(pop=pn, eps=eps, c=c, T=T, method=m, protocol="P1")))
        pr, er, cr = "banking77:tfidf", 0.03, 0.3
        sr = 90_000 + int(er * 1000) + int(cr * 10) + 7
        J.append((f"c real_dbl.json {m}", "one",
                  (pr, er, T, RE.S_EVAL, m, cr, RE.K_DEF, sr, RE.defaults(m, er, cr, 1.0, None),
                   {"protocol": "P1", "mult": [1.0, None]}),
                  "real_dbl", dict(pop=pr, eps=er, c=cr, T=T, method=m, protocol="P1")))
    # (d) noise2.json: TicketRouter, symmetric eta=.05, gamma*
    for m in ["ac_trusted", "ac_debias", "ac_fs"]:
        J.append((f"d noise2.json {m}", "one2",
                  ("router", 0.05, T, RE.S_EVAL, m, 0.3, RE.K_DEF, 75_000, RE.defaults2(m, 0.05, 0.3, 1.0),
                   {"noise": 0.05, "noise_mode": "sym", "gmult": 1.0}),
                  "noise2", dict(pop="router", method=m, noise=0.05, noise_mode="sym", gmult=1.0)))
    #     noise_civil.json: per-item annotator noise, ac_fs at gamma*
    eta_bar = float(np.mean(P.civil_eta()))
    J.append(("d noise_civil.json ac_fs", "one2",
              ("civil:tfidf", 0.03, T, 500, "ac_fs", 0.3, RE.K_DEF, 76_000, RE.defaults2("ac_fs", 0.03, 0.3, 1.0),
               {"noise": eta_bar, "noise_mode": "sym", "noise_item": "civil", "gmult": 1.0}),
              "noise_civil", dict(pop="civil:tfidf", method="ac_fs", gmult=1.0, noise_item="civil")))
    # (e) adaptive.json: run2("ac2_fs") on TicketRouter P1 (run_adaptive.one)
    J.append(("e adaptive.json ac2_fs", "ra_one",
              ("ac2_fs", "router", 0.05, T, RE.S_EVAL, 0.3, RA.seed_for("router", 0.05, 0.3), 1.0, {"protocol": "P1"}),
              "adaptive", dict(pop="router", eps=0.05, c=0.3, variant="ac2_fs", protocol="P1")))
    return J


def work(job):
    name, fn, args, _, _ = job
    t = time.time()
    r = {"one": RE.one, "one2": RE.one2, "ra_one": RA.one}[fn](args)
    return name, {f: r[f] for f in FIELDS}, time.time() - t


if __name__ == "__main__":
    J = jobs()
    t0 = time.time()
    with Pool(int(os.environ.get("JEV_PROCS", 6))) as pool:
        got = pool.map(work, J, chunksize=1)
    files = {}
    n_ok = 0
    for (name, fn, args, fname, key), (_, r, dt) in zip(J, got):
        rows = files.setdefault(fname, load(fname))
        nm, ok, msg = compare(name, r, rows, **key)
        n_ok += ok
        print(f"[{'PASS' if ok else 'FAIL'}] {name:42s} {msg}  [{dt:.0f}s]")
    print(f"{n_ok}/{len(J)} checks passed in {time.time()-t0:.0f}s")
    sys.exit(0 if n_ok == len(J) else 1)
