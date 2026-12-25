"""E3: unknown horizon. Batch sized for a guessed horizon, doubling sized by n_H, and AC+.

The contract was fixed before this code: results/e3-horizon-20261212/README.md (tag
e3-contract). "Section" below means a section of that README.

Nothing in engine.py changes. Certification calls engine.ltt_fs_threshold and engine.EProc as
buy() and the pooled doubling calibrator of engine.run do (engine.py lines 268-280, 304-310 and
400-426). Every batch method is costed by engine.run's accounting (lines 433-441) in closed form:
    committed batch : Reg_T = c n + T s(k),                           unsafe iff Phi(tau_k) > 1e-12;
    doubling        : Reg_T = c n_J(T) + sum_j |epoch_j cap [0, T)| s(k_j),
with s(k) = max(F(tau*) - F(tau_k), 0) and J(T) the last epoch that starts before T.
AC+ is engine.run2 with the P1 parameters of run_adaptive.VARIANTS.

Random numbers (section 4). Stream s of cell j draws CERT_MAX certification items from
default_rng([SEED, j, s, 1]); a batch of size n uses the first n, and the pooled doubling sample
of epoch j is the first n_j. AC+ uses engine.run2(..., seed=[SEED, j, 2]) at every horizon.

Usage (from paper/; workers from JEV_PROCS, default 6):
    python3 experiments/run_e3.py design
    python3 experiments/run_e3.py run --cells 101-102 --out results/e3-horizon-20261212/pilot
    python3 experiments/run_e3.py engine-check --out results/e3-horizon-20261212/pilot
    python3 experiments/run_e3.py pilot-summary --out results/e3-horizon-20261212/pilot
    python3 experiments/run_e3.py freeze --pilot results/e3-horizon-20261212/pilot \
        --out results/e3-horizon-20261212 --code-commit <sha>
    python3 experiments/run_e3.py run --cells 1-4 --out results/e3-horizon-20261212 \
        --freeze results/e3-horizon-20261212/freeze.json [--resume]
    python3 experiments/run_e3.py summary --out results/e3-horizon-20261212
"""
import argparse
import json
import math
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import engine as E
import populations as P
import run_adaptive as RA
import run_e2 as R2
import run_experiments as RX

SEED = 20261212
T_GRID = (10_000, 30_000, 100_000, 300_000, 1_000_000)
T0 = 100_000                                   # guessed horizon of the _t0 batches
S_DEF, DELTA, K, K0 = 200, 0.05, 200, 50
KAPPA = RX.KAPPA_HAT                           # 0.2, the P1 margin guess
N_MIN = 500
T1 = 1000                                      # first epoch of every doubling method
CERT_MAX = 125_000                             # above the largest pooled size (124,220)
CHUNK = 500                                    # e-process update chunk of engine's pooled doubling
TOL = 2.0                                      # horizon factor of a robust method (section 7)
ELL = {"fs": float(np.log(1 / DELTA)), "union": float(np.log(K / DELTA))}

# Section 2 (cells 1-4) and section 5 (LinearRisk pilot, 101-102).
CELLS = {1: ("router", 0.05, 0.3), 2: ("router", 0.03, 0.3), 3: ("router", 0.05, 1.0),
         4: ("workflow", 0.05, 0.3), 101: ("linear", 0.05, 0.3), 102: ("linear", 0.03, 0.3)}
EVAL = [1, 2, 3, 4]
PILOT = [101, 102]
E2_CELL = {1: 11, 2: 13, 3: 12, 4: 15}         # cell of E2 with the same (pool, eps, c)

# Section 3.
BATCH = ["ltt_fs_nh_t0", "ltt_nh_t0", "ltt_fs_nh_dbl", "ltt_nh_dbl", "ltt_fs_nh_known", "ltt_nh_known",
         "ltt_fs_cap", "ltt_cap", "ltt_fs", "ltt", "ltt_fs_dbl", "ltt_dbl"]
ONLINE = ["ac2_fs", "ac2"]
METHODS = BATCH + ONLINE
FAMILY = {"fs": dict(dbl="ltt_fs_nh_dbl", t0="ltt_fs_nh_t0", ac="ac2_fs", known="ltt_fs_nh_known",
                     cap="ltt_fs_cap", big="ltt_fs", big_dbl="ltt_fs_dbl"),
          "union": dict(dbl="ltt_nh_dbl", t0="ltt_nh_t0", ac="ac2", known="ltt_nh_known",
                        cap="ltt_cap", big="ltt", big_dbl="ltt_dbl")}
FIELDS = ("cost", "short", "labels", "unsafe")


def family(method):
    return "fs" if method.startswith("ltt_fs") or method == "ac2_fs" else "union"


def n_h(T, eps, c, ell, kappa=KAPPA):
    """n_H of prop:gammaH(b) for horizon T, rounded up (section 3; run_e2.n_h with T a parameter)."""
    return int(np.ceil((T * np.sqrt(2 * eps * ell) / (2 * c * kappa)) ** (2 / 3)))


def clip(n, lo, hi):
    return int(min(max(n, lo), hi))


_SETUP = {}


def cell_setup(j):
    """Pool, exact truth and the fixed sizes of cell j."""
    if j in _SETUP:
        return _SETUP[j]
    name, eps, c = CELLS[j]
    pop = RX.pop(name, eps)
    Phi, ts = P.truth(pop, eps)
    ph = E._phase_setup(pop, eps, K, Phi, ts)
    kp = R2.pool_kappa(Phi, ts)
    dbl = RX.defaults("ltt_dbl", eps, c)
    assert dbl == RX.defaults("ltt_fs_dbl", eps, c) and dbl["T1"] == T1 and dbl["kappa"] == KAPPA
    cs = dict(j=j, pool=name, eps=eps, c=c, pop=pop, Phi=Phi, ph=ph,
              binary=bool(ph["has_r"] or np.all((pop["L"] == 0) | (pop["L"] == 1))),
              tau_star=float(ts), kappa_pool=kp,
              n_star=int(RX.defaults("ltt", eps, c)["n_cal"]),
              n_cap=int(RX.defaults("ltt_cap", eps, c)["n_cal"]), nmult=float(dbl["nmult"]))
    _SETUP[j] = cs
    return cs


def committed_size(method, cs, T):
    """Certification size of a committed batch at horizon T (section 3)."""
    eps, c, fam = cs["eps"], cs["c"], family(method)
    if method.endswith("_t0"):
        return clip(n_h(T0, eps, c, ELL[fam]), N_MIN, T0 // 2)
    if method.endswith("_known"):
        return clip(n_h(T, eps, c, ELL[fam]), N_MIN, T // 2)
    if method.endswith("_cap"):
        return cs["n_cap"]
    if method in ("ltt_fs", "ltt"):
        return cs["n_star"]
    raise ValueError(method)


def schedule(method, cs, t_max):
    """Epochs of a doubling method that start before t_max: (start, length, delta_j, pooled size).
    Epoch j covers [T1 (2^j - 1), T1 (2^(j+1) - 1)) and delta_j = delta / ((j+1)(j+2)), as in engine.run.
    The pooled sample is topped up, never shrunk (engine: n_new = max(0, n_tgt - n_have))."""
    eps, c, fam = cs["eps"], cs["c"], family(method)
    out, have, j, start = [], 0, 0, 0
    while start < t_max:
        length = T1 * 2 ** j
        d = DELTA / ((j + 1) * (j + 2))
        if "_nh_" in method:
            lg = np.log(1 / d) if fam == "fs" else np.log(K / d)
            tgt = clip(n_h(length, eps, c, lg), N_MIN, max(N_MIN, length // 2))
        else:                                                  # engine's n* doubling (ltt_dbl, ltt_fs_dbl)
            tgt = int(np.ceil(cs["nmult"] * E.n_star_prop(eps, c, length, d, K, KAPPA)))
        have = max(have, tgt)
        out.append((start, length, d, have))
        start += length
        j += 1
    return out


def certify_committed(v, L, b, n, eps, fam, binary):
    """Certified grid index of one committed batch of size n, as buy() and run_e2.certify do."""
    if fam == "fs":
        return int(E.ltt_fs_threshold(v[None, :n], L[None, :n], eps, K, DELTA, K0, binary)[0])
    e = E.EProc(1, K, DELTA)
    e.update(L[None, :n] - eps, b[None, :n], np.ones((1, n), dtype=bool))
    return int(e.best()[0])


def certify_doubling(v, L, b, sched, eps, fam, binary):
    """Grid index of every epoch of a pooled doubling calibrator, as engine.run (lines 400-426) does:
    LTT-FS at level delta_j on the pooled sample, or one union e-process updated in chunks of 500
    labels at every top-up and tested at the current value with threshold log(K / delta_j)."""
    ks = []
    if fam == "union":
        ep, have = E.EProc(1, K, DELTA), 0
    for _, _, d, n in sched:
        if fam == "fs":
            ks.append(int(E.ltt_fs_threshold(v[None, :n], L[None, :n], eps, K, d, K0, binary)[0]))
            continue
        for a in range(have, n, CHUNK):
            z = min(a + CHUNK, n)
            ep.update(L[None, a:z] - eps, b[None, a:z], np.ones((1, z - a), dtype=bool))
        have = n
        ks.append(int(ep.best_at(np.log(K / d))[0]))
    return ks


def gap(ph, k):
    return float(max(ph["oracle_coverage"] - ph["coverage"][k], 0.0))


def doubling_at(sched, ks, ph, c, T):
    """Closed-form cost of a doubling run up to horizon T."""
    used = [i for i, ep in enumerate(sched) if ep[0] < T]
    labels = sched[used[-1]][3]
    short = float(sum((min(sched[i][0] + sched[i][1], T) - sched[i][0]) * gap(ph, ks[i]) for i in used))
    unsafe = bool(any(ph["unsafe"][ks[i]] for i in used))
    return dict(cost=c * labels + short, short=short, labels=int(labels), unsafe=int(unsafe))


def config(streams, horizons=T_GRID):
    return dict(seed=SEED, horizons=list(horizons), T0=T0, streams=streams, delta=DELTA, K=K, k0=K0, J=E.J_FIX,
                kappa=KAPPA, n_min=N_MIN, T1=T1, cert_max=CERT_MAX, chunk=CHUNK, tol=TOL, methods=METHODS)


def run_batch(j, streams=S_DEF, horizons=T_GRID):
    """The 12 batch methods on all streams of cell j, at every horizon (section 3)."""
    cs = cell_setup(j)
    ph, eps, c, binary = cs["ph"], cs["eps"], cs["c"], cs["binary"]
    hz = [str(T) for T in horizons]
    sched = {m: schedule(m, cs, max(horizons)) for m in BATCH if m.endswith("dbl")}
    rec = {m: dict(k=[], **{f: {h: [] for h in hz} for f in FIELDS}) for m in BATCH}
    for s in range(streams):
        v, L, b = R2.draw(ph, np.random.default_rng([SEED, j, s, 1]), CERT_MAX)
        cache = {}
        for m in BATCH:
            fam = family(m)
            if m in sched:
                ks = certify_doubling(v, L, b, sched[m], eps, fam, binary)
                rec[m]["k"].append(ks)
                for T, h in zip(horizons, hz):
                    r = doubling_at(sched[m], ks, ph, c, T)
                    for f in FIELDS:
                        rec[m][f][h].append(r[f])
                continue
            kk = []
            for T, h in zip(horizons, hz):
                n = committed_size(m, cs, T)
                if (fam, n) not in cache:
                    cache[(fam, n)] = certify_committed(v, L, b, n, eps, fam, binary)
                k = cache[(fam, n)]
                kk.append(k)
                short = T * gap(ph, k)
                rec[m]["cost"][h].append(c * n + short)
                rec[m]["short"][h].append(short)
                rec[m]["labels"][h].append(int(n))
                rec[m]["unsafe"][h].append(int(ph["unsafe"][k]))
            rec[m]["k"].append(kk if m.endswith("_known") else kk[0])
    return dict(j=j, kind="batch", pool=cs["pool"], eps=eps, c=c, n_items=int(ph["N"]), binary=binary,
                tau_star=cs["tau_star"], kappa_pool=cs["kappa_pool"], n_star=cs["n_star"], n_cap=cs["n_cap"],
                schedules={m: [list(map(float, ep[:3])) + [int(ep[3])] for ep in sc] for m, sc in sched.items()},
                config=config(streams, horizons), methods=rec)


def run_online(j, method, T, streams=S_DEF, horizons=T_GRID):
    """AC+ (engine.run2, P1 parameters of run_adaptive.VARIANTS) on all streams of cell j at horizon T."""
    cs = cell_setup(j)
    mth, params = RA.params_for(method, cs["eps"], cs["c"])
    out = E.run2(cs["pop"], cs["eps"], T, streams, mth, c=cs["c"], K=K, delta=DELTA, seed=[SEED, j, 2],
                 params=params, Phi=cs["Phi"], tau_star=cs["tau_star"])
    return dict(j=j, kind="online", method=method, T=T, pool=cs["pool"], eps=cs["eps"], c=cs["c"],
                params={k: float(v) if isinstance(v, (int, float, np.floating)) else v for k, v in params.items()},
                config=config(streams, horizons),
                cost=out["cost"].tolist(), short=out["short"].tolist(), labels=out["audits"].tolist(),
                explore=out["explore"].tolist(), unsafe=out["unsafe_any"].astype(int).tolist())


def job_name(job):
    return f"cell-{job[1]}-batch.json" if job[0] == "batch" else f"cell-{job[1]}-{job[2]}-T{job[3]}.json"


def job_weight(job):
    """Rough relative run time, to start the longest jobs first."""
    return 2.0 if job[0] == "batch" else job[3] / 1e5


def jobs_for(cells, horizons):
    out = []
    for j in cells:
        out.append(("batch", j))
        out += [("online", j, m, T) for m in ONLINE for T in horizons]
    return out


def _work(args):
    job, streams, horizons, raw = args
    t0 = time.time()
    rec = run_batch(job[1], streams, horizons) if job[0] == "batch" else run_online(job[1], job[2], job[3], streams, horizons)
    R2.write_json(os.path.join(raw, job_name(job)), rec)
    return job_name(job), time.time() - t0


def parse_cells(spec):
    out = []
    for part in spec.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b) + 1)) if b else [int(a)]
    bad = [j for j in out if j not in CELLS]
    if bad:
        raise SystemExit(f"unknown cells {bad}")
    return out


def cmd_run(a):
    cells = parse_cells(a.cells)
    horizons = tuple(int(x) for x in a.horizons.split(",")) if a.horizons else T_GRID
    cfg = config(a.streams, horizons)
    if a.freeze:
        fz = R2.read_json(a.freeze)
        if fz["config"] != cfg or sorted(cells) != sorted(int(j) for j in fz["cells"]):
            raise SystemExit("cells or configuration differ from freeze.json")
        err = frozen_state_error(fz, os.path.dirname(os.path.abspath(a.freeze)))
        if err:
            raise SystemExit(err)
    elif any(j in EVAL for j in cells):
        raise SystemExit("evaluation cells run only from freeze.json (contract sections 4 and 5)")
    raw = os.path.join(a.out, "raw")
    os.makedirs(raw, exist_ok=True)
    todo = []
    for job in jobs_for(cells, horizons):
        p = os.path.join(raw, job_name(job))
        if os.path.exists(p):
            if not a.resume:
                raise SystemExit(f"{p} exists: use --resume, or move the old run to runs/")
            if R2.read_json(p)["config"] != cfg:
                raise SystemExit(f"{p} was written with another configuration")
            continue
        todo.append(job)
    if a.limit is not None:                                   # used by the --resume test
        todo = todo[:a.limit]
    if not todo:
        return
    todo.sort(key=job_weight, reverse=True)
    procs = min(int(os.environ.get("JEV_PROCS", 6)), len(todo))
    t0, start = time.time(), R2.utc_now()
    with Pool(procs) as pool:
        for name, sec in pool.imap_unordered(_work, [(job, a.streams, horizons, raw) for job in todo]):
            print(f"{name}: {sec:.1f} s", flush=True)
    wall = time.time() - t0
    print(f"{len(todo)} jobs, {procs} workers, {wall:.1f} s wall", flush=True)
    if a.freeze:
        # Run record (the official run comes after the e3-freeze tag); raw/ stays free of clock times.
        with open(os.path.join(a.out, "run_log.jsonl"), "a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(dict(start_utc=start, end_utc=R2.utc_now(), jobs=[job_name(x) for x in todo],
                                    procs=procs, wall_seconds=round(wall, 1), resume=bool(a.resume),
                                    git=R2.git_state())) + "\n")


def frozen_state_error(fz, out):
    """Section 9: the official run and the reproduction use the frozen code from a clean tree, and the README
    (the contract) is unchanged since e3-freeze. Returns an error message, or None."""
    import subprocess
    readme = os.path.join(out, "README.md")
    if not os.path.exists(readme) or R2.sha256_file(readme) != fz.get("readme_sha256"):
        return "README.md differs from freeze.json: the contract is fixed at e3-freeze; notes go to KET_QUA.md"
    g = R2.git_state()
    if g is None:
        return "not a git checkout: run from a clean worktree of the e3-freeze tag (contract section 9)"
    if g["experiments_dirty"]:
        return "experiments/ has uncommitted changes: run from a clean worktree of the e3-freeze tag"
    here = os.path.dirname(os.path.abspath(__file__))
    r = subprocess.run(["git", "-C", here, "diff", "--quiet", fz["code_commit"], "HEAD", "--", "."], capture_output=True)
    if r.returncode != 0:
        return "experiments/ at HEAD is not the code of freeze.json code_commit"
    return None


def design_table(cells=EVAL):
    """Section 2 tables: truth of each pool and the sizes it implies (no method is run)."""
    rows = []
    for j in cells:
        cs = cell_setup(j)
        sz = {m: committed_size(m, cs, T0) for m in ("ltt_fs_nh_t0", "ltt_nh_t0")}
        rows.append(dict(j=j, pool=cs["pool"], eps=cs["eps"], c=cs["c"], tau_star=cs["tau_star"],
                         kappa_pool=cs["kappa_pool"], n_star=cs["n_star"], n_cap=cs["n_cap"],
                         t0_fs=sz["ltt_fs_nh_t0"], t0_union=sz["ltt_nh_t0"],
                         known_fs=[committed_size("ltt_fs_nh_known", cs, T) for T in T_GRID],
                         known_union=[committed_size("ltt_nh_known", cs, T) for T in T_GRID],
                         dbl={m: [ep[3] for ep in schedule(m, cs, max(T_GRID))]
                              for m in ("ltt_fs_nh_dbl", "ltt_nh_dbl", "ltt_fs_dbl", "ltt_dbl")},
                         epoch_starts=[ep[0] for ep in schedule("ltt_fs_dbl", cs, max(T_GRID))]))
    return rows


def cmd_design(a):
    for r in design_table(EVAL + PILOT):
        print(json.dumps(r))


# ---------------------------------------------------------------- analysis (sections 6 to 8)

def load_raw(out, cells, horizons=T_GRID):
    """{j: {method: {T: dict(cost, short, labels, unsafe)}}} plus the batch records."""
    data, batch = {}, {}
    for j in cells:
        b = R2.read_json(os.path.join(out, "raw", f"cell-{j}-batch.json"))
        batch[j] = b
        data[j] = {m: {T: {f: b["methods"][m][f][str(T)] for f in FIELDS} for T in horizons} for m in BATCH}
        for m in ONLINE:
            data[j][m] = {}
            for T in horizons:
                r = R2.read_json(os.path.join(out, "raw", f"cell-{j}-{m}-T{T}.json"))
                data[j][m][T] = {f: r[f] for f in FIELDS}
                data[j][m][T]["explore"] = r["explore"]
    return data, batch


def pct(x, T):
    return 100.0 * np.asarray(x, dtype=float) / T


def stats(d, T, c):
    """Main-table entry of one method at one horizon (section 7)."""
    from safety_tables import cp
    cost = pct(d["cost"], T)
    S = len(cost)
    u = int(np.sum(d["unsafe"]))
    lo, hi = cp(u, S)
    lab = np.asarray(d["labels"], dtype=float)
    return dict(cost=float(cost.mean()), se=float(cost.std(ddof=1) / np.sqrt(S)),
                ci95_half=float(1.96 * cost.std(ddof=1) / np.sqrt(S)), unsafe=u, streams=S, unsafe_cp95=[lo, hi],
                usable_at_T=not lo > DELTA, labels_median=float(np.median(lab)),
                label_cost=float(pct(c * lab, T).mean()), short=float(pct(d["short"], T).mean()))


def horizon_factors(st, horizons=T_GRID):
    """B(i, T), W_M(i) and usability of every method of one cell (section 7). st[m][T] are stats."""
    usable = {m: all(st[m][T]["usable_at_T"] for T in horizons) for m in st}
    best = {}
    for T in horizons:
        ok = [(st[m][T]["cost"], m) for m in st if usable[m]]
        best[T] = dict(cost=min(ok)[0], method=min(ok)[1]) if ok else None
        if best[T] is not None and not best[T]["cost"] > 0:     # every method buys labels at c > 0 (section 7)
            raise ValueError(f"B = {best[T]['cost']} at T = {T}: a horizon factor needs B > 0")
    W = {}
    for m in st:
        r = {T: st[m][T]["cost"] / best[T]["cost"] for T in horizons if best[T] and best[T]["cost"] > 0}
        Tm = max(r, key=r.get) if r else None
        W[m] = dict(W=float(r[Tm]) if r else None, at_T=Tm, ratio={str(T): float(x) for T, x in r.items()},
                    usable=usable[m], robust=bool(usable[m] and r and r[Tm] <= TOL))
    return best, W


def _ok(w):
    """A method that counts in the criteria and macros of one cell: usable, with a defined W (section 7)."""
    return bool(w["usable"]) and w["W"] is not None


def beats(dbl, t0):
    """Criterion (b) in one cell: doubling is usable, and t0 is unusable or has a larger W (section 7)."""
    return _ok(dbl) and (not _ok(t0) or dbl["W"] < t0["W"])


def criteria(W):
    """Section 7 primary criterion; W[j][m] from horizon_factors. Maxima run over the cells where the method is
    usable (None if it is usable in none); `unusable` counts the other cells."""
    out = {}
    for fam, f in FAMILY.items():
        cells = sorted(W)
        row = dict(dbl_robust=int(sum(bool(W[j][f["dbl"]]["robust"]) for j in cells)),
                   dbl_beats_t0=int(sum(beats(W[j][f["dbl"]], W[j][f["t0"]]) for j in cells)),
                   ac_robust=int(sum(bool(W[j][f["ac"]]["robust"]) for j in cells)))
        for key in ("dbl", "t0", "ac"):
            vals = [W[j][f[key]]["W"] for j in cells if _ok(W[j][f[key]])]
            row[f"{key}_W_max"] = max(vals) if vals else None
            row[f"{key}_unusable"] = len(cells) - len(vals)
        out[fam] = row
    return out


def ceil1(x):
    """W rounded up to one decimal, so a factor above 2 never prints as 2.0 (section 7)."""
    return "--" if x is None else f"{math.ceil(round(10 * x, 9)) / 10:.1f}"


def wording(cr, need=3):
    """Section 8 wording branch from the FS family."""
    dbl = cr["dbl_robust"] >= need and cr["dbl_beats_t0"] >= need
    ac = cr["ac_robust"] >= need
    return {(True, True): "dbl+ac", (True, False): "dbl", (False, True): "ac", (False, False): "none"}[(dbl, ac)]


def rel_drop(st, m, a=300_000, b=1_000_000):
    return (st[m][a]["cost"] - st[m][b]["cost"]) / st[m][a]["cost"]


def predictions(st, W, horizons=T_GRID):
    """Section 8. st[j][m][T] are stats; each prediction holds on a strict majority of its cells."""
    t_lo, t_hi = min(horizons), max(horizons)
    w = lambda j, m: W[j][m]["W"]                    # None only when no method is usable in the cell: then False
    tests = {
        1: (EVAL, lambda j: W[j]["ltt_fs_nh_t0"]["at_T"] == t_lo),
        2: (EVAL, lambda j: w(j, "ltt_fs_nh_dbl") is not None and w(j, "ltt_fs_nh_dbl") <= TOL),
        3: (EVAL, lambda j: all(st[j]["ltt_fs_nh_dbl"][T]["cost"] < st[j]["ltt_fs_dbl"][T]["cost"] for T in horizons)),
        4: (EVAL, lambda j: w(j, "ac2_fs") is not None and w(j, "ac2_fs") > TOL),
        5: (EVAL, lambda j: rel_drop(st[j], "ltt_fs_cap") < 0.2 and rel_drop(st[j], "ltt_fs_nh_dbl") > 0.2
            and rel_drop(st[j], "ac2_fs") > 0.2),
        6: ([4], lambda j: None not in (w(j, "ltt_nh_dbl"), w(j, "ltt_fs_nh_dbl"))
            and w(j, "ltt_nh_dbl") < w(j, "ltt_fs_nh_dbl")),
    }
    out = {}
    for p, (cells, f) in tests.items():
        cells = [j for j in cells if j in st]
        per = {str(j): bool(f(j)) for j in cells}
        out[str(p)] = dict(cells=per, holds=int(sum(per.values())), of=len(cells),
                           verdict=bool(sum(per.values()) > len(cells) / 2))
    return out


def macros(cr, price=None):
    out = dict(HzCells="4", HzTol=f"{TOL:g}")
    for fam, suf in (("fs", ""), ("union", "U")):
        c = cr[fam]
        out.update({f"HzDblRobust{suf}": str(c["dbl_robust"]), f"HzDblBeats{suf}": str(c["dbl_beats_t0"]),
                    f"HzAcRobust{suf}": str(c["ac_robust"]), f"HzDblW{suf}": ceil1(c["dbl_W_max"]),
                    f"HzTzW{suf}": ceil1(c["t0_W_max"]), f"HzAcW{suf}": ceil1(c["ac_W_max"]),
                    f"HzDblUnsafe{suf}": str(c["dbl_unusable"]), f"HzTzUnsafe{suf}": str(c["t0_unusable"]),
                    f"HzAcUnsafe{suf}": str(c["ac_unusable"])})
        if price is not None:
            p = price[fam]
            out.update({f"HzDblPrice{suf}": ceil1(p["dbl_known_max"]), f"HzKnownW{suf}": ceil1(p["known_W_max"])})
    return out


def horizon_price(st, W, cells, horizons=T_GRID):
    """Secondary analysis added 13/12 before e3-freeze (section 7): the price of not knowing T, apart from how good
    the n_H rule is. Ratio of doubling to the known-horizon batch of the same rule, per cell and T."""
    out = {}
    for fam, f in FAMILY.items():
        per = {}
        for j in cells:
            r = {str(T): float(st[j][f["dbl"]][T]["cost"] / st[j][f["known"]][T]["cost"]) for T in horizons}
            per[str(j)] = dict(dbl_over_known=r, dbl_known_max=max(r.values()), known_W=W[j][f["known"]]["W"],
                               known_usable=bool(W[j][f["known"]]["usable"]))
        kw = [v["known_W"] for v in per.values() if v["known_usable"] and v["known_W"] is not None]
        out[fam] = dict(cells=per, dbl_known_max=max(v["dbl_known_max"] for v in per.values()),
                        known_W_max=max(kw) if kw else None)
    return out


def summarize(data, cells, horizons=T_GRID):
    """summary.json content from loaded raw records (sections 7 and 8)."""
    from safety_tables import bootstrap_difference
    st = {j: {m: {T: stats(data[j][m][T], T, CELLS[j][2]) for T in horizons} for m in METHODS} for j in cells}
    best, W = {}, {}
    for j in cells:
        best[j], W[j] = horizon_factors(st[j], horizons)
    cr = criteria(W)
    price = horizon_price(st, W, cells, horizons)
    paired = {}
    for j in cells:
        paired[str(j)] = {}
        for fam, f in FAMILY.items():
            for a, b in ((f["dbl"], f["t0"]), (f["dbl"], f["known"]), (f["t0"], f["known"])):
                paired[str(j)][f"{a} - {b}"] = {str(T): bootstrap_difference(pct(data[j][a][T]["cost"], T),
                                                                             pct(data[j][b][T]["cost"], T))
                                                for T in horizons}
    floors = {str(j): {m: float(np.mean(pct(data[j][m][max(horizons)]["short"], max(horizons))))
                       for m in ("ltt_fs_nh_t0", "ltt_nh_t0", "ltt_fs_cap", "ltt_cap", "ltt_fs", "ltt")} for j in cells}
    drops = {str(j): {m: float(rel_drop(st[j], m)) for m in METHODS} for j in cells} \
        if {300_000, 1_000_000} <= set(horizons) else None
    checks = dict(
        t0_equals_known_at_T0={str(j): all(data[j][f["t0"]][T0]["cost"] == data[j][f["known"]][T0]["cost"]
                                           for f in FAMILY.values()) for j in cells} if T0 in horizons else None,
        online_cost_nondecreasing={str(j): {m: bool(np.all(np.diff(np.array([data[j][m][T]["cost"] for T in horizons]),
                                                                       axis=0) >= -1e-9)) for m in ONLINE} for j in cells})
    full = sorted(cells) == EVAL and tuple(horizons) == T_GRID
    return dict(criterion=dict(tol=TOL, family_deciding_wording="fs", cells_needed=3),
                cells={str(j): dict(pool=CELLS[j][0], eps=CELLS[j][1], c=CELLS[j][2]) for j in cells},
                table={str(j): {m: {str(T): st[j][m][T] for T in horizons} for m in METHODS} for j in cells},
                best={str(j): {str(T): best[j][T] for T in horizons} for j in cells},
                W={str(j): W[j] for j in cells}, result=cr, wording=wording(cr["fs"]),
                predictions=predictions(st, W, horizons) if full else None,
                horizon_price=price, paired=paired, floors=floors, relative_drop_3e5_1e6=drops, checks=checks,
                macros=macros(cr, price))


def _se2(x):
    """Squared SE of a mean; exactly 0 for a constant sample (np.var leaves rounding noise there)."""
    x = np.asarray(x, dtype=float)
    return 0.0 if np.ptp(x) == 0 else float(np.var(x, ddof=1) / len(x))


def pooled_se(a, b):
    return float(np.sqrt(_se2(a) + _se2(b)))


def gate_z(a, b, tie=1e-9):
    """Section 6 z. Both SE zero: 0 if the means differ by at most 1e-9, else None (a stop). One SE zero: the
    pooled SE is the other one. A non-finite value is returned as None, also a stop."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    d, se = float(a.mean() - b.mean()), pooled_se(a, b)
    if se == 0:
        return 0.0 if abs(d) <= tie else None
    z = d / se
    return float(z) if np.isfinite(z) else None


def gate_stops(z):
    """Section 6 hard stop, for the earlier reruns and the _t0 against E2 comparisons alike."""
    return z is None or abs(z) > 4


def gate(data, cells, horizons=T_GRID):
    """Section 6: reruns against the earlier numbers and _t0 against E2 _fixed; z on 100 Reg_T/T."""
    res = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
    src = {"horizon": ("ltt", "ltt_fs"), "horizon_dbl": ("ltt_cap", "ltt_fs_cap", "ltt_dbl", "ltt_fs_dbl"),
           "adaptive_horizon": ("ac2", "ac2_fs")}
    rows = []
    z = gate_z

    for fname, methods in src.items():
        recs = R2.read_json(os.path.join(res, f"{fname}.json"))
        for j in cells:
            pool, eps, c = CELLS[j]
            for m in methods:
                for T in horizons:
                    hit = [r for r in recs if r["method"] == m and r["pop"] == pool and r["eps"] == eps
                           and r["c"] == c and r["T"] == T]
                    if not hit:
                        continue
                    assert len(hit) == 1, (fname, j, m, T)
                    a, b = pct(data[j][m][T]["cost"], T), pct(hit[0]["cost"], T)
                    rows.append(dict(source=f"{fname}.json", cell=j, method=m, T=T, e3=float(a.mean()),
                                     reference=float(b.mean()), z=z(a, b), zero_se=bool(pooled_se(a, b) == 0)))
    e2 = os.path.join(res, "e2-batchrule-20261210", "raw")
    if T0 in horizons:
        for j in cells:
            if j not in E2_CELL:
                continue
            rec = R2.read_json(os.path.join(e2, f"cell-{E2_CELL[j]}.json"))["methods"]
            for m, ref in (("ltt_fs_nh_t0", "ltt_fs_nh_fixed"), ("ltt_nh_t0", "ltt_nh_fixed")):
                a, b = pct(data[j][m][T0]["cost"], T0), pct(rec[ref]["cost"], T0)
                rows.append(dict(source=f"e2 cell {E2_CELL[j]} {ref}", cell=j, method=m, T=T0, e3=float(a.mean()),
                                 reference=float(b.mean()), z=z(a, b), zero_se=bool(pooled_se(a, b) == 0)))
    stop = [r for r in rows if gate_stops(r["z"])]
    fin = [abs(r["z"]) for r in rows if r["z"] is not None]
    return dict(comparisons=len(rows), earlier=sum(r["source"].endswith(".json") for r in rows),
                over3=sum(x > 3 for x in fin), over4=len(stop), passed=not stop,
                zero_se=sum(r["zero_se"] for r in rows), max_abs_z=max(fin) if fin else None, rows=rows)


def engine_check(cells=PILOT, streams=S_DEF):
    """Section 5: run_e3's n* doubling against engine.run at T0 on the pilot cells (4 pooled SE)."""
    out = []
    for j in cells:
        cs = cell_setup(j)
        for m in ("ltt_fs_dbl", "ltt_dbl"):
            ref = E.run(cs["pop"], cs["eps"], T0, streams, m, c=cs["c"], K=K, delta=DELTA, seed=[SEED, j, 3],
                        params=RX.defaults(m, cs["eps"], cs["c"]), Phi=cs["Phi"], tau_star=cs["tau_star"])
            out.append(dict(cell=j, method=m, engine_cost=pct(ref["cost"], T0).tolist(),
                            engine_unsafe=int(np.sum(ref["unsafe_any"])), engine_labels=ref["audits"].tolist()))
    return out


def cmd_engine_check(a):
    data, _ = load_raw(a.out, PILOT)
    rows = []
    for r in engine_check():
        x = pct(data[r["cell"]][r["method"]][T0]["cost"], T0)
        y = np.asarray(r["engine_cost"])
        zz = (x.mean() - y.mean()) / np.sqrt(x.var(ddof=1) / len(x) + y.var(ddof=1) / len(y))
        lab = np.asarray(data[r["cell"]][r["method"]][T0]["labels"])
        rows.append(dict(cell=r["cell"], method=r["method"], run_e3=float(x.mean()), engine=float(y.mean()), z=float(zz),
                         run_e3_unsafe=int(np.sum(data[r["cell"]][r["method"]][T0]["unsafe"])),
                         engine_unsafe=r["engine_unsafe"],
                         labels_equal=bool(np.all(lab == np.asarray(r["engine_labels"])))))
    ok = all(abs(r["z"]) <= 4 and r["labels_equal"] for r in rows)
    R2.write_json(os.path.join(a.out, "engine_check.json"), dict(T=T0, rule="|z| <= 4 and equal label counts",
                                                                 passed=ok, rows=rows), indent=1)
    print(json.dumps(dict(passed=ok, z=[round(r["z"], 2) for r in rows])))
    if not ok:
        raise SystemExit("engine check failed: find the error before freezing (contract section 5)")


def cmd_pilot_summary(a):
    """Section 5: the pilot tables (LinearRisk only; nothing is chosen from them)."""
    data, _ = load_raw(a.out, PILOT)
    sm = summarize(data, PILOT)
    R2.write_json(os.path.join(a.out, "pilot_summary.json"), sm, indent=1)
    for j in PILOT:
        print(j, json.dumps({m: (None if sm["W"][str(j)][m]["W"] is None else round(sm["W"][str(j)][m]["W"], 2),
                                 sm["W"][str(j)][m]["at_T"],
                                 sm["W"][str(j)][m]["usable"]) for m in METHODS}))


def cmd_freeze(a):
    ec_path = os.path.join(a.pilot, "engine_check.json")
    if not R2.read_json(ec_path)["passed"]:
        raise SystemExit("engine_check.json did not pass")
    fz = dict(code_commit=a.code_commit, config=config(S_DEF),
              cells={str(j): dict(pool=CELLS[j][0], eps=CELLS[j][1], c=CELLS[j][2]) for j in EVAL},
              primary=dict(family="fs", main="ltt_fs_nh_dbl", tol=TOL, cells_needed=3),
              engine_check_sha256=R2.sha256_file(ec_path),
              readme_sha256=R2.sha256_file(os.path.join(a.out, "README.md")), environment=R2.environment())
    R2.write_json(os.path.join(a.out, "freeze.json"), fz, indent=1)


def cmd_summary(a):
    fz = R2.read_json(os.path.join(a.out, "freeze.json"))
    if R2.sha256_file(os.path.join(a.out, "README.md")) != fz.get("readme_sha256"):
        raise SystemExit("README.md changed after e3-freeze: the contract is fixed; notes go to KET_QUA.md")
    data, batch = load_raw(a.out, EVAL)
    if any(b["config"] != fz["config"] for b in batch.values()):
        raise SystemExit("raw records were not written with the frozen configuration")
    g = gate(data, EVAL)
    R2.write_json(os.path.join(a.out, "gate.json"), g, indent=1)
    print(json.dumps({k: g[k] for k in ("comparisons", "over3", "over4", "zero_se", "passed", "max_abs_z")}))
    if not g["passed"]:
        raise SystemExit("gate failed (|z| > 4, or zero SE with unequal means): find the cause before any analysis "
                         "(contract section 6)")
    sm = summarize(data, EVAL)
    sm.update(gate=dict(passed=True, comparisons=g["comparisons"], over3=g["over3"], max_abs_z=g["max_abs_z"]),
              code_commit=fz["code_commit"], freeze_sha256=R2.sha256_file(os.path.join(a.out, "freeze.json")),
              created_utc=R2.utc_now(), git=R2.git_state())
    R2.write_json(os.path.join(a.out, "summary.json"), sm, indent=1)
    print(json.dumps(dict(result=sm["result"], wording=sm["wording"],
                          predictions={p: v["verdict"] for p, v in sm["predictions"].items()})))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("design")
    r = sub.add_parser("run")
    r.add_argument("--cells", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--streams", type=int, default=S_DEF)
    r.add_argument("--horizons", help="comma-separated horizons (tests only; default the contract grid)")
    r.add_argument("--freeze")
    r.add_argument("--resume", action="store_true")
    r.add_argument("--limit", type=int)
    sub.add_parser("engine-check").add_argument("--out", required=True)
    sub.add_parser("pilot-summary").add_argument("--out", required=True)
    f = sub.add_parser("freeze")
    f.add_argument("--pilot", required=True)
    f.add_argument("--out", required=True)
    f.add_argument("--code-commit", required=True)
    sub.add_parser("summary").add_argument("--out", required=True)
    a = ap.parse_args(argv)
    {"design": cmd_design, "run": cmd_run, "engine-check": cmd_engine_check, "pilot-summary": cmd_pilot_summary,
     "freeze": cmd_freeze,
     "summary": cmd_summary}[a.cmd](a)


if __name__ == "__main__":
    main()
