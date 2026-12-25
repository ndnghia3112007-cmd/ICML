"""Later additions: AC2 variants (engine.run2) on five real pools, both TicketRouter risk levels, and TicketWorkflow.

Protocol P1 (theory-derived defaults, not prospectively preregistered): parameters use
stated guess kappa_hat = 0.2 and no access to the target.  The AC2 audit scale is
gamma_H = (sqrt(ell eps/3)/(c kappa_hat))^{2/3}  (engine.gamma_growth), with
ell = log(1/delta) for the fixed-sequence certificate and log(K/delta) for the union.
Fixed a priori: plug-in-bet regulariser n0 = 100 (one block), lam_max = 1/2, the
kappa plug-in clip [0.05, 1] with rho = 0.05 and t_min = 1000, doubling epochs
starting at t1 = 1000 with bands [1, 4] around the balance ratio 2.
Protocol P2 (transfer): multiplier m in {2^-5,...,2^2} (extended grid, SUGGESTED 7)
tuned on LinearRisk with the same (eps, c), applied to the target.

Outputs: results/adaptive.json (P1 + ablations), results/adaptive_P2.json,
results/adaptive_delta.json (delta stress, 1000 streams), results/adaptive_horizon.json.
Seeds equal those of run_experiments.py, so the baselines reproduce real.json/main.json.
"""
import json, os, sys, time
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(__file__))
import populations as P
import engine as E
import run_experiments as RE

OUT = RE.OUT
NPROC = int(os.environ.get("JEV_PROCS", 16))
MULTS2 = [2.0 ** k for k in range(-5, 3)]
CELLS = [(f"{d}:{m}", 0.03, c) for (d, m) in RE.REAL for c in (0.3, 1.0)] + [(pn, e, c) for pn, e in RE.SIM for c in (0.3, 1.0)]
BASE = ["ac", "ac_fs", "ltt", "ltt_fs", "etc", "ltt_cap", "ltt_fs_cap"]


def gH(eps, c, fs, kappa=RE.KAPPA_HAT, K=RE.K_DEF, delta=RE.DELTA):
    ell = np.log(1 / delta) if fs else np.log(K / delta)
    return E.gamma_growth(eps, c, kappa, ell)


# name -> (engine method, params builder(eps, c, m))
VARIANTS = {
    "ac2_fs":       ("ac2_fs", lambda e, c, m: dict(gamma=m * gH(e, c, True), wmode="mix", bet="hedge")),
    "ac2":          ("ac2",    lambda e, c, m: dict(gamma=m * gH(e, c, False), wmode="mix", bet="hedge")),
    "ac2_fs_prpl":  ("ac2_fs", lambda e, c, m: dict(gamma=m * gH(e, c, True), wmode="mix", bet="prpl")),
    "ac2_fs_dyad":  ("ac2_fs", lambda e, c, m: dict(gamma=m * gH(e, c, True), wmode="mix", bet="mix")),
    "ac2_fs_nofw":  ("ac2_fs", lambda e, c, m: dict(gamma=m * gH(e, c, True), wmode="q", bet="hedge")),
    "ac2_fs_orig":  ("ac2_fs", lambda e, c, m: dict(gamma=m * gH(e, c, True), wmode="q", bet="mix")),
    "ac2_fs_gstar": ("ac2_fs", lambda e, c, m: dict(gamma=m * RE.gamma_star(e, c), wmode="mix", bet="hedge")),
    "ac2_fs_kappa": ("ac2_fs", lambda e, c, m: dict(gamma=m * gH(e, c, True), wmode="mix", bet="hedge",
                                                    sched="kappa", mult=m)),
    "ac2_fs_dbl":   ("ac2_fs", lambda e, c, m: dict(gamma=m * gH(e, c, True), wmode="mix", bet="hedge",
                                                    sched="double")),
    "ac2_kappa":    ("ac2",    lambda e, c, m: dict(gamma=m * gH(e, c, False), wmode="mix", bet="hedge",
                                                    sched="kappa", mult=m)),
}
P2_METHODS = BASE + ["ac2_fs", "ac2"]


def seed_for(pn, eps, c):
    """Same seeds as run_experiments.evaluate for the real pools and the simulators."""
    if ":" in pn:
        return 90_000 + int(eps * 1000) + int(c * 10) + 7
    return 20_000 + int(eps * 1000) + int(c * 10)


def params_for(name, eps, c, m=1.0):
    if name in VARIANTS:
        mth, f = VARIANTS[name]
        return mth, f(eps, c, m)
    return name, RE.defaults(name, eps, c, m)


def one(args):
    name, pn, eps, T, S, c, seed, m, extra = args
    mth, prm = params_for(name, eps, c, m)
    p = RE.pop(pn, eps)
    Phi, ts = P.truth(p, eps)
    kw = {}
    d = RE.DELTA
    if extra:
        if "delta" in extra: d = extra["delta"]
        if "noise" in extra: kw["noise"] = extra["noise"]
        if "noise_mode" in extra: kw["noise_mode"] = extra["noise_mode"]
    fn = E.run2 if mth.startswith("ac2") else E.run
    r = fn(p, eps, T, S, mth, c=c, K=RE.K_DEF, delta=d, seed=seed, params=prm, Phi=Phi, tau_star=ts, **kw)
    out = RE.rec(r, pn, {k: (float(v) if isinstance(v, (np.floating, float, int)) else v) for k, v in prm.items()},
                 extra)
    out.update(seed=seed, streams=S, delta=d)
    out["variant"] = name
    out["mult"] = m
    if "gamma_final" in r:
        out["gamma_final"] = float(np.mean(r["gamma_final"]))
    return out


def tune2(pool, eps, c, names, T=100_000):
    """Transfer tuning on LinearRisk over the extended grid (same pilot seeds as RE.tune)."""
    sb = int(eps * 1000) + int(c * 10)
    jobs, keys = [], []
    for nm in names:
        for j, m in enumerate(MULTS2):
            jobs.append((nm, "linear", eps, T, RE.S_PILOT, c, 10_000 + sb + 31 * j, m, None))
            keys.append((nm, m))
    res = pool.map(one, jobs)
    best = {}
    for (nm, m), r in zip(keys, res):
        mc = float(np.mean(r["cost"]))
        if nm not in best or mc < best[nm][0]:
            best[nm] = (mc, m)
    return {k: v[1] for k, v in best.items()}, {f"{k}|{m}": float(np.mean(r["cost"])) / T
                                                for (k, m), r in zip(keys, res)}


def main(which):
    t0 = time.time()
    with Pool(NPROC) as pool:
        if "p1" in which:
            jobs = []
            for pn, eps, c in CELLS:
                for nm in BASE + list(VARIANTS):
                    jobs.append((nm, pn, eps, 100_000, RE.S_EVAL, c, seed_for(pn, eps, c), 1.0, {"protocol": "P1"}))
            res = pool.map(one, jobs, chunksize=1)
            json.dump(res, open(f"{OUT}/adaptive.json", "w"))
            print("p1", f"{time.time()-t0:.0f}s", flush=True)
        if "p2" in which:
            res, pilots = [], {}
            tuned = {}
            for eps, c in sorted({(e, c) for _, e, c in CELLS}):
                tuned[(eps, c)], pilots[f"{eps}|{c}"] = tune2(pool, eps, c, P2_METHODS)
                print("tune", eps, c, tuned[(eps, c)], f"{time.time()-t0:.0f}s", flush=True)
            jobs = []
            for pn, eps, c in CELLS:
                for nm in P2_METHODS:
                    jobs.append((nm, pn, eps, 100_000, RE.S_EVAL, c, seed_for(pn, eps, c), tuned[(eps, c)][nm],
                                 {"protocol": "P2"}))
            res = pool.map(one, jobs, chunksize=1)
            json.dump(res, open(f"{OUT}/adaptive_P2.json", "w"))
            json.dump({"tuned": {f"{e}|{c}": v for (e, c), v in tuned.items()}, "pilot_cost": pilots},
                      open(f"{OUT}/adaptive_P2_tuning.json", "w"), indent=1)
            print("p2", f"{time.time()-t0:.0f}s", flush=True)
        if "delta" in which:
            jobs = []
            for d in [0.05, 0.20]:
                for pn, eps in RE.SIM + [("banking77:bge", 0.03)]:
                    for T in [10_000, 100_000]:
                        for nm in ["ac2_fs", "ac2"]:
                            jobs.append((nm, pn, eps, T, 1000, 0.3, 70_000 + T % 991, 1.0, {"delta": d}))
            res = pool.map(one, jobs, chunksize=1)
            json.dump(res, open(f"{OUT}/adaptive_delta.json", "w"))
            print("delta", f"{time.time()-t0:.0f}s", flush=True)
        if "horizon" in which:
            jobs = []
            # baselines at these seeds are already in results/horizon.json (same seeds, same cells)
            for pn, eps, c in [("router", 0.05, 0.3)]:
                for T in [1_000_000, 300_000, 100_000, 30_000, 10_000]:
                    for nm in ["ac2_fs", "ac2"]:
                        jobs.append((nm, pn, eps, T, RE.S_EVAL, c, 80_000 + T % 991, 1.0, {"protocol": "P1"}))
            res = pool.map(one, jobs, chunksize=1)
            json.dump(res, open(f"{OUT}/adaptive_horizon.json", "w"))
            print("horizon", f"{time.time()-t0:.0f}s", flush=True)
    print("done", f"{time.time()-t0:.0f}s")


if __name__ == "__main__":
    main(sys.argv[1:] or ["p1", "p2", "delta", "horizon"])
