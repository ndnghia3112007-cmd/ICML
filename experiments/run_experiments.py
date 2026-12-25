"""All experiments of the paper (simulations + public real data with local models).
Outputs are consumed alongside run_adaptive.py and run_monitoring.py by the complete reproduction entry point.

Three hyper-parameter protocols (identical multiplier grids for every method):
  P1 "defaults"  : theory-derived defaults -- gamma* of thm:upper and n* of
                   prop:offline with a stated margin guess kappa_hat = 0.2, l-bar
                   evaluated at the design horizon T0 = 1e5 (no access to the target).
  P2 "transfer"  : multiplier m in M tuned on a DIFFERENT synthetic population
                   (LinearRisk with the same eps, c), then applied to the target.
  P3 "oracle"    : multiplier tuned on 40 pilot streams of the TARGET population using
                   the true cost (requires tau*; reported only as an upper reference).
B = 100 and J = 20 are fixed and independent of the horizon.
"""
import json, os, sys, time, itertools
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(__file__))
import populations as P
import engine as E

OUT = os.environ.get("JEV_RESULTS_DIR", os.path.join(os.path.dirname(__file__), "..", "results"))
os.makedirs(OUT, exist_ok=True)
S_EVAL, S_PILOT = 200, 40
DELTA = 0.05
K_DEF, T0, KAPPA_HAT = 200, 100_000, 0.2
MULTS = [1 / 32, 1 / 16, 1 / 8, 1 / 4, 1 / 2, 1, 2, 4]      # round 2: extended above 1 (S7)
T_MIN = 10_000                                               # stated lower bound on the horizon (capped batch)
REAL = [("banking77", "tfidf"), ("banking77", "bge"), ("clinc150", "tfidf"), ("clinc150", "bge"), ("civil", "tfidf")]

_POPS = {}
def pop(name, eps=None):
    key = (name, eps if name in ("linear",) else None)
    if key not in _POPS:
        if name == "router": p = P.ticket_router()
        elif name == "workflow": p = P.ticket_workflow()
        elif name == "linear": p = P.linear_risk(eps=eps)
        elif name == "lb+": p = P.lowerbound_pair(eps=0.10, kappa=0.10, delta_gap=0.02, sign=+1)
        elif name == "lb-": p = P.lowerbound_pair(eps=0.10, kappa=0.10, delta_gap=0.02, sign=-1)
        else:
            d, m = name.split(":"); p = P.real_pool(d, m)
        _POPS[key] = p
    return _POPS[key]


def lbar(K=K_DEF, T=T0, delta=0.05):
    return np.log(2 * K * T ** 2 * E.J_FIX / delta)


def gamma_star(eps, c, kappa=KAPPA_HAT):
    return (3.5 / kappa * np.sqrt(eps * lbar()) / c) ** (2 / 3)


def n_star(eps, c, T=T0, kappa=KAPPA_HAT):
    return int(np.ceil((3.5 / kappa * np.sqrt(eps * lbar()) * T / c) ** (2 / 3)))


TUNABLE = ["ac", "ac_fs", "ac_cv", "ac_xu", "ac_warm", "ac_const", "ac_defer", "xu", "xu_cv",
           "naive_rb", "etc", "ltt", "ltt_fs"]
ALL = ["full"] + TUNABLE + ["plugin"]


def defaults(method, eps, c, m=1.0, m2=None):
    """Pre-registered parameters; m (and m2 for warm start) are multipliers (=1 for P1)."""
    g = gamma_star(eps, c)
    if method in ("ac", "ac_fs", "ac_cv", "ac_xu", "xu", "xu_cv", "naive_rb", "plugin"):
        return {"gamma": m * g}
    if method == "ac_defer":                                      # exploration costs 1, not c
        return {"gamma": m * gamma_star(eps, 1.0)}
    if method == "ac_const":                                      # same expected budget at T0
        return {"q": min(1.0, 1.5 * m * g * T0 ** (-1 / 3))}
    if method in ("ltt", "ltt_fs"):
        return {"n_cal": max(10, int(m * n_star(eps, c)))}
    if method == "etc":                                           # Prop. 6: c replaced by F(tau*) <= 1
        return {"n0": max(10, int(m * n_star(eps, 1.0)))}
    if method == "ac_warm":
        m2 = m if m2 is None else m2
        return {"n_cal": max(10, int(0.5 * m * n_star(eps, c))), "gamma": m2 * g}
    # ---- later additions ----
    if method in ("naive_pt", "naive_fs"):                        # same audit schedule as AC
        return {"gamma": m * g}
    if method in ("ltt_cap", "ltt_fs_cap"):                       # batch capped at T_min/2
        return {"n_cal": max(10, min(int(m * n_star(eps, c)), T_MIN // 2))}
    if method in ("ltt_dbl", "ltt_fs_dbl"):                       # doubling-trick batch calibrator
        return {"T1": 1000, "kappa": KAPPA_HAT, "nmult": m}
    return {}


def grid_mults(method):
    if method == "ac_warm":
        return [(a, b) for a in [1 / 16, 1 / 4, 1] for b in [1 / 16, 1 / 4, 1]]
    if method in ("full", "plugin"):
        return [(1.0, None)]
    return [(m, None) for m in MULTS]


def rec(r, popname, prm, extra=None):
    out = dict(pop=popname, eps=r["eps"], T=r["T"], method=r["method"], c=r["c"], K=r["K"], params=prm,
               tau_star=r["tau_star"], cost=r["cost"].tolist(), short=r["short"].tolist(),
               audits=r["audits"].tolist(), explore=r["explore"].tolist(), auto=r["auto"].tolist(),
               unsafe_any=r["unsafe_any"].astype(int).tolist(), unsafe_frac=r["unsafe_frac"].tolist(),
               max_excess=r["max_excess"].tolist(), realised=r["realised"].tolist())
    if extra: out.update(extra)
    return out


def one(args):
    popname, eps, T, S, method, c, K, seed, prm, extra = args
    p = pop(popname, eps)
    Phi, ts = P.truth(p, eps)
    kw = {}
    if extra and "noise" in extra: kw["noise"] = extra["noise"]
    if extra and "noise_mode" in extra: kw["noise_mode"] = extra["noise_mode"]
    if extra and "delta" in extra: d = extra["delta"]
    else: d = DELTA
    r = E.run(p, eps, T, S, method, c=c, K=K, delta=d, seed=seed, params=prm, Phi=Phi, tau_star=ts, **kw)
    return rec(r, popname, prm, dict(extra or {}, seed=seed, streams=S, delta=d))


_TUNE_CACHE = {}
_TC_FILE = os.path.join(OUT, "transfer_cache.json")
if os.environ.get("JEV_RESUME_CACHE") == "1" and os.path.exists(_TC_FILE):
    _TUNE_CACHE.update({k: {m: tuple(v) for m, v in d.items()} for k, d in json.load(open(_TC_FILE)).items()})


def tune(pool, popname, eps, c, methods, seed_base, T=100_000):
    """Return {method: (m, m2)} minimising mean cost on S_PILOT streams of popname.
    Transfer tuning on LinearRisk depends only on (eps, c), so it is cached."""
    key = f"{popname}|{eps}|{c}"
    if popname == "linear" and key in _TUNE_CACHE and all(m in _TUNE_CACHE[key] for m in methods):
        return {m: _TUNE_CACHE[key][m] for m in methods}
    jobs, keys = [], []
    for mth in methods:
        for j, (m, m2) in enumerate(grid_mults(mth)):
            jobs.append((popname, eps, T, S_PILOT, mth, c, K_DEF, 10_000 + seed_base + 31 * j,
                         defaults(mth, eps, c, m, m2), None)); keys.append((mth, m, m2))
    res = pool.map(one, jobs)
    best = {}
    for (mth, m, m2), r in zip(keys, res):
        mc = np.mean(r["cost"])
        if mth not in best or mc < best[mth][0]:
            best[mth] = (mc, (m, m2))
    out = {k: v[1] for k, v in best.items()}
    if popname == "linear":
        _TUNE_CACHE[key] = out
        json.dump(_TUNE_CACHE, open(_TC_FILE, "w"))
    return out


def evaluate(pool, popname, eps, c, methods, seed, mults=None, T=100_000, S=S_EVAL, tag="P1"):
    jobs = []
    for mth in methods:
        m, m2 = (mults or {}).get(mth, (1.0, None))
        jobs.append((popname, eps, T, S, mth, c, K_DEF, seed, defaults(mth, eps, c, m, m2),
                     {"protocol": tag, "mult": [m, m2]}))
    return pool.map(one, jobs)


SIM = [("router", 0.03), ("router", 0.05), ("workflow", 0.05)]
# deferred-label noise: "sym" flips the error indicator; "miss" only hides true errors (rubber-stamping)
NOISE_CELLS = [("sym", 0.0), ("sym", 0.01), ("sym", 0.02), ("sym", 0.05), ("sym", 0.10),
               ("miss", 0.05), ("miss", 0.10), ("miss", 0.20)]



# ---------------------------------------------------------------------------------------
# Later additions: noise-aware certificates, empirical annotator noise, drift.
# ---------------------------------------------------------------------------------------
NOISE_METHODS = ["ac_fs", "ac_trusted", "ac_trusted_fs", "ac_debias", "ac_debias_fs"]
DRIFT_ONLINE = ["ac", "ac_mon", "ac_fs", "ac_fs_mon"]
DRIFT_BATCH = ["ltt", "ltt_fs", "ltt_dblf", "ltt_fs_dblf", "etc"]
DRIFT_GMULTS = [1 / 8, 1 / 4, 1]
NU_CTRL, T_DRIFT, N_WIN = 30_000, 100_000, 8


def defaults2(method, eps, c, m=1.0):
    """Pre-registered parameters of the new methods (same theory-derived scales as defaults())."""
    base = method[:-4] if method.endswith("_mon") else method
    if base in ("ltt_dblf", "ltt_fs_dblf"):          # fresh-label doubling calibrator (drift experiments)
        return {"n_coef": gamma_star(eps, c)}          # n*(T) = ceil(gamma* T^{2/3}) (Prop. 6)
    if base in ("ac_trusted", "ac_trusted_fs", "ac_debias", "ac_debias_fs", "ac", "ac_fs"):
        return {"gamma": m * gamma_star(eps, c)}
    return defaults(base, eps, c, m)


def rec2(r, popname, prm, extra=None):
    out = rec(r, popname, prm, extra)
    for k in ("unsafe_post", "max_excess_post", "audits_post", "delay", "resets", "first_safe_delay", "alarm_delay", "alarm_censored", "recovery_delay", "recovery_censored", "positive_automation_resumed", "excess_risk_integral", "audit_cost", "unsafe_duration"):
        if k in r: out[k] = np.asarray(r[k]).tolist()
    if "recovered" in r: out["recovered"] = r["recovered"].astype(int).tolist()
    if "nu" in r: out["nu"] = int(r["nu"]); out["tau_star_pre"] = float(r["tau_star_pre"])
    return out


def phases_from_spec(spec, eps):
    """Build the phase list of a drifting stream inside the worker."""
    if spec["kind"] == "ctrl":
        p0 = pop(spec["pop"], eps); Phi0, ts0 = P.truth(p0, eps)
        ph = [dict(t=0, pop=p0, Phi=Phi0, tau_star=ts0)]
        if spec["delta"] > 0:
            p1 = P.drift_pool(p0, spec["delta"], rho=spec.get("rho", 0.5), eps=eps)
            Phi1, ts1 = P.truth(p1, eps)
            ph.append(dict(t=spec["nu"], pop=p1, Phi=Phi1, tau_star=ts1))
        else:                                           # no-drift control with the same bookkeeping
            ph.append(dict(t=spec["nu"], pop=p0, Phi=Phi0, tau_star=ts0))
        return ph
    if spec["kind"] == "chrono":
        key = ("chrono", spec["n_windows"])
        if key not in _POPS:
            _POPS[key] = P.civil_chrono_windows(spec["n_windows"])
        wins = _POPS[key]
        T = spec["T"]; n = len(wins)
        ph = []
        Phi1, ts1 = P.truth(wins[0], eps)
        marked = False
        for j, w in enumerate(wins):
            Phi, ts = P.truth(w, eps)
            mark = (not marked) and j > 0 and Phi(ts1) > 1e-12      # first window where window-1's tau* is unsafe
            marked |= mark
            ph.append(dict(t=int(j * T / n), pop=w, Phi=Phi, tau_star=ts, mark=mark,
                           noise_item=w["eta"] if spec.get("noise") else None))
        return ph
    raise ValueError(spec)


def one2(args):
    """Worker for the later cells (noise models, bought-label quality, drift)."""
    popname, eps, T, S, method, c, K, seed, prm, extra = args
    extra = extra or {}
    kw = {}
    for k in ("noise", "noise_mode", "noise_cal"):
        if k in extra: kw[k] = extra[k]
    d = extra.get("delta", DELTA)
    if extra.get("noise_item") == "civil":
        kw["noise_item"] = P.civil_eta()
    if "phases" in extra:
        ph = phases_from_spec(extra["phases"], eps)
        p = ph[0]["pop"]; Phi, ts = ph[0]["Phi"], ph[0]["tau_star"]
        kw["phases"] = ph
    else:
        p = pop(popname, eps); Phi, ts = P.truth(p, eps)
    r = E.run(p, eps, T, S, method, c=c, K=K, delta=d, seed=seed, params=prm, Phi=Phi, tau_star=ts, **kw)
    ex = {k: v for k, v in extra.items() if k != "phases"}
    if "phases" in extra:
        ex["drift"] = extra["phases"]
    return rec2(r, popname, prm, dict(ex, seed=seed, streams=S, delta=d))


def main(which):
    global DELTA
    t0 = time.time()
    with Pool(int(os.environ.get("JEV_PROCS", 16))) as pool:
        if "main" in which:   # E1: main comparison, three protocols
            res = []
            for (pn, eps), c in itertools.product(SIM, [0.1, 0.3, 1.0]):
                sb = int(eps * 1000) + int(c * 10)
                res += evaluate(pool, pn, eps, c, ALL, 20_000 + sb, tag="P1")
                tr = tune(pool, "linear", eps, c, TUNABLE, sb)
                res += evaluate(pool, pn, eps, c, TUNABLE, 20_000 + sb, mults=tr, tag="P2")
                orc = tune(pool, pn, eps, c, TUNABLE, sb + 500)
                res += evaluate(pool, pn, eps, c, TUNABLE, 20_000 + sb, mults=orc, tag="P3")
                print("main", pn, eps, c, f"{time.time()-t0:.0f}s", flush=True)
            json.dump(res, open(f"{OUT}/main.json", "w"))
        if "real" in which:   # E8: public real data, local models (cross-fitted pools)
            res = []
            for (d, m), eps, c in itertools.product(REAL, [0.02, 0.03], [0.3, 1.0]):
                pn = f"{d}:{m}"
                sb = int(eps * 1000) + int(c * 10) + 7
                res += evaluate(pool, pn, eps, c, ALL, 90_000 + sb, tag="P1")
                if (eps, c) == (0.03, 0.3):         # P2 reported for this cell only
                    tr = tune(pool, "linear", eps, c, TUNABLE, sb)
                    res += evaluate(pool, pn, eps, c, TUNABLE, 90_000 + sb, mults=tr, tag="P2")
                print("real", pn, eps, c, f"{time.time()-t0:.0f}s", flush=True)
            json.dump(res, open(f"{OUT}/real.json", "w"))
        if "rates" in which:  # E2: regret vs T (P1 defaults, no tuning)
            res = []
            for pn, eps in [("linear", 0.10), ("router", 0.05), ("banking77:bge", 0.03)]:
                for T in [10_000, 30_000, 100_000, 300_000, 1_000_000]:
                    res += evaluate(pool, pn, eps, 0.3, ["full", "ac", "ac_fs", "xu", "etc"], 30_000 + T % 997,
                                    T=T, tag="P1")
                    print("rates", pn, T, f"{time.time()-t0:.0f}s", flush=True)
            json.dump(res, open(f"{OUT}/rates.json", "w"))
        if "cost" in which:   # E6: dependence on audit cost c (P1 defaults)
            res = []
            for c in [0.03, 0.1, 0.3, 1.0, 3.0]:
                res += evaluate(pool, "router", 0.05, c, ["ac", "ac_fs", "ac_defer", "etc", "ltt", "ltt_fs", "xu"],
                                55_000, tag="P1")
                print("cost", c, f"{time.time()-t0:.0f}s", flush=True)
            json.dump(res, open(f"{OUT}/cost.json", "w"))
        if "grid" in which:   # E4: grid sensitivity
            res = []
            g = gamma_star(0.05, 0.3)
            for K in [50, 200, 800]:
                res += pool.map(one, [("router", 0.05, 100_000, S_EVAL, mth, 0.3, K, 40_000, {"gamma": f * g},
                                       {"gmult": f}) for mth in ["ac", "ac_fs"] for f in [1 / 8, 1 / 4, 1]])
                print("grid", K, f"{time.time()-t0:.0f}s", flush=True)
            json.dump(res, open(f"{OUT}/grid.json", "w"))
        if "lb" in which:     # E5: lower-bound instance pair (P1 defaults)
            res = []
            for pn in ["lb+", "lb-"]:
                res += evaluate(pool, pn, 0.10, 0.3, ["ac", "full", "etc"], 50_000, tag="P1")
            json.dump(res, open(f"{OUT}/lb.json", "w"))
            trajs = {}
            for pn in ["lb+", "lb-"]:
                p = pop(pn, 0.10); Phi, ts = P.truth(p, 0.10)
                r = E.run(p, 0.10, 100_000, S_EVAL, "ac", c=0.3, K=K_DEF, delta=DELTA, seed=60_000,
                          params=defaults("ac", 0.10, 0.3), Phi=Phi, tau_star=ts, record=True)
                ts_ = [t for t, _ in r["traj"]]; taus = np.array([x for _, x in r["traj"]])
                trajs[pn] = dict(t=ts_, q10=np.quantile(taus, .1, 1).tolist(), q50=np.median(taus, 1).tolist(),
                                 q90=np.quantile(taus, .9, 1).tolist(), tau_star=ts)
            json.dump(trajs, open(f"{OUT}/lb_traj.json", "w"))
        if "horizon" in which:  # E7: horizon misspecification, P1 (batch methods designed for T0)
            res = []
            for (pn, eps), c in [(("router", 0.05), 0.3), (("router", 0.03), 0.3), (("router", 0.05), 1.0),
                                 (("workflow", 0.05), 0.3)]:
                for T in [10_000, 30_000, 100_000, 300_000, 1_000_000]:
                    res += evaluate(pool, pn, eps, c, ["ac", "ac_fs", "ac_warm", "etc", "ltt", "ltt_fs"],
                                    80_000 + T % 991, T=T, tag="P1")
                    print("horizon", pn, eps, c, T, f"{time.time()-t0:.0f}s", flush=True)
            json.dump(res, open(f"{OUT}/horizon.json", "w"))
        if "delta" in which:  # E3: safety stress at looser delta / smaller T; anytime vs naive
            jobs = []
            for d in [0.05, 0.20]:
                for pn, eps in SIM + [("banking77:bge", 0.03)]:
                    for T in [10_000, 100_000]:
                        g = gamma_star(eps, 0.3)
                        for mth, f in [("ac", 1.0), ("ac", 1 / 8), ("ac_fs", 1 / 8), ("naive_rb", 1.0),
                                       ("naive_rb", 1 / 8)]:
                            jobs.append((pn, eps, T, 1000, mth, 0.3, K_DEF, 70_000 + T % 991,
                                         {"gamma": f * g}, {"delta": d, "gmult": f}))
            res = pool.map(one, jobs, chunksize=1)   # same jobs and seeds as the serial loop
            print("delta", f"{time.time()-t0:.0f}s", flush=True)
            json.dump(res, open(f"{OUT}/delta.json", "w"))
        if "noise" in which:  # E9: noisy human labels on deferred items
            jobs = []
            for pn, eps in [("router", 0.05), ("banking77:bge", 0.03), ("civil:tfidf", 0.03)]:
                for mode, eta in NOISE_CELLS:
                    for mth, f in [("ac", 1.0), ("ac", 1 / 8)]:
                        jobs.append((pn, eps, 100_000, 1000 if f < 1 else S_EVAL, mth, 0.3, K_DEF, 75_000,
                                     {"gamma": f * gamma_star(eps, 0.3)},
                                     {"noise": eta, "noise_mode": mode, "gmult": f}))
            res = pool.map(one, jobs, chunksize=1)
            print("noise", f"{time.time()-t0:.0f}s", flush=True)
            json.dump(res, open(f"{OUT}/noise.json", "w"))
        # ---------------- later additions (new result files; nothing above is re-run) ----------------
        if "naive" in which:  # R2: genuinely naive baselines (pointwise / fixed-sequence, no time correction)
            jobs = []
            for d in [0.05, 0.20]:                   # same cells and seeds as the delta stress test
                for pn, eps in SIM + [("banking77:bge", 0.03)]:
                    for T in [10_000, 100_000]:
                        g = gamma_star(eps, 0.3)
                        for mth, f in [("naive_pt", 1.0), ("naive_pt", 1 / 8), ("naive_fs", 1.0), ("naive_fs", 1 / 8)]:
                            jobs.append((pn, eps, T, 1000, mth, 0.3, K_DEF, 70_000 + T % 991,
                                         {"gamma": f * g}, {"delta": d, "gmult": f}))
            res = pool.map(one, jobs, chunksize=1)
            json.dump(res, open(f"{OUT}/delta_naive.json", "w"))
            print("naive/delta", f"{time.time()-t0:.0f}s", flush=True)
            res = []
            for (dn, m), eps, c in itertools.product(REAL, [0.02, 0.03], [0.3, 1.0]):
                if (eps, c) == (0.02, 1.0): continue
                pn = f"{dn}:{m}"
                sb = int(eps * 1000) + int(c * 10) + 7   # same seeds as the real P1 cells
                res += evaluate(pool, pn, eps, c, ["naive_pt", "naive_fs"], 90_000 + sb, tag="P1")
            json.dump(res, open(f"{OUT}/real_naive.json", "w"))
            print("naive/real", f"{time.time()-t0:.0f}s", flush=True)
        if "dbl" in which:    # R3: doubling-trick and capped batch calibrators (fair unknown-horizon batch designs)
            NEWB = ["ltt_dbl", "ltt_fs_dbl", "ltt_cap", "ltt_fs_cap"]
            res = []
            for (pn, eps), c in [(("router", 0.05), 0.3), (("router", 0.03), 0.3), (("router", 0.05), 1.0),
                                 (("workflow", 0.05), 0.3)]:
                for T in [10_000, 30_000, 100_000, 300_000, 1_000_000]:
                    res += evaluate(pool, pn, eps, c, NEWB, 80_000 + T % 991, T=T, tag="P1")
                    print("dbl/horizon", pn, eps, c, T, f"{time.time()-t0:.0f}s", flush=True)
            json.dump(res, open(f"{OUT}/horizon_dbl.json", "w"))
            res = []
            for (dn, m) in REAL:
                pn = f"{dn}:{m}"; eps, c = 0.03, 0.3
                sb = int(eps * 1000) + int(c * 10) + 7
                res += evaluate(pool, pn, eps, c, NEWB, 90_000 + sb, tag="P1")
            json.dump(res, open(f"{OUT}/real_dbl.json", "w"))
            print("dbl/real", f"{time.time()-t0:.0f}s", flush=True)
        if "tuned" in which:  # S7: P2/P3 re-tuned on the extended multiplier grid (overrides main/real P2,P3 rows)
            _TUNE_CACHE.clear()                       # recompute the transfer tuning on the new grid
            if os.path.exists(_TC_FILE): os.remove(_TC_FILE)
            res = []
            for (pn, eps), c in itertools.product(SIM, [0.1, 0.3, 1.0]):
                sb = int(eps * 1000) + int(c * 10)
                tr = tune(pool, "linear", eps, c, TUNABLE, sb)
                res += evaluate(pool, pn, eps, c, TUNABLE, 20_000 + sb, mults=tr, tag="P2")
                orc = tune(pool, pn, eps, c, TUNABLE, sb + 500)
                res += evaluate(pool, pn, eps, c, TUNABLE, 20_000 + sb, mults=orc, tag="P3")
                print("tuned/main", pn, eps, c, f"{time.time()-t0:.0f}s", flush=True)
                json.dump(res, open(f"{OUT}/main_tuned.json", "w"))
            res = []
            for (dn, m) in REAL:
                pn = f"{dn}:{m}"; eps, c = 0.03, 0.3
                sb = int(eps * 1000) + int(c * 10) + 7
                tr = tune(pool, "linear", eps, c, TUNABLE, sb)
                res += evaluate(pool, pn, eps, c, TUNABLE, 90_000 + sb, mults=tr, tag="P2")
                print("tuned/real", pn, f"{time.time()-t0:.0f}s", flush=True)
                json.dump(res, open(f"{OUT}/real_tuned.json", "w"))
        if "noise2" in which:  # E10: noise-aware certificates, AC-FS and batch methods under noisy labels
            jobs = []
            for pn, eps in [("router", 0.05), ("banking77:bge", 0.03), ("civil:tfidf", 0.03)]:
                for mode, eta in NOISE_CELLS:
                    for mth in NOISE_METHODS:
                        for f in [1.0, 1 / 8]:
                            jobs.append((pn, eps, 100_000, S_EVAL, mth, 0.3, K_DEF, 75_000, defaults2(mth, eps, 0.3, f),
                                         {"noise": eta, "noise_mode": mode, "gmult": f}))
                    for mth in ["ltt", "ltt_fs", "etc"]:     # bought labels of deferral quality (noisy)
                        jobs.append((pn, eps, 100_000, S_EVAL, mth, 0.3, K_DEF, 75_000, defaults(mth, eps, 0.3),
                                     {"noise": eta, "noise_mode": mode, "gmult": 1.0, "noise_cal": True}))
                for mth in ["ltt", "ltt_fs"]:                 # bought labels of audit quality (clean)
                    jobs.append((pn, eps, 100_000, S_EVAL, mth, 0.3, K_DEF, 75_000, defaults(mth, eps, 0.3),
                                 {"noise": 0.0, "noise_mode": "sym", "gmult": 1.0, "noise_cal": False}))
            res = pool.map(one2, jobs, chunksize=1)
            print("noise2", f"{time.time()-t0:.0f}s", flush=True)
            json.dump(res, open(f"{OUT}/noise2.json", "w"))
        if "noise_civil" in which:  # E11: empirical per-item annotator noise on CivilComments
            jobs = []
            eps, pn = 0.03, "civil:tfidf"
            eta_bar = float(np.mean(P.civil_eta()))          # pool-mean flip rate, the only scalar a deployer could know
            for mth in ["ac", "ac_fs", "ac_trusted", "ac_trusted_fs", "ac_debias", "ac_debias_fs"]:
                for f in [1.0, 1 / 8]:
                    jobs.append((pn, eps, 100_000, 500, mth, 0.3, K_DEF, 76_000, defaults2(mth, eps, 0.3, f),
                                 {"noise": eta_bar, "noise_mode": "sym", "noise_item": "civil", "gmult": f}))
            for mth, ncal in [("ltt", False), ("ltt_fs", False), ("ltt", True), ("ltt_fs", True), ("etc", True)]:
                jobs.append((pn, eps, 100_000, 500, mth, 0.3, K_DEF, 76_000, defaults(mth, eps, 0.3),
                             {"noise": eta_bar, "noise_mode": "sym", "noise_item": "civil", "gmult": 1.0, "noise_cal": ncal}))
            res = pool.map(one2, jobs, chunksize=1)
            print("noise_civil", f"{time.time()-t0:.0f}s", flush=True)
            json.dump(res, open(f"{OUT}/noise_civil.json", "w"))
        if "drift" in which:  # E12: controlled drift (risk jump at nu) and the chronological CivilComments stream
            jobs = []
            for pn, eps in [("router", 0.05), ("civil:tfidf", 0.03)]:
                for dlt in [0.0, 0.03, 0.10]:
                    spec = {"kind": "ctrl", "pop": pn, "delta": dlt, "rho": 0.5, "nu": NU_CTRL}
                    for mth in DRIFT_ONLINE:
                        for f in (DRIFT_GMULTS if mth.endswith("_mon") else [1.0]):   # unmonitored: gamma* only
                            jobs.append((pn, eps, T_DRIFT, S_EVAL, mth, 0.3, K_DEF, 77_000, defaults2(mth, eps, 0.3, f),
                                         {"phases": spec, "gmult": f}))
                    for mth in DRIFT_BATCH:
                        jobs.append((pn, eps, T_DRIFT, S_EVAL, mth, 0.3, K_DEF, 77_000, defaults2(mth, eps, 0.3),
                                     {"phases": spec, "gmult": 1.0}))
            for noisy in [False, True]:
                spec = {"kind": "chrono", "n_windows": N_WIN, "T": T_DRIFT, "noise": noisy}
                onl = DRIFT_ONLINE + (["ac_trusted", "ac_trusted_mon"] if noisy else [])
                for mth in onl:
                    for f in (DRIFT_GMULTS if mth.endswith("_mon") else [1.0]):
                        jobs.append(("civil:chrono", 0.03, T_DRIFT, S_EVAL, mth, 0.3, K_DEF, 78_000, defaults2(mth, 0.03, 0.3, f),
                                     {"phases": spec, "gmult": f, "noise_cal": noisy}))
                for mth in DRIFT_BATCH:
                    jobs.append(("civil:chrono", 0.03, T_DRIFT, S_EVAL, mth, 0.3, K_DEF, 78_000, defaults2(mth, 0.03, 0.3),
                                 {"phases": spec, "gmult": 1.0, "noise_cal": noisy}))
            # noisy chronological stream: batch calibrators with audit-quality (clean) bought labels as well
            spec = {"kind": "chrono", "n_windows": N_WIN, "T": T_DRIFT, "noise": True}
            for mth in ["ltt", "ltt_fs", "ltt_dblf", "ltt_fs_dblf"]:
                jobs.append(("civil:chrono", 0.03, T_DRIFT, S_EVAL, mth, 0.3, K_DEF, 78_000, defaults2(mth, 0.03, 0.3),
                             {"phases": spec, "gmult": 1.0, "noise_cal": False}))
            res = pool.map(one2, jobs, chunksize=1)
            print("drift", f"{time.time()-t0:.0f}s", flush=True)
            json.dump(res, open(f"{OUT}/drift.json", "w"))
    print("done", f"{time.time()-t0:.0f}s")


if __name__ == "__main__":
    main(sys.argv[1:] or ["main", "real", "rates", "cost", "grid", "lb", "horizon", "delta", "noise", "naive", "dbl", "tuned", "noise2", "noise_civil", "drift"])
