"""E2 development forecast, run before the e2-freeze tag.

The LinearRisk pilot cannot measure kappa_hat: for r(u) = 4au the pool margin is kappa = eps - 2a*rho <= eps,
below the 0.05 clip. This script builds synthetic pools with the truth (eps, tau*, kappa) of each group of
evaluation cells (contract section 2; cells 7-8 have tau* = 1 and are not modelled), with uniform scores and
two shapes of risk curve, and runs the unchanged run_e2.run_cell on them at c = 0.3 and 1.0.
No evaluation pool is loaded. Nothing here feeds the primary criterion; the output is a forecast that is
committed before the official run.

    JEV_PROCS=6 python experiments/e2_dev_forecast.py --out results/e2-batchrule-20261210/pilot
"""
import argparse
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import populations as P          # noqa: E402
import run_e2 as R2              # noqa: E402
import run_experiments as RX     # noqa: E402

N_POOL = 400_000
POOL_SEED = 20261210
# (eps, tau*, kappa, evaluation cells with this truth), from the table of contract section 2.
GEOM = [(0.03, 0.844, 0.144, (1, 2)), (0.03, 0.926, 0.199, (3, 4)), (0.03, 0.973, 0.239, (5, 6)),
        (0.03, 0.927, 0.146, (9, 10)), (0.05, 0.883, 0.268, (11, 12)), (0.03, 0.815, 0.104, (13, 14)),
        (0.05, 0.801, 0.141, (15, 16))]
SHAPES = ("step", "ramp")
COSTS = (0.3, 1.0)
FIRST = 201


def risk(shape, eps, ts, kap, v):
    """Risk curve with Phi(tau*) = 0 and mean of r - eps over [tau* - rho, tau*] equal to kappa."""
    rho = R2.RHO
    if shape == "step":                       # r = 0 below t1, eps + kappa above
        t1 = kap * ts / (kap + eps)
        assert ts - t1 >= rho
        return np.where(v >= t1, eps + kap, 0.0)
    # ramp: r = s (v - v0)+ ; s d^2 / 2 = eps tau*, s (d - rho/2) = kappa + eps, d = tau* - v0
    a, b, c = kap + eps, -2 * eps * ts, rho * eps * ts
    d = (-b + np.sqrt(b * b - 4 * a * c)) / (2 * a)
    assert rho <= d <= ts
    s = 2 * eps * ts / d ** 2
    return np.clip(s * (v - (ts - d)), 0.0, 1.0)


def cells():
    out, j = {}, FIRST
    for g, (eps, ts, kap, ev) in enumerate(GEOM):
        for shape in SHAPES:
            for c in COSTS:
                out[j] = dict(name=f"dev-{shape}-{g}", eps=eps, c=c, geom=g, shape=shape,
                              tau_star_target=ts, kappa_target=kap, eval_cells=list(ev))
                j += 1
    return out


def register(j, spec):
    """Put the synthetic pool where run_experiments.pop finds it, and the cell into run_e2.CELLS."""
    key = (spec["name"], None)
    if key not in RX._POPS:
        eps, ts, kap = GEOM[spec["geom"]][:3]
        v = (np.arange(N_POOL) + 1) / N_POOL
        r = risk(spec["shape"], eps, ts, kap, v)
        rng = np.random.default_rng([POOL_SEED, spec["geom"], SHAPES.index(spec["shape"])])
        RX._POPS[key] = dict(name=spec["name"], v=v, L=(rng.random(N_POOL) < r).astype(float), r=r)
    R2.CELLS[j] = (spec["name"], spec["eps"], spec["c"])


def work(args):
    j, spec, streams = args
    register(j, spec)
    t0 = time.time()
    rec = R2.run_cell(j, streams)
    return j, rec, time.time() - t0


def describe(j, spec, rec, m_star):
    st = {k: R2.method_stats(rec["methods"][k]) for k in rec["methods"]}
    out = dict(spec, tau_star=rec["tau_star"], kappa_pool=rec["kappa_pool"], n_star=rec["n_star"],
               n_cap=rec["n_cap"], seconds=None)
    out["gaps"] = {fam: {f"m{m}": R2.cell_gap(st, fam, f"{R2.FAMILY[fam]['main']}@m{m}") for m in R2.M_GRID}
                   for fam in R2.FAMILY}
    for fam in R2.FAMILY:
        out["gaps"][fam]["oracle"] = R2.cell_gap(st, fam, R2.FAMILY[fam]["oracle"])
    kap = np.asarray(rec["methods"][f"ltt_fs_nh@m{m_star}"]["kappa"], dtype=float)
    kt = rec["kappa_pool"]
    out["kappa_hat"] = dict(median=float(np.median(kap)), iqr=np.quantile(kap, [.25, .75]).tolist(),
                            ratio_median=float(np.median(kap / kt)),
                            share_over_1_25=float(np.mean(kap > 1.25 * kt)),
                            share_under_0_8=float(np.mean(kap < 0.8 * kt)),
                            share_at_lower_clip=float(np.mean(kap <= R2.KAP_LO)),
                            share_at_upper_clip=float(np.mean(kap >= R2.KAP_HI)))
    out["stats"] = st
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--streams", type=int, default=R2.S_DEF)
    ap.add_argument("--m-star", type=int, default=None, help="default: m_star of <out>/pilot_summary.json")
    a = ap.parse_args()
    m_star = a.m_star or R2.read_json(os.path.join(a.out, "pilot_summary.json"))["m_star"]
    spec = cells()
    procs = min(int(os.environ.get("JEV_PROCS", 6)), len(spec))
    t0 = time.time()
    res = {}
    with Pool(procs) as pool:
        for j, rec, sec in pool.imap_unordered(work, [(j, s, a.streams) for j, s in spec.items()]):
            res[j] = describe(j, spec[j], rec, m_star)
            res[j]["seconds"] = round(sec, 1)
            print(f"cell {j} ({spec[j]['name']}, c = {spec[j]['c']}): {sec:.1f} s", flush=True)
    summary = {}
    for shape in SHAPES:
        js = [j for j in res if res[j]["shape"] == shape]
        summary[shape] = {fam: {key: dict(wins=int(sum(res[j]["gaps"][fam][key]["win"] for j in js)), of=len(js))
                                for key in [f"m{m}" for m in R2.M_GRID] + ["oracle"]}
                          for fam in R2.FAMILY}
    out = dict(note="Development forecast on synthetic pools; not evaluation data.",
               m_star=m_star, streams=a.streams, n_pool=N_POOL, pool_seed=POOL_SEED, config=R2.config(a.streams),
               summary=summary, cells={str(j): res[j] for j in sorted(res)})
    R2.write_json(os.path.join(a.out, "forecast.json"), out, indent=1)
    print(json.dumps(summary))
    print(f"{len(res)} cells, {procs} workers, {time.time() - t0:.1f} s wall", flush=True)


if __name__ == "__main__":
    main()
