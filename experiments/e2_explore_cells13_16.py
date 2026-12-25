"""Why is n_H too small on cells 13-16? EXPLORATORY, written after the official E2 run.

Nothing here feeds the primary criterion or the wording of the claim. The macros that e2_report.py takes
from it are listed as exploratory in paper_macros.json.

    python3 experiments/e2_explore_cells13_16.py      # from paper/; writes results/e2-batchrule-20261210/explore/cells13_16.json

1. Cost against a fixed batch size n on cells 13-16, both families, on the certify streams of the
   official run (same generators, run_e2.draw), no pilot. n in {n_H(true kappa), 2 n_H, 4 n_H, 5000, n*, 50000}.
2. Shape of the pool truth on all 16 cells, on the grid tau_k = k/K from k0 (where fixed-sequence starts)
   to k* (tau*):
     margin(k) = -Phi(tau_k) = F_k (eps - R_k)       (what a test at tau_k must detect)
     linear(k) = kappa (tau* - tau_k)                (the first-order model behind n_H; kappa as pool_kappa)
     n_req(k)  = 2 eps ell F_k / margin(k)^2         (labels at which the test at tau_k starts to reject)
   Fixed-sequence reaches k only if it rejects at every k' in [k0, k], so its bottleneck is the
   largest n_req on that stretch. Under the linear model the bottleneck is k itself.
3. Where the official run stopped: share of streams certifying index 0 (nothing accepted).
"""
import json
import os
import sys
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run_e2 as R2

OUT = os.path.join(HERE, "..", "results", "e2-batchrule-20261210")
CURVE_CELLS = [13, 14, 15, 16]


def sizes(cs, fam):
    nh = R2.clip_n(R2.n_h(cs["eps"], cs["c"], cs["kappa_or"], R2.ELL[fam]))
    return sorted({R2.clip_n(x) for x in (nh, 2 * nh, 4 * nh, cs["n_cap"], cs["n_star"], R2.N_MAX)}), nh


def cost_curve(j):
    cs = R2.cell_setup(j)
    ph, c = cs["ph"], cs["c"]
    grid = {fam: sizes(cs, fam) for fam in R2.FAMILY}
    acc = {fam: {n: dict(k=[], cost=[], short=[], unsafe=[]) for n in grid[fam][0]} for fam in R2.FAMILY}
    for s in range(R2.S_DEF):
        vc, Lc, bc = R2.draw(ph, np.random.default_rng([R2.SEED, j, s, 1]), R2.CERT_MAX)
        for fam in R2.FAMILY:
            for n in grid[fam][0]:
                k = int(R2.certify(vc[:n], Lc[:n], bc[:n], cs["eps"], fam, cs["binary"], chunk=1)[0])
                r = R2.batch_cost(k, n, 0, c, ph)
                a = acc[fam][n]
                a["k"].append(k); a["cost"].append(float(r["cost"])); a["short"].append(float(r["short"]))
                a["unsafe"].append(int(r["unsafe"]))
    out = {}
    for fam in R2.FAMILY:
        rows = []
        for n in grid[fam][0]:
            a = acc[fam][n]
            cost = R2.pct(a["cost"])
            rows.append(dict(n=n, ratio_to_nH=round(n / grid[fam][1], 2), cost=float(cost.mean()),
                             ci95_half=float(1.96 * cost.std(ddof=1) / np.sqrt(len(cost))),
                             short=float(R2.pct(a["short"]).mean()), unsafe=int(sum(a["unsafe"])),
                             share_k0=float(np.mean(np.asarray(a["k"]) == 0)), k_median=float(np.median(a["k"]))))
        best = min(rows, key=lambda r: r["cost"])
        out[fam] = dict(n_H_true_kappa=grid[fam][1], rows=rows, best_n=best["n"], best_ratio_to_nH=best["ratio_to_nH"])
    return j, out


def shape(j):
    cs = R2.cell_setup(j)
    ph, eps = cs["ph"], cs["eps"]
    K, k0 = R2.K, R2.K0
    F, Rk, phi = np.asarray(ph["coverage"]), np.asarray(ph["R"]), np.asarray(ph["phi"])
    tau = np.arange(K + 1) / K
    ks = int(round(cs["tau_star"] * K))
    res = dict(tau_star=cs["tau_star"], k_star=ks, kappa_pool=cs["kappa_pool"], k0=k0, F_k0=float(F[k0]),
               R_k0=float(Rk[k0]), phi_identity_maxdiff=float(np.max(np.abs(phi - F * (Rk - eps)))))
    if cs["kappa_pool"] is None:
        res["note"] = "tau* = 1: no unsafe threshold, kappa undefined"
        return res
    kap = cs["kappa_pool"]
    margin = -phi
    linear = kap * (cs["tau_star"] - tau)
    ks_fam = {}
    for fam in R2.FAMILY:
        ell = R2.ELL[fam]
        nh = R2.clip_n(R2.n_h(eps, cs["c"], kap, ell))
        k_lin = int(np.floor((cs["tau_star"] - np.sqrt(2 * eps * ell / nh) / kap) * K))
        with np.errstate(divide="ignore"):
            n_req = np.where(margin > 0, 2 * eps * ell * F / np.maximum(margin, 1e-300) ** 2, np.inf)
        seg = np.arange(k0, max(k_lin, k0) + 1)
        kb = int(seg[np.argmax(n_req[seg])])
        ratio = margin[seg] / linear[seg]
        ks_fam[fam] = dict(n_H=nh, k_lin=k_lin, tau_lin=k_lin / K, bottleneck_k=kb, bottleneck_tau=kb / K,
                           n_req_bottleneck=float(n_req[kb]), n_req_bottleneck_over_nH=float(n_req[kb] / nh),
                           n_req_at_k_lin=float(n_req[k_lin]) if k_lin >= 0 else None,
                           min_margin_over_linear=float(ratio.min()),
                           tau_of_min_ratio=float(seg[np.argmin(ratio)] / K))
    # monotonicity of R on [k0, k*]: largest drop of R after a running maximum
    rr = Rk[k0:ks + 1]
    drop = float(np.max(np.maximum.accumulate(rr) - rr)) if len(rr) else 0.0
    res.update(fam=ks_fam, R_max_drop_k0_to_kstar=drop, R_running_max_k0_to_kstar=float(rr.max()) if len(rr) else None,
               profile=dict(k=list(range(k0, ks + 1)), tau=[float(x) for x in tau[k0:ks + 1]],
                            F=[float(x) for x in F[k0:ks + 1]], R=[float(x) for x in Rk[k0:ks + 1]],
                            margin=[float(x) for x in margin[k0:ks + 1]], linear=[float(x) for x in linear[k0:ks + 1]]))
    return res


def stops(j):
    with open(os.path.join(OUT, "raw", f"cell-{j}.json"), encoding="utf-8") as f:
        rec = json.load(f)["methods"]
    out = {}
    for key in ("ltt_fs_nh@m1000", "ltt_fs_nh_or", "ltt_fs", "ltt_nh@m1000", "ltt_nh_or", "ltt"):
        k = np.asarray(rec[key]["k"])
        out[key] = dict(share_k0=float(np.mean(k == 0)), k_median=float(np.median(k)),
                        n_median=float(np.median(rec[key]["n"])))
    return out


def main():
    with Pool(min(int(os.environ.get("JEV_PROCS", 6)), len(CURVE_CELLS))) as pool:
        curves = dict(pool.map(cost_curve, CURVE_CELLS))
    out = dict(note="EXPLORATORY, written after the official run; not part of the pre-registered analysis. "
                    "See the module docstring of experiments/e2_explore_cells13_16.py for definitions.",
               config=dict(K=R2.K, k0=R2.K0, delta=R2.DELTA, T=R2.T, ell=R2.ELL, streams=R2.S_DEF, seed=R2.SEED),
               cost_curve={str(j): curves[j] for j in CURVE_CELLS},
               shape={str(j): shape(j) for j in R2.EVAL},
               official_stops={str(j): stops(j) for j in R2.EVAL})
    os.makedirs(os.path.join(OUT, "explore"), exist_ok=True)
    R2.write_json(os.path.join(OUT, "explore", "cells13_16.json"), out, indent=1)
    for j in CURVE_CELLS:
        print(j, {fam: (v["n_H_true_kappa"], v["best_n"], v["best_ratio_to_nH"]) for fam, v in curves[j].items()})


if __name__ == "__main__":
    main()
