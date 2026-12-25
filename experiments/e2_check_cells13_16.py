"""Independent check of the total-failure rate of fixed-sequence LTT on cells 13-16.
EXPLORATORY, after the official run; the match rule below was written before this check ran.

engine.ltt_fs_threshold returns index 0 exactly when the first test (at k0) fails to reject. Its
probability is computed here from the pool alone, without run_e2.draw, run_e2.certify or engine:
    binary loss   : count below tau_k0 ~ Bin(n, F), errors ~ Bin(count, R); exact binomial test, summed exactly;
    bounded loss  : Monte Carlo with its own generator; Hoeffding test written from its formula,
                    reject iff mean < eps and exp(-2 count (eps - mean)^2) <= delta.
It is compared with the share of streams at index 0 in explore/cells13_16.json (the cost-curve run).
Match: every difference within 3 standard errors, the standard error of the observed share taken at the
smoothed share (x + 1) / (S + 2) so that a share of 0 or 1 does not give a zero error, plus the Monte
Carlo error where there is one.

    python3 experiments/e2_check_cells13_16.py     # from paper/; writes explore/cells13_16_check.json
"""
import json
import os
import sys

import numpy as np
from scipy.stats import binom

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run_e2 as R2   # only for the cell definitions and the pool; no drawing or testing code is used

OUT = os.path.join(HERE, "..", "results", "e2-batchrule-20261210", "explore")
MC = 4000


def below(cs):
    ph = cs["ph"]
    tau0 = R2.K0 / R2.K
    m = ph["v"] <= tau0 + 1e-12
    return m, float(m.mean()), np.asarray(ph["L"], float)[m]


def p_fail_binary(n, F, R, eps, delta):
    c = np.arange(n + 1)
    q = binom.ppf(delta, np.maximum(c, 1), eps)                  # smallest e with cdf(e) >= delta
    q = np.where(binom.cdf(q, np.maximum(c, 1), eps) <= delta, q, q - 1)
    p_rej = np.where((c > 0) & (q >= 0), binom.cdf(q, c, R), 0.0)
    return float(1.0 - np.sum(binom.pmf(c, n, F) * p_rej))


def p_fail_bounded(n, F, losses, eps, delta, rng):
    cnt = rng.binomial(n, F, size=MC)
    rej = np.zeros(MC, bool)
    for i, c in enumerate(cnt):
        if c == 0:
            continue
        mean = losses[rng.integers(0, len(losses), size=c)].mean()
        rej[i] = mean < eps and np.exp(-2 * c * (eps - mean) ** 2) <= delta
    p = 1.0 - rej.mean()
    return float(p), float(np.sqrt(max(p * (1 - p), 1e-12) / MC))


def main():
    with open(os.path.join(OUT, "cells13_16.json"), encoding="utf-8") as f:
        curve = json.load(f)["cost_curve"]
    rng = np.random.default_rng(20261211)
    out, ok_all = {}, True
    for j in (13, 14, 15, 16):
        cs = R2.cell_setup(j)
        ph, eps = cs["ph"], cs["eps"]
        _, F, losses = below(cs)
        rows = []
        for r in curve[str(j)]["fs"]["rows"]:
            n, obs = r["n"], r["share_k0"]
            S = R2.S_DEF
            sm = (obs * S + 1) / (S + 2)
            se = np.sqrt(sm * (1 - sm) / S)
            if cs["binary"]:
                pred, se_mc = p_fail_binary(n, F, float(losses.mean()), eps, R2.DELTA), 0.0
            else:
                pred, se_mc = p_fail_bounded(n, F, losses, eps, R2.DELTA, rng)
            z = abs(pred - obs) / np.hypot(se, se_mc)
            rows.append(dict(n=n, observed=obs, predicted=pred, se_observed=float(se), se_mc=se_mc, z=float(z), ok=bool(z <= 3)))
            ok_all &= z <= 3
        out[str(j)] = dict(binary=cs["binary"], F_k0=F, R_k0=float(losses.mean()),
                           F_k0_engine=float(ph["coverage"][R2.K0]), R_k0_engine=float(ph["R"][R2.K0]), rows=rows)
        print(j, "binary" if cs["binary"] else "bounded", f"F {F:.4f} R {losses.mean():.4f}",
              [(r["n"], round(r["observed"], 3), round(r["predicted"], 3), round(r["z"], 1)) for r in rows])
    res = dict(note="EXPLORATORY. Independent computation of P(fixed-sequence certifies index 0).",
               mc_replicates=MC, match=bool(ok_all), cells=out)
    with open(os.path.join(OUT, "cells13_16_check.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(res, f, indent=1)
        f.write("\n")
    print("match:", ok_all)


if __name__ == "__main__":
    main()
