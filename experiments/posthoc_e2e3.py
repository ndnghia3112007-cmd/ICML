"""Exploratory analyses of the stored E2 and E3 records, done after both official runs. No simulation.

    python3 experiments/posthoc_e2e3.py           # from paper/: results/posthoc-20261222/summary.json and tables/post_*.tex
    python3 experiments/posthoc_e2e3.py check     # recomputes and compares with the stored files

(a) E2: paired 95% intervals of the cost of the rule minus the cheapest control, next to the tolerance. Interval 1 is
    the one of the contract (control fixed at the one with the lowest mean cost). Interval 2 chooses the cheapest
    control again in every resample.
(b) E3: the 12 methods that do not know T compared with each other only. W is the largest ratio, over the five
    horizons, of a mean cost to the smallest mean cost among these 12. The batches that know T are reported apart,
    relative to the same minimum. Batch methods share streams, and so do the two AC+ methods, so each group is
    resampled with one index (as in e3_report.py explore).
(c) The capped FS batch on TicketRouter at eps = 3%: its threshold depends on neither T nor c, so every stored run
    with its own seed repeats the same experiment.

The criteria, verdicts and tables fixed in the contracts of E2 and E3 are not touched.
render_macros.py copies the macros into results/macros_studies.tex.
"""
import hashlib
import json
import os
import sys

import numpy as np
from scipy.stats import binom, chi2

import e2_report as R
import e3_report as R3P
import run_e2 as R2
import run_e3 as R3

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
OUT = os.path.join(RES, "posthoc-20261222")
E2_DIR = os.path.join(RES, "e2-batchrule-20261210")
E3_DIR = os.path.join(RES, "e3-horizon-20261212")
REPS, SEED = 10_000, 20261222
FREE = [m for m in R3.METHODS if not m.endswith("_known")]
KNOWN = [m for m in R3.METHODS if m.endswith("_known")]


def f2(x):
    return f"{x:.2f}"


def ci(x):
    return np.percentile(x, [2.5, 97.5]).tolist()


def place(lo, hi, tol=R2.TOL):
    return "above" if lo > tol else "below" if hi < tol else "contains"


def e2_gaps():
    """Part (a): 16 cells, two families."""
    sm = R2.read_json(os.path.join(E2_DIR, "summary.json"))
    raw = R2.load_raw(E2_DIR, R2.EVAL)
    out = {}
    for fam, d in R2.FAMILY.items():
        main = f"{d['main']}@m{sm['m_star']}"
        for j in R2.EVAL:
            st = sm["table"][str(j)]
            ctrl = [m for m in d["controls"] if st[m]["usable"]]
            best = min(ctrl, key=lambda m: st[m]["cost"])
            stored = sm["paired"][str(j)][f"{main} - {best}"]
            cost = {m: R2.pct(raw[j]["methods"][m]["cost"]) for m in [main] + ctrl}
            rng = np.random.default_rng([SEED, 13, 1, j])                        # same resamples for both families
            ix = rng.integers(0, R2.S_DEF, (REPS, R2.S_DEF))
            mean = {m: x[ix].mean(1) for m, x in cost.items()}
            gap = mean[main] - np.min([mean[m] for m in ctrl], axis=0)
            g = float(cost[main].mean() - cost[best].mean())
            if abs(g - stored["mean"]) > 1e-9 or abs(g - sm["gaps"][fam][str(j)]["gap"]) > 1e-9:
                raise SystemExit(f"gap of cell {j} ({fam}) differs from summary.json")
            out[f"{fam}|{j}"] = dict(control=best, gap=g, ci95=stored["ci95"], place=place(*stored["ci95"]),
                                     ci95_reselected=ci(gap), place_reselected=place(*ci(gap)),
                                     share_same_control=float(np.all([mean[best] <= mean[m] for m in ctrl], axis=0).mean()))
    return sm, out


def e3_free():
    """Part (b)."""
    sm = R2.read_json(os.path.join(E3_DIR, "summary.json"))
    data, _ = R3.load_raw(E3_DIR, R3.EVAL)
    S, TS = R3.S_DEF, R3.T_GRID
    cells = {}
    for j in R3.EVAL:
        cost = {m: np.array([np.asarray(data[j][m][T]["cost"], float) / T for T in TS]) for m in R3.METHODS}   # (5, S)
        if not all(sm["W"][str(j)][m]["usable"] for m in R3.METHODS):
            raise SystemExit(f"cell {j}: a method is unusable")
        rng = np.random.default_rng([SEED, 13, 2, j])
        idx = {"batch": rng.integers(0, S, (REPS, S)), "online": rng.integers(0, S, (REPS, S))}
        boot = {m: np.array([x[idx["online" if m in R3.ONLINE else "batch"]].mean(1) for x in cost[m]]) for m in R3.METHODS}
        mean = {m: cost[m].mean(1) for m in R3.METHODS}                                                     # (5,)
        B, Bb = np.min([mean[m] for m in FREE], axis=0), np.min([boot[m] for m in FREE], axis=0)
        W = {}
        for m in FREE:
            r, rb = mean[m] / B, (boot[m] / Bb).max(0)
            W[m] = dict(W=float(r.max()), at_T=int(TS[int(r.argmax())]), ci95=ci(rb), W_all14=sm["W"][str(j)][m]["W"],
                        share_at_most_tol=float((rb <= R3.TOL).mean()))
        kn, knb = np.min([mean[m] for m in KNOWN], axis=0) / B, np.min([boot[m] for m in KNOWN], axis=0) / Bb
        cells[str(j)] = dict(
            cheapest={str(T): min(FREE, key=lambda m: mean[m][i]) for i, T in enumerate(TS)}, W=W,
            known={str(T): dict(ratio=float(kn[i]), ci95=ci(knb[i]), method=min(KNOWN, key=lambda m: mean[m][i]))
                   for i, T in enumerate(TS)})
    return sm, cells


def capped_runs():
    """Part (c): every stored run of the capped FS batch on TicketRouter at eps = 3%, in the units of c = .3, T = 10^5."""
    n, runs = 5000, []

    def add(label, short, T, zero):
        x = 100 * (.3 * n / 1e5 + np.asarray(short, float) / T)
        runs.append(dict(run=label, streams=len(x), cost=float(x.mean()), half=float(1.96 * x.std(ddof=1) / np.sqrt(len(x))),
                         nothing=int(np.sum(zero)), values=x))

    for name in ("adaptive", "horizon_dbl"):
        for r in R2.read_json(os.path.join(RES, f"{name}.json")):
            if (r["pop"], r["eps"], r["method"]) == ("router", .03, "ltt_fs_cap"):
                if r["params"]["n_cal"] != n:
                    raise SystemExit(f"{name}: another batch size")
                add(f"{name}, c={r['c']:g}, T={r['T']}", r["short"], r["T"], np.asarray(r["auto"]) == 0)
    for j in (13, 14):
        d = R2.read_json(os.path.join(E2_DIR, "raw", f"cell-{j}.json"))["methods"]["ltt_fs_cap"]
        add(f"E2 cell {j}", d["short"], R2.T, np.asarray(d["k"]) == 0)
    d = R2.read_json(os.path.join(E3_DIR, "raw", "cell-2-batch.json"))["methods"]["ltt_fs_cap"]
    add("E3 cell 2", d["short"]["100000"], 100_000, np.asarray(d["k"]) == 0)

    x = np.concatenate([r.pop("values") for r in runs])
    S = runs[0]["streams"]
    if any(r["streams"] != S for r in runs):
        raise SystemExit("runs of different size")
    z = np.array([r["nothing"] for r in runs])
    p = z.sum() / (S * len(runs))
    stat = float(((z - S * p) ** 2).sum() / (S * p * (1 - p)))
    ph = R3.cell_setup(2)["ph"]
    # first test: the number of labels at or below tau_{k0} is Binomial(n, F); FS rejects if binom.cdf(errors) <= delta
    F, Rk = float(ph["coverage"][R3.K0]), float(ph["R"][R3.K0])
    m = np.arange(n + 1)
    crit = binom.ppf(R3.DELTA, m, .03)                                  # smallest e with cdf(e) >= delta
    e = np.where(binom.cdf(crit, m, .03) <= R3.DELTA, crit, crit - 1)   # largest e that rejects
    miss = float((binom.pmf(m, n, F) * np.where((m > 0) & (e >= 0), binom.sf(e, m, Rk), 1.)).sum())
    means = np.array([r["cost"] for r in runs])
    return dict(n=n, runs=runs, streams=len(x), mean=float(x.mean()), half=float(1.96 * x.std(ddof=1) / np.sqrt(len(x))),
                half_one_run=float(1.96 * x.std(ddof=1) / np.sqrt(S)), sd_between_runs=float(means.std(ddof=1)),
                se_one_run=float(x.std(ddof=1) / np.sqrt(S)), low=float(means.min()), high=float(means.max()),
                nothing_share=float(p), chi2=stat, df=len(runs) - 1, p_value=float(chi2.sf(stat, len(runs) - 1)),
                first_test=dict(coverage=F, risk=Rk, miss_probability=miss))


LABEL = R3P.LABEL
CTRL = {"cap": "cap", "nstar": "$n^\\star$", "fixed": "$0.2$"}


def control_label(m):
    return CTRL["fixed" if m.endswith("_fixed") else "cap" if m.endswith("_cap") else "nstar"]


def e2_rows(sm, g):
    L = []
    for j in R2.EVAL:
        c, row = sm["cells"][str(j)], []
        for fam in ("fs", "union"):
            x = g[f"{fam}|{j}"]
            lo, hi = x["ci95"]
            s = f"${x['gap']:+.2f}$"
            row += [control_label(x["control"]), f"\\textbf{{{s}}}" if x["gap"] > R2.TOL else s,
                    f"$[{lo:.2f},{hi:.2f}]{'^{*}' if x['place'] == 'contains' else ''}$"]
        L.append(f"{j} & {R.LABEL[c['pool']]} & {100 * c['eps']:g}\\% & {c['c']:g} & " + " & ".join(row) + "\\\\")
    return "\n".join(L) + "\n"


def e3_rows(cells):
    L = []
    for k, fam in enumerate(("fs", "union")):
        L.append(("\\midrule\n" if k else "") + f"\\multicolumn{{5}}{{l}}{{\\emph{{{'FS' if fam == 'fs' else 'Union'}}}}}\\\\")
        for role in R3P.MAIN_ROLES:
            m = R3P.METHOD[fam][role]
            if m in KNOWN:
                continue
            ent = []
            for x in (cells[j]["W"][m] for j in cells):
                s = f2(x["W"])
                ent.append((f"\\textbf{{{s}}}" if x["W"] <= R3.TOL else s) + f" $[{x['ci95'][0]:.2f},{x['ci95'][1]:.2f}]$")
            L.append(f"{LABEL[role]}{'-FS' if fam == 'fs' and role == 'ac' else ''} & " + " & ".join(ent) + "\\\\")
    return "\n".join(L) + "\n"


def known_rows(cells):
    return "\n".join(f"{R3P.cell_name(dict(zip(('pool', 'eps', 'c'), R3.CELLS[int(j)])))} & " + " & ".join(
        f"{x['ratio']:.2f} $[{x['ci95'][0]:.2f},{x['ci95'][1]:.2f}]$" for x in c["known"].values()) + "\\\\"
        for j, c in cells.items()) + "\n"


def compute():
    sm2, gaps = e2_gaps()
    sm3, cells = e3_free()
    cap = capped_runs()
    count = lambda fam, key, what: sum(gaps[f"{fam}|{j}"][key] == what for j in R2.EVAL)
    moved = [k for k, x in gaps.items() if x["place"] != x["place_reselected"]]
    robust = {m: [j for j in cells if cells[j]["W"][m]["W"] <= R3.TOL] for m in FREE}
    open_ = {m: [j for j in cells if cells[j]["W"][m]["ci95"][0] <= R3.TOL <= cells[j]["W"][m]["ci95"][1]] for m in FREE}
    worst = {m: max(cells[j]["W"][m]["W"] for j in cells) for m in FREE}
    kn = [x for c in cells.values() for x in c["known"].values()]
    macros = dict(
        PhAboveFS=str(count("fs", "place", "above")), PhNearFS=str(count("fs", "place", "contains")),
        PhBelowFS=str(count("fs", "place", "below")), PhAboveU=str(count("union", "place", "above")),
        PhNearU=str(count("union", "place", "contains")), PhBelowU=str(count("union", "place", "below")),
        PhMoved=str(len(moved)),
        PhFreeMethods=str(len(FREE)), PhFreeAcW=R3.ceil1(worst["ac2_fs"]), PhFreeAcWU=R3.ceil1(worst["ac2"]),
        PhFreeRestW=f"{np.floor(10 * min(w for m, w in worst.items() if m not in R3.ONLINE)) / 10:.1f}",
        PhFreeAcRobust=str(len(robust["ac2_fs"])), PhFreeAcRobustU=str(len(robust["ac2"])),
        PhFreeBatchRobust=str(max(len(v) for m, v in robust.items() if m not in R3.ONLINE)),
        PhFreeOpen=str(sum(map(len, open_.values()))), PhFreeEntries=str(len(FREE) * len(cells)),
        PhKnownPairs=str(len(kn)), PhKnownBetter=str(sum(x["ci95"][1] < 1 for x in kn)),
        PhKnownWorse=str(sum(x["ci95"][0] > 1 for x in kn)),
        PhKnownMin=f2(min(x["ratio"] for x in kn)),
        PhCapRuns=str(len(cap["runs"])), PhCapLo=f"{cap['low']:.1f}", PhCapHi=f"{cap['high']:.1f}",
        PhCapMean=f"{cap['mean']:.1f}", PhCapHalf=f"{cap['half']:.1f}", PhCapHalfOne=f"{cap['half_one_run']:.1f}",
        PhCapNoneLo=str(min(r["nothing"] for r in cap["runs"])), PhCapNoneHi=str(max(r["nothing"] for r in cap["runs"])),
        PhCapNone=f"{100 * cap['nothing_share']:.1f}", PhCapExact=f"{100 * cap['first_test']['miss_probability']:.1f}",
        PhCapP=f2(cap["p_value"]))
    for j in cells:
        x = cells[j]["W"]["ac2_fs"]
        if j == "1":
            macros.update(PhFreeAcOneW=f2(x["W"]), PhFreeAcOneLo=f2(x["ci95"][0]), PhFreeAcOneHi=f2(x["ci95"][1]))
    source = {os.path.relpath(p, os.path.join(RES, "..")).replace(os.sep, "/"): R2.sha256_file(p) for p in (
        os.path.join(E2_DIR, "summary.json"), os.path.join(E3_DIR, "summary.json"),
        os.path.join(RES, "adaptive.json"), os.path.join(RES, "horizon_dbl.json"))}
    doc = dict(note="Exploratory, after the official runs of E2 and E3; changes no criterion and no verdict.",
               reps=REPS, seed=SEED, source=source, e2=gaps, e2_moved=moved,
               e3=dict(cells=cells, robust=robust, interval_contains_tol=open_, worst=worst), capped=cap, macros=macros)
    tables = {"post_e2_paired.tex": e2_rows(sm2, gaps), "post_e3_free.tex": e3_rows(cells),
              "post_e3_known.tex": known_rows(cells)}
    return doc, tables


def text(doc):
    return json.dumps(doc, indent=1) + "\n"


def cmd_check(a):
    import validate_results as V
    doc, tables = compute()
    V.same(R2.read_json(os.path.join(OUT, "summary.json")), json.loads(text(doc)), "summary.json")
    for name, rows in tables.items():
        with open(os.path.join(R.TAB, name), encoding="utf-8") as f:
            if f.read() != rows:
                raise SystemExit(f"{name} is out of date")
    print("PASS")


def main():
    if sys.argv[1:] == ["check"]:
        return cmd_check(None)
    doc, tables = compute()
    R.write_text(os.path.join(OUT, "summary.json"), text(doc))
    for name, rows in tables.items():
        R.write_text(os.path.join(R.TAB, name), rows)
        print(f"--- {name}\n{rows}")
    print(json.dumps(doc["capped"], indent=1))
    print("moved:", doc["e2_moved"], "\nrobust:", doc["e3"]["robust"], "\nopen:", doc["e3"]["interval_contains_tol"])
    print({j: c["cheapest"] for j, c in doc["e3"]["cells"].items()})
    print(json.dumps(doc["macros"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
