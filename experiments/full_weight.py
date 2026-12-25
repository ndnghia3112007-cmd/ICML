"""What does counting deferral labels at full weight buy? Paired runs (exploratory).

    python3 experiments/full_weight.py run --out DIR     # JEV_PROCS processes, default 6
    python3 experiments/full_weight.py summary           # summary.json and tables/post_weight*.tex
    python3 experiments/full_weight.py check             # recomputes them from raw/ and compares

Within a cell every run sees the same items, losses and audit uniforms (engine.run2 draws the same numbers whatever it
certifies). Audit rate, bets, block length and testing rule are fixed within a comparison, and only the weight of a
deferral label changes:
    ipw    every label at weight q_t                          (wmode "q")
    avg    average of the IPW and the full-weight process     (wmode "mix", the certificate of AC+)
    full   the full-weight process alone                      (wmode "one")
Two settings, each with the union and the fixed-sequence rule, all P1 defaults:
    plus   AC+'s schedule gamma_H and hedged bets, so "avg" is AC+ itself
    base   AC's schedule gamma* and dyadic bets, so "ipw" is AC itself
Cells: the 16 cells of E2 without the four that E3 uses. Design, expectations and reading rules: README.md of
results/full-weight-20261222, committed before the run (Markdown notes are not part of the archive).
"""
import argparse
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

import e2_report as R
import engine as E
import run_adaptive as RA
import run_e2 as R2
import run_e3 as R3
import run_experiments as RX

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
OUT = os.path.join(RES, "full-weight-20261222")
SEED, STUDY = 20261222, 12
T, S_DEF, DELTA, K, K0 = 100_000, 200, .05, 200, 50
CELLS = {j: c for j, c in R2.CELLS.items() if j in R2.EVAL and j not in R3.E2_CELL.values()}
ARMS = {"ipw": "q", "avg": "mix", "full": "one"}
FAMILIES = ("fs", "union")
SETTINGS = ("plus", "base")
FRACTIONS = (.5, .9)                                             # shares of the safe coverage C*


def params(setting, fam, arm, eps, c):
    if setting == "plus":
        return dict(gamma=RA.gH(eps, c, fam == "fs"), wmode=ARMS[arm], bet="hedge")
    return dict(gamma=RX.gamma_star(eps, c), wmode=ARMS[arm], bet="mix")


def run_job(j, setting, fam, arm, cell=None, S=S_DEF, horizon=T, seed=None):
    """One arm in one cell. Per-stream costs plus the times read off the path of the operated threshold."""
    t = time.time()
    name, eps, c = cell or CELLS[j]
    pop = RX.pop(name, eps)
    Phi, ts = RX.P.truth(pop, eps)
    ph = E._phase_setup(pop, eps, K, Phi, ts)
    prm = params(setting, fam, arm, eps, c)
    r = E.run2(pop, eps, horizon, S, "ac2_fs" if fam == "fs" else "ac2", c=c, K=K, delta=DELTA,
               seed=seed or [SEED, STUDY, j], params=prm, Phi=Phi, tau_star=ts, record=True)
    end = np.array([x for x, _ in r["traj"]], float)                                       # block ends
    k = np.rint(np.array([x for _, x in r["traj"]]) * K).astype(int)                       # (blocks, S), used from `end` on
    cov, star = ph["coverage"], ph["oracle_coverage"]
    reach = lambda ok: np.where(ok.any(0), end[np.argmax(ok, axis=0)], horizon)            # first block end with ok, else T
    first = reach(k > 0)
    start = first * star                                                                   # shortfall before that round
    rec = dict(cost=r["cost"], short=r["short"], labels=r["audits"], unsafe=r["unsafe_any"].astype(int),
               first=first, certified=(k > 0).any(0).astype(int), short_first=start, k=k[-1])
    for f in FRACTIONS:
        rec[f"reach{int(100 * f)}"] = reach(cov[k] >= f * star)
    if (r["short"] - start < -1e-6).any() or cov[0] != 0:
        raise SystemExit("the shortfall before the first certificate exceeds the total")
    grid = [float(reach(k >= g).mean()) for g in range(K + 1)]                             # mean time to operate at >= tau_g
    return dict(cell=j, pool=name, eps=eps, c=c, coverage_star=star, setting=setting, family=fam, arm=arm, params=prm,
                config=dict(seed=[SEED, STUDY], T=horizon, streams=S, delta=DELTA, K=K, k0=K0, block=E.B_FIX),
                streams={a: np.asarray(b).tolist() for a, b in rec.items()}, reach_grid=grid), time.time() - t


def job_name(j, setting, fam, arm):
    return f"cell-{j}-{setting}-{fam}-{arm}"


def work(a):
    job, out = a
    rec, sec = run_job(*job)
    R2.write_json(os.path.join(out, "raw", job_name(*job) + ".json"), rec)
    return job_name(*job), sec


def jobs():
    return [(j, s, f, a) for j in CELLS for s in SETTINGS for f in FAMILIES for a in ARMS]


def cmd_run(a):
    os.makedirs(os.path.join(a.out, "raw"), exist_ok=True)
    start, t = R2.utc_now(), time.time()
    procs, secs = int(os.environ.get("JEV_PROCS", 6)), {}
    with Pool(procs) as pool:
        for name, s in pool.imap_unordered(work, [(x, a.out) for x in jobs()]):
            secs[name] = round(s, 1)
            print(len(secs), name, f"{s:.0f}s", f"{time.time() - t:.0f}s", flush=True)
    R.write_text(os.path.join(a.out, "run.json"), json.dumps(dict(
        start_utc=start, end_utc=R2.utc_now(), procs=procs, wall_seconds=round(time.time() - t, 1), jobs=len(secs),
        job_seconds=dict(sorted(secs.items())), git=R2.git_state(), environment=R2.environment()), indent=1) + "\n")


def pct(x):
    return 100 * np.asarray(x, float) / T


def stored_gate(raw):
    """Arms that equal stored methods (other seeds): AC+, AC+-FS, AC+-FS without full weighting, AC and AC-FS."""
    old = {(r["pop"], r["eps"], r["c"], r["variant"]): pct(r["cost"]) for r in R2.read_json(os.path.join(RES, "adaptive.json"))}
    same = {("plus", "fs", "avg"): "ac2_fs", ("plus", "union", "avg"): "ac2", ("plus", "fs", "ipw"): "ac2_fs_nofw",
            ("base", "fs", "ipw"): "ac_fs", ("base", "union", "ipw"): "ac"}
    rows = []
    for j, cell in CELLS.items():
        for key, variant in same.items():
            x, o = pct(raw[(j, *key)]["streams"]["cost"]), old[(*cell, variant)]
            z = (x.mean() - o.mean()) / np.sqrt(x.var(ddof=1) / len(x) + o.var(ddof=1) / len(o))
            rows.append(dict(cell=j, method=variant, new=float(x.mean()), stored=float(o.mean()), z=float(z)))
    worst = max(abs(r["z"]) for r in rows)
    if len(rows) != 5 * len(CELLS) or not worst <= 4:
        raise SystemExit(f"disagreement with adaptive.json: {len(rows)} comparisons, largest |z| {worst:.2f}")
    return dict(comparisons=len(rows), max_abs_z=worst, over3=sum(abs(r["z"]) > 3 for r in rows), rows=rows)


def contrast(a, b):
    """Arm a minus arm b on the same streams, in points of 100 Reg_T/T, with the parts of the cost that add up to it."""
    from safety_tables import bootstrap_difference
    x, y, c = a["streams"], b["streams"], a["c"]
    parts = dict(cost=lambda s: pct(s["cost"]), start=lambda s: pct(s["short_first"]),
                 later=lambda s: pct(s["short"]) - pct(s["short_first"]), audits=lambda s: c * pct(s["labels"]),
                 first=lambda s: np.asarray(s["first"], float), reach50=lambda s: np.asarray(s["reach50"], float),
                 reach90=lambda s: np.asarray(s["reach90"], float))
    out = {}
    for name, f in parts.items():
        d = bootstrap_difference(f(x), f(y))
        out[name] = dict(mean=d["mean"], ci95=d["ci95"])
    ca, cb = parts["cost"](x), parts["cost"](y)
    out["relative"] = float(ca.mean() / cb.mean() - 1)
    lo, hi = out["cost"]["ci95"]
    out["verdict"] = "cheaper" if hi < 0 else "dearer" if lo > 0 else "unresolved"
    return out


def summarize(raw):
    from safety_tables import cp
    table, con = {}, {}
    for key, rec in raw.items():
        s = rec["streams"]
        cost, u, S = pct(s["cost"]), int(np.sum(s["unsafe"])), len(s["cost"])
        table["|".join(map(str, key))] = dict(
            cost=float(cost.mean()), half=float(1.96 * cost.std(ddof=1) / S ** .5), unsafe=u, unsafe_cp95=cp(u, S),
            audits=float(rec["c"] * pct(s["labels"]).mean()), short=float(pct(s["short"]).mean()),
            start=float(pct(s["short_first"]).mean()), first_mean=float(np.mean(s["first"])),
            first_median=float(np.median(s["first"])), never=int(S - np.sum(s["certified"])),
            reach50_median=float(np.median(s["reach50"])), reach90_median=float(np.median(s["reach90"])),
            rate_at_first=float(min(1., rec["params"]["gamma"] * np.median(s["first"]) ** (-1 / 3))),
            gamma=rec["params"]["gamma"])
    for j in CELLS:
        for s in SETTINGS:
            for f in FAMILIES:
                a = {arm: raw[j, s, f, arm] for arm in ARMS}
                con[f"{j}|{s}|{f}"] = {"avg-ipw": contrast(a["avg"], a["ipw"]), "full-ipw": contrast(a["full"], a["ipw"]),
                                       "full-avg": contrast(a["full"], a["avg"])}
    count = {f"{s}|{f}|{p}": {v: sum(con[f"{j}|{s}|{f}"][p]["verdict"] == v for j in CELLS)
                              for v in ("cheaper", "dearer", "unresolved")}
             for s in SETTINGS for f in FAMILIES for p in ("avg-ipw", "full-ipw", "full-avg")}
    # expectations written in the protocol
    rel = lambda j, s, f: con[f"{j}|{s}|{f}"]["avg-ipw"]["relative"]
    pairs = [(j, j + 1) for j in CELLS if j % 2 and j + 1 in CELLS]                       # same pool, c = .3 and c = 1
    share = {k: (x["avg-ipw"]["start"]["mean"] / x["avg-ipw"]["cost"]["mean"]) for k, x in con.items()}
    expect = {
        "1": dict(holds=sum(con[f"{j}|plus|{f}"]["avg-ipw"]["first"]["ci95"][1] < 0 for j in CELLS for f in FAMILIES),
                  of=2 * len(CELLS)),
        "2": dict(holds=sum(rel(b, "plus", f) < rel(a, "plus", f) for a, b in pairs for f in FAMILIES), of=2 * len(pairs)),
        "3": dict(holds=sum(rel(j, "plus", f) < rel(j, "base", f) for j in CELLS for f in FAMILIES), of=2 * len(CELLS)),
        "4": dict(holds=sum(share[f"{j}|plus|{f}"] > .5 for j in CELLS for f in FAMILIES), of=2 * len(CELLS)),
        "5": dict(holds=sum(con[f"{j}|plus|{f}"]["full-avg"]["start"]["mean"] < 0
                            < con[f"{j}|plus|{f}"]["full-avg"]["later"]["mean"] for j in CELLS for f in FAMILIES),
                  of=2 * len(CELLS))}
    for x in expect.values():
        x["held"] = 2 * x["holds"] > x["of"]
    return dict(table=table, contrasts=con, counts=count, start_share=share, expectations=expect)


def macros(sm):
    con, tab = sm["contrasts"], sm["table"]
    lo_hi = lambda v, d=0: (f"{min(v):.{d}f}", f"{max(v):.{d}f}")
    m = dict(FwCells=str(len(CELLS)), FwRuns=str(2 * len(CELLS)))
    for s, tag in (("plus", "P"), ("base", "B")):
        x = {(j, f): con[f"{j}|{s}|{f}"]["avg-ipw"] for j in CELLS for f in FAMILIES}
        y = {(j, f): con[f"{j}|{s}|{f}"]["full-avg"] for j in CELLS for f in FAMILIES}
        m[f"Fw{tag}Better"] = str(sum(z["verdict"] == "cheaper" for z in x.values()))
        m[f"Fw{tag}Worse"] = str(sum(z["verdict"] == "dearer" for z in x.values()))
        m[f"Fw{tag}AloneWorse"] = str(sum(z["verdict"] == "dearer" for z in y.values()))
        rate = [100 * tab[f"{j}|{s}|{f}|ipw"]["rate_at_first"] for j, f in x]
        m[f"Fw{tag}RateLo"], m[f"Fw{tag}RateHi"] = lo_hi(rate)
        if s == "base":
            m["FwBDiffLo"], m["FwBDiffHi"] = lo_hi([z["cost"]["mean"] for z in x.values()], 2)
            continue
        for name, keep in (("", lambda j, f: True), ("CheapFS", lambda j, f: CELLS[j][2] < 1 and f == "fs"),
                           ("CheapU", lambda j, f: CELLS[j][2] < 1 and f == "union"),
                           ("DearFS", lambda j, f: CELLS[j][2] == 1 and f == "fs"),
                           ("DearU", lambda j, f: CELLS[j][2] == 1 and f == "union")):
            m[f"FwPSave{name}Lo"], m[f"FwPSave{name}Hi"] = lo_hi([-100 * z["relative"] for k, z in x.items() if keep(*k)])
        # the text names these two cells as the largest savings
        if [min((x[j, f]["relative"], j) for j in CELLS)[1] for f in FAMILIES] != [8, 14]:
            raise SystemExit("the largest saving is not in cells 8 (FS) and 14 (union)")
        ratio = [tab[f"{j}|{s}|{f}|ipw"]["first_median"] / tab[f"{j}|{s}|{f}|avg"]["first_median"] for j, f in x]
        m["FwPDelayLo"], m["FwPDelayHi"] = lo_hi(ratio)
        m["FwPStart"] = str(sum(z["start"]["mean"] < z["cost"]["mean"] for z in x.values()))
        m["FwPLate"] = str(sum(z["reach90"]["ci95"][0] > 0 for z in x.values()))
        m["FwPAloneLater"] = str(sum(z["start"]["mean"] < 0 < z["later"]["mean"] for z in y.values()))
    m["FwUnsafeMax"] = str(max(x["unsafe"] for x in tab.values()))
    m["FwZ"] = f"{np.ceil(10 * sm['gate']['max_abs_z'] - 1e-9) / 10:.1f}"
    m["FwGate"] = str(sm["gate"]["comparisons"])
    return m


def rounds(x):
    return f"{int(round(x)):,}".replace(",", "{,}")


def rows(sm, s):
    L = []
    for n, f in enumerate(FAMILIES):
        L.append(("\\midrule\n" if n else "") + f"\\multicolumn{{12}}{{l}}{{\\emph{{{'FS' if f == 'fs' else 'Union'}}}}}\\\\")
        for j, (pool, eps, c) in CELLS.items():
            t = {a: sm["table"][f"{j}|{s}|{f}|{a}"] for a in ARMS}
            x = sm["contrasts"][f"{j}|{s}|{f}"]["avg-ipw"]
            lo, hi = x["cost"]["ci95"]
            L.append(f"{R.LABEL[pool]} & {100 * eps:g}\\% & {c:g} & " + " & ".join(R.cost_cell(t[a]) for a in ARMS)
                     + f" & ${x['cost']['mean']:.2f}$ $[{lo:.2f},{hi:.2f}]$ & ${100 * x['relative']:.1f}\\%$ & "
                     + f"${x['start']['mean']:.2f}$ & "
                     + " & ".join(rounds(t[a]["first_median"]) for a in ARMS) + "\\\\")
    return "\n".join(L) + "\n"


def results(folder=OUT):
    raw, sha = {}, {}
    for job in jobs():
        path = os.path.join(folder, "raw", job_name(*job) + ".json")
        rec = R2.read_json(path)
        if (rec["pool"], rec["eps"], rec["c"]) != tuple(CELLS[job[0]]) or rec["config"]["streams"] != S_DEF or rec["config"]["T"] != T:
            raise SystemExit(f"{path}: not the design")
        s = rec["streams"]
        if not np.allclose(s["cost"], np.asarray(s["short"]) + rec["c"] * np.asarray(s["labels"]), rtol=0, atol=1e-6):
            raise SystemExit(f"{path}: cost identity failed")
        raw[job], sha[os.path.basename(path)] = rec, R2.sha256_file(path)
    sm = dict(note="Exploratory. Intervals are paired by stream and not adjusted for the number of comparisons.",
              gate=stored_gate(raw), **summarize(raw))
    sm["macros"] = macros(sm)
    sm["raw_sha256"] = sha
    return sm, {"post_weight_plus.tex": rows(sm, "plus"), "post_weight_base.tex": rows(sm, "base")}


def cmd_summary(a):
    sm, tables = results()
    R.write_text(os.path.join(OUT, "summary.json"), json.dumps(sm, indent=1) + "\n")
    for name, body in tables.items():
        R.write_text(os.path.join(R.TAB, name), body)
        print(f"--- {name}\n{body}")
    print("gate", {k: v for k, v in sm["gate"].items() if k != "rows"})
    print("counts", json.dumps(sm["counts"], indent=1))
    print("expectations", json.dumps(sm["expectations"]))
    print(json.dumps(sm["macros"]))


def cmd_check(a):
    import validate_results as V
    sm, tables = results()
    V.same(R2.read_json(os.path.join(OUT, "summary.json")), json.loads(json.dumps(sm)), "summary.json")
    for name, body in tables.items():
        with open(os.path.join(R.TAB, name), encoding="utf-8") as f:
            if f.read() != body:
                raise SystemExit(f"{name} is out of date")
    print("PASS")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["run", "summary", "check"])
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    dict(run=cmd_run, summary=cmd_summary, check=cmd_check)[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
