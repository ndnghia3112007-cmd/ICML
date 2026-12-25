"""Is full weight needed for the saving that full_weight.py measures? Paired runs (exploratory).

    python3 experiments/weight_rule.py run --out DIR     # JEV_PROCS processes, default 6
    python3 experiments/weight_rule.py summary           # summary.json and tables/post_weight_rule.tex
    python3 experiments/weight_rule.py check             # recomputes them from raw/ and compares

The safety theorem of AC (section 6.1) allows every predictable weight w_s <= min_v pi_s(v). While tau_s = 0 every item is deferred,
so pi_s = 1 and w_s = 1 is allowed. Four rules see the same items, losses and audit uniforms:
    q         IPW with w = q_s                                       (AC, in the setting "base")
    min       IPW with w = min_v pi_s(v): 1 while tau_s = 0, then q_s   (the theorem of AC is enough)
    plus      average of the q process and the full-weight process   (AC+, in the setting "plus")
    plusmin   average of the min process and the full-weight process
"min" and "plusmin" agree until the first certificate. After it they differ only in full weight at tau_s > 0, the one
place that needs the safety theorem of AC+. Cells, settings, accounting and costs are those of full_weight.py; the main loop is
engine.run2, and only the weights handed to its e-process change. Design, decision rule and expectations: README.md of
results/weight-rule-20261222, committed before the run (Markdown notes are not part of the archive).
"""
import argparse
import json
import os
import sys
import time
from multiprocessing import Pool
from unittest import mock

import numpy as np

import e2_report as R
import engine as E
import full_weight as F
import run_e2 as R2

OUT = os.path.join(F.RES, "weight-rule-20261222")
TABLE = "post_weight_rule.tex"
STUDY = 19
ARMS = {"q": ("q",), "min": ("min",), "plus": ("q", "one"), "plusmin": ("min", "one")}
CELLS, FAMILIES, SETTINGS, S_DEF, T = F.CELLS, F.FAMILIES, F.SETTINGS, F.S_DEF, F.T
MARGIN, NEED = .5, 18                                            # decision rule: X points, Y of the 24 pairs
PAIRS = {"min-plus": ("min", "plus"), "min-plusmin": ("min", "plusmin"), "min-q": ("min", "q"), "plus-q": ("plus", "q")}
ENGINE_EPROC = E.EProc2


class Weighted:
    """Stands in for engine.EProc2 inside run2, which hands over every increment at weight q and at weight 1."""
    wmodes, nw = ["q", "one"], 2

    def __init__(self, S, K, delta, eps, wmode, **kw):
        self.parts = ARMS[wmode]
        self.ep = ENGINE_EPROC(S, K, delta, eps, wmode="q" if len(self.parts) == 1 else "mix", **kw)
        self.deferred = np.ones(S, bool)                         # streams with tau_s = 0 in the current block

    def update(self, zs, bins, mask, tcode=None, tval=None):
        z, v = dict(zip(self.wmodes, zs)), None if tval is None else dict(zip(self.wmodes, np.moveaxis(tval, 2, 0)))
        d = self.deferred[:, None]
        z["min"] = np.where(d, z["one"], z["q"])
        if v is not None:
            v["min"] = np.where(d, v["one"], v["q"])
            tval = np.stack([v[p] for p in self.parts], axis=2)
        self.ep.update([z[p] for p in self.parts], bins, mask, tcode, tval)

    def best(self):
        k = self.ep.best()
        self.deferred = k == 0
        return k


def run_job(j, setting, fam, arm, **kw):
    """full_weight.run_job with the four rules above in place of its three."""
    with mock.patch.object(E, "EProc2", Weighted), mock.patch.multiple(F, ARMS={a: a for a in ARMS}, STUDY=STUDY):
        return F.run_job(j, setting, fam, arm, **kw)


def work(a):
    job, out = a
    rec, sec = run_job(*job)
    R2.write_json(os.path.join(out, "raw", F.job_name(*job) + ".json"), rec)
    return F.job_name(*job), sec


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


def gates(raw):
    """Rules q and plus against the runs of full_weight.py (other seeds), and min against plusmin before the first certificate."""
    rows = []
    for (j, s, f, a), rec in raw.items():
        old = {"q": "ipw", "plus": "avg"}.get(a)
        if old is None:
            continue
        stored = R2.read_json(os.path.join(F.OUT, "raw", F.job_name(j, s, f, old) + ".json"))
        x, o = F.pct(rec["streams"]["cost"]), F.pct(stored["streams"]["cost"])
        se = np.sqrt(x.var(ddof=1) / len(x) + o.var(ddof=1) / len(o))
        rows.append(dict(run=F.job_name(j, s, f, a), new=float(x.mean()), stored=float(o.mean()), z=float((x.mean() - o.mean()) / se)))
    worst = max(abs(r["z"]) for r in rows)
    if len(rows) != 8 * len(CELLS) or not worst <= 4:
        raise SystemExit(f"disagreement with full_weight.py: {len(rows)} comparisons, largest |z| {worst:.2f}")
    differ = sum(int(np.sum(np.asarray(raw[j, s, f, "min"]["streams"]["first"]) != raw[j, s, f, "plusmin"]["streams"]["first"]))
                 for j in CELLS for s in SETTINGS for f in FAMILIES)
    if differ:
        raise SystemExit(f"min and plusmin certify first at different rounds in {differ} streams")
    return dict(comparisons=len(rows), max_abs_z=worst, over3=sum(abs(r["z"]) > 3 for r in rows), first_differs=differ, rows=rows)


def read(lo, hi):
    """Position of an interval next to the margin and next to 0."""
    return dict(margin="within" if hi <= MARGIN else "dearer" if lo > MARGIN else "unclear",
                sign="below" if hi < 0 else "above" if lo > 0 else "contains")


def best_scale(raw, j, f, a, b):
    """Rule a minus rule b, each at its cheaper setting. The setting is chosen again in every resample of the streams."""
    x = {r: np.array([F.pct(raw[j, s, f, r]["streams"]["cost"]) for s in SETTINGS]) for r in (a, b)}
    ix = np.random.default_rng([F.SEED, STUDY, j]).integers(0, S_DEF, (2000, S_DEF))
    boot = {r: v[:, ix].mean(2).min(0) for r, v in x.items()}
    mean = {r: v.mean(1) for r, v in x.items()}
    lo, hi = np.quantile(boot[a] - boot[b], [.025, .975]).tolist()
    return dict(cost={"mean": float(mean[a].min() - mean[b].min()), "ci95": [lo, hi]},
                relative=float(mean[a].min() / mean[b].min() - 1),
                setting={r: SETTINGS[int(np.argmin(m))] for r, m in mean.items()}, **read(lo, hi))


def summarize(raw):
    from safety_tables import cp
    table, con = {}, {}
    for key, rec in raw.items():
        s = rec["streams"]
        cost, u, S = F.pct(s["cost"]), int(np.sum(s["unsafe"])), len(s["cost"])
        table["|".join(map(str, key))] = dict(
            cost=float(cost.mean()), half=float(1.96 * cost.std(ddof=1) / S ** .5), unsafe=u, unsafe_cp95=cp(u, S),
            audits=float(rec["c"] * F.pct(s["labels"]).mean()), short=float(F.pct(s["short"]).mean()),
            start=float(F.pct(s["short_first"]).mean()), first_median=float(np.median(s["first"])),
            never=int(S - np.sum(s["certified"])), reach90_median=float(np.median(s["reach90"])), gamma=rec["params"]["gamma"])
    for j in CELLS:
        for f in FAMILIES:
            for s in SETTINGS:
                out = {}
                for name, (a, b) in PAIRS.items():
                    x = F.contrast(raw[j, s, f, a], raw[j, s, f, b])
                    x.pop("verdict")
                    out[name] = {**x, **read(*x["cost"]["ci95"])}
                con[f"{j}|{s}|{f}"] = out
            con[f"{j}|best|{f}"] = {name: best_scale(raw, j, f, a, b) for name, (a, b) in PAIRS.items()}
    count = {f"{s}|{p}": {**{v: sum(con[f"{j}|{s}|{f}"][p]["margin"] == v for j in CELLS for f in FAMILIES)
                            for v in ("within", "dearer", "unclear")},
                         **{v: sum(con[f"{j}|{s}|{f}"][p]["sign"] == v for j in CELLS for f in FAMILIES)
                            for v in ("below", "above", "contains")}}
             for s in ("plus", "base", "best") for p in PAIRS}
    # decision rule of the protocol: S1 is the setting "plus", S2 each rule at its better setting
    n = 2 * len(CELLS)
    against = ("min-plus", "min-plusmin")
    if all(count[f"{s}|{p}"]["within"] >= NEED for s in ("plus", "best") for p in against):
        verdict = "K1"
    elif any(all(count[f"{s}|{p}"]["dearer"] >= NEED for s in ("plus", "best")) for p in against):
        verdict = "K3"
    else:
        verdict = "K2"
    hold = {"1": sum(con[f"{j}|plus|{f}"]["min-q"]["sign"] == "below" for j in CELLS for f in FAMILIES),
            "2": count["plus|min-plus"]["within"],
            "3": sum(sum(con[f"{j}|plus|{f}"]["min-plusmin"][x]["mean"] for x in ("later", "audits")) < 0
                     for j in CELLS for f in FAMILIES),
            "4": sum(abs(con[f"{j}|base|{f}"]["min-plus"]["cost"]["mean"]) <= MARGIN for j in CELLS for f in FAMILIES)}
    return dict(table=table, contrasts=con, counts=count,
                decision=dict(margin=MARGIN, need=NEED, pairs=n, verdict=verdict),
                expectations={k: dict(holds=v, of=n, held=2 * v > n) for k, v in hold.items()})


def macros(sm):
    con, tab, n = sm["contrasts"], sm["table"], sm["counts"]
    keys = [(j, f) for j in CELLS for f in FAMILIES]
    get = lambda s, p: {(j, f): con[f"{j}|{s}|{f}"][p] for j, f in keys}
    iii, iv, best = get("plus", "min-plus"), get("plus", "min-plusmin"), {p: get("best", p) for p in PAIRS}
    pct = lambda v, d=0: (f"{-100 * max(v):.{d}f}", f"{-100 * min(v):.{d}f}")
    # the text of the appendix relies on these facts
    odd = [k for k in keys if iv[k]["sign"] == "above"]
    if (sm["decision"]["verdict"] != "K1" or odd != [(14, "fs")] or max(x["cost"]["mean"] for x in iii.values()) >= 0
            or any(x["setting"][r] != "plus" for p in ("min-plus", "min-plusmin") for x in best[p].values() for r in x["setting"])):
        raise SystemExit("the results no longer match the text")
    dearer = [-x["cost"]["mean"] for x in iv.values() if x["sign"] == "below"]
    m = dict(WrRuns=str(len(keys)), WrMargin=f"{MARGIN:g}", WrNeed=str(NEED),
             WrInPlus=str(n["plus|min-plus"]["within"]), WrInMix=str(n["plus|min-plusmin"]["within"]),
             WrBestInPlus=str(n["best|min-plus"]["within"]), WrBestInMix=str(n["best|min-plusmin"]["within"]),
             WrCheaper=str(n["plus|min-plus"]["below"]), WrMixDearer=str(n["plus|min-plusmin"]["below"]),
             WrMixCheaper=str(len(odd)), WrMixCostHi=f"{max(dearer):.2f}",
             WrBaseHi=f"{max(abs(x['cost']['mean']) for x in get('base', 'min-plus').values()):.2f}",
             WrUnsafeMax=str(max(x["unsafe"] for x in tab.values())),
             WrGate=str(sm["gate"]["comparisons"]), WrZ=f"{np.ceil(10 * sm['gate']['max_abs_z'] - 1e-9) / 10:.1f}")
    m["WrPointsLo"], m["WrPointsHi"] = (f"{-g(x['cost']['mean'] for x in iii.values()):.2f}" for g in (max, min))
    m["WrRelLo"], m["WrRelHi"] = pct([x["relative"] for x in iii.values()])
    m["WrSaveLo"], m["WrSaveHi"] = pct([x["relative"] for x in best["min-q"].values()])
    m["WrPlusSaveLo"], m["WrPlusSaveHi"] = pct([x["relative"] for x in best["plus-q"].values()])
    x = iv[odd[0]]["cost"]
    m["WrOddGain"], m["WrOddLo"], m["WrOddHi"] = (f"{v:.2f}" for v in (x["mean"], *x["ci95"]))
    return m


def rows(sm):
    """One line per cell and family at AC+'s schedule, then rule q at the cheaper of its two settings."""
    ci = lambda x: f"${x['cost']['mean']:.2f}$ $[{x['cost']['ci95'][0]:.2f},{x['cost']['ci95'][1]:.2f}]$"
    L = []
    for n, f in enumerate(FAMILIES):
        L.append(("\\midrule\n" if n else "") + f"\\multicolumn{{10}}{{l}}{{\\emph{{{'FS' if f == 'fs' else 'Union'}}}}}\\\\")
        for j, (pool, eps, c) in CELLS.items():
            t, x = {a: sm["table"][f"{j}|plus|{f}|{a}"] for a in ARMS}, sm["contrasts"][f"{j}|plus|{f}"]
            used = sm["contrasts"][f"{j}|best|{f}"]["min-q"]["setting"]["q"]
            L.append(f"{R.LABEL[pool]} & {100 * eps:g}\\% & {c:g} & " + " & ".join(R.cost_cell(t[a]) for a in ARMS)
                     + f" & {ci(x['min-plus'])} & {ci(x['min-plusmin'])} & {sm['table'][f'{j}|{used}|{f}|q']['cost']:.2f}"
                     + ("$^{\\star}$" if used == "base" else "") + "\\\\")
    return "\n".join(L) + "\n"


def results(folder=OUT):
    raw, sha = {}, {}
    for job in jobs():
        path = os.path.join(folder, "raw", F.job_name(*job) + ".json")
        rec = R2.read_json(path)
        if ((rec["pool"], rec["eps"], rec["c"]) != tuple(CELLS[job[0]]) or rec["config"]["seed"] != [F.SEED, STUDY]
                or rec["config"]["streams"] != S_DEF or rec["config"]["T"] != T):
            raise SystemExit(f"{path}: not the design")
        s = rec["streams"]
        if not np.allclose(s["cost"], np.asarray(s["short"]) + rec["c"] * np.asarray(s["labels"]), rtol=0, atol=1e-6):
            raise SystemExit(f"{path}: cost identity failed")
        raw[job], sha[os.path.basename(path)] = rec, R2.sha256_file(path)
    sm = dict(note="Exploratory. Intervals are paired by stream and not adjusted for the number of comparisons.",
              gate=gates(raw), **summarize(raw))
    sm["macros"] = macros(sm)
    sm["raw_sha256"] = sha
    return sm


def cmd_summary(a):
    sm = results(a.out)
    R.write_text(os.path.join(a.out, "summary.json"), json.dumps(sm, indent=1) + "\n")
    R.write_text(os.path.join(R.TAB, TABLE), rows(sm))
    print(rows(sm))
    print("gate", {k: v for k, v in sm["gate"].items() if k != "rows"})
    print("counts", json.dumps(sm["counts"], indent=1))
    print("decision", sm["decision"], "\nexpectations", sm["expectations"])
    print(json.dumps(sm["macros"]))


def cmd_check(a):
    import validate_results as V
    sm = results()
    V.same(R2.read_json(os.path.join(OUT, "summary.json")), json.loads(json.dumps(sm)), "summary.json")
    with open(os.path.join(R.TAB, TABLE), encoding="utf-8") as f:
        if f.read() != rows(sm):
            raise SystemExit(f"{TABLE} is out of date")
    print("PASS")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["run", "summary", "check"])
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    dict(run=cmd_run, summary=cmd_summary, check=cmd_check)[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
