"""The comparison of label_price.py on the two populations that it left out: TicketRouter at eps = 3% and TicketWorkflow.

    python3 experiments/hard_pools.py run --out DIR      # 16 parts, JEV_PROCS workers, default 6
    python3 experiments/hard_pools.py summary            # summary.json and the tables
    python3 experiments/hard_pools.py check              # recomputes them from raw/ and compares

Design, predictions and the sentence for each outcome: README.md of results/hard-pools-20261223, committed before the run.
Methods, streams, grids, horizons, choice of the batch size and intervals are those of label_price.py, whose code runs
unchanged; only the populations, and so the seeds [SEED, pool, chunk], are new. Prices are .1 and 1: c = .3 is a cell of E3.

That code counts binary losses. TicketWorkflow has losses 0, 1/2 and 1, so an item with loss 1/2 gets here a fresh fair coin
each time it is drawn. The excess loss mass of every threshold, the safe limit and the margin do not change.
"""
import argparse
import contextlib
import json
import os
import sys
import time
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import label_price as LP
import run_e2 as R2
import run_experiments as RX

OUT = os.path.join(LP.RES, "hard-pools-20261223")
POOLS = {7: ("router", .03), 8: ("workflow_coin", .05)}
NAMES = {7: "TicketRouter, 3\\%", 8: "TicketWorkflow"}
PRICES = (.1, 1.)
CHUNKS = range(LP.STREAMS // LP.CHUNK)
CELLS = [(j, c) for j in POOLS for c in PRICES]
ROWS = (("U", "Union, same e-process"), ("F", "FS, same e-process"), ("best", "Cheapest test, each side"),
        ("rate05", "Constant audit rate $.05$"), ("rate", "Best constant audit rate"))


@contextlib.contextmanager
def registered():
    """Makes the two populations known to label_price.py, and takes them out again."""
    if ("workflow_coin", None) not in RX._POPS:
        p = RX.pop("workflow")
        RX._POPS["workflow_coin", None] = dict(name="TicketWorkflow", v=p["v"], r=p["L"], L=p["L"], rhat=p["rhat"])
    LP.POOLS.update(POOLS)
    LP.PRICES.update({j: PRICES for j in POOLS})
    try:
        yield
    finally:
        for j in POOLS:
            del LP.POOLS[j], LP.PRICES[j]


def path(out, j, h):
    return os.path.join(out, "raw", f"pool-{j}-chunk-{h}.json")


def work(a):
    j, h, out = a
    t = time.time()
    with registered():
        R2.write_json(path(out, j, h), LP.record(j, h))
    return j, h, time.time() - t


def cmd_run(a):
    os.makedirs(os.path.join(a.out, "raw"), exist_ok=True)
    todo = [(j, h, a.out) for h in CHUNKS for j in POOLS if not os.path.exists(path(a.out, j, h))]
    start, t, secs, state = R2.utc_now(), time.time(), {}, R2.git_state()
    procs = int(os.environ.get("JEV_PROCS", 6))
    with Pool(procs, maxtasksperchild=1) as pool:
        for j, h, s in pool.imap_unordered(work, todo):
            secs[f"{j}:{h}"] = round(s, 1)
            print(f"pool {j} chunk {h}: {s:.0f}s", flush=True)
    R2.write_json(os.path.join(a.out, "run.json"), dict(
        start_utc=start, end_utc=R2.utc_now(), procs=procs, wall_seconds=round(time.time() - t, 1),
        task_seconds=dict(sorted(secs.items())), git=state, environment=R2.environment()), indent=1)


# ---------------------------------------------------------------- analysis

def first_run():
    """The cells of label_price.py that have an unsafe threshold, from its stored summary."""
    s = R2.read_json(os.path.join(LP.OUT, "summary.json"))["grids"][str(LP.GRIDS[0])]
    main = [(j, c) for j in (1, 2, 3, 5) for c in (.1, .3, 1.)] + [(6, .1)]
    return s, main


def predictions(an):
    """D1: every interval above 1 at the two largest horizons, same e-process. D2: at T = 10^6 at least 6 of the 8 ratios
    lie between 2.2 and 7.3, the range over the first 13 cells. D3: every slope of the log ratio is clearly positive.
    D4: at T = 10^5 at least one of the 8 intervals does not lie above 1."""
    x = {T: [LP.cell(an, j, c, T, p) for j, c in CELLS for p in "UF"] for T in LP.T_GRID}
    sl = [an["slopes"][f"{j}|{c:g}|{p}"]["ratio"]["ci"][0] for j, c in CELLS for p in "UF"]
    clear = {str(T): sum(y["ci"][0] > 1 for y in v) for T, v in x.items()}
    near = sum(2.2 <= round(y["ratio"], 1) <= 7.3 for y in x[1_000_000])
    return dict(clear=clear, within_first_range=near, rising=sum(v > 0 for v in sl), held=dict(
        D1=clear["1000000"] == clear["3000000"] == 8, D2=near >= 6, D3=all(v > 0 for v in sl), D4=clear["100000"] < 8))


def summarise(folder=OUT, reps=LP.REPS):
    with registered():
        raw = {j: LP.load(folder, j, CHUNKS) for j in POOLS}
        grids = {str(K): LP.rounded(LP.analyse(raw, K, reps)) for K in LP.GRIDS}
    return dict(grids=grids, predictions=predictions(grids[str(LP.GRIDS[0])]))


def table_main(an):
    """Smallest and largest value over the 13 cells of the first run and the 4 cells here."""
    first, main = first_run()
    out = []
    for p, name in ROWS:
        if p == "rate05":
            out.append("\\midrule")
        ent = [[LP.cell(first, j, c, T, p) for j, c in main] + [LP.cell(an, j, c, T, p) for j, c in CELLS] for T in LP.T_GRID]
        out.append(f"{name} & " + " & ".join(f"{LP.span([x['ratio'] for x in e])} ({sum(x['ci'][0] > 1 for x in e)})" for e in ent) + "\\\\")
    return "\n".join(out) + "\n"


def table_cells(an):
    """The four cells: both costs in points and their ratio with its interval, for each pair of tests."""
    out = []
    for p, name in ROWS[:3]:
        prev = None
        for j, c in CELLS:
            r = (NAMES[j] if j != prev else "") + f" & ${c:g}$".replace("0.", ".")
            for T in LP.T_GRID:
                x = LP.cell(an, j, c, T, p)
                r += f" & {x['cost']:.1f} / {x['ref_cost']:.1f} & {x['ratio']:.2f} {LP.interval(x['ci'])}"
            out.append(r + "\\\\")
            prev = j
        out.append("\\midrule")
    return "\n".join(out[:-1]) + "\n"


def macros(s):
    """Values of the \\Lh... macros: all cells with an unsafe threshold (13 + 4), and the 4 cells here (Hard)."""
    an, (first, main), out = s["grids"][str(LP.GRIDS[0])], first_run(), {}
    out.update(LhCells=len(main) + len(CELLS), LhHardCells=len(CELLS))
    for T, q in zip(LP.T_GRID, "ABCD"):
        for name, p in (("Union", "U"), ("Fs", "F"), ("Best", "best")):
            new = [LP.cell(an, j, c, T, p) for j, c in CELLS]
            both = new + [LP.cell(first, j, c, T, p) for j, c in main]
            for tag, v in ((name, both), ("Hard" + name, new)):
                out[f"Lh{tag}{q}Lo"], out[f"Lh{tag}{q}Hi"] = (f"{f(x['ratio'] for x in v):.1f}" for f in (min, max))
                out[f"Lh{tag}{q}Clear"] = sum(x["ci"][0] > 1 for x in v)
            out[f"Lh{name}{q}Below"] = sum(x["ci"][1] < 1 for x in both)
        for name, key in (("Batch", "cost"), ("Full", "ref_cost")):
            v = [LP.cell(a, j, c, T, "U")[key] for a, cells in ((an, CELLS), (first, main)) for j, c in cells]
            out[f"LhPts{name}{q}Lo"], out[f"LhPts{name}{q}Hi"] = f"{min(v):.1f}", f"{max(v):.1f}"
    out["LhUnsafeMax"] = max(x[q] for g in s["grids"].values() for x in g["cells"].values() for q in ("unsafe", "ref_unsafe"))
    out["LhHeld"], out["LhPredictions"] = sum(s["predictions"]["held"].values()), len(s["predictions"]["held"])
    return out


def results():
    s = json.loads(json.dumps(summarise()))
    s["raw_sha256"] = {f"pool-{j}-chunk-{h}.json": R2.sha256_file(path(OUT, j, h)) for j in POOLS for h in CHUNKS}
    s["macros"] = macros(s)
    an = s["grids"][str(LP.GRIDS[0])]
    return s, {"lh_main.tex": table_main(an), "lh_cells.tex": table_cells(an)}


def cmd_summary(a):
    s, tables = results()
    R2.write_json(os.path.join(OUT, "summary.json"), s, indent=1)
    for name, rows in tables.items():
        with open(os.path.join(LP.RES, "tables", name), "w", encoding="utf-8", newline="\n") as f:
            f.write(rows)
    LP.show(s["grids"][str(LP.GRIDS[0])])
    print(json.dumps(s["predictions"]))


def cmd_check(a=None):
    s, tables = results()
    ok = R2.read_json(os.path.join(OUT, "summary.json")) == json.loads(json.dumps(s))
    for name, rows in tables.items():
        with open(os.path.join(LP.RES, "tables", name), encoding="utf-8") as f:
            ok &= f.read() == rows
    if not ok:
        raise SystemExit("FAIL: summary or tables differ from the records")
    print("PASS: summary and tables match the records")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("run", "summary", "check"))
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    dict(run=cmd_run, summary=cmd_summary, check=cmd_check)[a.cmd](a)
