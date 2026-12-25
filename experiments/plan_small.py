"""The computed policy when the allowance xi is positive but smaller than the distance of the risk from a line.

  python3 experiments/plan_small.py run --procs 28      # raw/
  python3 experiments/plan_small.py pack | summary | check

The populations are those of link_control.py: a line plus a bump of height s on the easiest 30 percent. The closest line is .35 s away, so a
set with a smaller xi does not contain the population and the policy loses its guarantee. The design and the predictions are in README.md of
results/plan-small-20261224 (Markdown notes are not part of the archive).
"""
import argparse
import hashlib
import json
import math
import os
from multiprocessing import Pool

import numpy as np

import link_control as L
import plan_policy as P

OUT = os.path.join(P.HERE, "..", "results", "plan-small-20261224")
SEED, STREAMS, HORIZONS = 2026122461, 100, L.HORIZONS
FAMS, XI = list(L.FAMILIES), P.SETS
CELLS = [(1, 0), (1, 1), (1, 2), (2, 0), (2, 1), (2, 2), (3, 1), (3, 2), (3, 3)]      # bump index of link_control, index in SETS


def jobs():
    return [(f, b, i) for b, i in reversed(CELLS) for f in FAMS]


def path(job):
    return os.path.join(OUT, "raw", "-".join(map(str, job)) + ".json")


def work(job):
    f, b, i = job
    if not os.path.exists(path(job)):
        rec = P.simulate(L.Pop(*L.FAMILIES[f], L.BUMPS[b]), P.Curves(L.FAMILIES[f][0], XI[i]), STREAMS, HORIZONS, [SEED, FAMS.index(f), b, i])
        with open(path(job) + ".tmp", "w") as fh:
            json.dump({str(t): r for t, r in rec.items()}, fh)
        os.replace(path(job) + ".tmp", path(job))
    return job


def run(procs):
    os.makedirs(os.path.join(OUT, "raw"), exist_ok=True)
    todo = [j for j in jobs() if not os.path.exists(path(j))]
    with Pool(procs) as p:
        for i, j in enumerate(p.imap_unordered(work, todo), 1):
            print(i, len(todo), *j, flush=True)


def pack():
    a = {}
    for f, b, i in jobs():
        r = json.load(open(path((f, b, i))))
        for q, kind in (("lost", np.float32), ("paid", np.float32), ("unsafe", bool), ("k", np.int16)):
            a[f"{f}{b}|{i}|{q}"] = np.array([r[str(t)][q] for t in HORIZONS]).astype(kind)
    np.savez_compressed(os.path.join(OUT, "records.npz"), **a)


def summarise():
    a, sha = np.load(os.path.join(OUT, "records.npz")), lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
    cost, unsafe, over, bought, T = {}, {}, {}, {}, np.array(HORIZONS)
    for f, b, i in sorted(jobs()):
        n, pop = f"{f}{b}|{i}", L.Pop(*L.FAMILIES[f], L.BUMPS[b])
        cost[n] = (100 * (a[n + "|lost"] + a[n + "|paid"]).mean(1) / T).tolist()
        unsafe[n] = a[n + "|unsafe"].sum(1).tolist()
        bought[n] = float(a[n + "|paid"][3].mean())
        e = P.excess(pop, a[n + "|k"][3])
        over[n] = [len(e), float(e.mean()) if len(e) else 0., float(e.max()) if len(e) else 0.]
    big = lambda b, i: 3 if (b, i) in ((1, 2), (3, 3)) else 0            # the two sets that miss the population by .0005 only
    pred = dict(R1=all(unsafe[f"{f}{b}|{i}"][3] >= 95 for f in FAMS for b, i in CELLS if not big(b, i)),
                R2=all(unsafe[f"{f}{b}|{i}"][3] <= 5 for f in FAMS for b, i in CELLS if big(b, i)),
                R3=all(over[f"{f}{b}|{i}"][1] <= over[f"{f}{b}|{i - 1}"][1] for f in FAMS for b, i in CELLS if (b, i - 1) in CELLS))
    return dict(source={"results/plan-small-20261224/records.npz": sha(os.path.join(OUT, "records.npz"))}, horizons=list(HORIZONS), streams=STREAMS,
                cost=cost, unsafe=unsafe, bought=bought, over_budget_at_the_end=over, predictions={k: bool(v) for k, v in pred.items()})


def tables(s, folder):
    rows = []
    for b, i in CELLS:
        u = [sum(s["unsafe"][f"{f}{b}|{i}"][h] for f in FAMS) for h in range(4)]
        o = [s["over_budget_at_the_end"][f"{f}{b}|{i}"] for f in FAMS]
        o = [x for x in o if x[0]]
        size = " to ".join(dict.fromkeys(f"{f(x[1] for x in o):.2f}" for f in (min, max))) if o else "none"
        num = lambda x: f"{x:g}".replace("0.", ".")
        rows.append(" & ".join([f"${num(L.BUMPS[b])}$", f"${.35 * L.BUMPS[b]:.4f}$".replace("$0.", "$."), f"${num(XI[i])}$", *map(str, u), size]) + r"\\")
    with open(os.path.join(folder, "pl_small.tex"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(rows) + "\n")


def macros(s):
    total = lambda b, i, h: sum(s["unsafe"][f"{f}{b}|{i}"][h] for f in FAMS)
    out = dict(PxHeld=str(sum(s["predictions"].values())), PxPredictions=str(len(s["predictions"])), PxStreams=str(STREAMS * len(FAMS)))
    out["PxNearOne"], out["PxNearThree"] = str(total(1, 2, 3)), str(total(3, 3, 3))
    far = [total(b, i, 3) for b, i in CELLS if (b, i) not in ((1, 2), (3, 3))]
    out["PxFarLo"], out["PxFarHi"] = str(min(far)), str(max(far))
    # after the run: counts for the text, and the labels bought (their fees at c = 1)
    out.update(PxZeroOne=str(total(1, 0, 3)), PxZeroTwo=str(total(2, 0, 3)), PxOneTwo=str(total(2, 1, 3)), PxOneThree=str(total(3, 1, 3)))
    cells = [s["unsafe"][f"{f}{b}|{i}"][3] for b, i in CELLS if (b, i) not in ((1, 2), (3, 3)) for f in FAMS]
    out["PxFarMet"], out["PxFarCells"] = str(sum(x >= 95 for x in cells)), str(len(cells))
    out["PxClean"] = str(sum(total(b, i, 3) == 0 for b, i in CELLS))
    bought = lambda keep: [s["bought"][f"{f}{b}|{i}"] for b, i in CELLS if keep(i) for f in FAMS]
    out["PxFreeHi"] = str(math.ceil(max(bought(lambda i: i == 0))))
    few = bought(lambda i: i > 0)
    out["PxPaidLo"], out["PxPaidHi"] = f"{min(few) / 1000:.0f}", f"{max(few) / 1000:.0f}"
    return out


def write(folder, target):
    s = summarise()
    s["macros"] = macros(s)
    tables(s, folder)
    with open(target, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(s, fh, indent=1)
    return s


def check():
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        write(d, os.path.join(d, "summary.json"))
        same = lambda a, b: open(a, encoding="utf-8").read() == open(b, encoding="utf-8").read()
        ok = same(os.path.join(d, "summary.json"), os.path.join(OUT, "summary.json")) and same(os.path.join(d, "pl_small.tex"), os.path.join(OUT, "..", "tables", "pl_small.tex"))
    print("PASS" if ok else "FAIL")
    return ok


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["run", "pack", "summary", "check"])
    ap.add_argument("--procs", type=int, default=8)
    a = ap.parse_args()
    if a.what == "run":
        run(a.procs)
    elif a.what == "pack":
        pack()
    elif a.what == "check":
        raise SystemExit(0 if check() else 1)
    else:
        print(json.dumps(write(os.path.join(OUT, "..", "tables"), os.path.join(OUT, "summary.json")), indent=1))
