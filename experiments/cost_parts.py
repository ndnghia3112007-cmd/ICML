"""Where the cost of the rules that one can run comes from. Counted after the run of runnable_rules.py, from its records only.

    python3 experiments/cost_parts.py summary   # results/cost-parts-20261225/summary.json and results/tables/cp_main.tex
    python3 experiments/cost_parts.py check     # recomputes both and compares

Parts, in points of 100 / T, means over the last 100 streams of a cell, as in runnable_rules.py:
    fee       bought labels at price c, pilots, first batches and audits included
    start     coverage lost while the rule still defers every item, before its first certificate
    later     coverage lost after that
The table and summary.json give fee, lost = start + later, and start for the audit rules, whose records hold the round of the first
certificate. The records of the B-PAC schedule do not hold that round.
"""
import argparse
import json
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import adaptive_policy as AP
import label_price as LP
import run_e2 as R2
import runnable_rules as RR

OUT = os.path.join(LP.RES, "cost-parts-20261225")
LABEL = dict(best=r"Best batch", fixed=r"Batch of $4{,}800$", run_U=r"Pilot, then \cref{alg:ac}, union", run_F=r"Pilot, then \cref{alg:ac}, FS",
             start_U=r"Batch, then \cref{alg:ac}, union", start_F=r"Batch, then \cref{alg:ac}, FS", bpac=r"B-PAC schedule and bets")


def cell(s, j, c, star):
    """star: largest safe coverage of the pool, the loss of a round of full deferral."""
    runs = [RR.read(RR.OUT, "run", j, h, c) for h in range(RR.STREAMS // RR.CHUNK)]
    half, res = RR.STREAMS // 2, {}
    for T in RR.T_GRID:
        z = s["cells"][f"{j}|{c:g}"][str(T)]
        res[str(T)] = {m: dict(fee=z[m]["fee"], lost=z[m]["coverage"]) for m in LABEL}
        for m in RR.RUNS:
            began = np.concatenate([r["began"][m] for r in runs]).astype(float)
            short = np.concatenate([r["online"][str(T)][m]["short"] for r in runs])
            at = np.where((began < 0) | (began > T), T, began)
            if (star * at > short + 1e-6 * T).any():
                raise SystemExit(f"{j} {c} {m} {T}: more lost before the first certificate than in total")
            res[str(T)][m]["start"] = float(100 * star * at[half:].mean() / T)
    return res


def summarise():
    s = R2.read_json(os.path.join(RR.OUT, "summary.json"))
    cells = {}
    with RR.registered():
        for j in sorted({j for j, _ in RR.MAIN}):
            ph = LP.setup(j, RR.K)[0]
            star = float(ph["oracle_coverage"] - ph["coverage"][0])
            for c in [c for i, c in RR.MAIN if i == j]:
                cells[f"{j}|{c:g}"] = cell(s, j, c, star)
    name = "results/" + os.path.basename(RR.OUT)
    files = ["summary.json"] + sorted("raw/" + f for f in os.listdir(os.path.join(RR.OUT, "raw")) if f.startswith("run-"))
    out = dict(cells=cells, source={f"{name}/{f}": R2.sha256_file(os.path.join(RR.OUT, f)) for f in files})
    out["macros"] = macros(out)
    return json.loads(json.dumps(out))


def col(s, m, T, part):
    return np.array([x[str(T)][m][part] for x in s["cells"].values()])


def share(s, m, T):
    return 100 * col(s, m, T, "fee") / (col(s, m, T, "fee") + col(s, m, T, "lost"))


def macros(s):
    late, first, out = RR.T_GRID[2:], RR.T_GRID[0], {}
    both = lambda f: np.concatenate([f(T) for T in late])
    start = lambda m, T: 100 * col(s, m, T, "start") / (col(s, m, T, "fee") + col(s, m, T, "lost"))
    v = {"FeeU": both(lambda T: share(s, "run_U", T)), "FeeF": both(lambda T: share(s, "run_F", T)),
         "Start": np.concatenate([start(m, first) for m in ("run_U", "run_F")])}
    for k, x in v.items():
        out[f"Cp{k}Lo"], out[f"Cp{k}Hi"] = f"{x.min():.0f}", f"{x.max():.0f}"
    out["CpFeeShort"] = f"{min(share(s, m, first).min() for m in ('run_U', 'run_F')):.0f}"
    out["CpStartLate"] = str(int(np.ceil(max(start(m, RR.T_GRID[-1]).max() for m in ("run_U", "run_F")))))
    grow = lambda m: col(s, m, RR.T_GRID[-1], "fee") / col(s, m, RR.T_GRID[1], "fee")
    out["CpBpacGrowLo"], out["CpBpacGrowHi"] = f"{grow('bpac').min():.2f}", f"{grow('bpac').max():.2f}"
    out["CpAcGrowLo"], out["CpAcGrowHi"] = f"{grow('run_U').min():.2f}", f"{grow('run_U').max():.2f}"
    dear = [sum(col(s, "bpac", T, "fee") + col(s, "bpac", T, "lost") > col(s, "run_U", T, "fee") + col(s, "run_U", T, "lost")) for T in RR.T_GRID]
    out.update({f"CpBpacDear{q}": str(int(n)) for q, n in zip("ABCD", dear)})
    return out


def table(s, folder):
    rows = []
    for m, label in LABEL.items():
        row = [label]
        for T in RR.T_GRID:
            fee, lost = np.median(col(s, m, T, "fee")), np.median(col(s, m, T, "lost"))
            row.append(f"{fee:.2f} + {lost:.2f}" + (f" ({np.median(col(s, m, T, 'start')):.2f})" if m in RR.RUNS else ""))
        rows.append(" & ".join(row) + r"\\")
    AP.R2_write(os.path.join(folder, "cp_main.tex"), rows)


def cmd_summary():
    s = summarise()
    R2.write_json(os.path.join(OUT, "summary.json"), s, indent=1)
    table(s, os.path.join(LP.RES, "tables"))
    print(json.dumps(s["macros"], indent=0))


def cmd_check():
    s = summarise()
    if s != R2.read_json(os.path.join(OUT, "summary.json")):
        raise SystemExit("FAIL: summary.json differs from the records")
    with tempfile.TemporaryDirectory() as d:
        table(s, d)
        with open(os.path.join(d, "cp_main.tex"), "rb") as x, open(os.path.join(LP.RES, "tables", "cp_main.tex"), "rb") as y:
            if x.read() != y.read():
                raise SystemExit("FAIL: cp_main.tex differs from the records")
    print("PASS: summary and table match the records")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("summary", "check"))
    dict(summary=cmd_summary, check=cmd_check)[ap.parse_args().cmd]()
