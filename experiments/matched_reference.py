"""Full feedback against one batch under the same certificate (exploratory, after tab:real was known).

    python3 experiments/matched_reference.py run --out DIR        # one process per column (JEV_PROCS, default 6)
    python3 experiments/matched_reference.py summary              # summary.json and tables/post_matched*.tex
    python3 experiments/matched_reference.py check                # recomputes them from raw/ and compares

Columns: the six of tab:real (five real pools at eps = 3%, TicketRouter at 5%), c = 0.3, P1 defaults, 200 streams,
T = 10^5 and 10^6, new seeds. Design and reading rules: README.md of results/matched-reference-20261222, committed
before the run (Markdown notes are not part of the archive).

Reference. Every loss is observed at no charge, and the threshold is recomputed every 100 rounds with the dyadic
e-process of engine.EProc: the union rule (threshold K/delta, method "full" of engine.run) and the fixed-sequence rule
(threshold 1/delta, start k0 = 50), both on the same stream. The run at T = 10^5 is the prefix of the run at 10^6.

Batch. n labels are bought before deployment, n = 5,000 or n = n_H(T) with the P1 guess 0.2, and the threshold is
fixed. Three certificates on the same labels: union with the e-process, FS with the tests of the paper (binomial, as
every real pool and TicketRouter have binary losses), and FS with the e-process of the reference ("fse").
Cost = c n + T max(C* - F(tau), 0), as engine.run charges a committed batch.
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
import run_e2 as R2
import run_e3 as R3
import run_experiments as RX

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
OUT = os.path.join(RES, "matched-reference-20261222")
SEED, STUDY = 20261222, 16
T_GRID = (100_000, 1_000_000)
S_DEF, DELTA, K, K0, B, C, N_CAP = 200, .05, 200, 50, E.B_FIX, .3, 5000
COLS = {1: ("banking77:tfidf", .03), 2: ("banking77:bge", .03), 3: ("clinc150:tfidf", .03), 4: ("clinc150:bge", .03),
        5: ("civil:tfidf", .03), 6: ("router", .05)}
CERT = ("union", "fs", "fse")
REPS = 10_000


def setup(name, eps):
    pop = RX.pop(name, eps)
    Phi, ts = RX.P.truth(pop, eps)
    return E._phase_setup(pop, eps, K, Phi, ts), bool("r" in pop or np.all((pop["L"] == 0) | (pop["L"] == 1)))


def reference(ph, eps, S, rng, horizons=T_GRID, extra_draw=False):
    """Full feedback with both rules on one set of streams. Items are drawn as engine.run draws them. extra_draw also
    consumes the uniforms that engine.run spends on audits, for the comparison with "ac_fs" at audit rate one."""
    rules = dict(union=E.EProc(S, K, DELTA), fs=E.EProc(S, K, DELTA, fs_k0=K0))
    k = {r: np.zeros(S, int) for r in rules}
    short, unsafe = {r: np.zeros(S) for r in rules}, {r: np.zeros(S, bool) for r in rules}
    out, t0, ones = {}, 0, np.ones((S, B), bool)
    while t0 < max(horizons):
        v, L, bins = R2.draw(ph, rng, (S, B))
        if extra_draw:
            rng.random((S, B))
        for r, ep in rules.items():
            short[r] += B * np.maximum(ph["oracle_coverage"] - ph["coverage"][k[r]], 0.)
            unsafe[r] |= ph["unsafe"][k[r]]
            ep.update(L - eps, bins, ones)
            k[r] = ep.best()
        t0 += B
        if t0 in horizons:
            out[t0] = {r: dict(short=short[r].copy(), unsafe=unsafe[r].copy(), k=k[r].copy()) for r in rules}
    return out


def size(tag, cert, T, eps):
    if tag == "cap":
        return N_CAP
    return R3.clip(R3.n_h(T, eps, C, R3.ELL["union" if cert == "union" else "fs"]), R3.N_MIN, T // 2)


def certify(v, L, bins, eps, cert, binary, chunk=20):
    if cert != "fse":
        return R2.certify(v, L, bins, eps, cert, binary, chunk)
    out = np.empty(len(v), int)
    for a in range(0, len(v), chunk):
        sl = slice(a, a + chunk)
        ep = E.EProc(len(v[sl]), K, DELTA, fs_k0=K0)
        ep.update(L[sl] - eps, bins[sl], np.ones(v[sl].shape, bool))
        out[sl] = ep.best()
    return out


def batches(ph, binary, eps, S, rng, horizons=T_GRID):
    sizes = {(tag, cert, T): size(tag, cert, T, eps) for tag in ("cap", "nh") for cert in CERT for T in horizons}
    v, L, bins = R2.draw(ph, rng, (S, max(sizes.values())))
    done, out = {}, {}
    for (tag, cert, T), n in sizes.items():
        if (cert, n) not in done:
            done[cert, n] = certify(v[:, :n], L[:, :n], bins[:, :n], eps, cert, binary)
        k = done[cert, n]
        out.setdefault(T, {})[f"{tag}_{cert}"] = dict(
            n=n, k=k, short=T * np.maximum(ph["oracle_coverage"] - ph["coverage"][k], 0.), unsafe=ph["unsafe"][k])
    return out


def run_column(j, name=None, eps=None, S=S_DEF, horizons=T_GRID):
    t = time.time()
    if name is None:
        name, eps = COLS[j]
    ph, binary = setup(name, eps)
    ref = reference(ph, eps, S, np.random.default_rng([SEED, STUDY, j, 0]), horizons)
    bat = batches(ph, binary, eps, S, np.random.default_rng([SEED, STUDY, j, 1]), horizons)
    rec = {}
    for T in horizons:
        rec[str(T)] = {}
        for m, x in list((f"full_{r}", dict(y, n=0)) for r, y in ref[T].items()) + list(bat[T].items()):
            rec[str(T)][m] = dict(n=int(x["n"]), k=x["k"].tolist(), short=x["short"].tolist(),
                                  cost=(C * x["n"] + x["short"]).tolist(), unsafe=x["unsafe"].astype(int).tolist())
    return dict(column=j, pool=name, eps=eps, c=C, coverage_star=ph["oracle_coverage"], binary=binary,
                config=dict(seed=[SEED, STUDY], streams=S, delta=DELTA, K=K, k0=K0, block=B, horizons=list(horizons)),
                methods=rec), time.time() - t


def work(a):
    j, out = a
    rec, sec = run_column(j)
    R2.write_json(os.path.join(out, "raw", f"column-{j}.json"), rec)
    return j, sec


def cmd_run(a):
    os.makedirs(os.path.join(a.out, "raw"), exist_ok=True)
    start, t = R2.utc_now(), time.time()
    procs = int(os.environ.get("JEV_PROCS", 6))
    secs = {}
    with Pool(procs) as pool:
        for j, s in pool.imap_unordered(work, [(j, a.out) for j in COLS]):
            secs[str(j)] = round(s, 1)
            print("column", j, f"{s:.0f}s", flush=True)
    R.write_text(os.path.join(a.out, "run.json"), json.dumps(dict(
        start_utc=start, end_utc=R2.utc_now(), procs=procs, wall_seconds=round(time.time() - t, 1),
        column_seconds=dict(sorted(secs.items())), git=R2.git_state(), environment=R2.environment()), indent=1) + "\n")


def ci(x):
    return np.percentile(x, [2.5, 97.5]).tolist()


def stored_rows():
    """Per-stream costs behind the three rows of tab:real that this run repeats with new seeds."""
    rows = []
    for name in ("real.json", "real_dbl.json", "main.json", "horizon_dbl.json"):
        rows += R2.read_json(os.path.join(RES, name))
    out = {}
    for j, (pop, eps) in COLS.items():
        for m, new in (("full", "full_union"), ("ltt_cap", "cap_union"), ("ltt_fs_cap", "cap_fs")):
            hit = [r for r in rows if (r["pop"], r["eps"], r["c"], r["T"], r["method"]) == (pop, eps, C, 100_000, m)
                   and r.get("protocol", "P1") == "P1"]
            if len(hit) != 1:
                raise SystemExit(f"{len(hit)} stored rows for {pop} {m}")
            out[j, new] = 100 * np.asarray(hit[0]["cost"]) / 100_000
    return out


ROWS = [("full_union", "Full feedback, union"), ("cap_union", "Batch of $5{,}000$, union"),
        ("nh_union", "Batch of $n_H(T)$, union"), None,
        ("full_fs", "Full feedback, FS"), ("cap_fs", "Batch of $5{,}000$, FS"),
        ("cap_fse", "Batch of $5{,}000$, FS, e-process"), ("nh_fs", "Batch of $n_H(T)$, FS"),
        ("nh_fse", "Batch of $n_H(T)$, FS, e-process")]
PAIRS = {"cap_union": "full_union", "nh_union": "full_union", "cap_fs": "full_fs", "cap_fse": "full_fs",
         "nh_fs": "full_fs", "nh_fse": "full_fs"}


def summarize(raw):
    from safety_tables import cp
    table, ratio, gate, old = {}, {}, [], stored_rows()
    for j, rec in raw.items():
        for T in map(str, T_GRID):
            cost = {m: 100 * np.asarray(x["cost"]) / int(T) for m, x in rec["methods"][T].items()}
            S = len(cost["full_fs"])
            rng = np.random.default_rng([SEED, STUDY, j, 2, int(T)])
            ix = {"full": rng.integers(0, S, (REPS, S)), "batch": rng.integers(0, S, (REPS, S))}    # independent samples
            boot = {m: x[ix["full" if m.startswith("full") else "batch"]].mean(1) for m, x in cost.items()}
            for m, x in cost.items():
                u = int(np.sum(rec["methods"][T][m]["unsafe"]))
                table[f"{j}|{T}|{m}"] = dict(cost=float(x.mean()), half=float(1.96 * x.std(ddof=1) / S ** .5), unsafe=u,
                                             unsafe_cp95=cp(u, S), n=rec["methods"][T][m]["n"])
                if T == "100000" and (j, m) in old:
                    o = old[j, m]
                    z = (x.mean() - o.mean()) / np.sqrt(x.var(ddof=1) / S + o.var(ddof=1) / len(o))
                    gate.append(dict(column=j, method=m, new=float(x.mean()), stored=float(o.mean()), z=float(z)))
            for m, r in PAIRS.items():
                ratio[f"{j}|{T}|{m}"] = dict(ratio=float(cost[m].mean() / cost[r].mean()), ci95=ci(boot[m] / boot[r]))
            ratio[f"{j}|{T}|fs_over_union_reference"] = dict(
                ratio=float(cost["full_fs"].mean() / cost["full_union"].mean()), ci95=ci(boot["full_fs"] / boot["full_union"]))
    worst = max(abs(g["z"]) for g in gate)
    if len(gate) != 18 or not worst <= 4:
        raise SystemExit(f"the repeated rows disagree with tab:real: {len(gate)} comparisons, largest |z| {worst:.2f}")
    macros = dict(FrZ=f"{np.ceil(10 * worst - 1e-9) / 10:.1f}", FrGate=str(len(gate)), FrCols=str(len(raw)))
    for m, tag in (("cap_union", "CapU"), ("cap_fs", "CapFS"), ("cap_fse", "CapFSE"), ("nh_union", "NhU"), ("nh_fs", "NhFS"),
                   ("nh_fse", "NhFSE")):
        for T, t in (("100000", "A"), ("1000000", "B")):
            v = [ratio[f"{j}|{T}|{m}"] for j in raw]
            macros.update({f"Fr{tag}{t}Lo": f"{min(x['ratio'] for x in v):.1f}", f"Fr{tag}{t}Hi": f"{max(x['ratio'] for x in v):.1f}",
                           f"Fr{tag}{t}Clear": str(sum(x["ci95"][0] > 1 for x in v))})
    for T, t in (("100000", "A"), ("1000000", "B")):
        v = [ratio[f"{j}|{T}|fs_over_union_reference"]["ratio"] for j in raw]
        macros.update({f"FrRef{t}Lo": f"{min(v):.2f}", f"FrRef{t}Hi": f"{max(v):.2f}"})
    macros["FrUnsafeMax"] = str(max(x["unsafe"] for x in table.values()))
    # CLINC150/BGE (column 4), where every threshold is safe: rounds of coverage lost, equal at both horizons in every stream
    for m, tag in (("full_fs", "FS"), ("full_union", "U")):
        a, b = (np.asarray(raw[4]["methods"][T][m]["short"]) for T in ("100000", "1000000"))
        if not np.allclose(a, b, rtol=0, atol=1e-6):
            raise SystemExit("column 4: the reference loses coverage after round 10^5")
        macros[f"FrStart{tag}"] = f"{a.mean():,.0f}".replace(",", "{,}")
    return dict(note="Exploratory, after tab:real was known.", table=table, ratio=ratio, gate=dict(rows=gate, max_abs_z=worst),
                macros=macros)


def table_rows(sm, T):
    L = []
    for row in ROWS:
        if row is None:
            L.append("\\midrule")
            continue
        m, label = row
        ent = [R.cost_cell(sm["table"][f"{j}|{T}|{m}"]) for j in COLS]
        if m in PAIRS:
            ent = [f"{e} ({sm['ratio'][f'{j}|{T}|{m}']['ratio']:.1f})" for e, j in zip(ent, COLS)]
        L.append(f"{label} & " + " & ".join(ent) + "\\\\")
    return "\n".join(L) + "\n"


def results(folder=OUT):
    raw = {j: R2.read_json(os.path.join(folder, "raw", f"column-{j}.json")) for j in COLS}
    for j, rec in raw.items():
        if (rec["pool"], rec["eps"]) != COLS[j] or rec["config"]["streams"] != S_DEF:
            raise SystemExit(f"column {j}: not the design")
    sm = summarize(raw)
    sm["raw_sha256"] = {f"column-{j}.json": R2.sha256_file(os.path.join(folder, "raw", f"column-{j}.json")) for j in COLS}
    return sm, {"post_matched_5.tex": table_rows(sm, "100000"), "post_matched_6.tex": table_rows(sm, "1000000")}


def cmd_summary(a):
    sm, tables = results()
    R.write_text(os.path.join(OUT, "summary.json"), json.dumps(sm, indent=1) + "\n")
    for name, rows in tables.items():
        R.write_text(os.path.join(R.TAB, name), rows)
        print(f"--- {name}\n{rows}")
    for key, x in sm["ratio"].items():
        print(key, f"{x['ratio']:.3f} [{x['ci95'][0]:.3f}, {x['ci95'][1]:.3f}]")
    print(json.dumps(sm["gate"]), json.dumps(sm["macros"]), sep="\n")


def cmd_check(a):
    import validate_results as V
    sm, tables = results()
    V.same(R2.read_json(os.path.join(OUT, "summary.json")), json.loads(json.dumps(sm)), "summary.json")
    for name, rows in tables.items():
        with open(os.path.join(R.TAB, name), encoding="utf-8") as f:
            if f.read() != rows:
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
