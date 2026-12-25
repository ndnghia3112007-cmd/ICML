"""E2: certify with a batch sized by the first-order rule n_H, kappa estimated from a pilot.

The contract was fixed before this code: results/e2-batchrule-20261210/README.md (tag
e2-contract). "Section" below means a section of that README.

Nothing in engine.py changes. Certification calls engine.ltt_fs_threshold and engine.EProc
exactly as buy() inside engine.run does (engine.py lines 268-280). Every E2 method is a
committed batch, so its cost is engine.run's accounting (lines 434-441) in closed form:
    Reg_T = c (m + n) + T max(F(tau*) - F(tau_k), 0),     unsafe iff Phi(tau_k) > 1e-12,
with m pilot labels, n certification labels and tau_k the certified threshold.

Random numbers (section 6). Stream s of cell j uses two independent generators:
    pilot   : default_rng([SEED, j, s, 0]) draws PILOT_MAX items; a pilot of size m is the first m;
    certify : default_rng([SEED, j, s, 1]) draws CERT_MAX items; a batch of size n is the first n.
An item draw is integers(0, N, size) followed, for pools with exact risks r, by
random(size) < r (Bernoulli label), the order buy() uses.

Usage (from paper/; workers from JEV_PROCS, default 6):
    python3 experiments/run_e2.py design
    python3 experiments/run_e2.py run --cells 101-104 --out results/e2-batchrule-20261210/pilot
    python3 experiments/run_e2.py pilot-summary --out results/e2-batchrule-20261210/pilot
    python3 experiments/run_e2.py freeze --pilot results/e2-batchrule-20261210/pilot \
        --out results/e2-batchrule-20261210 --code-commit <sha>
    python3 experiments/run_e2.py run --cells 1-16 --out results/e2-batchrule-20261210 \
        --freeze results/e2-batchrule-20261210/freeze.json [--resume]
    python3 experiments/run_e2.py summary --out results/e2-batchrule-20261210
"""
import argparse
import json
import os
import platform
import sys
import time
from multiprocessing import Pool

import numpy as np
import scipy

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import engine as E
import populations as P
import run_experiments as RX

SEED = 20261208
T, S_DEF, DELTA, K, K0 = 100_000, 200, 0.05, 200, 50
RHO, KAP_LO, KAP_HI = 0.05, 0.05, 1.0        # engine.run2 defaults (line 735)
KAPPA_FIXED = RX.KAPPA_HAT                     # 0.2, the P1 margin guess
N_MIN, N_MAX = 500, T // 2
M_GRID = (500, 1000, 2000)
PILOT_MAX, CERT_MAX = max(M_GRID), N_MAX
ELL = {"fs": float(np.log(1 / DELTA)), "union": float(np.log(K / DELTA))}
TOL = 0.5                                      # win threshold of the primary criterion (points of 100 Reg_T/T)
TIE = 0.05                                     # tie tolerance of the m rule (section 5)

# Section 2 (cells 1-16, in the order of the table) and section 5 (LinearRisk, 101-104).
CELLS = {
    1: ("banking77:tfidf", 0.03, 0.3), 2: ("banking77:tfidf", 0.03, 1.0),
    3: ("banking77:bge", 0.03, 0.3), 4: ("banking77:bge", 0.03, 1.0),
    5: ("clinc150:tfidf", 0.03, 0.3), 6: ("clinc150:tfidf", 0.03, 1.0),
    7: ("clinc150:bge", 0.03, 0.3), 8: ("clinc150:bge", 0.03, 1.0),
    9: ("civil:tfidf", 0.03, 0.3), 10: ("civil:tfidf", 0.03, 1.0),
    11: ("router", 0.05, 0.3), 12: ("router", 0.05, 1.0),
    13: ("router", 0.03, 0.3), 14: ("router", 0.03, 1.0),
    15: ("workflow", 0.05, 0.3), 16: ("workflow", 0.05, 1.0),
    101: ("linear", 0.03, 0.3), 102: ("linear", 0.03, 1.0),
    103: ("linear", 0.05, 0.3), 104: ("linear", 0.05, 1.0),
}
EVAL = list(range(1, 17))
PILOT = [101, 102, 103, 104]

# Section 3.
METHODS = ["ltt_fs_nh", "ltt_nh", "ltt_fs_nh_fixed", "ltt_nh_fixed", "ltt_fs_cap", "ltt_cap",
           "ltt_fs", "ltt", "ltt_fs_nh_or", "ltt_nh_or"]
PILOTED = ("ltt_fs_nh", "ltt_nh")
FAMILY = {"fs": dict(main="ltt_fs_nh", controls=["ltt_fs_cap", "ltt_fs", "ltt_fs_nh_fixed"], oracle="ltt_fs_nh_or"),
          "union": dict(main="ltt_nh", controls=["ltt_cap", "ltt", "ltt_nh_fixed"], oracle="ltt_nh_or")}
FIELDS = ("kappa", "n", "k", "audit", "short", "pilot", "cost", "unsafe")

# Section 8: cells of each prediction.
PRED_CELLS = {1: [1, 3, 5, 7, 9], 2: [2, 4, 6, 8, 10, 12, 14, 16], 3: [13], 4: [15, 16],
              5: [1, 2, 9, 10, 11, 12, 13, 14, 15, 16]}


def family(method):
    return "fs" if method.startswith("ltt_fs") else "union"


def n_h(eps, c, kappa, ell):
    """n_H of prop:gammaH(b), rounded up (section 3)."""
    return int(np.ceil((T * np.sqrt(2 * eps * ell) / (2 * c * kappa)) ** (2 / 3)))


def clip_n(n):
    return int(min(max(n, N_MIN), N_MAX))


def pool_kappa(Phi, tau_star, h=0.05):
    """Margin of the pool, as make_figures.pop_stats computes it; None when tau* = 1."""
    if tau_star >= 1:
        return None
    return float((Phi(max(tau_star - h, 0)) - Phi(tau_star)) / h) * -1


_SETUP = {}


def cell_setup(j):
    """Pool, exact truth and the fixed batch sizes of cell j."""
    if j in _SETUP:
        return _SETUP[j]
    name, eps, c = CELLS[j]
    pop = RX.pop(name, eps)
    Phi, ts = P.truth(pop, eps)
    ph = E._phase_setup(pop, eps, K, Phi, ts)
    kp = pool_kappa(Phi, ts)
    cs = dict(j=j, pool=name, eps=eps, c=c, ph=ph,
              binary=bool(ph["has_r"] or np.all((pop["L"] == 0) | (pop["L"] == 1))),
              tau_star=float(ts), kappa_pool=kp, kappa_or=KAP_HI if kp is None else kp,
              n_star=int(RX.defaults("ltt", eps, c)["n_cal"]),
              n_cap=int(RX.defaults("ltt_cap", eps, c)["n_cal"]))
    _SETUP[j] = cs
    return cs


def draw(ph, rng, size):
    """size items i.i.d. uniform from the pool with their labels, in the order buy() draws them."""
    idx = rng.integers(0, ph["N"], size=size)
    L = (rng.random(idx.shape) < ph["L"][idx]).astype(float) if ph["has_r"] else ph["L"][idx]
    return ph["v"][idx], L, ph["bins"][idx]


def kappa_hat(v, L, eps, rho=RHO, lo=KAP_LO, hi=KAP_HI):
    """Plug-in slope of engine.run2 (lines 796-806) on pilots v, L of shape (S, m) or (m,),
    with unit weights and t_now = m (section 4). Returns one kappa_hat per row."""
    v, L = np.atleast_2d(v), np.atleast_2d(L)
    S, m = v.shape
    add = np.zeros((S, K + 2))
    np.add.at(add, (np.arange(S)[:, None].repeat(m, 1), E.grid_bins(v, K)), L - eps)
    plug = np.cumsum(add, axis=1)[:, :K + 1]              # m * Phi_hat(tau_k)
    okp = plug <= 0
    okp[:, 0] = True
    k_hat = K - np.argmax(okp[:, ::-1], axis=1)
    kk = k_hat - int(round(rho * K))
    slope = np.where(kk >= 1, -plug[np.arange(S), np.maximum(kk, 0)] / (m * rho), hi)
    return np.clip(slope, lo, hi)


def certify(v, L, bins, eps, fam, binary, chunk=20):
    """Certified grid index of each row, computed as buy() does (LTT-FS or the union e-process).
    Rows are independent streams, so processing them in chunks gives the same result."""
    v, L, bins = np.atleast_2d(v), np.atleast_2d(L), np.atleast_2d(bins)
    out = np.empty(v.shape[0], dtype=int)
    for a in range(0, v.shape[0], chunk):
        sl = slice(a, a + chunk)
        if fam == "fs":
            out[sl] = E.ltt_fs_threshold(v[sl], L[sl], eps, K, DELTA, K0, binary)
        else:
            e = E.EProc(v[sl].shape[0], K, DELTA)
            e.update(L[sl] - eps, bins[sl], np.ones(v[sl].shape, dtype=bool))
            out[sl] = e.best()
    return out


def batch_cost(k, n, m, c, ph):
    """engine.run's accounting of a batch committed at grid index k, in closed form."""
    k = np.asarray(k)
    short = T * np.maximum(ph["oracle_coverage"] - ph["coverage"][k], 0.0)
    audit = c * np.asarray(n, dtype=float)
    pilot = c * np.asarray(m, dtype=float)
    return dict(audit=audit, short=short, pilot=pilot, cost=audit + pilot + short, unsafe=ph["unsafe"][k])


def method_size(method, cs, khat=None):
    """(kappa used, batch size n) of a method in a cell (section 3); khat for the piloted methods."""
    if method.endswith("_cap"):
        return None, cs["n_cap"]
    if method in ("ltt_fs", "ltt"):
        return None, cs["n_star"]
    if method in PILOTED:
        kap = float(khat)
    elif method.endswith("_fixed"):
        kap = KAPPA_FIXED
    else:                                                   # _or
        kap = cs["kappa_or"]
    return kap, clip_n(n_h(cs["eps"], cs["c"], kap, ELL[family(method)]))


def method_keys(m_grid=M_GRID):
    """(record key, method, pilot size m). Piloted methods are run at every m of the grid."""
    keys = []
    for meth in METHODS:
        if meth in PILOTED:
            keys += [(f"{meth}@m{m}", meth, m) for m in m_grid]
        else:
            keys.append((meth, meth, 0))
    return keys


def config(streams):
    return dict(seed=SEED, T=T, streams=streams, delta=DELTA, K=K, k0=K0, J=E.J_FIX, m_grid=list(M_GRID),
                n_min=N_MIN, n_max=N_MAX, pilot_max=PILOT_MAX, cert_max=CERT_MAX, rho=RHO, kap_lo=KAP_LO,
                kap_hi=KAP_HI, kappa_fixed=KAPPA_FIXED, methods=METHODS)


def run_cell(j, streams=S_DEF):
    """All methods on all streams of cell j. Returns the raw record of section 10."""
    cs = cell_setup(j)
    ph, eps, c = cs["ph"], cs["eps"], cs["c"]
    keys = method_keys()
    rec = {key: {f: [] for f in FIELDS} for key, _, _ in keys}
    for s in range(streams):
        vp, Lp, _ = draw(ph, np.random.default_rng([SEED, j, s, 0]), PILOT_MAX)
        vc, Lc, bc = draw(ph, np.random.default_rng([SEED, j, s, 1]), CERT_MAX)
        khat = {m: float(kappa_hat(vp[:m], Lp[:m], eps)[0]) for m in M_GRID}
        done = {}
        for key, meth, m in keys:
            fam = family(meth)
            kap, n = method_size(meth, cs, khat.get(m))
            if (fam, n) not in done:
                done[(fam, n)] = int(certify(vc[:n], Lc[:n], bc[:n], eps, fam, cs["binary"], chunk=1)[0])
            k = done[(fam, n)]
            r = batch_cost(k, n, m, c, ph)
            row = rec[key]
            row["kappa"].append(kap)
            row["n"].append(int(n))
            row["k"].append(k)
            for f in ("audit", "short", "pilot", "cost"):
                row[f].append(float(r[f]))
            row["unsafe"].append(int(r["unsafe"]))
    return dict(j=j, pool=cs["pool"], eps=eps, c=c, n_items=int(ph["N"]), binary=cs["binary"],
                tau_star=cs["tau_star"], kappa_pool=cs["kappa_pool"], kappa_or=cs["kappa_or"],
                n_star=cs["n_star"], n_cap=cs["n_cap"], config=config(streams), methods=rec)


def utc_now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def git_state():
    """Commit and cleanliness of the checkout the code runs from (no paths, no names)."""
    import subprocess
    here = os.path.dirname(os.path.abspath(__file__))
    try:
        head = subprocess.run(["git", "-C", here, "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", here, "status", "--porcelain", "--", "."], capture_output=True, text=True,
                               check=True).stdout.strip() != ""
        return dict(head=head, experiments_dirty=dirty)
    except (OSError, subprocess.CalledProcessError):
        return None


def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def write_json(path, obj, indent=None):
    """Write atomically, so an interrupted run never leaves a truncated file under the final name."""
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(obj, indent=indent, separators=None if indent else (",", ":")) + "\n")
    os.replace(tmp, path)


def _work(args):
    j, streams, raw = args
    t0 = time.time()
    write_json(os.path.join(raw, f"cell-{j}.json"), run_cell(j, streams))
    return j, time.time() - t0


def parse_cells(spec):
    out = []
    for part in spec.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b) + 1)) if b else [int(a)]
    bad = [j for j in out if j not in CELLS]
    if bad:
        raise SystemExit(f"unknown cells {bad}")
    return out


def cmd_run(a):
    cells = parse_cells(a.cells)
    if a.freeze:
        fz = read_json(a.freeze)
        if fz["config"] != config(a.streams) or sorted(cells) != sorted(int(j) for j in fz["cells"]):
            raise SystemExit("cells or configuration differ from freeze.json")
    elif any(j in EVAL for j in cells):
        raise SystemExit("evaluation cells run only from freeze.json (contract sections 5 and 6)")
    raw = os.path.join(a.out, "raw")
    os.makedirs(raw, exist_ok=True)
    todo = []
    for j in cells:
        p = os.path.join(raw, f"cell-{j}.json")
        if os.path.exists(p):
            if not a.resume:
                raise SystemExit(f"{p} exists: use --resume, or move the old run to runs/")
            if read_json(p)["config"] != config(a.streams):
                raise SystemExit(f"{p} was written with another configuration")
            continue
        todo.append(j)
    if a.limit is not None:                                   # used by the --resume test
        todo = todo[:a.limit]
    if not todo:
        return
    procs = min(int(os.environ.get("JEV_PROCS", 6)), len(todo))
    t0, start = time.time(), utc_now()
    with Pool(procs) as pool:
        for j, sec in pool.imap_unordered(_work, [(j, a.streams, raw) for j in todo]):
            print(f"cell {j}: {sec:.1f} s", flush=True)
    wall = time.time() - t0
    print(f"{len(todo)} cells, {procs} workers, {wall:.1f} s wall", flush=True)
    if a.freeze:
        # Run record (the official run comes after the e2-freeze tag). raw/ itself stays
        # free of clock times so that --resume reproduces it byte for byte.
        with open(os.path.join(a.out, "run_log.jsonl"), "a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(dict(start_utc=start, end_utc=utc_now(), cells=todo, procs=procs,
                                    wall_seconds=round(wall, 1), resume=bool(a.resume), git=git_state())) + "\n")


def design_table(cells=EVAL):
    """Section 2 table: truth of each pool and the batch sizes it implies (no method is run)."""
    rows = []
    for j in cells:
        cs = cell_setup(j)
        eps, c = cs["eps"], cs["c"]
        rows.append(dict(j=j, pool=cs["pool"], eps=eps, c=c, tau_star=cs["tau_star"], kappa_pool=cs["kappa_pool"],
                         n_star=cs["n_star"], n_cap=cs["n_cap"],
                         nH_fixed_fs=n_h(eps, c, KAPPA_FIXED, ELL["fs"]),
                         nH_fixed_union=n_h(eps, c, KAPPA_FIXED, ELL["union"]),
                         nH_pool_fs=n_h(eps, c, cs["kappa_or"], ELL["fs"]),
                         nH_pool_union=n_h(eps, c, cs["kappa_or"], ELL["union"])))
    return rows


def cmd_design(a):
    for r in design_table(EVAL + PILOT):
        print(json.dumps(r))


def load_raw(out, cells):
    return {j: read_json(os.path.join(out, "raw", f"cell-{j}.json")) for j in cells}


def pct(x):
    return 100.0 * np.asarray(x, dtype=float) / T


def method_stats(d):
    """Main-table entry of one method in one cell (section 7)."""
    from safety_tables import cp
    cost = pct(d["cost"])
    S = len(cost)
    u = int(np.sum(d["unsafe"]))
    lo, hi = cp(u, S)
    n = np.asarray(d["n"], dtype=float)
    out = dict(cost=float(cost.mean()), ci95_half=float(1.96 * cost.std(ddof=1) / np.sqrt(S)),
               unsafe=u, streams=S, unsafe_cp95=[lo, hi], usable=not lo > DELTA,
               n_median=float(np.median(n)), n_iqr=np.quantile(n, [.25, .75]).tolist(),
               audit=float(pct(d["audit"]).mean()), short=float(pct(d["short"]).mean()),
               pilot=float(pct(d["pilot"]).mean()))
    if d["kappa"][0] is not None:
        kap = np.asarray(d["kappa"], dtype=float)
        out.update(kappa_median=float(np.median(kap)), kappa_iqr=np.quantile(kap, [.25, .75]).tolist())
    return out


def cell_gap(st, fam, main):
    """Primary criterion of one cell (section 7). main is the record key of the method under test."""
    if not st[main]["usable"]:
        return dict(gap=None, win=False, note="method under test unusable")
    ctrl = [st[k]["cost"] for k in FAMILY[fam]["controls"] if st[k]["usable"]]
    if not ctrl:
        return dict(gap=None, win=True, note="no usable control")
    g = st[main]["cost"] - min(ctrl)
    return dict(gap=float(g), win=bool(g <= TOL), note=None)


def family_result(gaps):
    wins = sum(g["win"] for g in gaps.values())
    finite = [g["gap"] for g in gaps.values() if g["gap"] is not None]
    return dict(wins=int(wins), fails=int(len(gaps) - wins), gap_max=max(finite) if finite else None,
                cells_without_gap=[j for j, g in gaps.items() if g["gap"] is None])


def predictions(st, m_star):
    """Section 8. st[j][key] are method statistics; each prediction holds on a strict majority of its cells."""
    fs, un = f"ltt_fs_nh@m{m_star}", f"ltt_nh@m{m_star}"

    def C(j, key):
        return st[j][key]["cost"]

    tests = {
        1: lambda j: abs(C(j, fs) - C(j, "ltt_fs_cap")) <= TOL,
        2: lambda j: st[j][fs]["n_median"] < 5000 and C(j, fs) < C(j, "ltt_fs_cap"),
        3: lambda j: st[j][fs]["n_median"] > 5000 and abs(C(j, fs) - C(j, "ltt_fs")) < abs(C(j, fs) - C(j, "ltt_fs_cap")),
        4: lambda j: C(j, un) < C(j, fs),
        5: lambda j: C(j, fs) < C(j, "ltt_fs_nh_fixed"),
    }
    out = {}
    for p, cells in PRED_CELLS.items():
        per = {str(j): bool(tests[p](j)) for j in cells}
        out[str(p)] = dict(cells=per, holds=int(sum(per.values())), of=len(cells),
                           verdict=bool(sum(per.values()) > len(cells) / 2))
    return out


def reference_rows(cs):
    """Earlier rows quoted for reference only (different seeds, not paired).
    Contract section 7 names the P1 rows `ac`/`ac_fs` of main.json/real.json; those are AC. AC+ is
    `ac2`/`ac2_fs`, whose P1 rows (variants `ac2`, `ac2_fs`) are in adaptive.json. Both are quoted."""
    res = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
    src = "real" if ":" in cs["pool"] else "main"
    out = {}
    for fname, label, key, names in [(src, "AC", "method", ("ac", "ac_fs")),
                                     ("adaptive", "AC+", "variant", ("ac2", "ac2_fs"))]:
        rows = read_json(os.path.join(res, f"{fname}.json"))
        for nm in names:
            hit = [r for r in rows if r.get(key) == nm and r["pop"] == cs["pool"] and r["eps"] == cs["eps"]
                   and r["c"] == cs["c"] and r.get("protocol", "P1") == "P1"]
            if len(hit) != 1:
                out[f"{label}:{nm}"] = None
                continue
            r = hit[0]
            out[f"{label}:{nm}"] = dict(file=f"{fname}.json", cost=float(pct(r["cost"]).mean()),
                                        unsafe=int(sum(r["unsafe_any"])), streams=len(r["cost"]))
    return out


def summarize(raw, m_star, m_grid=M_GRID):
    """summary.json content from raw records of the 16 cells (section 7 and 8)."""
    from safety_tables import bootstrap_difference
    st = {j: {key: method_stats(rec["methods"][key]) for key in rec["methods"]} for j, rec in raw.items()}
    main = {"fs": f"ltt_fs_nh@m{m_star}", "union": f"ltt_nh@m{m_star}"}
    gaps = {fam: {j: cell_gap(st[j], fam, main[fam]) for j in raw} for fam in FAMILY}
    res = {fam: family_result(gaps[fam]) for fam in FAMILY}
    secondary = {fam: {f"m{m}": family_result({j: cell_gap(st[j], fam, f"{FAMILY[fam]['main']}@m{m}") for j in raw})
                       for m in m_grid} for fam in FAMILY}
    for fam in FAMILY:
        secondary[fam]["oracle"] = family_result({j: cell_gap(st[j], fam, FAMILY[fam]["oracle"]) for j in raw})
    paired = {}
    for j, rec in raw.items():
        paired[str(j)] = {}
        for fam in FAMILY:
            a = pct(rec["methods"][main[fam]]["cost"])
            for other in FAMILY[fam]["controls"] + [FAMILY[fam]["oracle"]]:
                paired[str(j)][f"{main[fam]} - {other}"] = bootstrap_difference(a, pct(rec["methods"][other]["cost"]))
    fs = res["fs"]
    gm = fs["gap_max"]
    gmu = res["union"]["gap_max"]
    macros = dict(EpCells=str(len(raw)), EpTol=f"{TOL:g}", EpWins=str(fs["wins"]), EpFails=str(fs["fails"]),
                  EpGapMax="--" if gm is None else f"{gm:.2f}", EpWinsU=str(res["union"]["wins"]),
                  EpFailsU=str(res["union"]["fails"]), EpGapMaxU="--" if gmu is None else f"{gmu:.2f}")
    cells = {str(j): {k: rec[k] for k in ("pool", "eps", "c", "binary", "tau_star", "kappa_pool", "kappa_or",
                                         "n_star", "n_cap")} for j, rec in raw.items()}
    return dict(m_star=m_star, criterion=dict(tol=TOL, family_deciding_wording="fs"), cells=cells,
                table={str(j): st[j] for j in raw},
                gaps={fam: {str(j): g for j, g in gaps[fam].items()} for fam in FAMILY}, result=res,
                wording="near-optimal" if fs["wins"] >= 12 else "order-right-constants-matter",
                predictions=predictions(st, m_star) if set(raw) == set(EVAL) else None,
                paired=paired, secondary=secondary,
                reference={str(j): reference_rows(cell_setup(j)) for j in raw} if set(raw) <= set(EVAL) else None,
                macros=macros)


def pilot_choice(raw, m_grid=M_GRID):
    """m rule of section 5: score(m) = mean over the four LinearRisk configurations of
    (cost(ltt_fs_nh) + cost(ltt_nh)) / 2; m* = the smallest m whose score is within TIE of the best."""
    score = {}
    for m in m_grid:
        per = [(pct(raw[j]["methods"][f"ltt_fs_nh@m{m}"]["cost"]).mean()
                + pct(raw[j]["methods"][f"ltt_nh@m{m}"]["cost"]).mean()) / 2 for j in sorted(raw)]
        score[m] = float(np.mean(per))
    best = min(score.values())
    m_star = min(m for m in m_grid if score[m] - best <= TIE)
    return score, m_star


def cmd_pilot_summary(a):
    raw = load_raw(a.out, PILOT)
    score, m_star = pilot_choice(raw)
    table = {str(j): {key: method_stats(raw[j]["methods"][key]) for key in raw[j]["methods"]} for j in PILOT}
    out = dict(rule="m* = smallest m in the grid with score(m) <= min score + 0.05; "
                    "score(m) = mean over cells 101-104 of (cost(ltt_fs_nh@m) + cost(ltt_nh@m)) / 2, cost = 100 mean(Reg_T)/T",
               score={f"m{m}": s for m, s in score.items()}, m_star=m_star, n_min=N_MIN, table=table,
               cells={str(j): dict(pool=raw[j]["pool"], eps=raw[j]["eps"], c=raw[j]["c"], tau_star=raw[j]["tau_star"],
                                   kappa_pool=raw[j]["kappa_pool"]) for j in PILOT})
    write_json(os.path.join(a.out, "pilot_summary.json"), out, indent=1)
    print(json.dumps(dict(score=out["score"], m_star=m_star)))


def environment():
    return dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                system=platform.system(), release=platform.release(), machine=platform.machine())


def sha256_file(path):
    import hashlib
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def cmd_freeze(a):
    ps_path = os.path.join(a.pilot, "pilot_summary.json")
    ps = read_json(ps_path)
    raw = load_raw(a.pilot, PILOT)
    _, m_star = pilot_choice(raw)
    if m_star != ps["m_star"]:
        raise SystemExit("pilot_summary.json disagrees with the raw pilot records")
    fz = dict(code_commit=a.code_commit, m_star=m_star, n_min=N_MIN, n_max=N_MAX, config=config(S_DEF),
              cells={str(j): dict(pool=CELLS[j][0], eps=CELLS[j][1], c=CELLS[j][2]) for j in EVAL},
              primary=dict(family="fs", main=f"ltt_fs_nh@m{m_star}", tol=TOL, wins_needed=12),
              pilot_summary_sha256=sha256_file(ps_path),
              environment=environment())
    write_json(os.path.join(a.out, "freeze.json"), fz, indent=1)
    print(json.dumps(dict(m_star=m_star)))


def cmd_summary(a):
    fz = read_json(os.path.join(a.out, "freeze.json"))
    raw = load_raw(a.out, EVAL)
    if any(rec["config"] != fz["config"] for rec in raw.values()):
        raise SystemExit("raw records were not written with the frozen configuration")
    sm = summarize(raw, fz["m_star"])
    sm.update(code_commit=fz["code_commit"], freeze_sha256=sha256_file(os.path.join(a.out, "freeze.json")),
              created_utc=utc_now(), git=git_state())
    write_json(os.path.join(a.out, "summary.json"), sm, indent=1)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("design")
    r = sub.add_parser("run")
    r.add_argument("--cells", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--streams", type=int, default=S_DEF)
    r.add_argument("--freeze")
    r.add_argument("--resume", action="store_true")
    r.add_argument("--limit", type=int)
    sub.add_parser("pilot-summary").add_argument("--out", required=True)
    f = sub.add_parser("freeze")
    f.add_argument("--pilot", required=True)
    f.add_argument("--out", required=True)
    f.add_argument("--code-commit", required=True)
    sub.add_parser("summary").add_argument("--out", required=True)
    a = ap.parse_args(argv)
    {"design": cmd_design, "run": cmd_run, "pilot-summary": cmd_pilot_summary, "freeze": cmd_freeze,
     "summary": cmd_summary}[a.cmd](a)


if __name__ == "__main__":
    main()
