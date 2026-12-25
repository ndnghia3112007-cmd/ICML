"""Numbers in the text that come from formulas or from stored results, not from a run of their own.

    python3 experiments/text_numbers.py           # from paper/: writes results/text-20261222/summary.json
    python3 experiments/text_numbers.py check     # recomputes and compares with the stored file

render_macros.py copies the macros into results/macros_studies.tex. No simulation is run.

1. Bounds (macros \\Bh...): from which horizon do the bounds say something at the parameters of the
   pools? Formulas are evaluated at the 14 cells of E2 whose pool slope kappa is defined
   (CLINC150/BGE has tau* = 1), with fbar = 1, delta = .05 and block length B = 100:
       upper(T)   the whole right-hand side of thm:upper, with the bound on its burn-in t_0,
       lower(T)   the bound of thm:lower,
       n*(T), A   the batch size of prop:offline and its condition A <= n* <= T.
   The grid is K = max(ceil(sqrt(T)), ceil(2/rho)) and J = ceil(log2(T)/2), as the theorem asks. The
   margin width rho of a pool is not known, so two values are used: .05, the width over which kappa is
   measured, and eps/(16 kappa), the width on the lower-bound instances.
   T_use is the smallest horizon at which upper(T) is below C* T, the cost of deferring every item, and
   T_adaptive the same for the whole right-hand side of thm:adaptive(b) with kappa-bar = kappa, and
   T_one the same for thm:one-run with the cap N = T and the guess kappa-hat = kappa, T_one_off the
   larger of the two horizons for a guess of kappa/10 and of 10 kappa.
2. Matched certificates (macros \\Mc...): cost of the capped batch over the cost of full feedback,
   both with the union certificate, in the six columns of tab:real, and the number of columns in
   which the capped FS batch is cheaper than that reference. Also the smallest and largest cost in
   these columns of AC, full feedback and the capped batch, all with the union certificate.
3. Same test on both sides (macros \\McIn..., \\McOut...): ratios of tab:price for the batch of n_H(T)
   labels at T = 10^6 when batch and reference use the same e-process, over the columns in which some
   threshold is unsafe (largest safe coverage below 1), and in the one column where every threshold is safe.
4. Unsafe streams in E3 (macros \\UnMax...): the largest count over all methods, cells and horizons, its
   95% Clopper-Pearson interval as stored by run_e3.py, and the number of counts it is the largest of.
"""
import hashlib
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
E2 = os.path.join(RES, "e2-batchrule-20261210", "summary.json")
GS = os.path.join(RES, "guess-slope-20261223", "summary.json")
E3 = os.path.join(RES, "e3-horizon-20261212", "summary.json")
MR = os.path.join(RES, "matched-reference-20261222")
OUT = os.path.join(RES, "text-20261222")
DELTA, B, FBAR = .05, 100, 1.


def grid(T, rho):
    return max(math.ceil(math.sqrt(T)), math.ceil(2 / rho)), max(1, math.ceil(math.log2(T) / 2))


def lbar(T, rho):
    K, J = grid(T, rho)
    return math.log(2 * K * T ** 2 * J / DELTA)


def burn(eps, kap, rho, lb):                                  # A-bullet
    return max(784 * eps * lb / (kap * rho) ** 2, 52 * lb / (kap * rho))


def audit_mass(t, g):
    """Lower bound on Q_t, the sum over s <= t of min(1, g s^(-1/3)): integral minus its part on [0, 1]."""
    full = min(t, g ** 3)                                      # rounds audited with probability 1
    return full + 1.5 * g * (t ** (2 / 3) - full ** (2 / 3)) - max(1., 1.5 * g)


def burn_in(eps, kap, rho, lb, g):
    """t_0 of the proof: the first t with 7 sqrt(eps lb / Q_t) + 13 lb / Q_t <= kap rho / 2."""
    a, b = 13 * lb, 7 * math.sqrt(eps * lb)
    Q = (2 * a / (math.sqrt(b * b + 2 * a * kap * rho) - b)) ** 2
    lo, hi = 1., 1e30
    for _ in range(200):
        m = math.sqrt(lo * hi)
        lo, hi = (lo, m) if audit_mass(m, g) >= Q else (m, hi)
    return math.ceil(hi)


def upper(T, eps, kap, c, rho):
    """Right-hand side of the upper bound: (leading term, everything)."""
    lb, K = lbar(T, rho), grid(T, rho)[0]
    g = (3.5 * FBAR / kap * math.sqrt(eps * lb) / c) ** (2 / 3)
    t0 = burn_in(eps, kap, rho, lb, g)
    lead = 11 * c ** (1 / 3) * (FBAR / kap) ** (2 / 3) * (eps * lb) ** (1 / 3) * T ** (2 / 3)
    rest = (14 * FBAR / kap * math.sqrt(eps * lb * T) + FBAR * T / K + t0 + 2 + (1 + c) * B
            + 13 * FBAR * lb / kap * (1 + math.log(T) + 3 * T ** (1 / 3) / g))
    return lead, lead + rest


def adaptive(eps, kap, c, rho):
    """Right-hand side of thm:adaptive(b) with kappa-bar = kappa, as a function of T, and its T_0 = 2^(j_0 + 2) - 2."""
    def epoch(j):                                              # log term and lower bound on the audit mass of epoch j
        H = 2. ** (j + 1)
        K, J = math.ceil(FBAR * math.sqrt(H / eps)), math.ceil((j + 1) / 2)
        lb = math.log(2 * K * H ** 2 * J * (j + 1) * (j + 2) / DELTA)
        return lb, max(audit_mass(H, (9 * math.sqrt(eps * lb) / c) ** (2 / 3)), 1e-9)
    late = [j for j in range(140) for lb, Q in [epoch(j)] if 7 * math.sqrt(eps * lb / Q) + 13 * lb / Q > .7 * kap * rho]
    T0 = 2. ** (max(late, default=-1) + 3) - 2

    def rhs(T):
        lb = epoch(max(0, math.ceil(math.log2(T + 2)) - 2))[0]
        return (23 * (c * eps * lb) ** (1 / 3) * (FBAR / kap) ** (2 / 3) * T ** (2 / 3)
                + 45 * FBAR / kap * math.sqrt(eps * lb * T)
                + (1 + c) * (T0 + (B + 4) * math.log2(T + 1) + 2 ** (1 + math.sqrt(FBAR / (2 * kap)))))
    return rhs, T0


def one_run(T, eps, kap, c, rho, x=1.):
    """Right-hand side of thm:one-run at cap N = T and guess x kappa."""
    K, J = grid(T, rho)
    lb = math.log(4 * K * T ** 3 * J / DELTA)
    root = FBAR / kap * math.sqrt(eps * lb)
    g = (3.5 * root / (c * x)) ** (2 / 3)
    return ((10.5 * root / math.sqrt(g) + 1.5 * c * g) * T ** (2 / 3) + 14 * root * math.sqrt(T) + FBAR * math.sqrt(T)
            + 13 * FBAR * lb / kap * (1 + math.log(T) + 3 * T ** (1 / 3) / g) + burn_in(eps, kap, rho, lb, g) + 2 + (1 + c) * B)


def lower(T, eps, kap, c):
    ce, ld = min(c, 1.), math.log(1 / (4 * DELTA))
    if T < 12 * ce * kap * ld / eps ** 2:
        raise SystemExit("horizon below the range of the lower bound")
    return (ce * eps * ld) ** (1 / 3) * kap ** (-2 / 3) * T ** (2 / 3) / 7


def n_star(T, eps, kap, c, rho):
    return math.ceil((3.5 * FBAR / kap * math.sqrt(eps * lbar(T, rho)) * T / c) ** (2 / 3))


def dn(v, d):                                                 # ranges are rounded outwards
    return f"{math.floor(v * 10 ** d + 1e-9) / 10 ** d:.{d}f}"


def up(v, d):
    return f"{math.ceil(v * 10 ** d - 1e-9) / 10 ** d:.{d}f}"


def smallest(ok, lo=1e2, hi=1e18):
    """Smallest T (three digits) from which ok(T) holds at every larger T of a fine grid."""
    ts = [lo * 10 ** (k / 200) for k in range(int(200 * math.log10(hi / lo)) + 1)]
    bad = [t for t in ts if not ok(t)]
    a, b = (max(bad), max(bad) * 10 ** (1 / 200)) if bad else (lo, lo)
    if b >= hi:
        raise SystemExit("no horizon below the search limit")
    for _ in range(40):
        m = math.sqrt(a * b)
        a, b = (a, m) if ok(m) else (m, b)
    return b


def bounds():
    with open(E2, "rb") as f:
        raw = f.read()
    cells = {}
    for j, x in json.loads(raw)["cells"].items():
        if x["kappa_pool"] is None:
            continue
        eps, kap, c, C = x["eps"], x["kappa_pool"], x["c"], x["tau_star"]
        r = dict(pool=x["pool"], eps=eps, c=c, kappa=kap, coverage=C,
                 lower_pct=100 * lower(1e5, eps, kap, c) / 1e5,
                 leading_pct=100 * upper(1e5, eps, kap, c, .05)[0] / 1e5)
        for name, rho in (("rho_slice", .05), ("rho_hard", eps / (16 * kap))):
            r[name] = dict(
                rho=rho, T_use=smallest(lambda T: upper(T, eps, kap, c, rho)[1] <= C * T),
                T_adaptive=smallest(lambda T, f=adaptive(eps, kap, c, rho)[0]: f(T) <= C * T),
                T_batch=smallest(lambda T: burn(eps, kap, rho, lbar(T, rho)) <= n_star(T, eps, kap, c, rho) <= T))
        cells[j] = r
    with open(GS, "rb") as f:                                        # thm:one-run on the 17 cells of tab:price-main
        raw_gs = f.read()
    gs, one, rho = json.loads(raw_gs), {}, .05
    for key in gs["cells"]:
        j, c = key.split("|")
        eps, C = {(x["eps"], x["coverage"]) for x in cells.values() if x["kappa"] == gs["kappa"][j]}.pop()
        kap, c = gs["kappa"][j], float(c)
        one[key] = dict(eps=eps, kappa=kap, coverage=C,
                        T_one=smallest(lambda T: one_run(T, eps, kap, c, rho) <= C * T),
                        T_one_off=max(smallest(lambda T: one_run(T, eps, kap, c, rho, x) <= C * T) for x in (.1, 10.)))
    lo = lambda f: min(map(f, cells.values()))
    hi = lambda f: max(map(f, cells.values()))
    big = lambda s: f"{int(s):,}".replace(",", "{,}") if float(s) >= 1000 else s
    use, bat = lambda k: (lambda r: r[k]["T_use"] / 1e9), lambda k: (lambda r: r[k]["T_batch"] / 1e9)
    ada = lambda k: (lambda r: r[k]["T_adaptive"] / 1e9)
    macros = dict(
        BhUseLo=dn(100 * lo(use("rho_slice")), 1), BhUseHi=up(10 * hi(use("rho_slice")), 0),   # units 1e7, 1e8
        BhAdLo=dn(10 * lo(ada("rho_slice")), 1), BhAdHi=up(hi(ada("rho_slice")), 1),            # units 1e8, 1e9
        BhOneLo=dn(min(r["T_one"] for r in one.values()) / 1e7, 1),                             # units 1e7, 1e9
        BhOneHi=up(max(r["T_one"] for r in one.values()) / 1e9, 1),
        BhOneOffHi=up(max(r["T_one_off"] for r in one.values()) / 1e10, 1),                     # unit 1e10
        BhBatchLo=dn(lo(bat("rho_slice")), 1), BhBatchHi=up(hi(bat("rho_slice")), 0),
        BhUseHardLo=dn(lo(use("rho_hard")), 1), BhUseHardHi=up(hi(use("rho_hard")), 0),
        BhLowLo=dn(lo(lambda r: r["lower_pct"]), 2), BhLowHi=up(hi(lambda r: r["lower_pct"]), 2),
        BhLeadLo=dn(lo(lambda r: r["leading_pct"]), 0), BhLeadHi=up(hi(lambda r: r["leading_pct"]), 0))
    return dict(source={"results/e2-batchrule-20261210/summary.json": hashlib.sha256(raw).hexdigest(),
                        "results/guess-slope-20261223/summary.json": hashlib.sha256(raw_gs).hexdigest()},
                delta=DELTA, block=B, cells=cells, one_run=one, macros=macros)


def matched():
    """Full feedback, capped union batch and capped FS batch in the six columns of tab:real (P1, c = .3)."""
    rows, source = [], {}
    for name in ("real.json", "real_dbl.json", "main.json", "horizon_dbl.json"):
        with open(os.path.join(RES, name), "rb") as f:
            raw = f.read()
        source["results/" + name] = hashlib.sha256(raw).hexdigest()
        rows += [(name, r) for r in json.loads(raw)]
    pools = [(p, .03) for p in ("banking77:tfidf", "banking77:bge", "clinc150:tfidf", "clinc150:bge", "civil:tfidf")]
    table = {}
    for pop, eps in pools + [("router", .05)]:
        cost = {}
        for m in ("ac", "full", "ltt_cap", "ltt_fs_cap"):
            hit = [r for _, r in rows if (r["pop"], r["eps"], r["c"], r["T"], r["method"]) == (pop, eps, .3, 100000, m)
                   and r.get("protocol", "P1") == "P1"]
            if len(hit) != 1:
                raise SystemExit(f"{len(hit)} rows for {pop} {m}")
            cost[m] = 100 * sum(hit[0]["cost"]) / len(hit[0]["cost"]) / 100000
        table[f"{pop} {eps}"] = dict(cost, ratio=cost["ltt_cap"] / cost["full"])
    ratios = [x["ratio"] for x in table.values()]
    macros = dict(McRatioLo=f"{min(ratios):.1f}", McRatioHi=f"{max(ratios):.1f}", McCols=str(len(table)),
                  McFsCheaper=str(sum(x["ltt_fs_cap"] < x["full"] for x in table.values())))
    for m, name in (("ac", "McAc"), ("full", "McFull"), ("ltt_cap", "McCap")):     # rounded as in tab:real
        macros[name + "Lo"], macros[name + "Hi"] = (f"{f(x[m] for x in table.values()):.2f}" for f in (min, max))
    return dict(source=source, columns=table, macros=macros)


def same_test():
    """n_H(T) labels against full feedback at T = 10^6, both with the e-process (union rule, FS rule)."""
    with open(os.path.join(MR, "summary.json"), "rb") as f:
        raw = f.read()
    source, sm = {"results/matched-reference-20261222/summary.json": hashlib.sha256(raw).hexdigest()}, json.loads(raw)
    cols = {}
    for name in sorted(sm["raw_sha256"]):
        with open(os.path.join(MR, "raw", name), "rb") as f:
            raw = f.read()
        source["results/matched-reference-20261222/raw/" + name] = hashlib.sha256(raw).hexdigest()
        rec = json.loads(raw)
        cols[str(rec["column"])] = dict(pool=rec["pool"], eps=rec["eps"], coverage=rec["coverage_star"],
                                        **{k: sm["ratio"][f"{rec['column']}|1000000|{m}"]["ratio"]
                                           for k, m in (("union", "nh_union"), ("fs", "nh_fse"))})
    inner = [x for x in cols.values() if x["coverage"] < 1]
    outer = [x for x in cols.values() if x["coverage"] >= 1]
    if len(outer) != 1:
        raise SystemExit(f"{len(outer)} columns in which every threshold is safe")
    macros = dict(McInCols=str(len(inner)), McOutU=f"{outer[0]['union']:.1f}", McOutFs=f"{outer[0]['fs']:.1f}")
    for tag, keys in (("", ("union", "fs")), ("U", ("union",)), ("Fs", ("fs",))):
        v = [x[k] for x in inner for k in keys]
        macros[f"McIn{tag}Lo"], macros[f"McIn{tag}Hi"] = f"{min(v):.1f}", f"{max(v):.1f}"
    return dict(source=source, columns=cols, macros=macros)


def e3_unsafe():
    with open(E3, "rb") as f:
        raw = f.read()
    rows = [dict(cell=j, method=m, T=T, unsafe=x["unsafe"], streams=x["streams"], ci=x["unsafe_cp95"])
            for j, ms in json.loads(raw)["table"].items() for m, hs in ms.items() for T, x in hs.items()]
    top = max(rows, key=lambda r: r["unsafe"])
    if len({r["streams"] for r in rows}) != 1:
        raise SystemExit("unequal numbers of streams")
    macros = dict(UnMaxPct=f"{100 * top['unsafe'] / top['streams']:.1f}", UnMaxCount=str(len(rows)),
                  UnMaxLo=f"{100 * top['ci'][0]:.1f}", UnMaxHi=f"{100 * top['ci'][1]:.1f}")
    return dict(source={"results/e3-horizon-20261212/summary.json": hashlib.sha256(raw).hexdigest()},
                largest=[r for r in rows if r["unsafe"] == top["unsafe"]], macros=macros)


def cross():
    """One run of alg:ac (union, guess = slope) against the cheapest batch of the price runs. The two sides use different streams,
    so there is no paired interval. Also the largest counts of unsafe streams of tab:price-main, binomial batches apart."""
    source, sm = {}, {}
    for name in ("label-price-20261222", "hard-pools-20261223", "guess-slope-20261223"):
        with open(os.path.join(RES, name, "summary.json"), "rb") as f:
            raw = f.read()
        source[f"results/{name}/summary.json"], sm[name] = hashlib.sha256(raw).hexdigest(), json.loads(raw)
    price = {k: x for name in ("label-price-20261222", "hard-pools-20261223") for k, x in sm[name]["grids"]["2000"]["cells"].items()}
    runs, table, macros = sm["guess-slope-20261223"]["cells"], {}, {}
    for tag, T in zip("ABCD", ("100000", "300000", "1000000", "3000000")):
        rows = {}
        for key, x in runs.items():
            best = price[f"{key}|{T}|best"]
            rows[key] = dict(test=best["test"], batch=best["cost"], right=x[T]["1"]["points"] / best["cost"],
                             any=max(x[T][m]["points"] for m in ("0.1", "0.2", "1", "5", "10")) / best["cost"])
        table[T] = rows
        for name, k in (("Right", "right"), ("Any", "any")):
            v = [x[k] for x in rows.values()]
            macros[f"Xb{name}{tag}Lo"], macros[f"Xb{name}{tag}Hi"] = f"{min(v):.1f}", f"{max(v):.1f}"
    own = [k for k in price if "|".join(k.split("|")[:2]) in runs]
    counts = {(k, side): price[k][q] for k in own for side, q in (("batch", "unsafe"), ("full", "ref_unsafe"))
              if k.split("|")[3] in ("U", "F", "best")}
    binom = {k: n for k, n in counts.items() if k[1] == "batch" and price[k[0]].get("test") == "B"}
    other = {k: n for k, n in counts.items() if k not in binom}
    other_max = max(list(other.values()) + [y["unsafe"] for x in runs.values() for h in x.values() for y in h.values()])
    bp = [price[f"{key}|3000000|onebet"]["cost"] / price[f"{key}|3000000|F"]["cost"] for key in runs]     # same streams
    ell, N, K, J = math.log(2000 / DELTA), 4e6, 2000, 20
    ratio = (3.5 * math.sqrt(3 * math.log(4 * K * N ** 3 * J / DELTA) / ell)) ** (2 / 3)
    macros.update(XbUnsafeBin=str(max(binom.values())), XbUnsafeOther=str(other_max), XbScale=f"{ratio:.0f}",
                  XbBpacDLo=f"{min(bp):.1f}", XbBpacDHi=f"{max(bp):.1f}")
    return dict(source=source, table=table, scale_ratio=ratio, macros=macros)


def compute():
    parts = dict(bounds=bounds(), matched=matched(), same_test=same_test(), e3_unsafe=e3_unsafe(), cross=cross())
    return dict(description="see experiments/text_numbers.py", **parts,
                macros={k: v for x in parts.values() for k, v in x["macros"].items()})


def main():
    new, path = compute(), os.path.join(OUT, "summary.json")
    if sys.argv[1:] == ["check"]:
        with open(path, encoding="utf-8") as f:
            old = json.load(f)
        same = old["macros"] == new["macros"] and all(
            old[k]["source"] == new[k]["source"] for k in new if k not in ("description", "macros"))
        print("PASS" if same else "FAIL")
        return 0 if same else 1
    os.makedirs(OUT, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(new, f, indent=1)
        f.write("\n")
    for j, r in new["bounds"]["cells"].items():
        print(j, r["pool"], r["eps"], r["c"], f"{r['lower_pct']:.3f} {r['leading_pct']:.1f}",
              *(f"{k}: rho={r[k]['rho']:.4f} T_use={r[k]['T_use']:.3g} T_batch={r[k]['T_batch']:.3g}" for k in ("rho_slice", "rho_hard")))
    for k, x in new["matched"]["columns"].items():
        print(k, {a: round(v, 3) for a, v in x.items()})
    for k, x in new["same_test"]["columns"].items():
        print(k, x)
    for r in new["e3_unsafe"]["largest"]:
        print(r)
    print(new["macros"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
