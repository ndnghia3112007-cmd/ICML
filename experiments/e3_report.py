"""Reports of the E3 run, from results/e3-horizon-20261212/summary.json. Nothing here changes a result.

    python3 experiments/e3_report.py show         # result tables, to stdout
    python3 experiments/e3_report.py paper        # paper_macros.json and results/tables/e3_{fs,union,epochs,pred}.tex
    python3 experiments/e3_report.py explore      # explore/w_bootstrap.json; exploratory, after the official run
    python3 experiments/e3_report.py environment  # environment.txt; run on the machine of the official run
    python3 experiments/e3_report.py manifest     # manifest.json: SHA-256 of every file; run last
"""
import argparse
import hashlib
import json
import math
import os

import numpy as np

import e2_report as R
import run_e2 as R2
import run_e3 as R3

HERE = os.path.dirname(os.path.abspath(__file__))
NAME = "e3-horizon-20261212"
OUT = os.path.join(HERE, "..", "results", NAME)
TS = [str(T) for T in R3.T_GRID]
ROLES = ("dbl", "t0", "known", "cap", "nstar", "dbl_nstar", "ac")
METHOD = {"fs": dict(dbl="ltt_fs_nh_dbl", t0="ltt_fs_nh_t0", known="ltt_fs_nh_known", cap="ltt_fs_cap",
                     nstar="ltt_fs", dbl_nstar="ltt_fs_dbl", ac="ac2_fs"),
          "union": dict(dbl="ltt_nh_dbl", t0="ltt_nh_t0", known="ltt_nh_known", cap="ltt_cap",
                        nstar="ltt", dbl_nstar="ltt_dbl", ac="ac2")}
LABEL = {"dbl": "Doubling, rule size $n_H$", "t0": "One batch, $n_H(T_0)$", "known": "One batch, $n_H(T)$ ($T$ known)",
         "cap": "Capped batch, $5{,}000$", "nstar": "One batch, $n^\\star(T_0)$", "dbl_nstar": "Doubling, $n^\\star$",
         "ac": "\\ACtwo"}
MAIN_ROLES = ("ac", "dbl_nstar", "nstar", "t0", "cap", "dbl", "known")  # by largest FS W; "known" last: it knows T
MAIN_LABEL = {"dbl": "Doubling, $n_H$", "known": "One batch, $n_H(T)$"}


def load():
    sm = R2.read_json(os.path.join(OUT, "summary.json"))
    if sm["freeze_sha256"] != R2.sha256_file(os.path.join(OUT, "freeze.json")):
        raise SystemExit("summary.json does not match freeze.json")
    return sm


def cell_name(c):
    return f"{R.LABEL[c['pool']]}, $\\eps={100 * c['eps']:g}\\%$, $c={c['c']:g}$"


def rows(sm, fam):
    """Appendix rows: cost at the five horizons, unsafe streams in brackets, and W. Bold: cheapest usable of all 14."""
    L = []
    for n, (j, c) in enumerate(sm["cells"].items()):
        if n:
            L.append("\\midrule")
        L.append(f"\\multicolumn{{7}}{{l}}{{\\emph{{{cell_name(c)}}}}}\\\\")
        for role in ROLES:
            m = METHOD[fam][role]
            cells = []
            for T in TS:
                x = R.cost_cell(sm["table"][j][m][T])
                cells.append(f"\\textbf{{{x}}}" if sm["best"][j][T] and sm["best"][j][T]["method"] == m else x)
            w = sm["W"][j][m]
            W = R3.ceil1(w["W"]) if w["usable"] else "--"
            L.append(f"{LABEL[role]}{'-FS' if fam == 'fs' and role == 'ac' else ''} & " + " & ".join(cells) + f" & {W}\\\\")
    return "\n".join(L) + "\n"


def main_rows(sm):
    """Section-6 rows: the factor W per cell (FS) and the largest union W, each with the most unsafe streams at any
    horizon in brackets. Bold: usable and W at most the tolerance of the contract."""
    def entry(js, m):
        w = [sm["W"][j][m] for j in js]
        if not all(x["usable"] for x in w):
            return "--"
        top = max(x["W"] for x in w)
        k = max(sm["table"][j][m][T]["unsafe"] for j in js for T in TS)
        s = R3.ceil1(top) + (f"\\,\\textcolor{{cBad}}{{[{k}]}}" if k else "")
        return f"\\textbf{{{s}}}" if top <= R3.TOL else s
    L = []
    for role in MAIN_ROLES:
        if role == "known":
            L.append("\\midrule")
        fs, un = METHOD["fs"][role], METHOD["union"][role]
        L.append(f"{MAIN_LABEL.get(role, LABEL[role])} & " + " & ".join(entry([j], fs) for j in sm["cells"])
                 + f" & {entry(list(sm['cells']), un)}\\\\")
    return "\n".join(L) + "\n"


def epochs(j, rec, m):
    """Per epoch of doubling method m in cell j: first round, pooled size, median certified index, share of
    streams certifying nothing, and mean shortfall per round (x100). The closed-form cost at every T is
    recomputed from the same indices and must equal the raw record."""
    ph = R3.cell_setup(int(j))["ph"]
    k = np.asarray(rec["methods"][m]["k"])
    g = np.vectorize(lambda i: R3.gap(ph, i))(k)
    sc = rec["schedules"][m]
    for T in R3.T_GRID:
        rounds = np.array([max(min(st + ln, T) - st, 0) for st, ln, _, _ in sc])
        if np.abs(g @ rounds - np.asarray(rec["methods"][m]["short"][str(T)])).max() > 1e-6:
            raise SystemExit(f"epoch shortfall does not match raw: cell {j}, {m}, T={T}")
    return [dict(start=int(st), end=int(st + ln), n=n, k=float(np.median(k[:, i])), zero=float((k[:, i] == 0).mean()),
                 short=float(100 * g[:, i].mean())) for i, (st, ln, _, n) in enumerate(sc)]


def load_batch(sm):
    return {j: R2.read_json(os.path.join(OUT, "raw", f"cell-{j}-batch.json")) for j in sm["cells"]}


def thousands(n):
    return f"{n:,}".replace(",", "{,}")


def paper_macros(sm, ep):
    """Extra macros for section 7 and the appendix; the wording itself uses only summary["macros"]."""
    first = {j: next(i for i, e in enumerate(es) if e["k"] > 0) for j, es in ep.items()}  # epochs with median k = 0
    dbl = METHOD["fs"]["dbl"]
    share = []
    for j in sm["cells"]:
        x = sm["table"][j][dbl][str(sm["W"][j][dbl]["at_T"])]
        share.append(100 * x["short"] / x["cost"])
    worst = {m: max(sm["W"][j][m]["W"] for j in sm["cells"]) for m in R3.METHODS}
    rest = min(w for m, w in worst.items() if m not in R3.ONLINE)
    if max(worst[m] for m in R3.ONLINE) >= rest:
        raise SystemExit("AC+ no longer has the two smallest worst-case factors")
    robust = {m: sum(w[m]["usable"] and w[m]["W"] <= R3.TOL for w in sm["W"].values()) for m in R3.METHODS}
    pr = sm["predictions"]
    g = sm["gate"]
    return dict(HzStreams=str(R3.S_DEF), HzMethods=str(len(R3.METHODS)),
                HzEpochLo=str(min(first.values())), HzEpochHi=str(max(first.values())),
                HzRoundLo=thousands(min(ep[j][i]["start"] for j, i in first.items())),
                HzRoundHi=thousands(max(ep[j][i]["start"] for j, i in first.items())),
                HzShortLo=str(math.floor(min(share))), HzShortHi=str(math.ceil(max(share))),
                HzRestW=f"{math.floor(10 * rest) / 10:.1f}",
                HzDblStarW=R3.ceil1(worst["ltt_fs_dbl"]), HzDblStarWU=R3.ceil1(worst["ltt_dbl"]),
                HzCapW=R3.ceil1(worst["ltt_fs_cap"]),
                HzTzRobust=str(robust["ltt_fs_nh_t0"]), HzCapRobust=str(robust["ltt_fs_cap"]),
                HzFreeMax=str(max(r for m, r in robust.items() if not m.endswith("_known"))),
                HzPredHeld=str(sum(p["verdict"] for p in pr.values())), HzPredAll=str(len(pr)),
                HzGateN=str(g["comparisons"]), HzGateZ=R3.ceil1(g["max_abs_z"]),
                HzUnsafeMax=str(max(sm["table"][j][m][T]["unsafe"] for j in sm["cells"] for m in R3.METHODS for T in TS)))


def epoch_rows(sm, ep):
    L = []
    for n, (j, c) in enumerate(sm["cells"].items()):
        if n:
            L.append("\\midrule")
        es = ep[j]
        L.append(f"{cell_name(c)} & $n$ & " + " & ".join(thousands(e["n"]) for e in es) + "\\\\")
        L.append(" & certify nothing (\\%) & " + " & ".join(f"{100 * e['zero']:.1f}" for e in es) + "\\\\")
        L.append(" & shortfall per round ($\\times100$) & " + " & ".join(f"{e['short']:.1f}" for e in es) + "\\\\")
    return "\n".join(L) + "\n"


PRED = {"1": "The batch for $T_0$ has its largest factor at $T=10^4$, not at $10^6$",
        "2": "Doubling with $n_H$, FS: factor at most $2$",
        "3": "Doubling with $n_H$ is cheaper than doubling with $n^\\star$ at all five $T$ (FS)",
        "4": "\\ACtwo-FS: factor above $2$",
        "5": "From $T=3\\cdot10^5$ to $10^6$ the cost of the capped batch falls by under $20\\%$, and that of doubling with "
             "$n_H$ and of \\ACtwo-FS by over $20\\%$ (FS)",
        "6": "TicketWorkflow: doubling with $n_H$ has a smaller factor with union testing than with FS"}


def pred_rows(sm):
    return "\n".join(f"{i} & {PRED[i]} & {p['holds']}/{p['of']} & {'held' if p['verdict'] else 'failed'}\\\\"
                     for i, p in sm["predictions"].items()) + "\n"


def cmd_paper(a):
    sm = load()
    batch = load_batch(sm)
    ep = {j: epochs(j, batch[j], METHOD["fs"]["dbl"]) for j in sm["cells"]}
    macros = paper_macros(sm, ep)
    boot_path = os.path.join(OUT, "explore", "w_bootstrap.json")
    boot = R2.read_json(boot_path)
    if boot["summary_sha256"] != R2.sha256_file(os.path.join(OUT, "summary.json")):
        raise SystemExit("explore/w_bootstrap.json does not match summary.json")
    x = boot["cells"]["1"]["ac2_fs"]
    macros.update(HzAcBootW=f"{x['W']:.2f}", HzAcBootLo=f"{x['ci95'][0]:.2f}", HzAcBootHi=f"{x['ci95'][1]:.2f}")
    out = dict(note="Extra \\Hz macros for section 7 and appendix C, derived from summary.json and raw/.",
               summary_sha256=R2.sha256_file(os.path.join(OUT, "summary.json")),
               explore_sha256=R2.sha256_file(boot_path), exploratory=["HzAcBootW", "HzAcBootLo", "HzAcBootHi"],
               macros=macros,
               epochs={m: {j: epochs(j, batch[j], m) for j in sm["cells"]}
                       for m in ("ltt_fs_nh_dbl", "ltt_nh_dbl", "ltt_fs_dbl")})
    R.write_text(os.path.join(OUT, "paper_macros.json"), json.dumps(out, indent=1) + "\n")
    for fam in ("fs", "union"):
        R.write_text(os.path.join(R.TAB, f"e3_{fam}.tex"), rows(sm, fam))
    R.write_text(os.path.join(R.TAB, "e3_main.tex"), main_rows(sm))
    R.write_text(os.path.join(R.TAB, "e3_epochs.tex"), epoch_rows(sm, ep))
    R.write_text(os.path.join(R.TAB, "e3_pred.tex"), pred_rows(sm))
    print(json.dumps(macros))


def cmd_show(a):
    sm = load()
    raw, _ = R3.load_raw(OUT, R3.EVAL)
    batch = load_batch(sm)
    g = R2.read_json(os.path.join(OUT, "gate.json"))
    print("gate:", {k: g[k] for k in ("comparisons", "earlier", "over3", "over4", "zero_se", "passed", "max_abs_z")})
    print("z > 3:", [r for r in g["rows"] if r["z"] is None or abs(r["z"]) > 3])
    print("checks:", json.dumps(sm["checks"]))
    print("result:", json.dumps(sm["result"]), "\nwording:", sm["wording"])
    print("predictions:", json.dumps(sm["predictions"]))
    print("macros:", json.dumps(sm["macros"]))
    for j, c in sm["cells"].items():
        print(f"\n### cell {j}: {c}\n\n| method | " + " | ".join(TS) + " | W | at T | usable |\n|" + "---|" * 9)
        for m in R3.METHODS:
            w = sm["W"][j][m]
            cs = []
            for T in TS:
                x = sm["table"][j][m][T]
                mark = "**" if sm["best"][j][T] and sm["best"][j][T]["method"] == m else ""
                cs.append(f"{mark}{x['cost']:.2f}{mark}" + (f" [{x['unsafe']}]" if x["unsafe"] else ""))
            print(f"| `{m}` | " + " | ".join(cs) + f" | {w['W']:.2f} | {w['at_T']} | {w['usable']} |")
        print("label / shortfall split:")
        for m in ("ltt_fs_nh_dbl", "ltt_fs_nh_known", "ltt_fs_nh_t0", "ltt_fs_cap", "ac2_fs", "ltt_nh_dbl", "ac2"):
            print(f"  {m}: " + "; ".join(f"T={T} {sm['table'][j][m][T]['label_cost']:.2f}+{sm['table'][j][m][T]['short']:.2f}"
                                         for T in TS))
        for m in ("ltt_fs_nh_dbl", "ltt_nh_dbl", "ltt_fs_dbl"):
            k = np.asarray(batch[j]["methods"][m]["k"])
            print(f"  median k by epoch, {m}: {np.median(k, axis=0).tolist()}; n: {[e[3] for e in batch[j]['schedules'][m]]}")
        print(f"  tau*={batch[j]['tau_star']:.3f}, kappa={batch[j]['kappa_pool']:.3f}, n*={batch[j]['n_star']}")
        print("  price dbl/known:", {f: {T: round(x, 2) for T, x in sm["horizon_price"][f]["cells"][j]["dbl_over_known"].items()}
                                     for f in ("fs", "union")})
        print("  known W:", {f: round(sm["horizon_price"][f]["cells"][j]["known_W"], 2) for f in ("fs", "union")},
              " drop 3e5->1e6:", {m: round(v, 3) for m, v in sm["relative_drop_3e5_1e6"][j].items()})
        print("  floors:", {m: round(v, 2) for m, v in sm["floors"][j].items()})


def cmd_explore(a, reps=10_000, seed=20261216):
    """Exploratory, not in the contract: percentile bootstrap over streams of the factor W. Batch methods share
    their streams, and the two AC+ methods share seeds across T, so each group is resampled with one index."""
    sm = load()
    raw, _ = R3.load_raw(OUT, R3.EVAL)
    out = {}
    for j in sm["cells"]:
        rng = np.random.default_rng([seed, int(j)])
        S = R3.S_DEF
        idx = {"batch": rng.integers(0, S, (reps, S)), "online": rng.integers(0, S, (reps, S))}
        use = [m for m in R3.METHODS if sm["W"][j][m]["usable"]]
        mean = np.empty((len(use), len(R3.T_GRID), reps))
        for a_, m in enumerate(use):
            ix = idx["online" if m in R3.ONLINE else "batch"]
            for b_, T in enumerate(R3.T_GRID):
                mean[a_, b_] = np.asarray(raw[int(j)][m][T]["cost"], float)[ix].mean(1) / T
        W = (mean / mean.min(0)).max(1)
        out[j] = {m: dict(W=sm["W"][j][m]["W"], ci95=np.percentile(W[a_], [2.5, 97.5]).tolist(),
                          share_at_most_tol=float((W[a_] <= R3.TOL).mean())) for a_, m in enumerate(use)}
    R.write_text(os.path.join(OUT, "explore", "w_bootstrap.json"), json.dumps(dict(
        note="Exploratory, after the official run; changes no criterion.", reps=reps, seed=seed,
        summary_sha256=R2.sha256_file(os.path.join(OUT, "summary.json")), cells=out), indent=1) + "\n")
    for j in out:
        for m in ("ltt_fs_nh_dbl", "ltt_fs_nh_t0", "ac2_fs", "ltt_nh_dbl", "ltt_nh_t0", "ac2", "ltt_fs_cap"):
            x = out[j][m]
            print(j, m, f"W={x['W']:.2f} ci95=[{x['ci95'][0]:.2f}, {x['ci95'][1]:.2f}] share<=2: {x['share_at_most_tol']:.3f}")


def cmd_environment(a):
    R.OUT = OUT
    R.cmd_environment(a)


def cmd_manifest(a):
    files = {}
    for root, _, names in os.walk(OUT):
        for name in names:
            path = os.path.join(root, name)
            rel = os.path.relpath(path, OUT).replace(os.sep, "/")
            if rel == "manifest.json":
                continue
            with open(path, "rb") as f:
                data = f.read()
            files[rel] = dict(sha256=hashlib.sha256(data).hexdigest(), bytes=len(data))
    R.write_text(os.path.join(OUT, "manifest.json"),
                 json.dumps(dict(directory=f"results/{NAME}", files=dict(sorted(files.items()))), indent=1) + "\n")
    print(f"{len(files)} files")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["show", "paper", "explore", "environment", "manifest"])
    a = ap.parse_args()
    dict(show=cmd_show, paper=cmd_paper, explore=cmd_explore, environment=cmd_environment, manifest=cmd_manifest)[a.cmd](a)


if __name__ == "__main__":
    main()
