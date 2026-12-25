"""Figures and LaTeX tables from results/*.json (no number is typed by hand)."""
import json, os, shutil, subprocess, sys
import inspect
import hashlib
import builtins
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import beta as Beta
sys.path.insert(0, os.path.dirname(__file__))
import populations as P

ROOT = os.path.join(os.path.dirname(__file__), "..")
RES = os.environ.get("JEV_RESULTS_DIR", f"{ROOT}/results")
FIG = os.environ.get("JEV_FIGURES_DIR", f"{ROOT}/figures")
TAB = f"{RES}/tables"
os.makedirs(FIG, exist_ok=True); os.makedirs(TAB, exist_ok=True)
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "legend.fontsize": 6.5,
                     "axes.spines.top": False, "axes.spines.right": False, "font.family": "serif"})
# ICML asks for Type 1 fonts only, and Matplotlib writes its own text as Type 3. LaTeX therefore
# sets the text (Times, embedded as Type 1). Without LaTeX, or without the packages Matplotlib
# loads (type1cm, type1ec), the figures fall back to TrueType.
USETEX = bool(shutil.which("latex") and shutil.which("kpsewhich")) and subprocess.run(
    ["kpsewhich", "type1cm.sty", "type1ec.sty"], capture_output=True).returncode == 0
plt.rcParams.update({"text.usetex": True, "font.serif": ["Times"]} if USETEX else {"pdf.fonttype": 42})
PCT = "\\%" if USETEX else "%"
COL = {"full": "#6B7280", "ac": "#0D9488", "ac_fs": "#059669", "ac_cv": "#14B8A6", "ac_xu": "#5EEAD4",
       "ac_warm": "#2563EB", "ac_const": "#7C3AED", "ac_defer": "#D97706", "xu": "#CA8A04", "xu_cv": "#A16207",
       "naive_rb": "#F472B6", "etc": "#DC2626", "ltt": "#1D4ED8", "ltt_fs": "#6366F1", "plugin": "#9CA3AF"}
NAME = {"full": "Full feedback (reference)", "ac": "\\algname (ours)", "ac_fs": "\\AC-FS (ours)",
        "ac_cv": "\\AC-CV (ours)", "ac_xu": "\\AC + Xu policy + CV", "ac_warm": "\\AC + warm start",
        "ac_const": "\\AC, constant audit rate", "ac_defer": "\\AC, explore by deferral",
        "xu": "Decoupled labelling", "xu_cv": "Decoupled + Xu policy + CV",
        "naive_rb": "Naive repeated bound", "etc": "Explore-then-commit",
        "ltt": "Offline calib.\\ (union)", "ltt_fs": "Offline calib.\\ (LTT-FS)",
        "plugin": "Plug-in IPW (uncertified)"}
PNAME = {"full": "Full feedback", "ac": "AC (ours)", "ac_fs": "AC-FS (ours)", "ac_warm": "AC + warm start",
         "xu": "Decoupled", "xu_cv": "Decoupled+Xu+CV", "etc": "Explore-then-commit", "ltt": "Offline (union)",
         "ltt_fs": "Offline (LTT-FS)", "ac_defer": "AC, explore by deferral", "naive_rb": "Naive repeated bound"}
ORDER = ["full", "ac", "ac_fs", "ac_cv", "ac_xu", "ac_warm", "ac_const", "ac_defer", "xu", "xu_cv",
         "naive_rb", "etc", "ltt", "ltt_fs", "plugin"]
RULE_AFTER = {"full", "ac_defer", "naive_rb", "ltt_fs"}
SIM = [("router", 0.03), ("router", 0.05), ("workflow", 0.05)]
REALP = ["banking77:tfidf", "banking77:bge", "clinc150:tfidf", "clinc150:bge", "civil:tfidf"]
RLAB = {"banking77:tfidf": "Banking77/TF-IDF", "banking77:bge": "Banking77/BGE", "clinc150:tfidf": "CLINC150/TF-IDF",
        "clinc150:bge": "CLINC150/BGE", "civil:tfidf": "CivilComments/TF-IDF", "router": "TicketRouter",
        "workflow": "TicketWorkflow", "linear": "LinearRisk"}
MAC = {}
PROVENANCE = {"cells": [], "macros": {}}
READS = {}
TABLE_GENERATORS = {}

def open(file, mode="r", *args, **kwargs):
    """Record table writers; ordinary file I/O semantics are unchanged."""
    if any(flag in mode for flag in "wax") and Path(file).parent.resolve() == Path(TAB).resolve():
        TABLE_GENERATORS[Path(file).name] = inspect.currentframe().f_back.f_code.co_name
    return builtins.open(file, mode, *args, **kwargs)

class SourceRow(dict):
    def __getitem__(self, key):
        if key in ("cost", "audits", "short", "unsafe_any", "delay", "unsafe_post", "max_excess_post", "recovered", "audits_post", "resets"):
            frame = inspect.currentframe().f_back
            while frame and frame.f_code.co_name in ("<listcomp>", "<dictcomp>", "<genexpr>", "reg", "a2cell", "cell", "mci"):
                frame = frame.f_back
            fn = frame.f_code.co_name if frame else "unknown"
            READS.setdefault(fn, set()).add((dict.get(self, "_source_file"), dict.get(self, "_source_row")))
        return super().__getitem__(key)

def record_cell(r, rendered):
    if r is not None:
        frame=inspect.currentframe().f_back
        while frame and not frame.f_code.co_name.startswith(("tab_","fig_")):
            frame=frame.f_back
        fn=frame.f_code.co_name if frame else "unknown"
        PROVENANCE["cells"].append(dict(generator=fn,rendered=rendered,source=r.get("_source_file"),row=r.get("_source_row"),repriced=r.get("repriced",False),identity={k:r[k] for k in ("pop","method","variant","eps","c","T","protocol") if k in r}))
    return rendered

def load(n):
    p = f"{RES}/{n}.json"
    if not os.path.exists(p):
        raise FileNotFoundError(f"Required reproduction input missing: {p}")
    data = json.load(open(p))
    if isinstance(data, list):
        data = [SourceRow(r, _source_file=n+".json", _source_row=i) if isinstance(r,dict) else r for i,r in enumerate(data)]
    return data

def cp(k, n, a=0.05):
    lo = Beta.ppf(a / 2, k, n - k + 1) if k > 0 else 0.0
    hi = Beta.ppf(1 - a / 2, k + 1, n - k) if k < n else 1.0
    return lo, hi

def mci(x):
    x = np.asarray(x); return x.mean(), 1.96 * x.std(ddof=1) / np.sqrt(len(x))

# ---------------- Figure: simulator realism ----------------
def fig_sim():
    d = P.ticket_router(return_raw=True)
    fig, ax = plt.subplots(1, 3, figsize=(6.75, 1.75))
    ax[0].hist(d["pmax"], bins=np.linspace(0, 1, 41), color="#2563EB", alpha=.8)
    sat = (d["pmax"] == 1).mean()  # share quoted in the caption; no titles inside figures
    ax[0].set_xlabel("$p_{\\max}$"); ax[0].set_ylabel("tickets")
    bins = np.array([0, .3, .4, .5, .6, .7, .8, .9, .99, 1.0001])
    mid, acc = [], []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (d["pmax"] >= lo) & (d["pmax"] < hi)
        if m.sum() > 100: mid.append(d["pmax"][m].mean()); acc.append(1 - d["L"][m].mean())
    ax[1].plot([0, 1], [0, 1], ls=":", c="gray"); ax[1].plot(mid, acc, "o-", c="#D97706", ms=3)
    ax[1].set_xlabel("mean $p_{\\max}$ in bin"); ax[1].set_ylabel("accuracy")
    g = np.linspace(0, 1, 401)
    for eps, ls in [(0.03, "-"), (0.05, "--")]:
        Phi, ts = P.truth(d, eps)
        ax[2].plot(g, Phi(g), ls, c="#0D9488", label=f"$\\varepsilon={eps}$, $\\tau^\\star={ts:.2f}$")
    ax[2].axhline(0, c="gray", lw=.6); ax[2].set_xlabel("coverage $\\tau$"); ax[2].set_ylabel("$\\Phi(\\tau)$")
    ax[2].legend(frameon=False)
    fig.tight_layout(); fig.savefig(f"{FIG}/fig_sim.pdf"); plt.close(fig)
    _, tau_five = P.truth(d, .05)
    macro("routerDeferredRiskFive", f"{100*d['L'][d['v']>tau_five].mean():.1f}")
    json.dump(dict(sat=float(sat), err=float(d["L"].mean()), err_sat=float(d["L"][d["pmax"] == 1].mean())),
              open(f"{RES}/sim_stats.json", "w"))


def pick(R, **kw):
    out = [r for r in R if all((r.get(k) == v) for k, v in kw.items())]
    return out[0] if out else None

def reg(r):
    return mci(np.asarray(r["cost"]) / r["T"])

def cell(r, with_unsafe=True):
    if r is None: return ["--", "--"] if with_unsafe else ["--"]
    mu, ci = reg(r); k, n = int(np.sum(r["unsafe_any"])), len(r["unsafe_any"])
    us = f"{k}/{n}" if k == 0 else f"\\textcolor{{cBad}}{{{k}/{n}}}"
    return record_cell(r, [f"{100*mu:.2f}\\,$\\pm$\\,{100*ci:.2f}", us] if with_unsafe else [f"{100*mu:.2f}"])

def macro(name, val):
    MAC[name] = val
    fn=inspect.currentframe().f_back.f_code.co_name
    PROVENANCE["macros"][name]=dict(value=val,generator=fn,source_rows=[dict(file=f,row=i) for f,i in sorted(READS.get(fn,set()))])

# ---------------- Figure: regret vs T ----------------
def fig_rates():
    R = load("rates")
    pops = [("linear", 0.10), ("router", 0.05), ("banking77:bge", 0.03)]
    fig, ax = plt.subplots(1, 3, figsize=(6.75, 2.0))
    slopes = {}
    for a, (pn, eps) in zip(ax, pops):
        mus = {}
        for m in ["full", "ac", "ac_fs", "xu", "etc"]:
            rs = sorted([r for r in R if r["pop"] == pn and r["method"] == m], key=lambda r: r["T"])
            if not rs: continue
            T = np.array([r["T"] for r in rs]); C = np.array([np.asarray(r["cost"]) for r in rs])
            mu = C.mean(1); se = 1.96 * C.std(1, ddof=1) / np.sqrt(C.shape[1])
            a.errorbar(T, mu, yerr=se, marker="o", ms=2.2, lw=.9, c=COL[m], label=PNAME[m], capsize=1.2)
            mus[m] = mu
            rng = np.random.default_rng(0); bs = []
            for _ in range(500):
                idx = rng.integers(0, C.shape[1], C.shape[1])
                bs.append(np.polyfit(np.log(T[-3:]), np.log(np.maximum(C[-3:, idx].mean(1), 1e-9)), 1)[0])
            s = np.polyfit(np.log(T[-3:]), np.log(np.maximum(mu[-3:], 1e-9)), 1)[0]
            slopes[(pn, m)] = (s, np.quantile(bs, .025), np.quantile(bs, .975))
        a.plot(T, mus["full"][-1] * (T / T[-1]) ** 0.5 * 0.6, ":", c="k", lw=.7, label="$\\propto T^{1/2}$")
        a.plot(T, mus["ac"][-1] * (T / T[-1]) ** (2 / 3) * 1.5, "--", c="k", lw=.7, label="$\\propto T^{2/3}$")
        a.set_xscale("log"); a.set_yscale("log"); a.set_xlabel("horizon $T$")
        a.set_title(f"{RLAB[pn]} ($\\varepsilon={eps}$)", fontsize=7)
    ax[0].set_ylabel("regret")
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, ncol=7, loc="lower center", bbox_to_anchor=(0.5, -0.03), fontsize=6)
    fig.tight_layout(rect=(0, 0.1, 1, 1)); fig.savefig(f"{FIG}/fig_rates.pdf"); plt.close(fig)
    with open(f"{TAB}/slopes.tex", "w") as f:
        for pn, eps in pops:
            cells = [f"{slopes[(pn,m)][0]:.2f} [{slopes[(pn,m)][1]:.2f},{slopes[(pn,m)][2]:.2f}]"
                     for m in ["full", "ac", "ac_fs", "xu", "etc"]]
            f.write(f"{RLAB[pn]} & " + " & ".join(cells) + " \\\\\n")
    for pn, eps in pops:
        key = {"linear": "Lin", "router": "Rou", "banking77:bge": "Ban"}[pn]
        macro(f"slope{key}Full", f"{slopes[(pn,'full')][0]:.2f}")
        macro(f"slope{key}AC", f"{slopes[(pn,'ac')][0]:.2f}")
        macro(f"slope{key}ETC", f"{slopes[(pn,'etc')][0]:.2f}")
        macro(f"slope{key}Xu", f"{slopes[(pn,'xu')][0]:.2f}")
    json.dump({f"{k[0]}|{k[1]}": v for k, v in slopes.items()}, open(f"{RES}/slopes.json", "w"))

# ---------------- Figure: cost vs audit price ----------------
def fig_cost():
    R = load("cost")
    fig, a = plt.subplots(figsize=(3.25, 2.0))
    for m in ["ac", "ac_fs", "ac_defer", "ltt", "ltt_fs", "etc", "xu"]:
        rs = sorted([r for r in R if r["method"] == m], key=lambda r: r["c"])
        c = np.array([r["c"] for r in rs]); mu = np.array([np.mean(r["cost"]) / r["T"] for r in rs])
        se = np.array([1.96 * np.std(r["cost"], ddof=1) / np.sqrt(len(r["cost"])) / r["T"] for r in rs])
        a.errorbar(c, mu, yerr=se, marker="o", ms=2.2, lw=.9, c=COL[m], label=PNAME[m], capsize=1.2)
    a.set_xscale("log"); a.set_yscale("log"); a.set_xlabel("audit cost $c$"); a.set_ylabel("regret / $T$")
    a.set_ylim(bottom=.025); a.legend(frameon=False, fontsize=5.2, ncol=2, loc="lower right")
    fig.tight_layout(); fig.savefig(f"{FIG}/fig_cost.pdf"); plt.close(fig)
    for m in ["ac", "ac_defer", "etc", "ltt"]:
        for cc in [0.1, 1.0, 3.0]:
            r = pick(R, method=m, c=cc)
            if r: macro(f"cost{m.replace('_','')}{str(cc).replace('.','p')}", f"{100*np.mean(r['cost'])/r['T']:.1f}")

# ---------------- Figure: lower-bound pair trajectories ----------------
def fig_lb():
    tr = load("lb_traj")
    fig, a = plt.subplots(figsize=(3.25, 1.9))
    for pn, col, lab in [("lb+", "#DC2626", "instance $+$"), ("lb-", "#2563EB", "instance $-$")]:
        d = tr[pn]; t = np.array(d["t"])
        a.fill_between(t, d["q10"], d["q90"], color=col, alpha=.18, lw=0)
        a.plot(t, d["q50"], c=col, lw=1.2, label=f"{lab}: median $\\tau_t$")
        a.axhline(d["tau_star"], c=col, ls="--", lw=.8)
    a.set_xscale("log"); a.set_xlabel("round $t$"); a.set_ylabel("threshold $\\tau_t$")
    a.legend(frameon=False, loc="lower right")
    fig.tight_layout(); fig.savefig(f"{FIG}/fig_lb.pdf"); plt.close(fig)

# ---------------- Figure: horizon misspecification ----------------
HMETH = ["ac", "ac_fs", "ac_warm", "etc", "ltt", "ltt_fs"]
WINS = {}
def fig_horizon():
    R = load("horizon")
    fig, ax = plt.subplots(1, 2, figsize=(6.75, 1.95))
    for a, (pn, eps) in zip(ax, [("router", 0.05), ("router", 0.03)]):
        for m in HMETH:
            rs = sorted([r for r in R if r["method"] == m and r["c"] == 0.3 and r["pop"] == pn and r["eps"] == eps],
                        key=lambda r: r["T"])
            T = np.array([r["T"] for r in rs]); mu = np.array([np.mean(r["cost"]) / r["T"] for r in rs])
            se = np.array([1.96 * np.std(r["cost"], ddof=1) / np.sqrt(len(r["cost"])) / r["T"] for r in rs])
            a.errorbar(T, mu, yerr=se, marker="o", ms=2.2, lw=.9, c=COL[m], label=PNAME[m], capsize=1.2)
        a.axvline(1e5, c="gray", ls=":", lw=.8); a.set_xscale("log"); a.set_yscale("log")
        a.set_xlabel("deployed horizon $T$ (batch methods designed for $T_0=10^5$)"); a.set_ylabel("regret / $T$")
        a.set_title(f"TicketRouter, $\\varepsilon={eps}$, $c=0.3$ (defaults)", fontsize=7)
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, ncol=6, loc="lower center", bbox_to_anchor=(0.5, -0.03), fontsize=6)
    fig.tight_layout(rect=(0, 0.1, 1, 1)); fig.savefig(f"{FIG}/fig_horizon.pdf"); plt.close(fig)

def tab_horizon():
    R = load("horizon")
    lines = []
    present = sorted({(r["pop"], r["eps"], r["c"]) for r in R}, key=lambda x: (x[0], -x[1], x[2]))
    for pn, eps, c in present:
        for m in HMETH:
            rs = sorted([r for r in R if r["method"] == m and r["c"] == c and r["pop"] == pn and r["eps"] == eps],
                        key=lambda r: r["T"])
            cells = []
            for r in rs:
                mu, ci = reg(r); cells.append(f"{100*mu:.1f}\\,$\\pm$\\,{100*ci:.1f}")
            lines.append(f"{RLAB[pn]} & {eps} & {c} & {PNAME[m]} & " + " & ".join(cells) + " \\\\")
        lines[-1] += " \\midrule"
    open(f"{TAB}/horizon.tex", "w").write("\n".join(lines) + "\n")
    # winners per horizon
    for pn, eps, c in present:
        wins = []
        for T in [10_000, 30_000, 100_000, 300_000, 1_000_000]:
            best = min(HMETH, key=lambda m: np.mean(pick(R, method=m, c=c, pop=pn, eps=eps, T=T)["cost"]))
            wins.append(best)
        json.dump(wins, open(f"{RES}/horizon_winners_{pn}_{eps}_{c}.json", "w"))
        WINS[(pn, eps, c)] = wins
    # macros: hz<Pop><eps%><10c><method><T index 0..4>, value = 100*regret/T
    PK = {"router": "Rou", "workflow": "Wor"}
    for pn, eps, c in present:
        for m in HMETH:
            for k, T in enumerate([10_000, 30_000, 100_000, 300_000, 1_000_000]):
                mu, _ = reg(pick(R, method=m, c=c, pop=pn, eps=eps, T=T))
                macro(f"hz{PK[pn]}{int(round(100*eps))}{int(round(10*c))}{m.replace('_','')}{k}", f"{100*mu:.1f}")
    online = ("ac", "ac_fs", "ac_warm")
    for k, lab in enumerate(["A", "B", "C", "D", "E"]):
        macro(f"hzOnlineWins{lab}", f"{sum(w[k] in online for w in WINS.values())}")
    macro("hzConfigs", f"{len(WINS)}")

# ---------------- Tables: main (simulated) ----------------
def tab_main():
    R = load_over("main", "main_tuned")      # round 2: P2/P3 rows re-tuned on the extended grid
    for tag in ["P1", "P2", "P3"]:
        for c in [0.1, 0.3, 1.0]:
            lines = []
            for m in ORDER:
                if tag != "P1" and m in ("full", "plugin"): continue
                row = [NAME[m]]
                for pn, eps in SIM:
                    row += cell(pick(R, pop=pn, eps=eps, c=c, method=m, protocol=tag))
                lines.append(" & ".join(row) + " \\\\" + (" \\midrule" if m in RULE_AFTER and m != "ltt_fs" else ""))
            open(f"{TAB}/main_{tag}_c{c}.tex", "w").write("\n".join(lines) + "\n")
    # selected multipliers for P2 / P3
    lines = []
    for pn, eps in SIM:
        for c in [0.1, 0.3, 1.0]:
            ps = []
            for tag in ["P2", "P3"]:
                for m in ["ac", "ac_fs", "ac_warm", "etc", "ltt"]:
                    r = pick(R, pop=pn, eps=eps, c=c, method=m, protocol=tag)
                    mm = r["mult"] if r else None
                    if mm is None: ps.append("--")
                    elif mm[1] is None: ps.append(f"{mm[0]:.3g}")
                    else: ps.append(f"{mm[0]:.3g}/{mm[1]:.3g}")
            lines.append(f"{RLAB[pn]} & {eps} & {c} & " + " & ".join(ps) + " \\\\")
    open(f"{TAB}/mults.tex", "w").write("\n".join(lines) + "\n")
    # macros
    for pn, eps in SIM:
        k = {"router": "R", "workflow": "W"}[pn] + str(int(eps * 100))
        for c in [0.1, 0.3, 1.0]:
            for m in ORDER:
                for tag in ["P1", "P2", "P3"]:
                    r = pick(R, pop=pn, eps=eps, c=c, method=m, protocol=tag)
                    if r is None: continue
                    nm = f"m{tag}{k}c{str(c).replace('.','p')}{m.replace('_','')}"
                    macro(nm, f"{100*np.mean(r['cost'])/r['T']:.2f}")
                    macro(nm + "U", f"{int(np.sum(r['unsafe_any']))}")
    # plugin violation magnitude
    pl = [r for r in R if r["method"] == "plugin"]
    macro("plugMaxExc", f"{100*max(max(r['max_excess']) for r in pl):.1f}")
    macro("plugMedExc", f"{100*np.median([np.median(r['max_excess']) for r in pl]):.1f}")
    macro("plugFracLo", f"{100*min(np.mean(r['unsafe_frac']) for r in pl):.0f}")
    macro("plugFracHi", f"{100*max(np.mean(r['unsafe_frac']) for r in pl):.0f}")
    union = [r for r in R if r["method"] not in ("plugin", "naive_rb", "ac_fs", "ltt_fs")]
    macro("unionUnsafeTotal", f"{int(sum(np.sum(r['unsafe_any']) for r in union))}")
    macro("unionStreams", f"{sum(len(r['unsafe_any']) for r in union):,}".replace(",", "{,}"))
    fs = [r for r in R if r["method"] in ("ac_fs", "ltt_fs")]
    kmax = max(int(np.sum(r["unsafe_any"])) for r in fs)
    macro("fsUnsafeMax", f"{kmax}")
    macro("fsUnsafeMaxCP", f"{100*cp(kmax, 200)[1]:.1f}")
    fsP1 = [r for r in fs if r["protocol"] == "P1"]
    macro("fsUnsafeMaxPone", f"{max(int(np.sum(r['unsafe_any'])) for r in fsP1)}")
    tot = sum(int(np.sum(r["unsafe_any"])) for r in fs); n = sum(len(r["unsafe_any"]) for r in fs)
    macro("fsUnsafeRate", f"{100*tot/n:.2f}")
    nr = [r for r in R if r["method"] == "naive_rb"]
    macro("naiveUnsafeMax", f"{max(int(np.sum(r['unsafe_any'])) for r in nr)}")
    # realised vs population risk (AC, P1, c=0.3)
    for pn, eps in SIM:
        r = pick(R, pop=pn, eps=eps, c=0.3, method="ac", protocol="P1")
        k = {"router": "R", "workflow": "W"}[pn] + str(int(eps * 100))
        macro(f"realised{k}", f"{100*np.mean(r['realised']):.2f}")
        macro(f"realisedMax{k}", f"{100*np.max(r['realised']):.2f}")

# ---------------- Tables: real data ----------------
def pop_stats():
    import populations as Pp
    rows, st = [], {}
    for pn in REALP:
        d, m = pn.split(":"); p = Pp.real_pool(d, m)
        out = dict(N=len(p["v"]), err=float(p["L"].mean()), sat=float((p["pmax"] >= .995).mean()))
        for eps in [0.02, 0.03]:
            Phi, ts = Pp.truth(p, eps)
            kap = float((Phi(max(ts - .05, 0)) - Phi(ts)) / .05) * -1 if ts < 1 else float("nan")
            out[f"tau{eps}"] = float(ts); out[f"kap{eps}"] = kap
        st[pn] = out
    json.dump(st, open(f"{RES}/real_stats.json", "w"), indent=1)
    return st

def tab_real():
    R = load_over("real", "real_tuned")      # round 2: P2 rows re-tuned on the extended grid
    st = pop_stats()
    for eps in [0.02, 0.03]:
        hdr = [f"$N$ / error / sat. & " + " & ".join(
            f"{st[p]['N']:,} / {100*st[p]['err']:.1f}\\% / {100*st[p]['sat']:.0f}\\%".replace(",", "{,}") for p in REALP) + " \\\\",
               f"$\\tau^\\star$ / $\\kappa$ & " + " & ".join(
            (f"{st[p][f'tau{eps}']:.3f} / {st[p][f'kap{eps}']:.2f}" if st[p][f'tau{eps}'] < 1 else "1 / --") for p in REALP) + " \\\\ \\midrule"]
        for c in [0.3, 1.0]:
            for tag in ["P1", "P2"]:
                lines = list(hdr)
                for m in ORDER:
                    if tag == "P2" and m in ("full", "plugin"): continue
                    row = [NAME[m]]
                    for pn in REALP:
                        r = pick(R, pop=pn, eps=eps, c=c, method=m, protocol=tag)
                        if r is None: row.append("--"); continue
                        mu, ci = reg(r); k = int(np.sum(r["unsafe_any"]))
                        s = f"{100*mu:.2f}"
                        if k > 0: s += f"\\,\\textcolor{{cBad}}{{[{k}]}}"
                        row.append(s)
                    lines.append(" & ".join(row) + " \\\\" + (" \\midrule" if m in RULE_AFTER and m != "ltt_fs" else ""))
                open(f"{TAB}/real_{tag}_eps{eps}_c{c}.tex", "w").write("\n".join(lines) + "\n")
    cert = [r for r in R if r["method"] not in ("plugin", "naive_rb")]
    macro("realCertUnsafe", f"{int(sum(np.sum(r['unsafe_any']) for r in cert))}")
    macro("realCertRuns", f"{len(cert)}")
    macro("realCertStreams", f"{sum(len(r['unsafe_any']) for r in cert):,}".replace(",", "{,}"))
    pl = [r for r in R if r["method"] == "plugin" and r["tau_star"] < 1]
    macro("realPlugUnsafeMin", f"{min(int(np.sum(r['unsafe_any'])) for r in pl)}")
    macro("realPlugUnsafeMax", f"{max(int(np.sum(r['unsafe_any'])) for r in pl)}")
    un2 = [r for r in R if r["method"] in ("ltt", "etc", "ac", "ac_fs", "ac_warm", "xu") and r["protocol"] == "P1"]
    wins2 = {}
    for pn in REALP:
        for eps in [0.02, 0.03]:
            for c in [0.3, 1.0]:
                cand = ["ac", "ac_cv", "ac_warm", "ac_const", "ac_defer", "xu", "etc", "ltt"]
                best = min(cand, key=lambda m: np.mean(pick(R, pop=pn, eps=eps, c=c, method=m, protocol="P1")["cost"]))
                wins2[best] = wins2.get(best, 0) + 1
    for m in ["ltt", "etc", "ac"]:
        macro(f"realUWins{m}", f"{wins2.get(m, 0)}")
    nr = [r for r in R if r["method"] == "naive_rb"]
    macro("realNaiveUnsafeMax", f"{max(int(np.sum(r['unsafe_any'])) for r in nr)}")
    for pn in REALP:
        k = pn.replace(":", "").replace("banking77", "Bank").replace("clinc150", "Clinc").replace("civil", "Civil").replace("tfidf", "Tf").replace("bge", "Bge")
        for eps in [0.02, 0.03]:
            for c in [0.3, 1.0]:
                for m in ORDER:
                    for tag in ["P1", "P2"]:
                        r = pick(R, pop=pn, eps=eps, c=c, method=m, protocol=tag)
                        if r is None: continue
                        macro(f"r{tag}{k}e{int(eps*100)}c{str(c).replace('.','p')}{m.replace('_','')}",
                              f"{100*np.mean(r['cost'])/r['T']:.2f}")
    # win counts across the 20 real cells (P1)
    wins = {}
    for pn in REALP:
        for eps in [0.02, 0.03]:
            for c in [0.3, 1.0]:
                cand = [m for m in ORDER if m not in ("full", "plugin", "naive_rb")]
                best = min(cand, key=lambda m: np.mean(pick(R, pop=pn, eps=eps, c=c, method=m, protocol="P1")["cost"]))
                wins[best] = wins.get(best, 0) + 1
    json.dump(wins, open(f"{RES}/real_winners_P1.json", "w"))
    for m, n in wins.items():
        macro(f"realWins{m.replace('_','')}", f"{n}")
    for m in ORDER:
        macro(f"realWins{m.replace('_','')}", MAC.get(f"realWins{m.replace('_','')}", "0"))
    # mean regret over the five pools
    for tag, eps, c in [("P1", 0.03, 0.3), ("P1", 0.02, 0.3), ("P1", 0.03, 1.0), ("P2", 0.03, 0.3)]:
        for m in ORDER:
            vals = [np.mean(r["cost"]) / r["T"] for pn in REALP
                    for r in [pick(R, pop=pn, eps=eps, c=c, method=m, protocol=tag)] if r is not None]
            if len(vals) == len(REALP):
                macro(f"realMean{tag}e{int(eps*100)}c{str(c).replace('.','p')}{m.replace('_','')}", f"{100*np.mean(vals):.1f}")
    fsr = [r for r in R if r["method"] in ("ac_fs", "ltt_fs")]
    k = max(int(np.sum(r["unsafe_any"])) for r in fsr)
    macro("realFsUnsafeMax", f"{k}")
    macro("realFsUnsafeRate", f"{100*sum(int(np.sum(r['unsafe_any'])) for r in fsr)/sum(len(r['unsafe_any']) for r in fsr):.2f}")
    un = [r for r in R if r["method"] not in ("plugin", "naive_rb", "ac_fs", "ltt_fs")]
    macro("realUnionUnsafe", f"{int(sum(np.sum(r['unsafe_any']) for r in un))}")
    macro("realUnionStreams", f"{sum(len(r['unsafe_any']) for r in un):,}".replace(",", "{,}"))

def tab_delta():
    R = load("delta")
    lines = []
    for d in [0.05, 0.2]:
        for pn, eps in SIM + [("banking77:bge", 0.03)]:
            for T in [10_000, 100_000]:
                cells = []
                for mth, f in [("ac", 1.0), ("ac", 0.125), ("ac_fs", 0.125), ("naive_rb", 1.0), ("naive_rb", 0.125)]:
                    r = [x for x in R if x["delta"] == d and x["pop"] == pn and x["eps"] == eps and x["T"] == T
                         and x["method"] == mth and abs(x["gmult"] - f) < 1e-9][0]
                    k, n = int(np.sum(r["unsafe_any"])), len(r["unsafe_any"])
                    cells.append(f"{k}" if k == 0 else f"\\textcolor{{cBad}}{{{k}}}")
                lines.append(f"{d} & {RLAB[pn]} & {eps} & {T:,} & ".replace(",", "{,}") + " & ".join(cells) + " \\\\")
        lines[-1] += " \\midrule"
    open(f"{TAB}/delta.tex", "w").write("\n".join(lines) + "\n")
    cert = [r for r in R if r["method"] in ("ac", "ac_fs")]
    macro("deltaCertUnsafe", f"{int(sum(np.sum(r['unsafe_any']) for r in cert))}")
    macro("deltaCertStreams", f"{sum(len(r['unsafe_any']) for r in cert):,}".replace(",", "{,}"))
    nr = [r for r in R if r["method"] == "naive_rb"]
    macro("deltaNaiveMax", f"{max(int(np.sum(r['unsafe_any'])) for r in nr)}")
    nr5 = [r for r in nr if r["delta"] == 0.05]
    macro("deltaNaiveMaxFive", f"{max(int(np.sum(r['unsafe_any'])) for r in nr5)}")
    acfs = [r for r in R if r["method"] == "ac_fs" and r["delta"] == 0.2]
    macro("deltaFSmaxTwenty", f"{max(int(np.sum(r['unsafe_any'])) for r in acfs)}")
    un = [r for r in R if r["method"] == "ac"]
    macro("deltaUnionUnsafe", f"{int(sum(np.sum(r['unsafe_any']) for r in un))}")
    macro("deltaUnionStreams", f"{sum(len(r['unsafe_any']) for r in un):,}".replace(",", "{,}"))
    acfs5 = [r for r in R if r["method"] == "ac_fs" and r["delta"] == 0.05]
    macro("deltaFSmaxFive", f"{max(int(np.sum(r['unsafe_any'])) for r in acfs5)}")
    nrc = [r for r in nr if r["delta"] == 0.05]
    macro("deltaNaiveCellsUnsafe", f"{sum(int(np.sum(r['unsafe_any'])) > 0.05 * len(r['unsafe_any']) for r in nrc)}")
    macro("deltaNaiveCells", f"{len(nrc)}")

def tab_noise():
    R = load("noise")
    cells_def = [("sym", 0.0), ("sym", 0.01), ("sym", 0.02), ("sym", 0.05), ("sym", 0.10),
                 ("miss", 0.05), ("miss", 0.10), ("miss", 0.20)]
    md = lambda r: r.get("noise_mode", "sym")
    get = lambda pn, mode, eta, f: [x for x in R if x["pop"] == pn and md(x) == mode and x["noise"] == eta
                                    and abs(x["gmult"] - f) < 1e-9][0]
    lines = []
    for pn, eps in [("router", 0.05), ("banking77:bge", 0.03), ("civil:tfidf", 0.03)]:
        for f in [1.0, 0.125]:
            cells = []
            for mode, eta in cells_def:
                r = get(pn, mode, eta, f)
                k, n = int(np.sum(r["unsafe_any"])), len(r["unsafe_any"]); mu, ci = reg(r)
                us = f"{k}" if k == 0 else f"\\textcolor{{cBad}}{{{k}}}"
                cells.append(f"{100*mu:.1f}\\,({us})")
            g = "$\\gamma^\\star$" if f == 1 else "$\\gamma^\\star/8$"
            lines.append(f"{RLAB[pn]} & {eps} & {g} & " + " & ".join(cells) + " \\\\")
    open(f"{TAB}/noise.tex", "w").write("\n".join(lines) + "\n")
    def worst(mode, eta):
        rr = [r for r in R if md(r) == mode and r["noise"] == eta]
        return max(int(np.sum(r["unsafe_any"])) / len(r["unsafe_any"]) for r in rr)
    macro("noiseWorstTen", f"{100*worst('sym', 0.10):.1f}")
    macro("noiseSymWorstFive", f"{100*worst('sym', 0.05):.1f}")
    macro("noiseMissWorstFive", f"{100*worst('miss', 0.05):.1f}")
    macro("noiseMissWorstTen", f"{100*worst('miss', 0.10):.1f}")
    macro("noiseMissWorstTwenty", f"{100*worst('miss', 0.20):.1f}")
    for mode, eta in cells_def:
        rr = [r for r in R if md(r) == mode and r["noise"] == eta and r["gmult"] == 1.0]
        key = f"noiseReg{mode}{int(round(1000*eta))}"
        macro(key, f"{100*np.mean([reg(r)[0] for r in rr]):.1f}")
        macro(f"noiseUnsafe{mode}{int(round(1000*eta))}",
              f"{sum(int(np.sum(r['unsafe_any'])) for r in R if md(r) == mode and r['noise'] == eta)}")
    macro("noiseStreamsPerCell", f"{sum(len(r['unsafe_any']) for r in R if md(r) == 'sym' and r['noise'] == 0.0):,}".replace(",", "{,}"))

def tab_grid():
    R = load("grid")
    lines = []
    for mth in ["ac", "ac_fs"]:
        for K in [50, 200, 800]:
            cells = []
            for f in [0.125, 0.25, 1.0]:
                r = [x for x in R if x["K"] == K and x["method"] == mth and abs(x["gmult"] - f) < 1e-9][0]
                mu, ci = reg(r); cells.append(f"{100*mu:.2f}\\,$\\pm$\\,{100*ci:.2f}")
            lines.append(f"{PNAME[mth]} & {K} & " + " & ".join(cells) + " \\\\")
    open(f"{TAB}/grid.tex", "w").write("\n".join(lines) + "\n")

def tab_lb():
    R = load("lb")
    lines = []
    for r in R:
        mu, ci = reg(r); k, n = int(np.sum(r["unsafe_any"])), len(r["unsafe_any"])
        lines.append(f"{'$+$' if r['pop']=='lb+' else '$-$'} & {r['tau_star']:.3f} & {PNAME[r['method']]} & "
                     f"{100*mu:.2f}\\,$\\pm$\\,{100*ci:.2f} & {np.mean(r['audits']):.0f} & {k}/{n} \\\\")
    open(f"{TAB}/lb.tex", "w").write("\n".join(lines) + "\n")

def tab_defaults():
    sys.path.insert(0, os.path.dirname(__file__))
    import run_experiments as RE
    lines = []
    for eps in [0.02, 0.03, 0.05]:
        for c in [0.1, 0.3, 1.0]:
            lines.append(f"{eps} & {c} & {RE.gamma_star(eps, c):.1f} & {RE.n_star(eps, c):,} & {RE.n_star(eps, 1.0):,} \\\\".replace(",", "{,}"))
    open(f"{TAB}/defaults.tex", "w").write("\n".join(lines) + "\n")
    macro("lbarVal", f"{RE.lbar():.1f}")
    macro("gammaDefFive", f"{RE.gamma_star(0.05, 0.3):.1f}")
    macro("nDefFive", f"{RE.n_star(0.05, 0.3):,}".replace(",", "{,}"))

def san(k):
    return "".join("ZABCDEFGHI"[int(ch)] if ch.isdigit() else ch for ch in k)

def write_macros():
    with open(f"{RES}/macros.tex", "w") as f, open(f"{RES}/macros_index.txt", "w") as g:
        for k, v in sorted(MAC.items()):
            f.write(f"\\newcommand{{\\{san(k)}}}{{{v}}}\n")
            g.write(f"{k}\t\\{san(k)}\t{v}\n")

# ======================= later additions (new methods, new result files) =======================
# naive_pt / naive_fs: genuinely naive bounds (level delta, no union, no time correction);
# ltt_dbl / ltt_fs_dbl: doubling-trick batch calibrators; ltt_cap / ltt_fs_cap: batch capped at T_min/2.
NAME["naive_rb"] = "Union bound, no time correction"
PNAME["naive_rb"] = "Union bound, no time corr."
NAME.update({"naive_pt": "Pointwise bound, no time correction", "naive_fs": "Fixed-seq.\\ bound, no time correction",
             "ltt_dbl": "Doubling batch (union)", "ltt_fs_dbl": "Doubling batch (LTT-FS)",
             "ltt_cap": "Capped batch (union, $n\\le T_{\\min}/2$)", "ltt_fs_cap": "Capped batch (LTT-FS, $n\\le T_{\\min}/2$)"})
PNAME.update({"naive_pt": "Pointwise, no time corr.", "naive_fs": "Fixed-seq., no time corr.",
              "ltt_dbl": "Doubling batch (union)", "ltt_fs_dbl": "Doubling batch (LTT-FS)",
              "ltt_cap": "Capped batch (union)", "ltt_fs_cap": "Capped batch (LTT-FS)"})
COL.update({"naive_pt": "#DB2777", "naive_fs": "#9D174D", "ltt_dbl": "#9333EA", "ltt_fs_dbl": "#C084FC",
            "ltt_cap": "#0EA5E9", "ltt_fs_cap": "#7DD3FC"})
ORDER2 = ["full", "ac", "ac_fs", "ac_cv", "ac_xu", "ac_warm", "ac_const", "ac_defer", "xu", "xu_cv",
          "naive_rb", "naive_pt", "naive_fs", "etc", "ltt", "ltt_fs", "ltt_dbl", "ltt_fs_dbl", "plugin"]
RULE_AFTER2 = {"full", "ac_defer", "naive_fs"}
HMETH2 = ["ac", "ac_fs", "ac_warm", "etc", "ltt", "ltt_fs", "ltt_cap", "ltt_fs_cap", "ltt_dbl", "ltt_fs_dbl"]
HT = [10_000, 30_000, 100_000, 300_000, 1_000_000]

def _rkey(r):
    return (r.get("pop"), r.get("eps"), r.get("T"), r.get("c"), r.get("K"), r.get("method"), r.get("protocol"),
            r.get("delta"), r.get("gmult"), r.get("noise"), r.get("noise_mode"))

def load_over(name, *extras):
    """Base result file with rows of the extra files overlaid (same key -> extra row wins)."""
    R = load(name)
    for e in extras:
        X = load(e)
        keys = {_rkey(x) for x in X}
        R = [r for r in R if _rkey(r) not in keys] + X
    return R

def unsafe_cell(k, n):
    return f"{k}" if k == 0 else f"\\textcolor{{cBad}}{{{k}}}"

# ---- real-data tables with the new rows (overwrites the files written by tab_real) ----
def tab_real2():
    R = load_over("real", "real_tuned", "real_naive", "real_dbl")
    st = json.load(open(f"{RES}/real_stats.json"))
    for eps in [0.02, 0.03]:
        hdr = [f"$N$ / error / sat. & " + " & ".join(
            f"{st[p]['N']:,} / {100*st[p]['err']:.1f}\\% / {100*st[p]['sat']:.0f}\\%".replace(",", "{,}") for p in REALP) + " \\\\",
               f"$\\tau^\\star$ / $\\kappa$ & " + " & ".join(
            (f"{st[p][f'tau{eps}']:.3f} / {st[p][f'kap{eps}']:.2f}" if st[p][f'tau{eps}'] < 1 else "1 / --") for p in REALP) + " \\\\ \\midrule"]
        for c in [0.3, 1.0]:
            for tag in ["P1", "P2"]:
                lines = list(hdr)
                for m in ORDER2:
                    if tag == "P2" and m in ("full", "plugin"): continue
                    row = [NAME[m]]; have = False
                    for pn in REALP:
                        r = pick(R, pop=pn, eps=eps, c=c, method=m, protocol=tag)
                        if r is None: row.append("--"); continue
                        have = True
                        mu, ci = reg(r); k = int(np.sum(r["unsafe_any"]))
                        s = f"{100*mu:.2f}"
                        if k > 0: s += f"\\,\\textcolor{{cBad}}{{[{k}]}}"
                        row.append(s)
                    if not have: continue                       # method not run in this cell: no row
                    lines.append(" & ".join(row) + " \\\\" + (" \\midrule" if m in RULE_AFTER2 else ""))
                open(f"{TAB}/real_{tag}_eps{eps}_c{c}.tex", "w").write("\n".join(lines) + "\n")
    newm = ["naive_pt", "naive_fs", "ltt_dbl", "ltt_fs_dbl", "ltt_cap", "ltt_fs_cap"]
    for pn in REALP:
        k = pn.replace(":", "").replace("banking77", "Bank").replace("clinc150", "Clinc").replace("civil", "Civil").replace("tfidf", "Tf").replace("bge", "Bge")
        for eps in [0.02, 0.03]:
            for c in [0.3, 1.0]:
                for m in newm:
                    r = pick(R, pop=pn, eps=eps, c=c, method=m, protocol="P1")
                    if r is None: continue
                    macro(f"rP1{k}e{int(eps*100)}c{str(c).replace('.','p')}{m.replace('_','')}", f"{100*np.mean(r['cost'])/r['T']:.2f}")
                    macro(f"rP1{k}e{int(eps*100)}c{str(c).replace('.','p')}{m.replace('_','')}U", f"{int(np.sum(r['unsafe_any']))}")
    for eps, c in [(0.03, 0.3), (0.02, 0.3), (0.03, 1.0)]:
        for m in newm:
            vals = [np.mean(r["cost"]) / r["T"] for pn in REALP
                    for r in [pick(R, pop=pn, eps=eps, c=c, method=m, protocol="P1")] if r is not None]
            if len(vals) == len(REALP):
                macro(f"realMeanP1e{int(eps*100)}c{str(c).replace('.','p')}{m.replace('_','')}", f"{100*np.mean(vals):.1f}")
    for m, key in [("naive_pt", "NaivePt"), ("naive_fs", "NaiveFs"), ("ltt_dbl", "Dbl"), ("ltt_fs_dbl", "FsDbl"),
                   ("ltt_cap", "Cap"), ("ltt_fs_cap", "FsCap")]:
        rr = [r for r in R if r["method"] == m]
        if not rr: continue
        macro(f"real{key}UnsafeMax", f"{max(int(np.sum(r['unsafe_any'])) for r in rr)}")
        macro(f"real{key}UnsafeTot", f"{sum(int(np.sum(r['unsafe_any'])) for r in rr)}")
        macro(f"real{key}Streams", f"{sum(len(r['unsafe_any']) for r in rr):,}".replace(",", "{,}"))
        macro(f"real{key}Cells", f"{len(rr)}")
    # like-for-like comparisons at eps=3%, c=0.3 (P1): in how many of the five pools AC beats the doubling design
    wins_dbl = sum(np.mean(pick(R, pop=pn, eps=0.03, c=0.3, method="ac", protocol="P1")["cost"]) <
                   np.mean(pick(R, pop=pn, eps=0.03, c=0.3, method="ltt_dbl", protocol="P1")["cost"]) for pn in REALP)
    wins_fsdbl = sum(np.mean(pick(R, pop=pn, eps=0.03, c=0.3, method="ac_fs", protocol="P1")["cost"]) <
                     np.mean(pick(R, pop=pn, eps=0.03, c=0.3, method="ltt_fs_dbl", protocol="P1")["cost"]) for pn in REALP)
    macro("realACbeatsDbl", f"{wins_dbl}"); macro("realACFSbeatsFsDbl", f"{wins_fsdbl}")
    # FS unsafe counts at P2 (like-for-like framing of the P2 result)
    for m, key in [("ac_fs", "acfs"), ("ltt_fs", "lttfs")]:
        rr = [pick(R, pop=pn, eps=0.03, c=0.3, method=m, protocol="P2") for pn in REALP]
        if all(r is not None for r in rr):
            macro(f"realPBunsafe{key}", f"{sum(int(np.sum(r['unsafe_any'])) for r in rr)}")
            macro(f"realPBstreams{key}", f"{sum(len(r['unsafe_any']) for r in rr):,}".replace(",", "{,}"))
    # P2 multipliers chosen for AC / AC-FS on the extended grid (real cells)
    for m in ["ac", "ac_fs", "ltt", "ltt_fs"]:
        r = pick(R, pop=REALP[0], eps=0.03, c=0.3, method=m, protocol="P2")
        if r is not None: macro(f"realPBmult{m.replace('_','')}", f"{r['mult'][0]:.3g}")

# ---- delta stress test with the genuinely naive rules (overwrites delta.tex) ----
DCOLS = [("ac", 1.0), ("ac", 0.125), ("ac_fs", 0.125), ("naive_rb", 1.0), ("naive_rb", 0.125),
         ("naive_pt", 1.0), ("naive_pt", 0.125), ("naive_fs", 1.0), ("naive_fs", 0.125)]
def tab_delta2():
    R = load_over("delta", "delta_naive")
    get = lambda d, pn, eps, T, mth, f: [x for x in R if x["delta"] == d and x["pop"] == pn and x["eps"] == eps
                                         and x["T"] == T and x["method"] == mth and abs(x["gmult"] - f) < 1e-9][0]
    lines = []
    for d in [0.05, 0.2]:
        for pn, eps in SIM + [("banking77:bge", 0.03)]:
            for T in [10_000, 100_000]:
                cells = []
                for mth, f in DCOLS:
                    r = get(d, pn, eps, T, mth, f)
                    cells.append(unsafe_cell(int(np.sum(r["unsafe_any"])), len(r["unsafe_any"])))
                lines.append(f"{d} & {RLAB[pn]} & {eps} & {T:,} & ".replace(",", "{,}") + " & ".join(cells) + " \\\\")
        lines[-1] += " \\midrule"
    open(f"{TAB}/delta.tex", "w").write("\n".join(lines) + "\n")
    for m, key in [("naive_rb", "NaiveRb"), ("naive_pt", "NaivePt"), ("naive_fs", "NaiveFs")]:
        rr = [r for r in R if r["method"] == m]
        macro(f"delta{key}Max", f"{max(int(np.sum(r['unsafe_any'])) for r in rr)}")
        macro(f"delta{key}Tot", f"{sum(int(np.sum(r['unsafe_any'])) for r in rr)}")
        macro(f"delta{key}Streams", f"{sum(len(r['unsafe_any']) for r in rr):,}".replace(",", "{,}"))
        macro(f"delta{key}CellsAbove", f"{sum(int(np.sum(r['unsafe_any'])) > r['delta'] * len(r['unsafe_any']) for r in rr)}")
        macro(f"delta{key}Cells", f"{len(rr)}")
        for d, lab in [(0.05, "Five"), (0.2, "Twenty")]:
            rd = [r for r in rr if r["delta"] == d]
            macro(f"delta{key}Max{lab}", f"{max(int(np.sum(r['unsafe_any'])) for r in rd)}")
            macro(f"delta{key}Tot{lab}", f"{sum(int(np.sum(r['unsafe_any'])) for r in rd)}")
        macro(f"delta{key}MaxExc", f"{100*max(max(r['max_excess']) for r in rr):.2f}")
        macro(f"delta{key}MaxFrac", f"{100*max(np.mean(r['unsafe_frac']) for r in rr):.2f}")
    # regret of the naive rules vs AC at delta=.05, T=1e5, gamma* (mean over the four populations)
    for mth, f, key in [("ac", 1.0, "ac"), ("naive_rb", 1.0, "naiverb"), ("naive_pt", 1.0, "naivept"), ("naive_fs", 1.0, "naivefs"),
                        ("ac_fs", 0.125, "acfsEighth"), ("naive_fs", 0.125, "naivefsEighth"), ("naive_pt", 0.125, "naiveptEighth"), ("ac", 0.125, "acEighth")]:
        vals = [reg(get(0.05, pn, eps, 100_000, mth, f))[0] for pn, eps in SIM + [("banking77:bge", 0.03)]]
        macro(f"deltaReg{key}", f"{100*np.mean(vals):.1f}")

# ---- slope decomposition: audit component c*audits and shortfall, fitted separately ----
def _slope(T, C, seed=0, nb=500):
    rng = np.random.default_rng(seed); bs = []
    for _ in range(nb):
        idx = rng.integers(0, C.shape[1], C.shape[1])
        bs.append(np.polyfit(np.log(T[-3:]), np.log(np.maximum(C[-3:, idx].mean(1), 1e-9)), 1)[0])
    s = np.polyfit(np.log(T[-3:]), np.log(np.maximum(C[-3:].mean(1), 1e-9)), 1)[0]
    return s, np.quantile(bs, .025), np.quantile(bs, .975)

def tab_slopes2():
    R = load("rates")
    pops = [("linear", 0.10), ("router", 0.05), ("banking77:bge", 0.03)]
    PK = {"linear": "Lin", "router": "Rou", "banking77:bge": "Ban"}
    fmt = lambda s: f"{s[0]:.2f}\\,[{s[1]:.2f},{s[2]:.2f}]"
    lines = []; out = {}
    for pn, eps in pops:
        row = []
        for m in ["full", "ac", "ac_fs", "xu", "etc"]:
            rs = sorted([r for r in R if r["pop"] == pn and r["method"] == m], key=lambda r: r["T"])
            T = np.array([r["T"] for r in rs]); C = np.array([np.asarray(r["cost"]) for r in rs])
            out[(pn, m, "cost")] = _slope(T, C); row.append(fmt(out[(pn, m, "cost")]))
            if m in ("ac", "ac_fs", "xu"):
                A = np.array([r["c"] * np.asarray(r["audits"]) for r in rs]); Sh = np.array([np.asarray(r["short"]) for r in rs])
                out[(pn, m, "audit")] = _slope(T, A); out[(pn, m, "short")] = _slope(T, Sh)
                for k, TT in zip(["Four", "Five", "Six"], [10_000, 100_000, 1_000_000]):
                    i = int(np.where(T == TT)[0][0])
                    macro(f"audShare{PK[pn]}{m.replace('_','').upper()}{k}", f"{100*A[i].mean()/C[i].mean():.0f}")
                    macro(f"shortPct{PK[pn]}{m.replace('_','').upper()}{k}", f"{100*Sh[i].mean()/TT:.2f}")
                    macro(f"audPct{PK[pn]}{m.replace('_','').upper()}{k}", f"{100*A[i].mean()/TT:.2f}")
                macro(f"slope{PK[pn]}{m.replace('_','').upper()}audit", f"{out[(pn, m, 'audit')][0]:.2f}")
                macro(f"slope{PK[pn]}{m.replace('_','').upper()}short", f"{out[(pn, m, 'short')][0]:.2f}")
                macro(f"slope{PK[pn]}{m.replace('_','').upper()}shortLo", f"{out[(pn, m, 'short')][1]:.2f}")
                macro(f"slope{PK[pn]}{m.replace('_','').upper()}shortHi", f"{out[(pn, m, 'short')][2]:.2f}")
        row += [fmt(out[(pn, "ac", "audit")]), fmt(out[(pn, "ac", "short")])]   # AC-FS / decoupled: macros only
        lines.append(f"{RLAB[pn]} & " + " & ".join(row) + " \\\\")
    open(f"{TAB}/slopes.tex", "w").write("\n".join(lines) + "\n")
    json.dump({f"{k[0]}|{k[1]}|{k[2]}": v for k, v in out.items()}, open(f"{RES}/slopes_decomp.json", "w"))

# ---- horizon experiment with the doubling and capped batch designs (overwrites horizon outputs) ----
def _hz_rows(R, m, pn, eps, c):
    return sorted([r for r in R if r["method"] == m and r["c"] == c and r["pop"] == pn and r["eps"] == eps], key=lambda r: r["T"])

def fig_horizon2():
    R = load_over("horizon", "horizon_dbl")
    fig, ax = plt.subplots(1, 2, figsize=(6.75, 2.1))
    for a, (pn, eps) in zip(ax, [("router", 0.05), ("router", 0.03)]):
        for m in HMETH2:
            rs = _hz_rows(R, m, pn, eps, 0.3)
            T = np.array([r["T"] for r in rs]); mu = np.array([np.mean(r["cost"]) / r["T"] for r in rs])
            se = np.array([1.96 * np.std(r["cost"], ddof=1) / np.sqrt(len(r["cost"])) / r["T"] for r in rs])
            ls = "--" if m in ("ltt_dbl", "ltt_fs_dbl", "ltt_cap", "ltt_fs_cap") else "-"
            a.errorbar(T, mu, yerr=se, marker="o", ms=2.2, lw=.9, ls=ls, c=COL[m], label=PNAME[m], capsize=1.2)
        a.axvline(1e5, c="gray", ls=":", lw=.8); a.set_xscale("log"); a.set_yscale("log")
        a.set_xlabel("deployed horizon $T$ (dotted: $T_0=10^5$)"); a.set_ylabel("regret / $T$")
        a.set_title(f"TicketRouter, $\\varepsilon={eps}$, $c=0.3$ (defaults)", fontsize=7)
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, ncol=5, loc="lower center", bbox_to_anchor=(0.5, -0.01), fontsize=5.6)
    fig.tight_layout(rect=(0, 0.14, 1, 1)); fig.savefig(f"{FIG}/fig_horizon.pdf"); plt.close(fig)

def tab_horizon2():
    R = load_over("horizon", "horizon_dbl")
    lines = []
    present = sorted({(r["pop"], r["eps"], r["c"]) for r in R}, key=lambda x: (x[0], -x[1], x[2]))
    for pn, eps, c in present:
        for m in HMETH2:
            cells = []
            for r in _hz_rows(R, m, pn, eps, c):
                mu, ci = reg(r); k = int(np.sum(r["unsafe_any"]))
                cells.append(f"{100*mu:.1f}\\,$\\pm$\\,{100*ci:.1f}" + (f"\\,\\textcolor{{cBad}}{{[{k}]}}" if k > 0 else ""))
            lines.append(f"{RLAB[pn]} & {eps} & {c} & {PNAME[m]} & " + " & ".join(cells) + " \\\\")
        lines[-1] += " \\midrule"
    open(f"{TAB}/horizon.tex", "w").write("\n".join(lines) + "\n")
    PK = {"router": "Rou", "workflow": "Wor"}
    online = ("ac", "ac_fs", "ac_warm"); newb = ("ltt_dbl", "ltt_fs_dbl", "ltt_cap", "ltt_fs_cap")
    WINS.clear(); wins_vs_new = {}; ac_vs_dbl = {}; acfs_vs_fsdbl = {}; online_vs_dbl = {}
    for pn, eps, c in present:
        mean = lambda m, T: np.mean(pick(R, method=m, c=c, pop=pn, eps=eps, T=T)["cost"])
        wins = []
        for k, T in enumerate(HT):
            wins.append(min(HMETH2, key=lambda m: mean(m, T)))
            wins_vs_new[(pn, eps, c, k)] = min(mean(m, T) for m in online) < min(mean(m, T) for m in newb)
            ac_vs_dbl[(pn, eps, c, k)] = mean("ac", T) < mean("ltt_dbl", T)
            acfs_vs_fsdbl[(pn, eps, c, k)] = mean("ac_fs", T) < mean("ltt_fs_dbl", T)
            online_vs_dbl[(pn, eps, c, k)] = min(mean(m, T) for m in online) < min(mean("ltt_dbl", T), mean("ltt_fs_dbl", T))
        json.dump(wins, open(f"{RES}/horizon_winners_{pn}_{eps}_{c}.json", "w"))
        WINS[(pn, eps, c)] = wins
        for m in HMETH2:
            for k, T in enumerate(HT):
                mu, _ = reg(pick(R, method=m, c=c, pop=pn, eps=eps, T=T))
                macro(f"hz{PK[pn]}{int(round(100*eps))}{int(round(10*c))}{m.replace('_','')}{k}", f"{100*mu:.1f}")
    for k, lab in enumerate(["A", "B", "C", "D", "E"]):
        macro(f"hzOnlineWins{lab}", f"{sum(w[k] in online for w in WINS.values())}")
        macro(f"hzOnlineBeatsNewBatch{lab}", f"{sum(v for (pn, e, c, kk), v in wins_vs_new.items() if kk == k)}")
        macro(f"hzOnlineBeatsDbl{lab}", f"{sum(v for (pn, e, c, kk), v in online_vs_dbl.items() if kk == k)}")
        macro(f"hzACbeatsDbl{lab}", f"{sum(v for (pn, e, c, kk), v in ac_vs_dbl.items() if kk == k)}")
        macro(f"hzACFSbeatsFsDbl{lab}", f"{sum(v for (pn, e, c, kk), v in acfs_vs_fsdbl.items() if kk == k)}")
    macro("hzConfigs", f"{len(WINS)}")
    macro("hzACbeatsDblTotal", f"{sum(ac_vs_dbl.values())}"); macro("hzACFSbeatsFsDblTotal", f"{sum(acfs_vs_fsdbl.values())}")
    macro("hzDblBeatsACTotal", f"{len(ac_vs_dbl) - sum(ac_vs_dbl.values())}")
    macro("hzFsDblBeatsACFSTotal", f"{len(acfs_vs_fsdbl) - sum(acfs_vs_fsdbl.values())}")
    macro("hzOnlineBeatsDblTotal", f"{sum(online_vs_dbl.values())}"); macro("hzPairs", f"{len(ac_vs_dbl)}")
    # unsafe counts of the new batch designs over the horizon experiment
    for m, key in [("ltt_dbl", "Dbl"), ("ltt_fs_dbl", "FsDbl"), ("ltt_cap", "Cap"), ("ltt_fs_cap", "FsCap")]:
        rr = [r for r in R if r["method"] == m]
        macro(f"hz{key}UnsafeMax", f"{max(int(np.sum(r['unsafe_any'])) for r in rr)}")
        macro(f"hz{key}UnsafeTot", f"{sum(int(np.sum(r['unsafe_any'])) for r in rr)}")
    # label spend of the doubling calibrator (mean audits) at each horizon on router eps=.05 c=.3
    for k, T in enumerate(HT):
        r = pick(R, method="ltt_dbl", c=0.3, pop="router", eps=0.05, T=T)
        macro(f"hzDblLabels{['A','B','C','D','E'][k]}", f"{np.mean(r['audits']):,.0f}".replace(",", "{,}"))

# =============================================================================
# Later additions: AC2 variants (results/adaptive*.json from run_adaptive.py).
# Macros carry the prefix "aTwo"; tables go to results/tables/adaptive_*.tex.
# =============================================================================
A2CELLS = [(p, 0.03, c) for p in REALP for c in (0.3, 1.0)] + [("router", 0.05, 0.3)]
A2NAME = {"ac": "\\algname", "ac_fs": "\\AC-FS", "ltt": "Offline calib.\\ (union)", "ltt_fs": "Offline calib.\\ (LTT-FS)",
          "etc": "Explore-then-commit",
          "ac2_fs": "\\ACtwo-FS (ours)", "ac2": "\\ACtwo (ours, union)",
          "ac2_fs_prpl": "\\ACtwo-FS, plug-in bet only (no dyadic hedge)",
          "ac2_fs_dyad": "\\ACtwo-FS, dyadic mixture only (no plug-in bet)",
          "ac2_fs_nofw": "\\ACtwo-FS, deferral labels at weight $q_t$",
          "ac2_fs_orig": "\\AC-FS increments at $\\gamma_H$ (weight $q_t$, dyadic)",
          "ac2_fs_gstar": "\\ACtwo-FS at $\\gamma^\\star$",
          "ac2_fs_kappa": "\\ACtwo-FS, plug-in $\\hat\\kappa_t$ schedule",
          "ac2_fs_dbl": "\\ACtwo-FS, geometric $\\gamma$ search",
          "ac2_kappa": "\\ACtwo (union), plug-in $\\hat\\kappa_t$ schedule"}
A2ORDER = ["ac", "ac_fs", "ltt", "ltt_fs", "ltt_cap", "ltt_fs_cap", "etc", "ac2_fs", "ac2", "ac2_fs_kappa", "ac2_fs_dbl", "ac2_kappa",
           "ac2_fs_gstar", "ac2_fs_orig", "ac2_fs_nofw", "ac2_fs_dyad", "ac2_fs_prpl"]
A2NAME.update({"ltt_cap": "Capped batch (union, 5{,}000 labels)", "ltt_fs_cap": "Capped batch (LTT-FS, 5{,}000 labels)"})
# certified methods compared for wins; the capped batch is included
A2CERT = ["ac", "ac_fs", "ltt", "ltt_fs", "ltt_cap", "ltt_fs_cap", "etc", "ac2_fs", "ac2"]

def n_growth(eps, c, kappa, ell, T):
    """Mean-growth batch size n_H = (T sqrt(2 eps ell) / (2 c kappa))^(2/3): the batch analogue of gamma_H."""
    return (T * np.sqrt(2 * eps * ell) / (2 * c * kappa)) ** (2 / 3)
A2KEY = {"banking77:tfidf": "BankTf", "banking77:bge": "BankBge", "clinc150:tfidf": "ClincTf",
         "clinc150:bge": "ClincBge", "civil:tfidf": "CivilTf", "router": "Router"}

def a2pick(R, **kw):
    out = [r for r in R if all(r.get(k) == v for k, v in kw.items())]
    return out[0] if out else None

def a2cell(r):
    if r is None: return "--"
    mu, ci = reg(r); k = int(np.sum(r["unsafe_any"]))
    s = f"{100*mu:.2f}"
    if k > 0: s += f"\\,\\textcolor{{cBad}}{{[{k}]}}"
    return record_cell(r, s)

def tab_adaptive(fn="adaptive", tag="P1"):
    R = load(fn)
    if tag == "P1":
        for pn,e,c in A2CELLS:
            for method in ("ltt_cap","ltt_fs_cap"):
                if a2pick(R,pop=pn,eps=e,c=c,variant=method) is None:
                    raise ValueError(f"Missing directly rerun capped-batch cell: {pn,e,c,method}")
    cols = [(p, 0.03) for p in REALP] + [("router", 0.05)]
    for c in [0.3, 1.0]:
        lines = []
        for m in A2ORDER:
            row = [A2NAME[m]]
            for pn, eps in cols:
                cc = 0.3 if pn == "router" else c
                row.append(a2cell(a2pick(R, pop=pn, eps=eps, c=cc, variant=m)))
            if all(x == "--" for x in row[1:]): continue
            lines.append(" & ".join(row) + " \\\\" + (" \\midrule" if m in ("etc", "ac2", "ac2_kappa") else ""))
        if c == 1.0 and tag == "P1" and any(r.get("repriced") for r in R):
            lines.append("\\multicolumn{7}{l}{\\scriptsize Capped-batch rows at $c=1$ are the $c=0.3$ streams re-priced (the batch does not depend on $c$ once capped).} \\\\")
        open(f"{TAB}/adaptive_{tag}_c{c}.tex", "w").write("\n".join(lines) + "\n")
    # per-cell macros, wins among certified methods, means over the five real pools
    wins = {}
    for pn, eps, c in A2CELLS:
        cand = {m: a2pick(R, pop=pn, eps=eps, c=c, variant=m) for m in A2CERT}
        cand = {m: r for m, r in cand.items() if r is not None}
        if len(cand) < len(A2CERT): continue
        best = min(cand, key=lambda m: np.mean(cand[m]["cost"]))
        wins[best] = wins.get(best, 0) + 1
        for m, r in cand.items():
            macro(f"aTwo{tag}{A2KEY[pn]}c{str(c).replace('.','p')}{m.replace('_','')}", f"{100*np.mean(r['cost'])/r['T']:.1f}")
            macro(f"aTwo{tag}{A2KEY[pn]}c{str(c).replace('.','p')}{m.replace('_','')}U", f"{int(np.sum(r['unsafe_any']))}")
    for m in A2CERT:
        macro(f"aTwo{tag}Wins{m.replace('_','')}", f"{wins.get(m, 0)}")
    macro(f"aTwo{tag}Cells", f"{sum(wins.values())}")
    for m in A2ORDER:
        for c in [0.3, 1.0]:
            vals = [np.mean(r["cost"]) / r["T"] for pn in REALP for r in [a2pick(R, pop=pn, eps=0.03, c=c, variant=m)] if r is not None]
            if len(vals) == len(REALP):
                macro(f"aTwo{tag}Meanc{str(c).replace('.','p')}{m.replace('_','')}", f"{100*np.mean(vals):.1f}")
            aud = [r["c"] * np.mean(r["audits"]) / r["T"] / (np.mean(r["cost"]) / r["T"]) for pn in REALP
                   for r in [a2pick(R, pop=pn, eps=0.03, c=c, variant=m)] if r is not None]
            if len(aud) == len(REALP):
                macro(f"aTwo{tag}AudFracc{str(c).replace('.','p')}{m.replace('_','')}", f"{100*np.mean(aud):.0f}")
    if tag == "P1":
        # ratios capped batch vs AC+-FS (means over the five real pools) and the cell-wise count where the cap wins
        for c in [0.3, 1.0]:
            a = [np.mean(a2pick(R, pop=pn, eps=0.03, c=c, variant="ac2_fs")["cost"]) for pn in REALP]
            b = [np.mean(a2pick(R, pop=pn, eps=0.03, c=c, variant="ltt_fs_cap")["cost"]) for pn in REALP]
            macro(f"aTwoP1RatioCapAcBfsc{str(c).replace('.','p')}", f"{np.mean(a)/np.mean(b):.1f}")
            ac_ = [np.mean(a2pick(R, pop=pn, eps=0.03, c=c, variant="ac")["cost"]) for pn in REALP]
            macro(f"aTwoP1RatioAcAcBfsc{str(c).replace('.','p')}", f"{np.mean(ac_)/np.mean(a):.1f}")
            macro(f"aTwoP1CapWinsCellsc{str(c).replace('.','p')}", f"{sum(x > y for x, y in zip(a, b))}")
        rt = a2pick(R, pop="router", eps=0.05, c=0.3, variant="ltt_fs_cap"); ra = a2pick(R, pop="router", eps=0.05, c=0.3, variant="ac2_fs")
        if rt is not None and ra is not None:
            macro("aTwoP1RouterRatioCapAcBfs", f"{np.mean(ra['cost'])/np.mean(rt['cost']):.1f}")
        # the capped-batch unsafe counts (max over the six run cells)
        cr = [r for r in R if r["variant"] == "ltt_fs_cap" and not r.get("repriced")]
        macro("aTwoP1CapUnsafeMax", f"{max(int(np.sum(r['unsafe_any'])) for r in cr)}")
        macro("aTwoP1CapUnsafeTot", f"{int(sum(np.sum(r['unsafe_any']) for r in cr))}")
        macro("aTwoP1CapStreams", f"{sum(len(r['unsafe_any']) for r in cr):,}".replace(",", "{,}"))
    # unsafe totals of the new certified variants
    for m in ["ac2_fs", "ac2", "ac2_fs_prpl", "ac2_fs_dyad", "ac2_fs_kappa", "ac2_fs_dbl", "ac2_kappa"]:
        rr = [r for r in R if r["variant"] == m]
        if rr:
            macro(f"aTwo{tag}Unsafe{m.replace('_','')}", f"{int(sum(np.sum(r['unsafe_any']) for r in rr))}")
            macro(f"aTwo{tag}Streams{m.replace('_','')}", f"{sum(len(r['unsafe_any']) for r in rr):,}".replace(",", "{,}"))
            macro(f"aTwo{tag}UnsafeMax{m.replace('_','')}", f"{max(int(np.sum(r['unsafe_any'])) for r in rr)}")
    if tag == "P2":
        tn = load("adaptive_P2_tuning")
        if tn:
            for key, d in tn["tuned"].items():
                e, c = key.split("|")
                for m, mm in d.items():
                    macro(f"aTwoMult{m.replace('_','')}e{int(round(float(e)*100))}c{c.replace('.','p')}", f"{mm:.3g}")
    # gamma values
    import run_experiments as RE
    import engine as E
    for eps, c in [(0.03, 0.3), (0.03, 1.0), (0.05, 0.3)]:
        k = f"e{int(round(eps*100))}c{str(c).replace('.','p')}"
        macro(f"aTwoGammaStar{k}", f"{RE.gamma_star(eps, c):.1f}")
        macro(f"aTwoGammaHfs{k}", f"{E.gamma_growth(eps, c, RE.KAPPA_HAT, np.log(1/RE.DELTA)):.2f}")
        macro(f"aTwoGammaHun{k}", f"{E.gamma_growth(eps, c, RE.KAPPA_HAT, np.log(RE.K_DEF/RE.DELTA)):.2f}")
        macro(f"aTwoNHfs{k}", f"{n_growth(eps, c, RE.KAPPA_HAT, np.log(1/RE.DELTA), 100_000):,.0f}".replace(",", "{,}"))
        macro(f"aTwoNHun{k}", f"{n_growth(eps, c, RE.KAPPA_HAT, np.log(RE.K_DEF/RE.DELTA), 100_000):,.0f}".replace(",", "{,}"))
        macro(f"aTwoNStar{k}", f"{RE.n_star(eps, c, 100_000):,.0f}".replace(",", "{,}") if hasattr(RE, "n_star") else "--")

def tab_adaptive_delta():
    R = load("adaptive_delta")
    lines = []
    for d in [0.05, 0.2]:
        for pn, eps in SIM + [("banking77:bge", 0.03)]:
            for T in [10_000, 100_000]:
                cells = []
                for m in ["ac2_fs", "ac2"]:
                    r = a2pick(R, delta=d, pop=pn, eps=eps, T=T, variant=m)
                    if r is None: cells.append("--"); continue
                    k = int(np.sum(r["unsafe_any"]))
                    cells.append(f"{k}" if k == 0 else f"\\textcolor{{cBad}}{{{k}}}")
                lines.append(f"{d} & {RLAB[pn]} & {eps} & {T:,} & ".replace(",", "{,}") + " & ".join(cells) + " \\\\")
        lines[-1] += " \\midrule"
    open(f"{TAB}/adaptive_delta.tex", "w").write("\n".join(lines) + "\n")
    for m in ["ac2_fs", "ac2"]:
        for d in [0.05, 0.2]:
            rr = [r for r in R if r["variant"] == m and r["delta"] == d]
            if not rr: continue
            k = f"aTwoDelta{m.replace('_','')}{'Five' if d == 0.05 else 'Twenty'}"
            macro(k + "Max", f"{max(int(np.sum(r['unsafe_any'])) for r in rr)}")
            macro(k + "Tot", f"{int(sum(np.sum(r['unsafe_any']) for r in rr))}")
            macro(k + "Streams", f"{sum(len(r['unsafe_any']) for r in rr):,}".replace(",", "{,}"))
            macro(k + "Rate", f"{100*sum(int(np.sum(r['unsafe_any'])) for r in rr)/sum(len(r['unsafe_any']) for r in rr):.2f}")

def tab_adaptive_horizon():
    R = load("adaptive_horizon")
    # baselines (same seeds and cells) come from results/horizon.json
    H = load("horizon") or []
    R = R + [dict(r, variant=r["method"]) for r in H if r["pop"] == "router" and r["eps"] == 0.05 and r["c"] == 0.3]
    HD = load("horizon_dbl") or []
    R = R + [dict(r, variant=r["method"]) for r in HD if r["pop"] == "router" and r["eps"] == 0.05 and r["c"] == 0.3
             and r["method"] in ("ltt_cap", "ltt_fs_cap", "ltt_fs_dbl")]
    A2NAME.setdefault("ltt_fs_dbl", "Doubling batch (LTT-FS)")
    meths = ["ac2_fs", "ac2", "ac_fs", "ltt", "ltt_fs", "ltt_fs_dbl", "ltt_cap", "ltt_fs_cap", "etc"]
    Ts = [10_000, 30_000, 100_000, 300_000, 1_000_000]
    lines = []
    for pn, eps, c in [("router", 0.05, 0.3)]:
        wins = []
        for T in Ts:
            rs = {m: a2pick(R, pop=pn, eps=eps, c=c, T=T, variant=m) for m in meths}
            if any(v is None for v in rs.values()): continue
            wins.append(min(meths, key=lambda m: np.mean(rs[m]["cost"])))
        for m in meths:
            cells = []
            for k, T in enumerate(Ts):
                r = a2pick(R, pop=pn, eps=eps, c=c, T=T, variant=m)
                if r is None: cells.append("--"); continue
                mu, ci = reg(r); cells.append(f"{100*mu:.1f}\\,$\\pm$\\,{100*ci:.1f}")
                macro(f"aTwoHz{A2KEY[pn]}{m.replace('_','')}{k}", f"{100*mu:.1f}")
            lines.append(f"{RLAB[pn]} & {eps} & {c} & {A2NAME[m]} & " + " & ".join(cells) + " \\\\")
        lines[-1] += " \\midrule"
        for k, w in enumerate(wins):
            macro(f"aTwoHzWin{A2KEY[pn]}{k}", A2NAME[w])
        macro(f"aTwoHzOnlineWins{A2KEY[pn]}", f"{sum(w in ('ac2_fs', 'ac2', 'ac_fs') for w in wins)}")
    open(f"{TAB}/adaptive_horizon.tex", "w").write("\n".join(lines) + "\n")

def tab_adaptive_all():
    if load("adaptive") is not None: tab_adaptive("adaptive", "P1")
    if load("adaptive_P2") is not None: tab_adaptive("adaptive_P2", "P2")
    tab_adaptive_delta(); tab_adaptive_horizon()



# ---- earlier comparison: real pools (eps=3%, c=.3) + TicketRouter (eps=5%, c=.3), P1, selected rows ----
def tab_main_real():
    Rr = load_over("real", "real_tuned", "real_naive", "real_dbl"); Rm = load_over("main", "main_tuned")
    A = load("adaptive")
    cols = [(p, 0.03) for p in REALP] + [("router", 0.05)]
    Hd = load("horizon_dbl"); Dn = load("delta_naive")
    def base_row(m):
        cells = []
        for pn, eps in cols:
            R = Rr if pn != "router" else Rm
            r = pick(R, pop=pn, eps=eps, c=0.3, method=m, protocol="P1")
            if r is None and pn == "router" and Hd is not None and m in ("ltt_dbl", "ltt_fs_dbl", "ltt_cap", "ltt_fs_cap"):
                r = pick(Hd, pop=pn, eps=eps, c=0.3, method=m, T=100_000)        # same P1 cell, horizon run
            if r is None and pn == "router" and Dn is not None and m == "naive_pt":
                r = pick(Dn, pop=pn, eps=eps, method=m, T=100_000, delta=0.05, gmult=1.0)   # 1,000 streams
            if r is None: raise ValueError(f"Missing headline table row: {pn,eps,m}")
            cells.append(a2cell(r))
        return cells
    def a2_row(var):
        selected=[a2pick(A,pop=pn,eps=eps,c=0.3,variant=var) for pn,eps in cols]
        if any(r is None for r in selected):raise ValueError(f"Missing headline AC+ row: {var}")
        return [a2cell(r) for r in selected]
    rows = [("Full feedback (reference)", base_row("full"), "rule"),
            ("\\algname (ours)", base_row("ac"), ""),
            ("\\AC-FS (ours)", base_row("ac_fs"), ""),
            ("\\ACtwo (ours, union)", a2_row("ac2"), ""),
            ("\\ACtwo-FS (ours)", a2_row("ac2_fs"), ""),
            ("\\ACtwo-FS, plug-in $\\hat\\kappa_t$ (ours)", a2_row("ac2_fs_kappa"), "rule"),
            ("Pointwise bound, no time corr.", base_row("naive_pt"), "rule"),
            ("Explore-then-commit", base_row("etc"), ""),
            ("Offline calib.\\ (union)", base_row("ltt"), ""),
            ("Offline calib.\\ (LTT-FS)", base_row("ltt_fs"), ""),
            ("Doubling batch (union)", base_row("ltt_dbl"), ""),
            ("Doubling batch (LTT-FS)", base_row("ltt_fs_dbl"), ""),
            ("Capped batch (union, 5{,}000 labels)", base_row("ltt_cap"), ""),
            ("Capped batch (LTT-FS, 5{,}000 labels)", base_row("ltt_fs_cap"), "rule"),
            ("Plug-in IPW (uncertified)", base_row("plugin"), "")]
    lines = []
    for name, cells, rule in rows:
        if all(c == "--" for c in cells): continue
        lines.append(f"{name} & " + " & ".join(cells) + " \\\\" + (" \\midrule" if rule == "rule" else ""))
    open(f"{TAB}/main_real.tex", "w").write("\n".join(lines) + "\n")
    compact = [rows[i] for i in (0, 1, 3, 4, 12, 13)]
    short_lines = [name + " & " + " & ".join(cells) + " \\\\" for name,cells,_ in compact]
    open(f"{TAB}/main_real_compact.tex", "w").write("\n".join(short_lines) + "\n")


def round1_all():
    """Everything of the original experiments plus the later baseline / AC+ additions."""
    fig_sim(); fig_rates(); fig_cost(); fig_lb(); fig_horizon()
    tab_main(); tab_real(); tab_grid(); tab_lb(); tab_horizon(); tab_defaults()
    tab_delta(); tab_noise()
    tab_real2(); tab_delta2(); tab_slopes2(); fig_horizon2(); tab_horizon2()   # later: naive / doubling / capped
    tab_adaptive_all()                                                        # later: AC+ (ac2, ac2_fs)


# =======================================================================================
# Later additions: noise-aware certificates, empirical annotator noise.
# =======================================================================================
NAME2 = {"ac": "\\AC", "ac_fs": "\\AC-FS", "ac_trusted": "\\AC-T (trusted audits)", "ac_trusted_fs": "\\AC-T-FS",
         "ac_debias": "\\AC-D (known $\\eta$)", "ac_debias_fs": "\\AC-D-FS", "ltt": "Offline (union)",
         "ltt_fs": "LTT-FS", "etc": "Explore-then-commit"}
NOISE2_CELLS = [("sym", 0.0), ("sym", 0.01), ("sym", 0.02), ("sym", 0.05), ("sym", 0.10),
                ("miss", 0.05), ("miss", 0.10), ("miss", 0.20)]
NOISE2_POPS = [("router", 0.05), ("banking77:bge", 0.03), ("civil:tfidf", 0.03)]


def _cell_short(r):
    k, n = int(np.sum(r["unsafe_any"])), len(r["unsafe_any"]); mu, ci = reg(r)
    us = f"{k}" if k == 0 else f"\\textcolor{{cBad}}{{{k}}}"
    return f"{100*mu:.1f}\\,({us})"


def tab_noise2():
    """Table: AC-FS, the noise-aware certificates and the batch methods under the noise cells."""
    R = load("noise2"); R0 = load("noise")
    md = lambda r: r.get("noise_mode", "sym")

    def get(src, pn, mode, eta, mth, f, ncal=None):
        rr = [x for x in src if x["pop"] == pn and md(x) == mode and abs(x["noise"] - eta) < 1e-9 and x["method"] == mth
              and abs(x["gmult"] - f) < 1e-9 and (ncal is None or x.get("noise_cal") == ncal)]
        return rr[0] if rr else None
    lines, summ = [], {}
    for pn, eps in NOISE2_POPS:
        for f in [1.0, 0.125]:
            g = "$\\gamma^\\star$" if f == 1 else "$\\gamma^\\star/8$"
            for mth in ["ac", "ac_fs", "ac_trusted", "ac_trusted_fs", "ac_debias", "ac_debias_fs"]:
                src = R0 if mth == "ac" else R
                cells = []
                for mode, eta in NOISE2_CELLS:
                    r = get(src, pn, mode, eta, mth, f)
                    cells.append(_cell_short(r) if r else "--")
                    if r and f == 1.0: summ.setdefault((mth, mode, eta), []).append((reg(r)[0], int(np.sum(r["unsafe_any"]))))
                lines.append(f"{RLAB[pn]} & {eps} & {g} & {NAME2[mth]} & " + " & ".join(cells) + " \\\\")
        for mth, ncal, tag in [("ltt", False, "audit-quality labels"), ("ltt", True, "deferral-quality labels"),
                               ("ltt_fs", False, "audit-quality labels"), ("ltt_fs", True, "deferral-quality labels"),
                               ("etc", True, "deferral labels")]:
            cells = []
            for mode, eta in NOISE2_CELLS:
                r = get(R, pn, mode, eta, mth, 1.0, ncal)
                if r is None and not ncal: r = get(R, pn, "sym", 0.0, mth, 1.0, False)   # clean labels: noise-independent
                cells.append(_cell_short(r) if r else "--")
                if r: summ.setdefault((mth + ("" if ncal else "_clean"), mode, eta), []).append((reg(r)[0], int(np.sum(r["unsafe_any"]))))
            lines.append(f"{RLAB[pn]} & {eps} & -- & {NAME2[mth]}, {tag} & " + " & ".join(cells) + " \\\\")
        lines.append("\\midrule")
    open(f"{TAB}/noise2.tex", "w").write("\n".join(lines[:-1]) + "\n")
    # compact summary: mean regret over the three pools at gamma* (and total unsafe streams)
    slines = []
    for mth in ["ac", "ac_fs", "ac_trusted", "ac_trusted_fs", "ac_debias", "ac_debias_fs", "ltt_clean", "ltt", "ltt_fs_clean", "ltt_fs", "etc"]:
        cells = []
        for mode, eta in NOISE2_CELLS:
            v = summ.get((mth, mode, eta))
            if not v: cells.append("--"); continue
            mu = 100 * np.mean([a for a, _ in v]); k = sum(b for _, b in v)
            us = f"{k}" if k == 0 else f"\\textcolor{{cBad}}{{{k}}}"
            cells.append(f"{mu:.1f}\\,({us})")
            macro(f"nzSum{mth.replace('_', '')}{mode}{int(round(1000*eta))}", f"{mu:.1f}")
            macro(f"nzUns{mth.replace('_', '')}{mode}{int(round(1000*eta))}", f"{k}")
        name = NAME2[mth.replace("_clean", "")] + (", audit-quality labels" if mth.endswith("_clean") else
                                                   (", deferral-quality labels" if mth in ("ltt", "ltt_fs") else ""))
        slines.append(f"{name} & " + " & ".join(cells) + " \\\\")
    open(f"{TAB}/noise2_summary.tex", "w").write("\n".join(slines) + "\n")
    macro("nzStreams", f"{len(R[0]['unsafe_any'])}")
    router_fs = get(R, "router", "miss", .20, "ac_fs", .125)
    if router_fs is None: raise ValueError("Missing Router missed-error diagnostic")
    macro("nzRouterFSFastMissTwenty", f"{int(sum(router_fs['unsafe_any']))}")


def noise_model_stats():
    """Empirical annotator-noise model on the civil pool and the fail-safe condition of Q5(b)."""
    import populations as Pp
    p = Pp.real_pool("civil", "tfidf"); eta = Pp.civil_eta(); eps = 0.03
    L, v = p["L"], p["v"]
    Phi, ts = Pp.truth(p, eps)
    macro("etaBar", f"{100*eta.mean():.1f}"); macro("etaMedian", f"{100*np.median(eta):.1f}")
    macro("etaPosFrac", f"{100*(eta > 0).mean():.0f}")
    macro("etaGivenErr", f"{100*eta[L == 1].mean():.1f}"); macro("etaGivenOk", f"{100*eta[L == 0].mean():.1f}")
    order = np.argsort(v); vs = v[order]
    G = np.concatenate([[0.0], np.cumsum((eta * (1 - 2 * L))[order])]) / len(v)   # Phi~ - Phi for tau_t = 0
    cum = np.concatenate([[0.0], np.cumsum((L - eps)[order])]) / len(v)
    vgrid = np.concatenate([[0.0], vs])
    obs = cum + G
    ts_obs = vgrid[np.where(obs <= 0)[0].max()]
    macro("tauStarCivil", f"{100*ts:.1f}"); macro("tauObsCivil", f"{100*ts_obs:.1f}")
    i = np.searchsorted(vs, ts, side="right")
    macro("GatTauStar", f"{100*G[i]:+.2f}")
    sl = v > ts                                     # deferred slice at tau*
    r_sl = L[sl].mean(); wr = (eta[sl] * L[sl]).sum() / eta[sl].sum()
    macro("sliceErrCivil", f"{100*r_sl:.1f}"); macro("sliceErrEtaCivil", f"{100*wr:.1f}")
    sl2 = (v > ts) & (v <= min(1.0, ts + 0.05))     # the slice just above tau* (next 5 coverage points)
    macro("sliceErrEtaNextCivil", f"{100*(eta[sl2] * L[sl2]).sum() / eta[sl2].sum():.1f}")
    macro("sliceErrNextCivil", f"{100*L[sl2].mean():.1f}")
    Phi_at = Phi(ts_obs)
    macro("PhiAtTauObs", f"{100*Phi_at:+.2f}")
    with np.errstate(divide="ignore", invalid="ignore"):
        macro("RiskAtTauObs", f"{100*(eps + Phi_at / ts_obs):.2f}")
    return dict(ts=ts, ts_obs=ts_obs)


def tab_noise_civil():
    R = load("noise_civil"); RR = load("real")

    def clean(mth):
        return pick(RR, pop="civil:tfidf", eps=0.03, c=0.3, method=mth, protocol="P1") if RR else None
    lines = []
    rows = [("ac", 1.0, None), ("ac_fs", 1.0, None), ("ac_trusted", 1.0, None), ("ac_trusted_fs", 1.0, None),
            ("ac_debias", 1.0, None), ("ac_debias_fs", 1.0, None),
            ("ac", .125, None), ("ac_fs", .125, None), ("ac_trusted", .125, None), ("ac_trusted_fs", .125, None),
            ("ac_debias", .125, None), ("ac_debias_fs", .125, None),
            ("ltt", 1.0, False), ("ltt", 1.0, True), ("ltt_fs", 1.0, False), ("ltt_fs", 1.0, True), ("etc", 1.0, True)]
    for mth, f, ncal in rows:
        rr = [x for x in R if x["method"] == mth and abs(x["gmult"] - f) < 1e-9 and (ncal is None or x.get("noise_cal") == ncal)]
        if not rr: continue
        r = rr[0]
        mu, ci = reg(r); k, n = int(np.sum(r["unsafe_any"])), len(r["unsafe_any"])
        us = f"{k}/{n}" if k == 0 else f"\\textcolor{{cBad}}{{{k}/{n}}}"
        c0 = clean(mth) if f == 1.0 else None
        ref = f"{100*reg(c0)[0]:.1f}" if c0 else "--"
        g = "" if mth in ("ltt", "ltt_fs", "etc") else (" ($\\gamma^\\star$)" if f == 1 else " ($\\gamma^\\star/8$)")
        tag = "" if ncal is None else (", audit-quality labels" if not ncal else ", deferral-quality labels")
        lines.append(f"{NAME2[mth]}{g}{tag} & {ref} & {100*mu:.1f}\\,$\\pm$\\,{100*ci:.1f} & {100*np.mean(r['auto']):.1f} & "
                     f"{100*np.mean(r['audits'])/r['T']:.1f} & {us} & {100*np.mean(r['max_excess']):.2f} & {100*np.max(r['max_excess']):.2f} \\\\")
        key = f"nc{mth.replace('_', '')}{'A' if f == 1 else 'B'}{'' if ncal is None else ('clean' if not ncal else 'noisy')}"
        macro(key + "Reg", f"{100*mu:.1f}"); macro(key + "Uns", f"{k}"); macro(key + "Auto", f"{100*np.mean(r['auto']):.1f}")
        macro(key + "Aud", f"{100*np.mean(r['audits'])/r['T']:.1f}"); macro(key + "MaxExc", f"{100*np.max(r['max_excess']):.2f}")
        if c0: macro(key + "Clean", ref)
    open(f"{TAB}/noise_civil.tex", "w").write("\n".join(lines) + "\n")
    macro("ncStreams", f"{len(R[0]['unsafe_any'])}")


def tab_matched_batches():
    """Matched P1 run-family comparison, with exact source-row provenance."""
    data = load("adaptive")
    columns = [("router", .05), ("router", .03), ("workflow", .05)]
    methods = [("ac2", r"\ACtwo, union"), ("ac2_fs", r"\ACtwo-FS"),
               ("ltt_cap", "Capped union"), ("ltt_fs_cap", "Capped FS"),
               ("ltt_fs", r"Larger FS ($n^\star$)")]
    lines = []
    for method, label in methods:
        cells = []
        for pop, eps in columns:
            matches = [r for r in data if r['pop'] == pop and r['eps'] == eps
                       and r['c'] == .3 and r['T'] == 100000 and r['variant'] == method
                       and r.get('protocol') == 'P1']
            if len(matches) != 1:
                raise ValueError(f"Expected one matched cell: {pop, eps, method}")
            r = matches[0]
            cells.append(record_cell(r, f"{100*np.mean(r['cost'])/r['T']:.2f}"))
        lines.append(label + ' & ' + ' & '.join(cells) + r' \\')
    text = r'''\begin{table}[t]
\centering\scriptsize\setlength{\tabcolsep}{3pt}
\caption{Matched costs (\% of $T$): P1 adaptive runs, $c=.3$, $T=10^5$,
200 streams. Capped batches use $5{,}000$ labels; safety intervals are in
\cref{tab:adaptive,tab:coverage-P1}.}
\label{tab:matched-batches}
\begin{tabular}{lrrr}\toprule
 & Router & Router & Workflow\\
Method & $\eps=.05$ & $\eps=.03$ & $\eps=.05$\\\midrule
'''
    text += '\n'.join(lines) + '\n' + r'\bottomrule\end{tabular}\end{table}' + '\n'
    with open(f"{TAB}/matched_tests.tex", "w") as f:
        f.write(text)


def fig_rate_components():
    """Describe AC's cost components; do not fit a minimax lower bound."""
    data = load('rates')
    fig, axes = plt.subplots(1, 3, figsize=(6.75, 2.0))
    for ax, pop in zip(axes, ['linear', 'router', 'banking77:bge']):
        rows = sorted([r for r in data if r['pop'] == pop and r['method'] == 'ac'],
                      key=lambda r: r['T'])
        ts = [r['T'] for r in rows]
        for metric, label, color in [('audits', 'Audit expenditure', '#2563EB'),
                                     ('short', 'Coverage shortfall', '#D97706')]:
            values = [np.asarray(r[metric]) * (r['c'] if metric == 'audits' else 1) for r in rows]
            means = [v.mean() for v in values]
            ci = [1.96*v.std(ddof=1)/np.sqrt(len(v)) for v in values]
            ax.errorbar(ts, means, yerr=ci, color=color, marker='o', ms=2, lw=1, label=label)
        ax.set(xscale='log', yscale='log', xlabel='Horizon $T$', title=RLAB[pop])
    axes[0].set_ylabel('Cumulative cost')
    axes[1].legend(frameon=False, fontsize=6)
    fig.tight_layout()
    fig.savefig(f'{FIG}/fig_rate_components.pdf')
    plt.close(fig)


def extended_all():
    tab_main_real()
    tab_matched_batches(); fig_rate_components()
    noise_model_stats()
    tab_noise2(); tab_noise_civil()


if __name__ == "__main__":
    from validate_results import validate
    validate(RES)
    round1_all()
    keys1 = set(MAC)
    extended_all()                                             # macros of the later additions
    with open(f"{RES}/macros_extended.tex", "w") as f:        # the later macros alone (for inspection)
        for k, v in sorted(MAC.items()):
            if k not in keys1:
                f.write(f"\\newcommand{{\\{san(k)}}}{{{v}}}\n")
    write_macros()                                           # macros.tex carries every macro, each once
    print("figures/tables written:", len(keys1), "macros (main + naive/doubling + AC+),",
          len(MAC) - len(keys1), "later macros; macros.tex has", len(MAC))

if __name__ == "__main__":
    PROVENANCE["macro_source_scope"]="Conservative dependency set: numeric rows accessed by the generator through macro emission. Rendered cell records identify exact rows."
    PROVENANCE["source_hashes"]={p:hashlib.sha256(open(os.path.join(RES,p),"rb").read()).hexdigest() for p in os.listdir(RES) if p.endswith(".json") and p != "figure_provenance.json"}
    PROVENANCE["generator_sources"]={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob('*.py')}
    PROVENANCE["pool_inputs"]={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(P.DATA).glob('*.npz')}
    PROVENANCE["tables"]={name:dict(generator=fn,source_rows=[dict(file=f,row=i) for f,i in sorted(READS.get(fn,set()))],sha256=hashlib.sha256(Path(TAB,name).read_bytes()).hexdigest()) for name,fn in TABLE_GENERATORS.items()}
    PROVENANCE["non_row_sources"]="Analytical defaults and pool summaries are reproduced by the named generator with the hashed generator sources and pool inputs; they need no experiment row."
    with open(os.path.join(RES,"figure_provenance.json"),"w") as f:json.dump(PROVENANCE,f,indent=2)
