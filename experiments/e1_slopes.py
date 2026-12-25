"""E1 log-log slopes of the theorem rates, read from the archived results; nothing is rerun.

    python3 experiments/e1_slopes.py        # from paper/

Writes results/e1-slopes-20261210/ (summary.json, report.md, environment.txt, manifest.json last)
and the table body results/tables/e1_slopes_table.tex. render_macros.py reads the macros from summary.json.

Checks before anything is written:
  1. results/rates.json and results/slopes.json have the SHA-256 values in SOURCES, those of the
     archived original run.
  2. Slopes recomputed from rates.json with the procedure of make_figures.fig_rates (least squares
     of log mean cost on log T over the three largest T; 500 bootstrap resamples of streams with
     default_rng(0) for each pool and method; 2.5% and 97.5% quantiles) equal slopes.json to 1e-9.

The slopes had been seen before, so this is a consistency check without a pass criterion.
One-sided methods are ac, ac_fs and xu (Decoupled). Explore-then-commit stays in summary.json and report.md but is left out of the table
and the macros: its exploration length is the same at every T, so its slope reflects that choice.
"""
import hashlib
import json
import os
import platform
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PAPER = os.path.normpath(os.path.join(HERE, ".."))
RES = os.path.join(PAPER, "results")
OUT = os.path.join(RES, "e1-slopes-20261210")
TABLE = os.path.join(RES, "tables", "e1_slopes_table.tex")
SOURCES = {
    "results/rates.json": "ae272f5b5cc5d26e53d9ec6c100949d51099a1a75816ba3bb22d55faac86b872",
    "results/slopes.json": "83999305d3ee3ad3f643ba5746907d5145f285f681b016f1fe6327cb93a42975",
}

POOLS = [("linear", "LinearRisk"), ("router", "TicketRouter"), ("banking77:bge", "Banking77/BGE")]
FULL = ["full"]
ONE_SIDED = ["ac", "ac_fs", "xu"]
EXCLUDED = {"etc": "exploration length fixed across T, so the slope reflects that choice, not a rate"}
METHODS = FULL + ONE_SIDED + list(EXCLUDED)
N_FIT, N_BOOT, TOL = 3, 500, 1e-9


def sha256_file(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def load_json(rel):
    with open(os.path.join(PAPER, rel), encoding="utf-8") as f:
        return json.load(f)


def rows_for(R, pool, method):
    return sorted([r for r in R if r["pop"] == pool and r["method"] == method], key=lambda r: r["T"])


def fit_slopes(R):
    """The slope procedure of make_figures.fig_rates: {(pool, method): (point, lo, hi)}."""
    out = {}
    for pool, _ in POOLS:
        for m in METHODS:
            rs = rows_for(R, pool, m)
            T = np.array([r["T"] for r in rs])
            C = np.array([np.asarray(r["cost"]) for r in rs])
            x = np.log(T[-N_FIT:])
            rng = np.random.default_rng(0)
            bs = []
            for _ in range(N_BOOT):
                idx = rng.integers(0, C.shape[1], C.shape[1])
                bs.append(np.polyfit(x, np.log(np.maximum(C[-N_FIT:, idx].mean(1), 1e-9)), 1)[0])
            s = np.polyfit(x, np.log(np.maximum(C.mean(1)[-N_FIT:], 1e-9)), 1)[0]
            out[(pool, m)] = (float(s), float(np.quantile(bs, .025)), float(np.quantile(bs, .975)))
    return out


def check_sources():
    got = {rel: sha256_file(os.path.join(PAPER, rel)) for rel in SOURCES}
    bad = [rel for rel in SOURCES if SOURCES[rel] != got[rel]]
    if bad:
        raise SystemExit(f"not the archived files: {bad}")
    return got


def check_reproduction(R, stored):
    recomputed = fit_slopes(R)
    diff = max(abs(a - b) for k, v in recomputed.items() for a, b in zip(v, stored[f"{k[0]}|{k[1]}"]))
    if diff > TOL:
        raise SystemExit(f"slopes.json does not reproduce from rates.json (max diff {diff:.3g})")
    return recomputed, diff


def git_state():
    def run(*args):
        return subprocess.run(["git", "-C", HERE, *args], capture_output=True, text=True, check=True).stdout.strip()
    try:
        return dict(head=run("rev-parse", "HEAD"), experiments_dirty=bool(run("status", "--porcelain", "--", ".")))
    except (OSError, subprocess.CalledProcessError):
        return None


def fmt(x):
    return f"{x:.2f}"


def build_summary(R, sources, slopes, diff):
    pools = {}
    for pool, label in POOLS:
        fit_rows = rows_for(R, pool, "full")[-N_FIT:]
        n0 = sorted({r["params"]["n0"] for r in rows_for(R, pool, "etc")})
        if len(n0) != 1:
            raise SystemExit(f"explore-then-commit length varies with T on {pool}: {n0}")
        pools[pool] = dict(label=label, eps=fit_rows[0]["eps"], c=fit_rows[0]["c"],
                           protocol=fit_rows[0]["protocol"], streams=len(fit_rows[0]["cost"]),
                           T_fit=[r["T"] for r in fit_rows], etc_n0=n0[0],
                           slopes={m: dict(zip(("point", "lo", "hi"), slopes[(pool, m)])) for m in METHODS})
    one = [slopes[(p, m)][0] for p, _ in POOLS for m in ONE_SIDED]
    full = [slopes[(p, m)][0] for p, _ in POOLS for m in FULL]
    macros = dict(SlOneLo=fmt(min(one)), SlOneHi=fmt(max(one)), SlFullLo=fmt(min(full)), SlFullHi=fmt(max(full)))
    return dict(rule="consistency check on slopes already seen; no pass criterion; etc is left out of the table and the macros",
                sources={rel: dict(sha256=h, matches_archived_sha256=True) for rel, h in sources.items()},
                fit=dict(procedure="make_figures.fig_rates", n_largest_T=N_FIT, bootstrap=N_BOOT, seed=0,
                         quantiles=[0.025, 0.975]),
                reproduction=dict(max_abs_diff=diff, tol=TOL, ok=True),
                full=FULL, one_sided=ONE_SIDED, excluded=EXCLUDED, pools=pools, macros=macros,
                created_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), git=git_state())


def table_rows(sm):
    """Body of the section-6 table: point slopes, one row per pool (ETC left out)."""
    lines = []
    for pool, _ in POOLS:
        p = sm["pools"][pool]
        cells = [fmt(p["slopes"][m]["point"]) for m in FULL + ONE_SIDED]
        lines.append(f"{p['label']} & {p['eps']:g} & " + " & ".join(cells) + " \\\\")
    return "\n".join(lines) + "\n"


def report(sm):
    head = "| Pool | eps | " + " | ".join(METHODS) + " |"
    lines = ["# E1: log-log slopes", "",
             "Written by `experiments/e1_slopes.py` from `summary.json`. Entries: point estimate [bootstrap 95% interval].",
             f"Largest difference from the archived `slopes.json`: {sm['reproduction']['max_abs_diff']:.1e}.", "",
             head, "|" + "---|" * (len(METHODS) + 2)]
    for pool, _ in POOLS:
        p = sm["pools"][pool]
        cells = [f"{fmt(s['point'])} [{fmt(s['lo'])}, {fmt(s['hi'])}]" for s in (p["slopes"][m] for m in METHODS)]
        lines.append(f"| {p['label']} | {p['eps']:g} | " + " | ".join(cells) + " |")
    lines += ["", "`etc` is left out of the section-6 table and the macros: its exploration length does not change with T, n0 = "
              + ", ".join(f"{sm['pools'][p]['etc_n0']:,} ({sm['pools'][p]['label']})" for p, _ in POOLS) + ".", "",
              "Macros: " + ", ".join(f"`\\{k}` = {v}" for k, v in sm["macros"].items()) + "."]
    return "\n".join(lines) + "\n"


def environment():
    os_name = "unknown"
    if os.path.exists("/etc/os-release"):
        with open("/etc/os-release") as f:
            kv = dict(line.rstrip("\n").split("=", 1) for line in f if "=" in line)
        os_name = kv.get("PRETTY_NAME", "unknown").strip('"')
    return "\n".join([f"os: {os_name}", f"kernel: {platform.release()}", f"machine: {platform.machine()}",
                      f"python: {platform.python_version()}", f"numpy: {np.__version__}"]) + "\n"


def write(path, text):
    with open(path + ".tmp", "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    os.replace(path + ".tmp", path)


def manifest():
    files = {}
    for root, _, names in os.walk(OUT):
        for name in names:
            rel = os.path.relpath(os.path.join(root, name), OUT).replace(os.sep, "/")
            if rel != "manifest.json":
                files[rel] = dict(sha256=sha256_file(os.path.join(root, name)),
                                  bytes=os.path.getsize(os.path.join(root, name)))
    return json.dumps(dict(directory="results/e1-slopes-20261210", files=dict(sorted(files.items()))), indent=1) + "\n"


def main():
    sources = check_sources()
    R, stored = load_json("results/rates.json"), load_json("results/slopes.json")
    slopes, diff = check_reproduction(R, stored)
    sm = build_summary(R, sources, slopes, diff)
    os.makedirs(OUT, exist_ok=True)
    write(os.path.join(OUT, "summary.json"), json.dumps(sm, indent=1, ensure_ascii=False) + "\n")
    write(os.path.join(OUT, "report.md"), report(sm))
    write(os.path.join(OUT, "environment.txt"), environment())
    write(TABLE, table_rows(sm))
    write(os.path.join(OUT, "manifest.json"), manifest())
    print(json.dumps(dict(macros=sm["macros"], max_abs_diff=diff)))


if __name__ == "__main__":
    sys.exit(main())
