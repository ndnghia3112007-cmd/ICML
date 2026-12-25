"""Controlled study of a link: what a learner gains by trusting that risk is close to a line in the score, and what it risks.

Scores take K values with equal mass, so items enter only through counts per value and a stream of 10^7 rounds is cheap.
Thresholds move at the end of blocks (thm:safety allows any block schedule). The rules:
  link(x)  no audits. Evidence for a threshold comes from deferral labels only. The part at or below the operating threshold u is
           predicted by the affine weight g_u, which is exact if risk is affine; x is the error of the link that the rule allows for
  ac       alg:ac with the union bound, audit rate gamma t^(-1/3), with the scale of the main study at the true slope
  full     every label, weight one
  batch    n labels before the start, tested once
"""
import argparse
import hashlib
import json
import math
import os
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "results", "link-control-20261223")
SEED, K, J, DELTA, GROW = 2026122360, 2000, 14, .05, .03
V = (np.arange(1, K + 1) - .5) / K
LAM = .5 ** np.arange(1, J + 1)


class Pop:
    """Risk a + b v, plus bump (1 - v/d)_+, on K equally likely scores."""

    def __init__(self, eps, a, b, bump=0., d=.3):
        self.eps, self.bump = eps, bump
        self.r = a + b * V + bump * np.maximum(1 - V / d, 0)
        assert np.all(np.diff(self.r) >= -1e-12) and self.r[0] > 0 and self.r[-1] < 1
        self.phi = np.concatenate([[0.], np.cumsum(self.r - eps) / K])
        self.kstar = int(np.nonzero(self.phi <= 1e-15)[0].max())
        self.slope = self.r[self.kstar - 1] - eps


def weights(u):
    """g_u on the scores above grid point u: affine, with the same sums against 1 and v as the scores up to u."""
    if u == 0:
        return np.zeros(K), 0., 1.
    hi = V[u:]
    g = np.zeros(K)
    g[u:] = np.stack([np.ones(K - u), hi], 1) @ np.linalg.solve([[K - u, hi.sum()], [hi.sum(), (hi ** 2).sum()]], [u, V[:u].sum()])
    return g, u / K + np.abs(g).sum() / K, max(np.abs(g[u:]).max(), np.abs(1 + g[u:]).max())


def blocks(horizons):
    s, out = 0, []
    for t in horizons:
        while s < t:
            n = min(max(50, math.ceil(GROW * s)), t - s)
            out.append((s, n))
            s += n
    return out


def certify(lw, need):
    top = lw.max(1, keepdims=True)
    return top[:, 0] + np.log(np.exp(lw - top).mean(1)) >= need


def simulate(pop, rule, x, S, horizons, seed, c=1.):
    """Cumulative coverage loss and audits per stream at each horizon, and whether an unsafe threshold was used by then."""
    rng = np.random.default_rng(seed)
    need, eps = math.log(K / DELTA), pop.eps
    gamma = (math.sqrt(need * eps / 3) / (c * pop.slope)) ** (2 / 3)
    lw, k = np.zeros((S, J, K)), np.zeros(S, int)
    lost, paid, bad = np.zeros(S), np.zeros(S), np.zeros(S, bool)
    ks, rec, cache = np.arange(1, K + 1), {}, {0: weights(0)}
    unsafe = np.concatenate([[False], pop.phi[1:] > 1e-15])
    for s, n in blocks(horizons):
        q = min(1., gamma * (s + 1) ** (-1 / 3))
        cnt = rng.multinomial(n, np.full(K, 1 / K), size=S)
        lost += n * np.maximum(pop.kstar - k, 0) / K
        bad |= unsafe[k]
        auto = ks <= k[:, None]
        if rule == "ac":
            cnt = np.where(auto, rng.binomial(cnt, q), cnt)
            paid += (cnt * auto).sum(1)
        elif rule == "link":
            cnt = np.where(auto, 0, cnt)
        n1 = rng.binomial(cnt, pop.r)
        n0 = cnt - n1
        if rule == "link":
            for i in range(S):
                u = int(k[i])
                if u not in cache:
                    cache[u] = weights(u)
                g, one, H = cache[u]
                with np.errstate(all="ignore"):
                    f = lambda h: (n0[i] * np.log1p(-LAM[:, None] * (x * one - eps * h) / H) + n1[i] * np.log1p(-LAM[:, None] * (x * one + (1 - eps) * h) / H))
                    out, inn = f(g), f(1 + g)
                lw[i] += out.sum(1, keepdims=True) + np.cumsum(inn - out, 1)
        else:
            w = np.where(auto | (k[:, None] == 0) | (rule == "full"), 1., q)
            for l, lam in enumerate(LAM):
                lw[:, l] += np.cumsum(n0 * np.log1p(lam * w * eps) + n1 * np.log1p(-lam * w * (1 - eps)), 1)
        ok = certify(lw, need) & ~auto
        k = np.maximum(k, np.where(ok.any(1), K - np.argmax(ok[:, ::-1], 1), 0))
        if s + n in horizons:
            rec[s + n] = (lost.copy(), paid.copy(), bad.copy(), k.copy())
    return rec


def batch(pop, n, S, seed):
    """Threshold after one union test on n labels per stream."""
    rng = np.random.default_rng(seed)
    cnt = rng.multinomial(n, np.full(K, 1 / K), size=S)
    n1 = rng.binomial(cnt, pop.r)
    lw = np.stack([np.cumsum((cnt - n1) * np.log1p(l * pop.eps) + n1 * np.log1p(-l * (1 - pop.eps)), 1) for l in LAM], 1)
    ok = certify(lw, math.log(K / DELTA))
    return np.where(ok.any(1), K - np.argmax(ok[:, ::-1], 1), 0)


FAMILIES = {"A": (.2, .04, .64), "B": (.2, .08, .60), "C": (.1, .02, .32)}
BUMPS, ALLOW, COSTS = (0., .01, .02, .03), (0., .001, .003, .01, .03), (.3, 1.)
HORIZONS, STREAMS, CHUNK = (10 ** 5, 10 ** 6, 10 ** 7, 10 ** 8), 200, 50
SIZES = tuple(int(round(500 * 2 ** (i / 2))) for i in range(33))                # 500 to 32 768 000


def jobs():
    out = []
    for f in FAMILIES:
        for b, bump in enumerate(BUMPS):
            for h in range(STREAMS // CHUNK):
                out += [(f, b, "link", i, h) for i in range(len(ALLOW))] + [(f, b, "ac", i, h) for i in range(len(COSTS))] + [(f, b, "full", 0, h)]
            out += [(f, b, "batch", 0, h) for h in range(2)]                    # part 0 chooses the size, part 1 is reported
    return out


def path(job):
    return os.path.join(OUT, "raw", "-".join(map(str, job)) + ".json")


def work(job):
    f, b, rule, i, h = job
    if os.path.exists(path(job)):
        return job
    pop = Pop(*FAMILIES[f], BUMPS[b])
    seed = [SEED, list(FAMILIES).index(f), b, ("link", "ac", "full", "batch").index(rule), i, h]
    if rule == "batch":
        res = {str(n): batch(pop, n, STREAMS, seed + [n]).tolist() for n in SIZES}
    else:
        rec = simulate(pop, rule, ALLOW[i] if rule == "link" else 0., CHUNK, HORIZONS, seed, COSTS[i] if rule == "ac" else 1.)
        res = {str(t): dict(lost=r[0].tolist(), paid=r[1].tolist(), unsafe=r[2].tolist(), k=r[3].tolist()) for t, r in rec.items()}
    with open(path(job) + ".tmp", "w") as fh:
        json.dump(res, fh)
    os.replace(path(job) + ".tmp", path(job))
    return job


def run(procs):
    os.makedirs(os.path.join(OUT, "raw"), exist_ok=True)
    todo = [j for j in jobs() if not os.path.exists(path(j))]
    with Pool(procs) as p:
        for i, j in enumerate(p.imap_unordered(work, todo), 1):
            print(i, len(todo), *j, flush=True)



NAMES = [f"link{i}" for i in range(len(ALLOW))] + [f"ac{i}" for i in range(len(COSTS))] + ["full"]


def pack():
    """One compressed file with every record of the run, from raw/."""
    a = {}
    for f in FAMILIES:
        for b in range(len(BUMPS)):
            for name in NAMES:
                rule, i = (name, 0) if name == "full" else (name[:-1], int(name[-1]))
                parts = [json.load(open(path((f, b, rule, i, h)))) for h in range(STREAMS // CHUNK)]
                for q in ("lost", "paid", "unsafe", "k"):
                    v = np.array([sum((x[str(t)][q] for x in parts), []) for t in HORIZONS])
                    a[f"{f}{b}|{name}|{q}"] = v.astype(dict(unsafe=bool, k=np.int16).get(q, np.float32))
            for h in range(2):
                r = json.load(open(path((f, b, "batch", 0, h))))
                a[f"{f}{b}|batch{h}"] = np.array([r[str(n)] for n in SIZES], np.int16)
    np.savez_compressed(os.path.join(OUT, "records.npz"), **a)


def interval(x, n):
    from scipy.stats import beta
    return (0. if x == 0 else float(beta.ppf(.025, x, n - x + 1))), (1. if x == n else float(beta.ppf(.975, x + 1, n - x)))


def summarise():
    a = np.load(os.path.join(OUT, "records.npz"))
    cost, se, unsafe, size = {}, {}, {}, {}
    for f in FAMILIES:
        for b, bump in enumerate(BUMPS):
            pop, cell = Pop(*FAMILIES[f], bump), f"{f}{b}"
            for name in NAMES:
                fees = COSTS[int(name[-1])] if name.startswith("ac") else 0.
                y = 100 * (a[f"{cell}|{name}|lost"] + fees * a[f"{cell}|{name}|paid"]) / np.array(HORIZONS)[:, None]
                cost[f"{cell}|{name}"], se[f"{cell}|{name}"] = y.mean(1).tolist(), (y.std(1, ddof=1) / math.sqrt(y.shape[1])).tolist()
                unsafe[f"{cell}|{name}"] = a[f"{cell}|{name}|unsafe"].sum(1).tolist()
            for i, c in enumerate(COSTS):
                rows = []
                for t in HORIZONS:
                    tot = [100 * (c * np.array(SIZES)[:, None] / t + np.maximum(pop.kstar - a[f"{cell}|batch{h}"], 0) / K) for h in range(2)]
                    fit = [m if n <= t else -1 for m, n in enumerate(SIZES)]
                    m = min((m for m in fit if m >= 0), key=lambda m: tot[0][m].mean())
                    rows.append((float(tot[1][m].mean()), float(tot[1][m].std(ddof=1) / math.sqrt(tot[1].shape[1])), SIZES[m], int((a[f"{cell}|batch1"][m] > pop.kstar).sum())))
                cost[f"{cell}|batch{i}"], se[f"{cell}|batch{i}"], size[f"{cell}|batch{i}"], unsafe[f"{cell}|batch{i}"] = map(list, zip(*rows))
    T, fams = {t: i for i, t in enumerate(HORIZONS)}, list(FAMILIES)
    slope = {n: math.log10(np.mean([cost[f"{f}0|{n}"][3] for f in fams]) / np.mean([cost[f"{f}0|{n}"][2] for f in fams])) + 1
             for n in NAMES + ["batch0", "batch1"]}
    low = [(k, HORIZONS[i]) for k, v in unsafe.items() for i, x in enumerate(v)
           if (not k.split("|")[1].startswith("link") or ALLOW[int(k[-1])] >= BUMPS[int(k[1])]) and interval(x, STREAMS)[0] > DELTA]
    pred = dict(
        Q1=all(cost[f"{f}0|link0"][i] < cost[f"{f}0|ac1"][i] for f in fams for i in range(4)),
        Q2=.45 <= slope["link0"] <= .65 and .60 <= slope["ac1"] <= .72 and .40 <= slope["full"] <= .60,
        Q3=all(unsafe[f"{f}3|link0"][T[10 ** 7]] >= 190 for f in "AB"),
        Q4=not low,
        Q5=all(cost[f"{f}0|link1"][T[10 ** 6]] < cost[f"{f}0|ac1"][T[10 ** 6]] and cost[f"{f}0|link3"][T[10 ** 7]] > cost[f"{f}0|ac1"][T[10 ** 7]] for f in fams),
        Q6=all(cost[f"{f}0|ac1"][i] >= .9 * cost[f"{f}0|batch1"][i] for f in fams for i in range(4)))
    return dict(source={"results/link-control-20261223/records.npz": hashlib.sha256(open(os.path.join(OUT, "records.npz"), "rb").read()).hexdigest()}, horizons=list(HORIZONS),
                streams=STREAMS, cost=cost, se=se, unsafe=unsafe, size=size, slope=slope, too_unsafe=low, predictions={k: bool(v) for k, v in pred.items()})



ROWS = [("link0", r"\textsc{Link}$(0)$"), ("link1", r"\textsc{Link}$(.001)$"), ("link2", r"\textsc{Link}$(.003)$"),
        ("link3", r"\textsc{Link}$(.01)$"), ("link4", r"\textsc{Link}$(.03)$"), ("ac1", r"\cref{alg:ac}"),
        ("batch1", "Best batch, union"), ("full", "Full feedback, union")]


def tables(s, folder):
    """Cost at c = 1, smallest to largest over the families, and streams with an unsafe threshold, of all families."""
    for name, b in (("lk_line", 0), ("lk_bump", 3)):
        rows = []
        for m, label in ROWS:
            row = [label]
            for i in range(len(HORIZONS)):
                v = [s["cost"][f"{f}{b}|{m}"][i] for f in FAMILIES]
                bad = sum(s["unsafe"][f"{f}{b}|{m}"][i] for f in FAMILIES)
                row.append(f"{min(v):.1f} to {max(v):.1f}" + (f" [{bad}]" if bad else "") if min(v) >= 1 else f"{min(v):.2f} to {max(v):.2f}" + (f" [{bad}]" if bad else ""))
            rows += ([r"\midrule"] if m == "ac1" else []) + [" & ".join(row) + r"\\"]
        with open(os.path.join(folder, name + ".tex"), "w", encoding="utf-8", newline="\n") as fh:
            fh.write("\n".join(rows) + "\n")


def ratio(s, top, bottom, i, b=0):
    v = [s["cost"][f"{f}{b}|{top}"][i] / s["cost"][f"{f}{b}|{bottom}"][i] for f in FAMILIES]
    return f"{min(v):.1f}", f"{max(v):.1f}"


def macros(s):
    out, fams = {}, list(FAMILIES)
    for key, top, bottom, at in (("Gain", "ac1", "link0", "AD"), ("Cheap", "ac0", "link0", "AD"), ("Batch", "ac1", "batch1", "AD"),
                                 ("OneAc", "link1", "ac1", "B"), ("LineFull", "link0", "full", "AD"), ("CentAc", "link3", "ac1", "BD")):
        for h in at:
            out[f"Lk{key}{h}Lo"], out[f"Lk{key}{h}Hi"] = ratio(s, top, bottom, "ABCD".index(h))
    for n, key in (("link0", "Line"), ("ac1", "Ac"), ("full", "Full"), ("batch1", "Batch")):
        out[f"LkSlope{key}"] = f"{s['slope'][n]:.2f}".lstrip("0")
    for b, key in ((1, "One"), (2, "Two"), (3, "Three")):
        out[f"LkBad{key}C"] = str(sum(s["unsafe"][f"{f}{b}|link0"][2] for f in fams))
    for b, n, key in ((1, "link1", "One"), (2, "link2", "Two")):
        out[f"LkSmall{key}D"] = str(sum(s["unsafe"][f"{f}{b}|{n}"][3] for f in fams))
    assert all(s["cost"][f"{f}3|link0"][i] < s["cost"][f"{f}3|full"][i] for f in fams for i in (2, 3))   # said in the text
    out["LkStreams"] = str(STREAMS * len(fams))
    covered = [x for k, v in s["unsafe"].items() for x in v if not k.split("|")[1].startswith("link") or ALLOW[int(k[-1])] >= BUMPS[int(k[1])]]
    assert max(covered) == 0                               # the text says that no such stream was ever unsafe
    out["LkSafeHi"] = f"{100 * interval(0, STREAMS)[1]:.1f}"
    out["LkHeld"], out["LkPredictions"] = str(sum(s["predictions"].values())), str(len(s["predictions"]))
    return out


def write(folder, target):
    s = summarise()
    s["macros"] = macros(s)
    os.makedirs(folder, exist_ok=True)
    tables(s, folder)
    with open(target, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(s, fh, indent=1)
    return s


def check():
    """Recompute summary.json and the tables from the stored records and compare."""
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        write(d, os.path.join(d, "summary.json"))
        same = lambda a, b: open(a, encoding="utf-8").read() == open(b, encoding="utf-8").read()
        ok = same(os.path.join(d, "summary.json"), os.path.join(OUT, "summary.json")) and all(
            same(os.path.join(d, n), os.path.join(OUT, "..", "tables", n)) for n in ("lk_line.tex", "lk_bump.tex"))
    print("PASS" if ok else "FAIL")
    return ok


def show(s):
    for f in FAMILIES:
        for b in range(len(BUMPS)):
            print(f"== {f} bump {BUMPS[b]}")
            for n in NAMES + ["batch0", "batch1"]:
                k = f"{f}{b}|{n}"
                print(f"  {n:7s}", *(f"{c:8.3f}({e:.3f}) u{u:3d}" for c, e, u in zip(s["cost"][k], s["se"][k], s["unsafe"][k])), s["size"].get(k, ""))
    print(json.dumps(dict(slope=s["slope"], low=s["too_unsafe"], pred=s["predictions"]), indent=0))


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
        show(write(os.path.join(OUT, "..", "tables"), os.path.join(OUT, "summary.json")))
