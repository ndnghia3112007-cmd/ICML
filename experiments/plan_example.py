"""One planned test of plan_policy.py, worked out for the example in appendix B and its figure (figures/fig-plan.tex).

    python3 experiments/plan_example.py            # from paper/: results/plan-example-20261224/summary.json and the figure
    python3 experiments/plan_example.py check

The set holds the risks within one point of a line, linear between the multiples of .1, with eps = .2 (family A of link_control.py). The
learner operates at u = .4, plans for 10^6 rounds and asks whether tau = .45 is safe. Nothing is simulated: the script solves the linear
programs for several numbers of bought labels and reports the largest slack that the labels leave open and where they are bought. The
programs stop when the pair they return is within 1 percent of the bound (the runs of plan_policy.py use 25 percent).
"""
import hashlib
import io
import json
import math
import os
import sys

import link_control as L
import plan_policy as P

OUT = os.path.join(P.HERE, "..", "results", "plan-example-20261224", "summary.json")
FIG = os.path.join(P.HERE, "..", "figures", "fig-plan.tex")
BEGIN, END = "% BEGIN data (experiments/plan_example.py)", "% END data"
FAMILY, XI, U, TAU, N, SHOWN = "A", .01, 800, 900, 10 ** 6, 10_000
BUDGETS, BINS = (0, 100, 300, 1000, 3000, 10_000, 30_000, 100_000), 100


def compute():
    eps, a, b = L.FAMILIES[FAMILY]
    pop, d = L.Pop(eps, a, b, 0.), P.Planner(P.Curves(eps, XI), U, N)
    open_slack, bought = {}, None
    for B in BUDGETS:
        o = d.solve(TAU, B, .01)
        open_slack[str(B)] = round(1000 * o["x"], 2)
        if B == SHOWN:
            bought = (o["mu"].reshape(BINS, -1).mean(1) / N)[:round(U / P.K * BINS)]
            near = [k / 10 for k in range(5)]
            v = (P.np.arange(P.K) + .5) / P.K
            at = P.np.min([abs(v[:U] - k) for k in near[:4]], 0)
            share = float(o["mu"][:U][at <= .015].sum() / o["mu"][:U].sum())
    return dict(family=FAMILY, xi=XI, threshold=U / P.K, target=TAU / P.K, rounds=N, safe_limit=pop.kstar / P.K,
                slack=round(-1000 * float(pop.phi[TAU]), 2), open_slack=open_slack, seen_below=[round(float(x), 3) for x in bought],
                share_within_015_of_0_1_2_3=round(share, 2))


def macros(s):
    up = lambda x: f"{math.ceil(10 * x) / 10:.1f}"          # the program bounds the open slack from above
    return dict(PeSlack=f"{s['slack']:.1f}", PeOpenFree=f"{math.ceil(s['open_slack']['0'])}", PeOpenPaid=up(s["open_slack"][str(SHOWN)]),
                PeNear=f"{100 * s['share_within_015_of_0_1_2_3']:.0f}")


def block(s):
    bars = " ".join(f"{i / BINS:.2f}/{x:.3f}" for i, x in enumerate(s["seen_below"]) if x > 0).replace(" ", ",")
    pts = " ".join(f"({math.log10(B):.3f},{math.log10(s['open_slack'][str(B)]):.3f})" for B in BUDGETS if B)
    return "\n".join([BEGIN, f"\\def\\planBars{{{bars}}}", f"\\def\\planOpen{{{pts}}}", f"\\def\\planOpenFree{{{math.log10(s['open_slack']['0']):.3f}}}",
                      f"\\def\\planSlack{{{math.log10(s['slack']):.3f}}}", END])


def render(text, s):
    a, b = text.index(BEGIN), text.index(END) + len(END)
    return text[:a] + block(s) + text[b:]


def full():
    s = compute()
    s["macros"] = macros(s)
    with open(P.__file__, "rb") as fh:
        s["source"] = {"experiments/plan_policy.py": hashlib.sha256(fh.read()).hexdigest()}
    return json.loads(json.dumps(s))


if __name__ == "__main__":
    s = full()
    with io.open(FIG, encoding="utf-8", newline="") as fh:
        fig = fh.read()
    if sys.argv[1:] == ["check"]:
        with open(OUT, encoding="utf-8") as fh:
            sys.exit(print("PASS") if json.load(fh) == s and render(fig, s) == fig else "FAIL")
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(s, fh, indent=1)
    with io.open(FIG, "w", encoding="utf-8", newline="") as fh:
        fh.write(render(fig, s))
    print(json.dumps(s, indent=0), block(s), sep="\n")
