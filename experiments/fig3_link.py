"""Curves of Figure 3 (figures/fig3-link.tex) from the stored summaries of link_control.py and plan_policy.py.

    python3 experiments/fig3_link.py            # from paper/

The drawing is written by hand. This script rewrites only the block between the two marker lines. Left: cost in points at c = 1 and
T = 10^8, averaged over the three families, when the risk is a line, against the error of the link that the policy allows for (0, .1, .3, 1
and 3 points). Right: percent of the 600 streams of Link(0) that had used an unsafe
threshold by T, when the risk of the easiest 30% is up to 1, 2 or 3 points above the line. Algorithm 1 has none (asserted here).
"""
import io
import json
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "..", "figures", "fig3-link.tex")
SUMMARY = os.path.join(HERE, "..", "results", "link-control-20261223", "summary.json")
PLAN = os.path.join(HERE, "..", "results", "plan-policy-20261224", "summary.json")
BEGIN, END = "% BEGIN data (experiments/fig3_link.py)", "% END data"
FAMILIES, LOGT = "ABC", (5, 6, 7, 8)


def block():
    with open(SUMMARY, encoding="utf-8") as f:
        s = json.load(f)
    with open(PLAN, encoding="utf-8") as f:
        p = json.load(f)
    out = [BEGIN]
    for name, cost, rule in (("Trust", s["cost"], "0|link{}"), ("Plan", p["cost"], "0|plan{}"), ("Ac", s["cost"], "0|ac1")):
        mean = [sum(cost[f + rule.format(i)][3] for f in FAMILIES) / 3 for i in range(5)]
        out.append(f"\\def\\linkCost{name}{{" + " ".join(f"({x},{math.log10(v):.3f})" for x, v in enumerate(mean)) + "}")
    for name, bump in (("One", 1), ("Two", 2), ("Three", 3)):
        bad = [sum(s["unsafe"][f"{f}{bump}|link0"][i] for f in FAMILIES) / 6 for i in range(4)]
        out.append(f"\\def\\linkBad{name}{{" + " ".join(f"({x},{v:.1f})" for x, v in zip(LOGT, bad)) + "}")
        assert not any(s["unsafe"][f"{f}{bump}|ac1"][i] for f in FAMILIES for i in range(4))
    return "\n".join(out + [END])


def render(text):
    a, b = text.index(BEGIN), text.index(END) + len(END)
    return text[:a] + block() + text[b:]


if __name__ == "__main__":
    with io.open(FIG, encoding="utf-8", newline="") as fh:
        old = fh.read()
    with io.open(FIG, "w", encoding="utf-8", newline="") as fh:
        fh.write(render(old))
    print(block())
