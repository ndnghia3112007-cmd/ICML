"""Curves of Figure 1 (figures/fig1-slack.tex), computed from the TicketRouter simulator.

    python3 experiments/fig1_slack.py            # from paper/

The drawing is written by hand. This script rewrites only the block between the two marker
lines: the cumulative number of misroutes per 1,000 tickets, in rank order, for the router and
for a copy whose automated region (rank <= .70) hides twice as many errors. Above .70 the two
populations have the same losses, so they show the same free labels.
"""
import io
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import populations as P  # noqa: E402

FIG = os.path.join(HERE, "..", "figures", "fig1-slack.tex")
BEGIN, END = "% BEGIN data (experiments/fig1_slack.py)", "% END data"
TAU, EPS, TOP = 700, 0.05, 56.0     # operated threshold per 1,000, risk budget, top of the plot


def curves():
    """Rank (per 1,000) and cumulative misroutes (per 1,000) of both populations."""
    d = P.ticket_router()
    n = len(d["v"])
    e = np.concatenate([[0.0], np.cumsum(d["L"][np.argsort(d["v"])])]) * 1000 / n
    x = np.arange(n + 1) * 1000 / n
    k = TAU * n // 1000
    return x, e, np.where(np.arange(n + 1) <= k, 2 * e, e + e[k]), k


def facts():
    """The numbers quoted in the figure, its caption and the introduction."""
    x, e, e2, k = curves()
    limit = lambda y: float(x[np.nonzero(y <= EPS * x)[0].max()]) / 1000
    return dict(errors=float(e[k]), allowed=EPS * TAU, slack=float(EPS * TAU - e[k]),
                errors_twice=float(e2[k]), limit=limit(e), limit_twice=limit(e2))


def block():
    x, e, e2, k = curves()
    n = len(x) - 1
    at = lambda y, g: " ".join(f"({v},{y[v * n // 1000]:.1f})" for v in g if y[v * n // 1000] <= TOP)
    left, right = range(0, TAU + 1, 50), range(TAU, 1001, 10)
    f = facts()
    out = [BEGIN]
    for name, y in (("Router", e), ("Twice", e2)):
        for part, g in (("Hidden", left), ("Free", right)):
            out.append(f"\\def\\draw{name}{part}#1{{\\draw[#1] plot coordinates {{{at(y, g)}}};}}")
    for name, lim in (("Router", f["limit"]), ("Twice", f["limit_twice"])):
        out.append(f"\\def\\limit{name}{{{1000 * lim:.0f},{1000 * EPS * lim:.1f}}}")
        out.append(f"\\def\\limit{name}X{{{1000 * lim:.0f}}}")
    return "\n".join(out + [END])


def render(text):
    a, b = text.index(BEGIN), text.index(END) + len(END)
    return text[:a] + block() + text[b:]


if __name__ == "__main__":
    with io.open(FIG, encoding="utf-8", newline="") as fh:
        old = fh.read()
    with io.open(FIG, "w", encoding="utf-8", newline="") as fh:
        fh.write(render(old))
    print(facts())
