"""Rows of Table 1 (tab:price-main): absolute costs, what hidden labels cost, rules that one can run, and audits without a pilot.

    python3 experiments/main_table.py          # writes results/tables/main_{points,price,rules,tuning}.tex
    python3 experiments/main_table.py check    # compares them with the stored summaries

Nothing is simulated here. The first two parts come from label_price.py and hard_pools.py, the third from
runnable_rules.py, the fourth from guess_slope.py, proved_scale.py and adaptive_policy.py. Every entry is the smallest and the largest value
over the 17 cells, with the median in parentheses. The restarts ran in the first 13 cells only.
"""
import json
import os
import statistics
import sys

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, "results")
T_GRID = (100_000, 1_000_000, 3_000_000)
CELLS = [f"{j}|{c}" for j in (1, 2, 3, 5) for c in ("0.1", "0.3", "1")] + ["6|0.1", "7|0.1", "7|1", "8|0.1", "8|1"]


GUESSES = ("0.1", "0.2", "1", "5", "10")


def load(name):
    with open(os.path.join(RES, name, "summary.json"), encoding="utf-8") as f:
        return json.load(f)


def entry(values, points):
    """Ratios have one decimal. Costs in points have two when they are below one."""
    v = [f"{x:.{2 if points and x < 1 else 1}f}" for x in (min(values), max(values), statistics.median(values))]
    return f"{v[0]} to {v[1]} ({v[2]})"


def build():
    price = {**load("label-price-20261222")["grids"]["2000"]["cells"], **load("hard-pools-20261223")["grids"]["2000"]["cells"]}
    rules = load("runnable-rules-20261223")["cells"]
    guess = load("guess-slope-20261223")["cells"]
    restart = load("adaptive-policy-20261223")["cells"]
    proved = load("proved-scale-20261224")["cells"]
    p = lambda m, key: [[price[f"{x}|{t}|{m}"][key] for x in CELLS] for t in T_GRID]
    r = lambda m: [[rules[x][str(t)][m]["per_best"]["ratio"] for x in CELLS] for t in T_GRID]
    g = lambda ms: [[guess[x][str(t)][m]["per_batch"]["ratio"] for x in CELLS for m in ms] for t in T_GRID]
    a = lambda m: [[restart[x][str(t)][m]["per_batch"]["ratio"] for x in CELLS[:13]] for t in T_GRID]
    s = [[proved[x][str(t)]["right"]["per_batch"]["ratio"] for x in CELLS] for t in T_GRID]
    best_union = [[u / b for u, b in zip(x, y)] for x, y in zip(p("U", "cost"), p("best", "cost"))]
    return {
        "main_points": [("Full feedback", p("best", "ref_cost"), True), ("Best batch", p("best", "cost"), True)],
        "main_price": [("Same e-process, union", p("U", "ratio"), False), ("Same e-process, FS", p("F", "ratio"), False),
                       ("Cheapest test on each side", p("best", "ratio"), False)],
        "main_rules": [("Batch of 4{,}800 labels", r("fixed"), False), ("Pilot, then \\cref{alg:ac}, union", r("run_U"), False),
                       ("Batch, then \\cref{alg:ac}, FS", r("start_F"), False)],
        "main_tuning": [("This reference, divided by the best batch", best_union, False),
                        ("\\cref{alg:ac}, $\\hat\\kappa$ equal to the slope", g(("1",)), False),
                        ("\\cref{alg:ac}, $\\hat\\kappa$ off by up to ten times", g(GUESSES), False),
                        ("\\cref{alg:ac}, scale as proved, $\\hat\\kappa$ equal to the slope", s, False),
                        ("Restarts as proved", a("thm7"), False), ("Restarts, smaller constants", a("fo"), False)],
    }


def text(rows):
    return "".join(f"{name} & " + " & ".join(entry(v, d) for v in values) + "\\\\\n" for name, values, d in rows)


def main():
    bad = []
    for name, rows in build().items():
        path = os.path.join(RES, "tables", name + ".tex")
        if len(sys.argv) > 1 and sys.argv[1] == "check":
            with open(path, encoding="utf-8") as f:
                if f.read() != text(rows):
                    bad.append(name)
        else:
            with open(path, "w", encoding="utf-8", newline="\n") as f:
                f.write(text(rows))
            print(text(rows), end="")
    if len(sys.argv) > 1:
        sys.exit("differs: " + ", ".join(bad) if bad else print("PASS: Table 1 matches the summaries"))


if __name__ == "__main__":
    main()
