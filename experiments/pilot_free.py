"""Which batch without a pilot is close to the cheapest one? A count from the stored E2 records, made after the results.

    python3 experiments/pilot_free.py             # from paper/: results/pilot-free-20261222/summary.json
    python3 experiments/pilot_free.py check       # recomputes and compares with the stored file

The three controls of E2 that need no pilot are the capped batch, the n* batch and n_H with the fixed guess 0.2. A
control is near the cheapest in a cell if its mean cost is at most the tolerance of E2 above the smallest mean cost of
the three. Nothing is simulated, and the criterion and verdict of E2 are not touched. render_macros.py copies the macros.
"""
import json
import os
import sys

import e2_report as R
import run_e2 as R2

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
OUT = os.path.join(RES, "pilot-free-20261222")
E2_DIR = os.path.join(RES, "e2-batchrule-20261210")


def kind(m):
    return "fixed" if m.endswith("_fixed") else "cap" if m.endswith("_cap") else "nstar"


def compute():
    from safety_tables import bootstrap_difference
    sm, raw = R2.read_json(os.path.join(E2_DIR, "summary.json")), R2.load_raw(E2_DIR, R2.EVAL)
    cells, near = {}, {}
    for fam, d in R2.FAMILY.items():
        ctrl = {kind(m): m for m in d["controls"]}
        if set(ctrl) != {"fixed", "cap", "nstar"}:
            raise SystemExit("not the three controls")
        for j in R2.EVAL:
            cost = {a: R2.pct(raw[j]["methods"][m]["cost"]) for a, m in ctrl.items()}
            if any(abs(cost[a].mean() - sm["table"][str(j)][m]["cost"]) > 1e-9 or not sm["table"][str(j)][m]["usable"]
                   for a, m in ctrl.items()):
                raise SystemExit(f"cell {j}: not the stored means, or an unusable control")
            best = min(cost, key=lambda a: cost[a].mean())
            x = bootstrap_difference(cost["fixed"], cost[best])
            cells[f"{fam}|{j}"] = dict(cheapest=best, gap={a: float(v.mean() - cost[best].mean()) for a, v in cost.items()},
                                       fixed_ci95=x["ci95"])
        near[fam] = {a: [j for j in R2.EVAL if cells[f"{fam}|{j}"]["gap"][a] <= R2.TOL] for a in ctrl}
    miss = {fam: {str(j): cells[f"{fam}|{j}"]["gap"]["fixed"] for j in R2.EVAL if j not in near[fam]["fixed"]} for fam in near}
    open_ = {fam: [j for j in R2.EVAL if cells[f"{fam}|{j}"]["fixed_ci95"][0] <= R2.TOL <= cells[f"{fam}|{j}"]["fixed_ci95"][1]]
             for fam in near}
    macros = {f"Pf{name}{tag}": str(len(near[fam][a])) for fam, tag in (("fs", "FS"), ("union", "U"))
              for a, name in (("fixed", "Fixed"), ("cap", "Cap"), ("nstar", "Nstar"))}
    for fam, tag in (("fs", "FS"), ("union", "U")):
        macros[f"PfMiss{tag}"] = str(len(miss[fam]))
        macros[f"PfMissLo{tag}"], macros[f"PfMissHi{tag}"] = (f"{g(miss[fam].values()):.1f}" for g in (min, max))
        macros[f"PfOpen{tag}"] = str(len(open_[fam]))
    source = {os.path.relpath(p, os.path.join(RES, "..")).replace(os.sep, "/"): R2.sha256_file(p)
              for p in [os.path.join(E2_DIR, "summary.json")] + [os.path.join(E2_DIR, "raw", f"cell-{j}.json") for j in R2.EVAL]}
    return dict(note="Exploratory: counted after the results of E2 were known. Changes no criterion and no verdict.",
                tolerance=R2.TOL, near=near, fixed_misses=miss, interval_contains_tol=open_, cells=cells, source=source,
                macros=macros)


def cmd_check(a):
    import validate_results as V
    V.same(R2.read_json(os.path.join(OUT, "summary.json")), json.loads(json.dumps(compute())), "summary.json")
    print("PASS")


def main():
    if sys.argv[1:] == ["check"]:
        return cmd_check(None)
    doc = compute()
    R.write_text(os.path.join(OUT, "summary.json"), json.dumps(doc, indent=1) + "\n")
    print(json.dumps({k: doc[k] for k in ("near", "fixed_misses", "interval_contains_tol", "macros")}, indent=1))
    for k, x in doc["cells"].items():
        print(k, x["cheapest"], {a: round(g, 2) for a, g in x["gap"].items()}, [round(y, 2) for y in x["fixed_ci95"]])


if __name__ == "__main__":
    sys.exit(main())
