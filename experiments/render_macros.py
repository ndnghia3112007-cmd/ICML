"""Write the macros of the studies into results/macros_studies.tex from frozen results.

Only the value of each \\newcommand{\\Name}{...} line changes; comments and macros without a
result stay as they are (\\notrendered prints a red "??"). Result numbers are never typed by hand.

    python3 experiments/render_macros.py            # from paper/

Sources:
    E2 (\\Ep...): results/e2-batchrule-20261210/summary.json, written by run_e2.py summary from the
    official run; refused unless it carries the code commit and the SHA-256 of freeze.json.
    Section-6 \\Ep macros: paper_macros.json in the same folder (e2_report.py paper), refused unless
    it records the SHA-256 of summary.json and explore/cells13_16.json.
    E1 (\\Sl...): results/e1-slopes-20261210/summary.json, written by e1_slopes.py from the archived
    slopes.json; refused unless the SHA-256 of slopes.json it records matches the file.
    E3 (\\Hz...): results/e3-horizon-20261212/summary.json, written by run_e3.py summary from the
    official run, and paper_macros.json (e3_report.py paper) next to it; same SHA-256 checks as E2.
    Numbers from formulas or stored results (\\Bh..., \\Mc..., \\Un...): results/text-20261222/summary.json, written by
    text_numbers.py; refused unless the files it records have the same SHA-256.
    Exploratory analyses after the official runs: \\Ph... from results/posthoc-20261222 (posthoc_e2e3.py),
    \\Fr... from results/matched-reference-20261222 (matched_reference.py), \\Fw... from
    results/full-weight-20261222 (full_weight.py), \\Wr... from results/weight-rule-20261222 (weight_rule.py) and
    \\Pf... from results/pilot-free-20261222 (pilot_free.py); refused unless the records they name have the same SHA-256.
    The price of hidden labels at four horizons: \\Lp... from results/label-price-20261222 (label_price.py), same checks.
    The policy that knows neither T nor kappa: \\Ap... from results/adaptive-policy-20261223 (adaptive_policy.py), same checks.
    The same comparison on two harder populations: \\Lh... from results/hard-pools-20261223 (hard_pools.py), same checks.
    One run of AC with a wrong guess of kappa: \\Gs... from results/guess-slope-20261223 (guess_slope.py), same checks.
    Rules that a deployed learner can run: \\Rr... from results/runnable-rules-20261223 (runnable_rules.py), same checks.
    Populations on which a link holds or fails by design: \\Lk... from results/link-control-20261223 (link_control.py), same checks.
    The policy computed by linear programs on those populations: \\Pl... from results/plan-policy-20261224 (plan_policy.py), same checks.
    One planned test, worked out: \\Pe... from results/plan-example-20261224 (plan_example.py). The same policy with too small an
    allowance: \\Px... from results/plan-small-20261224 (plan_small.py), same checks.
    One run of AC with the audit scale of the theorem: \\Ps... from results/proved-scale-20261224 (proved_scale.py), same checks.
    Audits and a batch after the same pilot: \\Mp... from results/matched-pilot-20261224 (matched_pilot.py), same checks.
    Bets, starts of the fixed sequence, ties and the first rounds: \\Bt... from results/bet-start-20261225 (bet_and_start.py), same checks.
    Fees and lost coverage of the runnable rules: \\Cp... from results/cost-parts-20261225 (cost_parts.py), same checks.
"""
import hashlib
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
E2_DIR = os.path.join(RES, "e2-batchrule-20261210")
E1_DIR = os.path.join(RES, "e1-slopes-20261210")
E3_DIR = os.path.join(RES, "e3-horizon-20261212")
TEXT_DIR = os.path.join(RES, "text-20261222")
AFTER = {"posthoc-20261222": "Ph", "matched-reference-20261222": "Fr", "full-weight-20261222": "Fw",
         "weight-rule-20261222": "Wr", "pilot-free-20261222": "Pf", "label-price-20261222": "Lp",
         "adaptive-policy-20261223": "Ap", "hard-pools-20261223": "Lh", "guess-slope-20261223": "Gs",
         "runnable-rules-20261223": "Rr", "link-control-20261223": "Lk",
         "plan-policy-20261224": "Pl", "plan-example-20261224": "Pe", "plan-small-20261224": "Px",
         "proved-scale-20261224": "Ps", "matched-pilot-20261224": "Mp", "bet-start-20261225": "Bt",
         "cost-parts-20261225": "Cp"}
# a value is plain text (thousands separator {,} allowed), \notrendered, or a wrapped negative
LINE = re.compile(r"^(\\newcommand\{\\([A-Za-z]+)\})\{((?:[^{}]|\{,\})*|\\ensuremath\{[^{}]*\})\}(.*)$")


def tex_value(v):
    v = str(v)
    return "\\ensuremath{" + v + "}" if v.startswith("-") else v


def render(text, values):
    """Replace the value of each macro named in values; return the new text and the names replaced."""
    out, done = [], []
    for line in text.split("\n"):
        m = LINE.match(line)
        if m and m.group(2) in values:
            line = f"{m.group(1)}{{{tex_value(values[m.group(2)])}}}{m.group(4)}"
            done.append(m.group(2))
        out.append(line)
    return "\n".join(out), done


def e2_values():
    path = os.path.join(E2_DIR, "summary.json")
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as f:
        sm = json.load(f)
    with open(os.path.join(E2_DIR, "freeze.json"), "rb") as f:
        fz_bytes = f.read()
    fz_hash = hashlib.sha256(fz_bytes).hexdigest()
    if sm.get("freeze_sha256") != fz_hash:
        raise SystemExit("summary.json does not match freeze.json")
    if set(sm["table"]) != {str(j) for j in range(1, 17)}:
        raise SystemExit("summary.json does not cover the 16 evaluation cells")
    values = dict(sm["macros"])
    # target fixed in the contract (README section 8): cells needed for the "near-optimal" wording
    values["EpWinsNeed"] = str(json.loads(fz_bytes)["primary"]["wins_needed"])
    extra = os.path.join(E2_DIR, "paper_macros.json")   # section-6 macros (e2_report.py paper)
    if os.path.exists(extra):
        with open(extra, encoding="utf-8") as f:
            pm = json.load(f)
        with open(path, "rb") as f:
            if pm["summary_sha256"] != hashlib.sha256(f.read()).hexdigest():
                raise SystemExit("paper_macros.json does not match summary.json")
        with open(os.path.join(E2_DIR, "explore", "cells13_16.json"), "rb") as f:
            if pm["explore_sha256"] != hashlib.sha256(f.read()).hexdigest():
                raise SystemExit("paper_macros.json does not match explore/cells13_16.json")
        values.update(pm["macros"])
    return values


def e1_values():
    path = os.path.join(E1_DIR, "summary.json")
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as f:
        sm = json.load(f)
    with open(os.path.join(RES, "slopes.json"), "rb") as f:
        slopes_hash = hashlib.sha256(f.read()).hexdigest()
    if sm["sources"]["results/slopes.json"]["sha256"] != slopes_hash or not sm["reproduction"]["ok"]:
        raise SystemExit("e1 summary.json does not match results/slopes.json")
    return dict(sm["macros"])


def e3_values():
    path = os.path.join(E3_DIR, "summary.json")
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as f:
        sm = json.load(f)
    with open(os.path.join(E3_DIR, "freeze.json"), "rb") as f:
        if sm.get("freeze_sha256") != hashlib.sha256(f.read()).hexdigest():
            raise SystemExit("e3 summary.json does not match freeze.json")
    if set(sm["table"]) != {"1", "2", "3", "4"} or not sm["gate"]["passed"]:
        raise SystemExit("e3 summary.json does not cover the 4 cells or did not pass the gate")
    with open(os.path.join(E3_DIR, "paper_macros.json"), encoding="utf-8") as f:
        pm = json.load(f)
    for key, name in (("summary_sha256", "summary.json"), ("explore_sha256", os.path.join("explore", "w_bootstrap.json"))):
        with open(os.path.join(E3_DIR, name), "rb") as f:
            if pm[key] != hashlib.sha256(f.read()).hexdigest():
                raise SystemExit(f"e3 paper_macros.json does not match {name}")
    if set(pm["macros"]) & set(sm["macros"]):
        raise SystemExit("e3 paper_macros.json repeats a macro of summary.json")
    return {**sm["macros"], **pm["macros"]}


def text_values():
    path = os.path.join(TEXT_DIR, "summary.json")
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as f:
        sm = json.load(f)
    for part in (x for x in sm.values() if isinstance(x, dict) and "source" in x):
        for name, sha in part["source"].items():
            with open(os.path.join(RES, "..", name), "rb") as f:
                if sha != hashlib.sha256(f.read()).hexdigest():
                    raise SystemExit(f"text summary.json does not match {name}")
    return dict(sm["macros"])


def after_values():
    """Macros of the exploratory analyses. A summary names its records by path ("source") or by file in raw/."""
    out = {}
    for folder, prefix in AFTER.items():
        path = os.path.join(RES, folder, "summary.json")
        if not os.path.exists(path):
            continue
        with open(path, encoding="utf-8") as f:
            sm = json.load(f)
        files = {os.path.join(RES, "..", name): sha for name, sha in sm.get("source", {}).items()}
        files.update({os.path.join(RES, folder, "raw", name): sha for name, sha in sm.get("raw_sha256", {}).items()})
        for name, sha in files.items():
            with open(name, "rb") as f:
                if sha != hashlib.sha256(f.read()).hexdigest():
                    raise SystemExit(f"{folder}/summary.json does not match {os.path.basename(name)}")
        if not files or not all(k.startswith(prefix) for k in sm["macros"]):
            raise SystemExit(f"{folder}/summary.json: no records, or a macro without the prefix {prefix}")
        out.update(sm["macros"])
    return out


def main():
    path = os.path.join(RES, "macros_studies.tex")
    with open(path, encoding="utf-8") as f:
        text = f.read()
    values = {**e2_values(), **e1_values(), **e3_values(), **text_values(), **after_values()}
    new, done = render(text, values)
    missing = sorted(set(values) - set(done))
    if missing:
        raise SystemExit(f"macros not found in macros_studies.tex: {missing}")
    with open(path + ".tmp", "w", encoding="utf-8", newline="\n") as f:
        f.write(new)
    os.replace(path + ".tmp", path)
    print(json.dumps(dict(written=done)))


if __name__ == "__main__":
    sys.exit(main())
