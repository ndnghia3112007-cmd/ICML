"""Run the E2 or E3 evaluation cells again and compare every record with the stored one. From paper/:

    python3 experiments/rerun_studies.py e2 --out DIR
    python3 experiments/rerun_studies.py e3 --out DIR [--batch-only]

This repeats the official runs with the same code, configuration and seeds; it is a check of determinism and of
the stored files, not new evidence. DIR must be new. Workers come from JEV_PROCS (default 6). The two drivers
have their own `run` command, which for E3 also requires the git history of the frozen version; this script
needs no git. Agreement means equal structure and numbers within 1e-6, the tolerance fixed in both contracts.
--batch-only leaves out the 40 online jobs of E3, which take most of the time.
"""
import argparse
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_e2 as R2
import run_e3 as R3
import validate_results as V

RESULTS = Path(__file__).resolve().parents[1] / "results"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("experiment", choices=["e2", "e3"])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--batch-only", action="store_true")
    a = ap.parse_args()
    stored = RESULTS / V.STUDIES[a.experiment.upper()]
    fz = R2.read_json(stored / "freeze.json")
    raw = a.out / "raw"
    raw.mkdir(parents=True)                                    # an existing DIR/raw is an error
    if a.experiment == "e2":
        cfg, work = R2.config(R2.S_DEF), R2._work
        todo = {f"cell-{j}.json": (j, R2.S_DEF, str(raw)) for j in R2.EVAL}
    else:
        cfg, work = R3.config(R3.S_DEF), R3._work
        jobs = sorted(R3.jobs_for(R3.EVAL, R3.T_GRID), key=R3.job_weight, reverse=True)
        todo = {R3.job_name(x): (x, R3.S_DEF, R3.T_GRID, str(raw)) for x in jobs if x[0] == "batch" or not a.batch_only}
    if cfg != fz["config"]:
        raise SystemExit("the configuration in the code differs from freeze.json")
    t0 = time.time()
    with Pool(min(int(os.environ.get("JEV_PROCS", 6)), len(todo))) as pool:
        for name, sec in pool.imap_unordered(work, todo.values()):
            print(f"{name}: {sec:.1f} s", flush=True)
    equal = 0
    for name in todo:
        V.same(R2.read_json(stored / "raw" / name), R2.read_json(raw / name), name, rtol=0, atol=1e-6)
        equal += (stored / "raw" / name).read_bytes() == (raw / name).read_bytes()
    print(f"MATCH: {len(todo)} records within 1e-6, {equal} of them byte for byte, {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
