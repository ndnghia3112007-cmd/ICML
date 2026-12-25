# Experiments

Run every command from the top folder. `JEV_PROCS` sets the number of worker processes.

**How the studies were planned.** Each study had a written design (the code calls it the contract) with its question, cells, methods, seeds and
predictions. It was committed in our development repository before the run, but it was not registered publicly. The designs are written in Vietnamese and
are not in this folder. Appendix C of the paper states their content. Failed predictions are listed below and in the paper.

## Studies

| Study | Script | Run again with | Time (workers) | Predictions that held |
|---|---|---|---|---|
| E2, batch size from a pilot (C.4) | `run_e2.py` | `rerun_studies.py e2 --out DIR` | 20 s (6) | 4 of 5 |
| E3, unknown horizon (C.5) | `run_e3.py` | `rerun_studies.py e3 --out DIR` | 20 min (6) | 2 of 6 |
| Price of hidden labels (C.7) | `label_price.py` | `label_price.py run --out DIR` | 55 min (6) | 8 of 9 |
| Two harder populations (C.7) | `hard_pools.py` | `hard_pools.py run --out DIR` | 21 min (12) | 3 of 4 |
| Policy without T and kappa (C.3, C.8) | `adaptive_policy.py` | `adaptive_policy.py run --out DIR` | 80 min (16) | 6 of 9 |
| Wrong guess of kappa (C.9) | `guess_slope.py` | `guess_slope.py run --out DIR` | 16 min (14) | 4 of 5 |
| Audit scale of the theorem (C.9) | `proved_scale.py` | `proved_scale.py run --out DIR` | 14 min (18) | 4 of 4 |
| Rules that one can run (C.10) | `runnable_rules.py` | `runnable_rules.py run --out DIR` | 25 min (18) | 8 of 8 |
| Same pilot, same test (C.10) | `matched_pilot.py` | `matched_pilot.py run --out DIR` | 19 min (26) | 5 of 5 |
| Other bets, starts and ties (C.10) | `bet_and_start.py` | `bet_and_start.py run --out DIR` | 40 min (20) | 5 of 6 |
| Links that hold or fail (C.11) | `link_control.py` | `link_control.py run --procs 16` | 20 min (16) | 5 of 6 |
| The computed policy Plan (C.12) | `plan_policy.py` | `plan_policy.py run --procs 27` | 21 min (27) | 6 of 6 |
| Sets that miss by a little (C.12) | `plan_small.py` | `plan_small.py run --procs 26` | 14 min (26) | 2 of 3 |

Prefix every command with `python experiments/`. `check` instead of `run` compares the stored summary, tables and numbers with the stored records. For
`link_control.py`, `plan_policy.py` and `plan_small.py`, `pack` and then `summary` rebuild the stored files after a run. `plan_policy.py limits` adds the cost of the
sets with bounded safe limits, which was computed after the run.

## What the failed predictions said

- **E2.** The rule came within 0.5 points of the cheapest batch in 7 of 16 cells. The target was 12, so the paper does not claim it. The failed prediction: the pilot rule is
  cheaper than a fixed guess of kappa wherever the two slopes differ by .05 or more. This held in 4 of 10 cells.
- **E3.** A method counts as robust in a cell if it costs at most twice the cheapest method at every horizon, and three of four cells were needed. Doubling reached
  none and AC+ with a fixed sequence reached two, so neither is supported. Four of the six predictions failed (appendix C.5).
- **Price of hidden labels.** The ratio grew faster with T than predicted.
- **Two harder populations.** At least six of the eight ratios at T = 10^6 should have been between 2.2 and 7.3. Five were, and the other three were smaller.
- **Policy without T and kappa.** Three slopes on the instances of Theorem 1 were off: full feedback and the ratio in the last decade, and the ratio in the first decade at c = 1.
- **Wrong guess of kappa.** A guess ten times too small costs slightly more than twice the right guess in three cells at T = 3,000,000.
- **Other bets.** We had expected one plug-in bet to lower the cost of audits with a union bound by 3% to 20% at T = 10^6.
- **Links.** We had expected Algorithm 1 to be at most 10% cheaper than the best batch when the line is exact and c = 1 (appendix C.11).
- **Sets that miss by a little.** We had expected every set that misses the population by .0025 or more to fail in nearly every stream.

## Counted or added after a run

These numbers were not planned. The paper marks them as exploratory or says that they were counted after the run.

- `runnable_rules.py`: the short table, the batch of 19,000 labels, and one rule for all horizons.
- `cost_parts.py`: the split of the cost into fees and lost coverage, from the records of `runnable_rules.py`.
- `proved_scale.py`: the numbers for a wrong guess.
- `matched_pilot.py`: the table of fees, lost coverage and counts.
- `bet_and_start.py`: the best batch from deferred rounds, the pairs `own_F`, `old_F`, `old_U`, `flow` and `fhigh`, and the counts, slacks and ranges over horizons.
- `plan_policy.py`: the growth of the cost of the policy and its ratio to the cost of the set. One check was added to the policy after the run: a
  threshold counts as safe for every member only if weak duality confirms it.
- `plan_small.py`: the counts of bought labels.
- Five exploratory analyses after E2 and E3: `posthoc_e2e3.py`, `matched_reference.py`, `full_weight.py`, `weight_rule.py` and `pilot_free.py`. The first and the last read
  stored records and run nothing.
- `explore/` in the folders of E2 and E3, and the numbers listed under `exploratory` in their `paper_macros.json`.

## Notes on the runs

- E2 and E3 were frozen and tagged before their first evaluation run. E2 was repeated from a clean copy and on a second machine, and E3 on a second machine. Every value of every
  stream was the same. The repeats use the same seeds, so they add no statistical evidence.
- The records of E2 carry the flag `experiments_dirty: true`. While E2 ran, two files that it does not import were edited in the same folder. The repeats from clean copies
  gave the same records.
- After the official run, the design file of E2 was edited in its lists of commands and files and its change log. Its question, cells, methods, seeds, analysis plan, criterion and
  predictions did not change.
- The run of `adaptive_policy.py` stopped once, when the computer went to sleep, after 24 of 110 parts. The other 86 were run later with the same code and seeds.
- `manifest.json` in the folders of E1, E2 and E3 also lists the design files and notes that are not here.
- We also ran a study of distribution shift. The paper makes no claim about it, so its records are not here. Some code paths for it remain in `engine.py`,
  `populations.py` and `run_experiments.py`.

## The first experiments

`run_experiments.py` and `run_adaptive.py` produced the JSON files directly under `results/`: the earlier comparison, growth rates, horizon sweeps, a stress test over delta, the
lower-bound pair and noisy deferral labels. `e1_slopes.py` (E1) recomputes the growth slopes from `rates.json` and has no pass criterion.

To draw their figures and tables again from the stored records, work in a new folder (40 s):

```bash
mkdir -p reproductions/stored && cp -r results reproductions/stored/
bash run_all.sh --stages figures build --output-dir reproductions/stored
```

This also writes figures and per-cell tables that the paper does not print. To run everything from the start (hours of CPU time):

```bash
JEV_PROCS=4 bash run_all.sh --clean --output-dir reproductions/full
```
