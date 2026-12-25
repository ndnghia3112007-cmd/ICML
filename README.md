# When Automation Hides Labels: The Cost of Safe Threshold Selection

Paper, code, data and stored results. The layout follows a submission with its supplementary material: `main.pdf` is the paper,
and everything else is what one needs to build it and to check its numbers. No GPU, API key or paid service is needed.

**The question.** A system answers a case on its own when its score passes a threshold and hands it to a person otherwise.
The person's answer reveals a label. An automated case reveals nothing, unless the system pays for an audit. How much does it cost to find
the best threshold that keeps the error rate of the automated cases below a budget, at every time?

**Where to read what** (`main.pdf`, 63 pages; the body is pages 1 to 8)

| Part | Pages | Content |
|---|---|---|
| Sections 1 to 3 | 1 to 3 | Problem, related work, setting |
| Section 4 | 3 to 5 | Lower bounds: hidden labels cost order T^(2/3), full feedback order T^(1/2) |
| Section 5 | 5 to 6 | When knowledge about the risk removes this price, and when it cannot |
| Section 6 | 6 to 7 | Algorithm 1 (Audit-and-Climb), its safety and its upper bound |
| Section 7 | 7 to 8 | Experiments |
| Section 8 | 8 | Discussion and limitations |
| Appendix A | from 13 | Proofs of safety and of the upper bounds |
| Appendix B | from 26 | Proofs of the lower bounds and of section 5 |
| Appendix C | from 47 | Experimental details and additional results |
| Appendices D, E | from 59 | Score choice, noisy labels, extended related work |

## Contents

| Path | What it is |
|---|---|
| `main.pdf`, `main.tex`, `sections/`, `figures/`, `refs.bib` | The paper. The style files are those of ICML 2027, unmodified |
| `experiments/` | Code. `engine.py` and `populations.py` hold the policies and the populations, and each study has its own script |
| `data/` | Six numerical files with the scores and losses of the real pools. No text and no model weights |
| `results/` | Records of every stream, one folder per study, with a `summary.json` |
| `results/tables/`, `results/macros.tex`, `results/macros_studies.tex` | Table rows and numbers that the paper reads. Scripts write them, nobody types them |
| `EXPERIMENTS.md` | Every study: its script, its records, how to run it again, and which predictions failed |

## Build the PDF

```bash
latexmk -pdf main.tex
```

## Check the numbers

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt                               # numpy 2.4.6, scipy 1.17.1, matplotlib 3.10.9

python experiments/verify_inputs.py                           # the six data files, seconds
python experiments/validate_results.py                        # every stored record, 10 s
python -m unittest discover -s experiments -p "test_*.py"     # unit tests, about 4 minutes
python experiments/main_table.py check                        # Table 1 against the stored summaries
```

`python experiments/<script>.py check` recomputes the summary, tables and numbers of one study from its stored records.
We used Python 3.14.4 on Linux x86-64. Times are from a laptop with 28 logical CPUs.

## From the paper to the files

| In the paper | Script | Records in `results/` |
|---|---|---|
| Figure 1 | `fig1_slack.py` | none, computed from the simulator |
| Figure 3 | `fig3_link.py` | `link-control-20261223`, `plan-policy-20261224` |
| Figure 4 | `plan_example.py` | `plan-example-20261224` |
| Table 1 | `main_table.py` | `label-price-20261222`, `hard-pools-20261223`, `runnable-rules-20261223`, `guess-slope-20261223`, `proved-scale-20261224`, `adaptive-policy-20261223` |
| Tables 2, 3 and 16 | written by hand | none |
| Table 4 (C.4) | `run_e2.py`, `e2_report.py` | `e2-batchrule-20261210` |
| Appendix C.5 | `run_e3.py`, `e3_report.py` | `e3-horizon-20261212` |
| Table 5 (C.7) | `label_price.py`, `hard_pools.py` | `label-price-20261222`, `hard-pools-20261223` |
| Table 6 (C.3, C.8) | `adaptive_policy.py` | `adaptive-policy-20261223` |
| Tables 7 and 8 (C.9) | `guess_slope.py`, `proved_scale.py` | `guess-slope-20261223`, `proved-scale-20261224` |
| Table 9 (C.10) | `cost_parts.py` | `cost-parts-20261225`, from the records of `runnable-rules-20261223` |
| Table 10 (C.10) | `matched_pilot.py` | `matched-pilot-20261224` |
| Table 11 (C.10) | `bet_and_start.py` | `bet-start-20261225` |
| Table 12 (C.10) | `runnable_rules.py` | `runnable-rules-20261223` |
| Table 13 (C.11) | `link_control.py` | `link-control-20261223` |
| Tables 14 and 15 (C.12) | `plan_policy.py`, `plan_small.py` | `plan-policy-20261224`, `plan-small-20261224` |
| Appendix D.2 | `run_experiments.py` | `noise.json`, `noise2.json` |

The appendix sends the reader to the supplement in several places. These are the files:

| The appendix says that the supplement has | File |
|---|---|
| Size, error rate, safe limit and margin of each pool (C.1) | `results/real_stats.json` |
| The earlier comparison on six populations (C.2) | `results/tables/main_real_compact.tex` |
| All growth slopes (C.3) | `results/tables/ap_growth.tex` |
| E2 with the union family (C.4) | `results/tables/e2_union.tex` |
| The exploratory horizon sweep, and every cost of E3 (C.5) | `results/tables/horizon.tex`, `e3_fs.tex`, `e3_union.tex`, `e3_epochs.tex` |
| Every cell of the comparison with full feedback, and CLINC150/BGE (C.7) | `results/tables/lp_points.tex`, `lp_ratio.tex`, `lh_cells.tex` |
| The cells at a budget of 4% (C.10) | `results/tables/rr_fresh.tex` |

## Data sources and licences

We checked the licences on these pages in December 2026.

| Source | Used for | Licence | Page |
|---|---|---|---|
| Banking77 (Casanueva et al., 2020) | `banking77_*.npz` | CC BY 4.0 | https://huggingface.co/datasets/PolyAI/banking77 |
| CLINC150 (Larson et al., 2019), in-scope queries | `clinc150_*.npz` | CC BY 3.0 | https://huggingface.co/datasets/clinc/clinc_oos |
| CivilComments (Borkan et al., 2019) | `civil_tfidf.npz`, `civil_tox.npz` | CC0 1.0 | https://huggingface.co/datasets/google/civil_comments |
| BAAI/bge-base-en-v1.5 (Xiao et al., 2023) | embeddings behind `*_bge.npz` | MIT | https://huggingface.co/BAAI/bge-base-en-v1.5 |

`experiments/real_data.py` shows how the pools were built. It downloads the current public versions and needs extra packages
(`datasets`, `sentence-transformers`, `torch`, `scikit-learn`), so its output may differ from the files in `data/`. Use the files in `data/` to
reproduce the paper.
