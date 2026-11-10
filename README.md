# Physical Modeling of Incipient Faults From Distribution-Line Field Recordings

Code, estimated parameters and all reported numbers for the manuscript

> **Physical Modeling of Incipient Faults From Distribution-Line Field Recordings: A Network-Embedded Hybrid Arc
> Model and the Estimability of Its Parameters** (submitted to *IEEE Transactions on Power Delivery*).

The goal is physical modeling, not detection: every record is already labelled, and the question is whether a
physical model with constant parameters reproduces the recorded fault, and which of its parameters the recordings
determine. The network-embedded hybrid dielectric–thermal arc model (NE-HDA) is fitted to the sub-cycle (SIF) and
multi-cycle (MIF) incipient-fault records of the public dataset of Xiong et al.
(<https://github.com/xiongsiheng/Incipient-fault-waveform-dataset>, MIT licence). According to the dataset paper, the
records come from pole-mounted fault recorders on 10-kV, 50-Hz overhead lines of networks grounded through
arc-suppression coils (103 lines, July 2016); currents are measured with PCB Rogowski coils and voltages with space
capacitive dividers, 4 + 12 cycles at 4096 Hz. Of the 85 SIF/MIF records, 82 have a detectable fault current and form
69 independent events.

## Model in one paragraph
A gap that is either open (dielectric strength `U_b(t)` recovering after each extinction and escalating by `dU`
per strike) or conducting (Mayr arc whose cooling power grows in time, so the arc self-extinguishes) sits in a
superimposed network equivalent: local capacitance `C_p`, series `R`–`L` and, for ground loops, a zero-sequence return
path `C0 || arc-suppression coil || G`; the coil is tuned to resonance with `C0`, as the networks are documented as
resonant-grounded (the detuning is not documented and is neglected). The series resistance is tied to the reactance,
`R = rho * w50 * L` with `rho = R/X` in [0.1, 2] (10-kV overhead lines and distribution transformers): a free `R` traded
off against the arc voltage and was not estimable. The outputs are what the
line-mounted recorder sees: the residual current through the Rogowski coil and its integrator (first-order high-pass,
`tau_ct`) and the loop-voltage disturbance and neutral displacement `u0` through the capacitive divider (first-order
high-pass, `tau_vd`). Breakdowns after at least one quiet cycle are exogenous triggers; everything else is simulated
freely. With the estimated path between fault and recorder, the model also gives the (unmeasured) gap voltage and arc
current at the fault (`src/fault_point.py`). Equations and implementation constants are in the docstring of `src/model.py`.

## Requirements
Python ≥ 3.10 with `numpy`, `scipy`, `pandas`, `matplotlib`. CPU only; one 80-generation parameter estimation takes
about 65 s per record on one core.

## Quick start
```bash
git clone https://github.com/xiongsiheng/Incipient-fault-waveform-dataset ../Incipient-fault-waveform-dataset
python3 src/prepare_data.py ../Incipient-fault-waveform-dataset   # -> data/raw.npz (+ checks data/groups.npy)
python3 src/fit.py 215 demo 80                                    # estimate one record -> results/fits_demo.jsonl
```
All scripts are run from the repository root.

## Repository layout
| path | content |
|---|---|
| `src/prepare_data.py` | builds `data/raw.npz` from the dataset and the near-duplicate clusters `data/groups.npy` |
| `src/events.py` | onset, pre-fault least-squares fits, loop detection (ground / phase-to-phase from `3i0`), measured signals, evaluation grid |
| `src/model.py` | NE-HDA simulator with Rogowski-coil and divider responses (vectorised over parameter sets), classical gap models, EI / harmonic EI / charge EI |
| `src/fit.py` | differential evolution with physics-informed seeds; env. `SEED`, `WARM` (warm-start member), `USE2LG` (two-phase-to-ground equivalent); options `obj_u0`, `tau_lo`, `vsensor` and the mechanism switches |
| `src/stage_r.sh` | the runs of the paper in three stages per queue: final estimation, ablation, seeds and classical gaps |
| `src/fault_point.py` | fault-point gap voltage and arc current from the fitted model |
| `src/test_ext.py` | tested extensions (`NEHDA_EXTRA=aa`: recorder anti-aliasing filter, `NEHDA_FAA` for a fixed common corner; `NEHDA_EXTRA=gsw`: losses switched during the fault) |
| `src/run_win.sh`, `src/win_summary.py` | sensitivity to the pre-processing settings (`NEHDA_WIN="org=8,act=6,trig=0.2,quiet=82,pre=2"`) |
| `src/analyze.py`, `src/rigor.py`, `src/phys_table.py`, `src/tex_tables.py` | summaries, event-level medians with cluster-bootstrap CIs, bound hits, physics table and grounding check |
| `src/run_ablation.sh`, `src/ablation_summary.py` | mechanism, sensor and loop-equivalent ablation |
| `src/compare.py`, `src/compare_seeds.py` | Mayr, Cassie, Schwarz and Kizilcay gaps in the same network; NE-HDA common indices over five seeds |
| `src/ident.py`, `src/sens.py`, `src/sens_sub.py` | blind parameter recovery; optimizer-free objective slices; their repetition with 64 substeps and the discretization floor |
| `src/seeds_summary.py`, `src/taufix_summary.py` | five-seed variability and rank test, network ablation without `u0` in J, refits with `tau ≥ h` |
| `src/gen.py`, `src/run_gen.py` | stochastic event generator and its held-out validation |
| `src/figstyle.py`, `src/fig_paper_*.py`, `src/fig_heatmaps.py` | all manuscript figures (one shared style; output to `$FIGDIR`, default `figs/`) |
| `results/` | every run used in the paper (`fits_*.jsonl`) and every derived table (`*.csv`, `rigor.json`) |
| `results/devruns/fits_final_free_kappa_R.jsonl` | development run with free compensation degree and free `R`; mapped to the present parameters, it supplies one population member of the final estimation |
| `results/fits_nodivider.jsonl`, `results/nodivider/` | runs of the first model version without the divider, kept for provenance |
| `figs/` | manuscript figures (PDF) |

## Reproducing the paper
```bash
# two queues (A, B) on two cores; each stage waits for the previous one of its queue
for q in A B; do for s in 1 2 3; do bash src/stage_r.sh $q $s; done & done; wait
python3 src/analyze.py && python3 src/rigor.py && python3 src/phys_table.py && python3 src/tex_tables.py
python3 src/ident.py $(cat results/abl_files.txt) && python3 src/sens.py && python3 src/sens_sub.py
python3 src/seeds_summary.py && python3 src/compare.py && python3 src/compare_seeds.py && python3 src/ablation_summary.py
python3 src/fit.py $(cat results/taufix_files.txt) taufix 80 '{"tau_lo": -4.8}' && python3 src/taufix_summary.py
python3 src/run_gen.py && python3 src/fault_point.py
for f in data circuit flow fits; do python3 src/fig_paper_$f.py; done; python3 src/fig_heatmaps.py
```
Differential evolution is stochastic; with the stored seeds the runs are reproducible on the same library versions.
All numbers in the paper can be recomputed from the files in `results/` without re-running the estimation.

## Headline results
| | |
|---|---|
| multi-cycle phase-to-phase arcs (subtype 2, 3 events) | EI_i 0.11, EI_q 0.054, EI_h1 0.029 |
| single-phase strikes (subtype 1, 9 events) | EI_u0 0.13, EI_dv 0.12 |
| arc voltage at the fault (not measured) | 0.69 kV for multi-cycle arcs (~690 A peak), 0.6 kV over all resolved events |
| resistance in blind recovery | within 0.3 decades in 10/15 records (free R: 4/15) |
| network between fault and recorder | L, beta, delta recovered within 10 % of range in 11/15 records |
| arc micro-mechanisms | recovery/escalation/cooling growth leave J unchanged; Mayr and Cassie gaps fit as well (p = 0.37) |
| tested and rejected | anti-aliasing filter (J slightly lower, EI_i unchanged); coil damping resistor switched during the fault (no effect) |
| pre-processing settings | estimates move about as much as between optimizer seeds |
| re-ignition events (subtype 3) | reproduced only with an overdamped return path (damping 1.8 vs 0.008 for subtype 1) |

## Development note
Parts of the code and analysis were developed with the assistance of Claude Opus 5.5 (Anthropic); the authors
reviewed, executed and verified all code and results (see the Acknowledgment of the manuscript).
