# Physical Modeling of Incipient-Fault Arcs From Distribution-Line Field Recordings

Code, estimated parameters and all reported numbers for the manuscript

> **Physical Modeling of Incipient-Fault Arcs From Distribution-Line Field Recordings: A Network-Embedded Arc Model
> Estimated on the Arc Intervals** (submitted to *IEEE Transactions on Power Delivery*).

The goal is physical modeling, not detection. The model describes the **burning arc only**: the intervals in which an
arc burns are taken from each recording, the arc and its network are simulated over these intervals, and the
parameters are estimated and scored on the samples of these intervals alone. The start and the end of an arc are
inputs, not model outputs, and the samples before, between and after the arc intervals are not used.

The records are the incipient-fault records of the public dataset of Xiong et al.
(<https://github.com/xiongsiheng/Incipient-fault-waveform-dataset>, MIT licence): pole-mounted fault recorders on
10-kV, 50-Hz overhead lines of networks grounded through arc-suppression coils (103 lines, July 2016), PCB Rogowski
coils and space capacitive dividers, 4 + 12 cycles at 4096 Hz.

## Model in one paragraph
During an arc interval the arc conductance follows an arc equation with constant parameters (reference: Mayr; also a
constant resistance, Cassie, Mayr with growing cooling power, Schavemaker, Kizilcay, Schwarz type and Habedank).
The arc sits in a superimposed network equivalent: the series impedance `R`–`L` between the source and the fault
(`R = rho * w50 * L`, the share `beta` lies behind the recorder), the local capacitance `C_p` and, for ground loops,
the zero-sequence return path `C0 || arc-suppression coil (tuned to resonance) || G`. The outputs are what the
line-mounted recorder sees: the current through the Rogowski coil and its integrator (first-order high-pass
`tau_ct`), and the loop-voltage disturbance and neutral displacement `u0` through the capacitive divider (first-order
high-pass `tau_vd`). There is no breakdown, extinction or re-ignition logic. Equations and constants are in the
docstring of `src/model.py`.

## Requirements
Python ≥ 3.10 with `numpy`, `scipy`, `pandas`, `matplotlib`. CPU only; one 80-generation estimation takes 1–20 s per
record on one core.

## Quick start
```bash
git clone https://github.com/xiongsiheng/Incipient-fault-waveform-dataset ../Incipient-fault-waveform-dataset
python3 src/prepare_data.py ../Incipient-fault-waveform-dataset   # -> data/raw.npz (+ checks data/groups.npy)
python3 src/usable.py                                             # arc intervals of every record -> results/arc_data.csv
python3 src/fit.py 75 demo 80                                     # estimate one record -> results/fits_demo.jsonl
```
All scripts are run from the repository root.

## Repository layout
| path | content |
|---|---|
| `src/prepare_data.py` | builds `data/raw.npz` from the dataset and the near-duplicate clusters `data/groups.npy` |
| `src/events.py` | pre-fault fits, loop detection, measured signals, removal of the slow component of ground-loop currents, **arc intervals** |
| `src/model.py` | simulator of the arc in its network over the arc intervals (vectorised over parameter sets), eight arc descriptions, indices on the arc samples |
| `src/fit.py` | differential evolution with starting points derived from the arc-interval data; env. `SEED`, `NEARC_SET` (detection settings), `NEARC_SRC` (tested capacitance behind the recorder) |
| `src/usable.py` | arc-interval statistics and the list of modelled records |
| `stageA.sh`, `stageB.sh`, `stageC.sh` | the runs of the paper: five restarts and element removals; arc descriptions; detection settings, prediction, blind recovery |
| `src/case.py`, `src/case_table.py` | step-by-step estimation of records 215 and 107 (convergence over the generations, one-at-a-time parameter influence) |
| `src/predict.py` | estimation on the first arc intervals and scoring on the later ones |
| `src/recover.py` | blind recovery from synthetic records |
| `src/summary.py`, `src/tex_tables.py` | every number and table of the paper (`results/summary.json`, event-level medians with cluster-bootstrap intervals) |
| `src/figstyle.py`, `src/fig_*.py` | all manuscript figures (output to `$FIGDIR`, default `figs/`) |
| `results/` | every run used in the paper (`fits_*.jsonl`, `predict_p.jsonl`, `recover_r.jsonl`) and every derived table |
| `legacy/` | code and results of the earlier model version with breakdown, extinction and recovery logic, kept for provenance |
| `figs/` | manuscript figures (PDF) |

Notes on the dataset (conditions, challenges, what was tried; in Persian): [`docs/DATASET_NOTES.md`](docs/DATASET_NOTES.md).

## Reproducing the paper
```bash
python3 src/usable.py                      # arc intervals, direction test, class lists (files_feeder/behind/ground.txt)
./stageA.sh 1 2 3 4 & ./stageB.sh resistor cassie mayr_g schavemaker schwarz kizilcay habedank & wait   # ground loops
./stageC.sh 1 2 & ./stageC.sh 3 4 & wait   # ground-loop tests (results/v2_noCs; the ground-loop model is unchanged)
./stageE.sh b1 b2 b3 b4                    # P-B: five restarts, arc equations, element tests, settings
./stageF.sh Q1 & ./stageF.sh Q2 & wait     # P-F: five restarts, arc equations, element tests, settings
./stageF.sh P                              # merge (src/merge_v3.py), summary, prediction and blind recovery of P-F
./stageE.sh p r                            # prediction and blind recovery of P-B (after the merge)
python3 src/merge_v3.py && python3 src/summary.py && python3 src/tex_tables.py
CASES=215,114 python3 src/case.py && python3 src/case_table.py
for f in mech data circuit case fits idx estim fault; do python3 src/fig_$f.py; done
```
Differential evolution is stochastic; with the stored seeds the runs are reproducible on the same library versions.
All numbers in the paper can be recomputed from the files in `results/` without re-running the estimation.

## Classes and reference models
* **P-F** – phase-to-phase loop, arc on the monitored feeder (13 records, 3 events): Mayr equation with growing cooling
  power, recorder anti-aliasing filter (2 x first order, 1.6 kHz), 10 parameters.
* **P-B** – phase-to-phase loop, arc behind the recorder (29 records): the direction of the superimposed energy at the
  recorder is positive, i.e. the recorder is on a healthy feeder. Busbar with capacitance C_s, healthy-feeder
  equivalent R_l-L_l || C_l by least squares, loop inductance fixed at 50 mH, Mayr arc, 8 parameters.
* **G** – ground loop (23 records, 21 events): Mayr arc with zero-sequence path and arc-suppression coil, 12 parameters.

## Main results (event-level medians; `results/summary.json`)
65 of the 85 incipient-fault records (53 independent events) contain at least 12 arc samples.

| class | events | EI_i | EI_q | EI_dv | EI_u0 |
|---|---|---|---|---|---|
| P-F, arc on the monitored feeder (37.6 ms) | 3 | 0.037 | 0.009 | 0.53 (noise floor 0.37) | – |
| P-B, arc behind the recorder | 29 | 0.70 (healthy-feeder current) | – | 0.34 | – |
| G, ground loops (median 1.1 ms) | 21 | 0.88 | 0.67 | 0.26 | 0.31 |

* P-F: arc voltage at the fault 0.54 kV at 656 A, consistent over restarts and arc descriptions; every alternative arc
  description fits worse (ΔJ +0.02 to +0.03); a capacitance at the recorder node fits worse (ΔJ +0.035).
* P-B: the busbar voltage is reproduced (EI_dv 0.34 against 0.74 when the recorded current is taken as the arc
  current); the arc itself is not determined.
* G: the zero-sequence return path is required (ΔJ = 0.23 when removed); voltages are reproduced, the 1-ms currents not.

## Development note
Parts of the code and analysis were developed with the assistance of Claude (Anthropic; models Opus 5.5 and
Fable 5.2); the authors reviewed, executed and verified all code and results (see the Acknowledgment of the manuscript).
