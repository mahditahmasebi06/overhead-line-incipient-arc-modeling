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

## Reproducing the paper
```bash
python3 src/usable.py
./stageA.sh 1 2 3 4 & ./stageB.sh resistor cassie mayr_g schavemaker schwarz kizilcay habedank & wait
python3 src/summary.py                       # writes results/best.jsonl (best of five restarts)
./stageC.sh 1 2 & ./stageC.sh 3 4 & wait
NEARC_SRC=1 python3 src/fit.py $(cat results/files_phase.txt) abl_srccap 80   # capacitance behind the recorder
python3 src/summary.py && python3 src/tex_tables.py
python3 src/case.py && python3 src/case_table.py
for f in mech data circuit case sens fits idx alt estim fault flow; do python3 src/fig_$f.py; done
```
Differential evolution is stochastic; with the stored seeds the runs are reproducible on the same library versions.
All numbers in the paper can be recomputed from the files in `results/` without re-running the estimation.

## Main results (event-level medians; `results/summary.json`)
65 of the 85 incipient-fault records (53 independent events) contain at least 12 arc samples; the arc intervals are
4.8 % of their samples.

| class | events | EI_i | EI_q | EI_dv | EI_u0 |
|---|---|---|---|---|---|
| phase-to-phase, long arc (37.6 ms) | 3 | 0.061 | 0.015 | 0.55 | – |
| phase-to-phase, short arcs (median 2.9 ms) | 29 | 0.80 | 0.39 | 0.93 | – |
| ground, short arcs (median 1.1 ms) | 21 | 0.88 | 0.67 | 0.26 | 0.31 |

* Long arcs: arc voltage at the fault 0.49 kV at 660 A, consistent over five restarts and eight arc descriptions;
  the arc dynamics (behaviour around current zero) are not determined by the recordings.
* Arc descriptions: indistinguishable from the Mayr arc except the constant resistance on the short
  phase-to-phase arcs (worse, p = 0.010).
* Ground loops: the zero-sequence return path is required (ΔJ = 0.23 when removed); the voltages are reproduced,
  the 1-ms currents are not.
* Blind recovery from synthetic records reproduces the short arcs (EI_q 0.03–0.10), so the misfit on the field
  records is a model-structure limitation, not a sampling limitation.


## Development note
Parts of the code and analysis were developed with the assistance of Claude (Anthropic; models Opus 5.5 and
Fable 5.2); the authors reviewed, executed and verified all code and results (see the Acknowledgment of the manuscript).
