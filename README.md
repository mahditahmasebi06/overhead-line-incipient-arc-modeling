# Physical Modeling of Incipient Cable Faults

Code, identified parameters and all reported numbers for the manuscript

> **Terminal-Level Physical Modeling of Incipient Cable Faults From Feeder-Head Field Recordings:
> A Network-Embedded Hybrid Arc Model and Its Identifiability** (submitted to *IEEE Transactions on Power Delivery*).

The network-embedded hybrid dielectric–thermal arc model (NE-HDA) is identified with constant parameters from
feeder-head field recordings of sub-cycle (SIF) and multi-cycle (MIF) incipient faults in the public dataset of
Xiong et al. (<https://github.com/xiongsiheng/Incipient-fault-waveform-dataset>, MIT licence). Only the 85 SIF/MIF
records are used; 82 have a detectable fault current and form 69 independent events.

## Model in one paragraph
A gap that is either open (dielectric strength `U_b(t)` recovering after each extinction and escalating by `dU`
per strike) or conducting (Mayr thermal arc whose cooling power grows in time, so the arc self-extinguishes) sits in
a superimposed feeder equivalent: local capacitance `C_p`, series `R`–`L` to the bus and, for ground loops, a
zero-sequence return path `C0 || arc-suppression coil (compensation degree kappa) || G`. The outputs are what the
feeder-head recorder sees: the residual current through a first-order current transformer, the loop-voltage
disturbance and the neutral displacement `u0`. Breakdowns after at least one quiet cycle are exogenous triggers;
everything else is simulated freely. Equations and implementation constants are in the docstring of
`src/model.py`.

## Requirements
Python ≥ 3.10 with `numpy`, `scipy`, `pandas`, `matplotlib`. CPU only; one identification run takes about 75 s
per record on one core.

## Quick start
```bash
git clone https://github.com/xiongsiheng/Incipient-fault-waveform-dataset ../Incipient-fault-waveform-dataset
python3 src/prepare_data.py ../Incipient-fault-waveform-dataset   # -> data/raw.npz (+ checks data/groups.npy)
python3 src/fit.py 215 demo 80                                    # identify one record -> results/fits_demo.jsonl
```
All scripts are run from the repository root.

## Repository layout
| path | content |
|---|---|
| `src/prepare_data.py` | builds `data/raw.npz` from the dataset and the near-duplicate clusters `data/groups.npy` |
| `src/events.py` | onset, pre-fault least-squares fits, loop detection, measured signals, evaluation grid |
| `src/model.py` | NE-HDA simulator (vectorised over parameter sets), classical gap models, EI / harmonic EI / charge EI |
| `src/fit.py` | differential evolution with physics-informed seeds; `SEED` env. variable; options `obj_u0`, `tau_lo`, ablation switches |
| `src/merge.py` | best of the three identification runs per record → `results/fits_final.jsonl` |
| `src/analyze.py`, `src/rigor.py`, `src/phys_table.py`, `src/tex_tables.py` | summaries, event-level medians with cluster-bootstrap CIs, bound hits, physics table |
| `src/run_ablation.sh`, `src/ablation_summary.py` | mechanism ablation |
| `src/compare.py`, `src/compare_seeds.py` | Mayr, Cassie, Schwarz and Kizilcay gaps in the same network; NE-HDA common indices over five seeds |
| `src/ident.py`, `src/sens.py`, `src/sens_sub.py` | blind parameter recovery; optimizer-free objective slices; their repetition with 64 substeps and the discretization floor |
| `src/run_rigor.sh`, `src/seeds_summary.py`, `src/taufix_summary.py` | five-seed variability and rank test, network ablation without `u0` in J, refits with `tau ≥ h` |
| `src/gen.py`, `src/run_gen.py` | stochastic event generator and its held-out validation |
| `src/figstyle.py`, `src/fig_paper_*.py`, `src/fig_heatmaps.py` | all manuscript figures (one shared style; output to `$FIGDIR`, default `figs/`) |
| `src/legacy/` | first identification run (`fits_v2.jsonl`), kept for provenance |
| `results/` | every run used in the paper (`fits_*.jsonl`) and every derived table (`*.csv`, `rigor.json`) |
| `figs/` | manuscript figures (PDF) |

## Reproducing the paper
```bash
# identification: three runs, then the best per record (results/fits_v2|v3|v4.jsonl -> fits_final.jsonl)
python3 src/fit.py $(cat results/v4_files.txt) v4 80                         # current fit.py = run "v4"
python3 src/merge.py && python3 src/analyze.py && python3 src/rigor.py && python3 src/phys_table.py
# comparisons and identifiability (15 records in results/abl_files.txt)
bash src/run_ablation.sh $(cat results/abl_files.txt) p1 && python3 src/ablation_summary.py
python3 src/compare.py && python3 src/ident.py $(cat results/abl_files.txt) && python3 src/sens.py && python3 src/sens_sub.py
bash src/run_rigor.sh && python3 src/compare_seeds.py
python3 src/run_gen.py
# figures
for f in data circuit flow fits; do python3 src/fig_paper_$f.py; done; python3 src/fig_heatmaps.py
```
Run "v2" (no escalation, older objective) was made with `src/legacy/fit_v2.py`; run "v3" (69 records in
`results/v3_a.txt`, `v3_b.txt`) used the same hybrid simulator as `src/model.py` with an earlier, episode-based
trigger rule in `fit.py`; run "v4" (17 records with re-breakdowns) is the current `fit.py`. `merge.py` re-scores all
three with the current objective. Differential evolution is stochastic; with the stored seeds the runs are
reproducible on the same library versions.
All numbers in the paper can be recomputed from the files in `results/` without re-running the identification.

## Headline results (median over independent events, 95 % cluster-bootstrap interval)
| subtype (events) | EI_i | EI_q | EI_dv | EI_u0 |
|---|---|---|---|---|
| 0 SIF (37) | 0.93 (0.86–0.99) | 0.35 (0.24–0.83) | 0.78 (0.69–0.94) | 0.81 (0.24–0.91) |
| 1 SIF, compensated (9) | 0.71 (0.40–1.00) | 0.30 (0.08–0.80) | 0.12 (0.08–0.19) | 0.12 (0.06–0.18) |
| 2 MIF phase-to-phase (3) | 0.085 (0.065–0.131) | 0.20 (0.19–0.23) | 0.56 (0.24–0.66) | – |
| 3 MIF intermittent (20) | 1.00 (0.96–1.01) | 0.83 (0.63–0.94) | 0.57 (0.44–0.77) | 0.57 (0.47–0.75) |

- **Identifiable:** the zero-sequence network (`C0`, `kappa`, `L`), which is needed to explain both `u0` and the phase-voltage disturbance.
- **Not identifiable from 4096-Hz feeder-head data:** dielectric recovery, escalation, cooling growth and the choice of arc equation. The Mayr, Cassie, Schwarz and Kizilcay gaps are statistically indistinguishable from the hybrid gap.

## Development note
Parts of the code and analysis were developed with the assistance of Claude Opus 5.5 (Anthropic); the authors
reviewed, executed and verified all code and results (see the Acknowledgment of the manuscript).
