#!/bin/bash
# Statistical-rigor runs reported in Section VI (run from anywhere; ~2 h on two cores):
#   five-seed optimizer variability, network ablation without u0 in J, and refits with tau >= integration substep.
cd "$(dirname "$0")/.."
F=$(cat results/abl_files.txt)
for s in 1 2 3 4; do SEED=$s python3 src/fit.py $F seed$s 40; done
G=198,200,6,178,188,106,202,4,179                                   # ground-loop records among the 15
python3 src/fit.py $G abl_full_nou0 40 '{"obj_u0": false}'
python3 src/fit.py $G abl_nonetwork_nou0 40 '{"obj_u0": false, "network": false}'
T=$(python3 -c "import pandas as pd, sys; sys.path.insert(0,'src'); import model as M, events as E
d=pd.read_csv('results/fit_summary.csv'); print(','.join(str(f) for f in d[d.p_tau < 1/(E.FS*M.SUB)].file))")
python3 src/fit.py $T taufix 80 '{"tau_lo": -4.8}'
python3 src/seeds_summary.py && python3 src/taufix_summary.py
