#!/bin/bash
# usage: run_ablation.sh <files> <part-tag>
cd "$(dirname "$0")/.."
F=$1; P=$2
python3 src/fit.py $F abl_full_$P 40
python3 src/fit.py $F abl_norecovery_$P 40 '{"recovery": false}'
python3 src/fit.py $F abl_noescal_$P 40 '{"escalation": false}'
python3 src/fit.py $F abl_nocooling_$P 40 '{"cooling_growth": false}'
python3 src/fit.py $F abl_nolocalcap_$P 40 '{"local_cap": false}'
G=$(python3 -c "
import sys; sys.path.insert(0,'src'); import numpy as np, events as E
d=np.load('data/raw.npz'); X=d['X']
print(','.join(f for f in '$F'.split(',') if E.extract(X[int(f)-1])['ground']))")
M=$(python3 -c "
import sys; sys.path.insert(0,'src'); import numpy as np, events as E
d=np.load('data/raw.npz'); X, ys=d['X'], d['ys']
print(','.join(f for f in '$F'.split(',') if E.extract(X[int(f)-1])['ground'] and ys[int(f)-1] in (0,2,3)))")
[ -n "$G" ] && python3 src/fit.py $G abl_nonetwork_$P 40 '{"network": false}'
python3 src/fit.py $F abl_novsensor_$P 40 '{"vsensor": false}'
[ -n "$M" ] && USE2LG=1 python3 src/fit.py $M abl_2lg_$P 40
[ -n "$G" ] && python3 src/fit.py $G abl_full_nou0_$P 40 '{"obj_u0": false}'
[ -n "$G" ] && python3 src/fit.py $G abl_nonetwork_nou0_$P 40 '{"obj_u0": false, "network": false}'
echo ABLATION_DONE
