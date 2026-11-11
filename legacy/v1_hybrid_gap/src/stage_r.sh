#!/bin/bash
# usage: stage_r.sh A|B 1|2|3 -- final model: coil fixed at resonance, R = rho*w*L with rho = R/X in [0.1, 2]
cd "$(dirname "$0")/.."
Q=$1; ST=$2; F15=$(cat results/abl_files.txt)
if [ "$Q" = A ]; then MAIN=$(cat results/main_a.txt); ABL=$(cat results/abl_p1.txt); SEEDS="1 2"; ARCS="mayr cassie"; PT=p1
else MAIN=$(cat results/main_b.txt); ABL=$(cat results/abl_p2.txt); SEEDS="3 4"; ARCS="schwarz kizilcay"; PT=p2; fi
case $ST in
1) WARM_CONVERT=1 WARM=results/devruns/fits_final_free_kappa_R.jsonl python3 src/fit.py $MAIN final 80 ;;
2) bash src/run_ablation.sh $ABL $PT ;;
3) for s in $SEEDS; do SEED=$s python3 src/fit.py $F15 seed$s 40; done
   for a in $ARCS; do python3 src/fit.py $F15 base_$a 40 "{\"arc\": \"$a\"}"; done ;;
esac
touch results/stage_r_${Q}_${ST}.done; echo STAGE_R_${Q}_${ST}_DONE
