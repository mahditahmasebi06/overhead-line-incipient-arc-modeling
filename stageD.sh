#!/bin/bash
# Re-estimation of the phase-to-phase loops with the capacitance behind the recorder (reference model of the revision).
# Tags are written as c_<tag>; merge_cs.py combines them with the unchanged ground-loop results.
cd "$(dirname "$0")"; PH=$(cat results/files_phase.txt); ALL=$(cat results/files_all.txt); mkdir -p logs
run(){ tag=$1; files=$2; opt=$3; seed=${4:-0}; [ -f results/done_c_$tag ] && return; rm -f results/fits_c_$tag.jsonl
  SEED=$seed python3 src/fit.py $files c_$tag 80 "$opt" > logs/c_$tag.log 2>&1 && touch results/done_c_$tag; }
win(){ tag=$1; set=$2; [ -f results/done_c_$tag ] && return; rm -f results/fits_c_$tag.jsonl
  NEARC_SET=$set python3 src/fit.py $PH c_$tag 80 > logs/c_$tag.log 2>&1 && touch results/done_c_$tag; }
for part in "$@"; do case $part in
 1) run final "$PH" '{}' 0; run seed1 "$PH" '{}' 1; run seed2 "$PH" '{}' 2; run seed3 "$PH" '{}' 3; run seed4 "$PH" '{}' 4;;
 2) for a in resistor cassie mayr_g schavemaker schwarz kizilcay habedank; do run arc_$a "$PH" "{\"arc\": \"$a\"}" 0; done;;
 3) run abl_nolocalcap "$PH" '{"local_cap": false}'; run abl_novsensor "$PH" '{"vsensor": false}'; run abl_noct "$PH" '{"ct": false}'; run abl_aa1600 "$PH" '{"f_aa": 1600}';;
 4) run abl_point "$ALL" '{"point": true}';;
 5) win win_kr05 kr=0.05; win win_kr20 kr=0.2; win win_gap2 gap=2; win win_gap8 gap=8; win win_pre1 pre=1; win win_pre3 pre=3;;
esac; done
