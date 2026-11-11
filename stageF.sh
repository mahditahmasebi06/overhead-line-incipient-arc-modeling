#!/bin/bash
# P-F class with the final reference model (Mayr with growing cooling power, anti-aliasing filter, no capacitance at the
# recorder node). Seed 0 is results/fits_e_f_final.jsonl; the variant with that capacitance is e_f_abl_src.
cd "$(dirname "$0")"; FD=$(cat results/files_feeder.txt); mkdir -p logs
run(){ tag=$1; opt=$2; seed=${3:-0}; set=${4:-}; [ -f results/done_e_$tag ] && return; rm -f results/fits_e_$tag.jsonl
  NEARC_SET=$set SEED=$seed python3 -W ignore src/fit.py $FD e_$tag 80 "$opt" > logs/e_$tag.log 2>&1 && touch results/done_e_$tag; }
case $1 in
 Q1) run f_seed1 '{}' 1; run f_seed2 '{}' 2
     for a in mayr resistor cassie schavemaker schwarz kizilcay habedank; do run f_arc_$a "{\"arc\": \"$a\"}"; done;;
 Q2) run f_seed3 '{}' 3; run f_seed4 '{}' 4
     run f_abl_nolocalcap '{"local_cap": false}'; run f_abl_novsensor '{"vsensor": false}'; run f_abl_noct '{"ct": false}'
     run f_abl_noaa '{"f_aa": null}'; run f_abl_point '{"point": true}'
     for w in kr=0.05:kr05 kr=0.2:kr20 gap=2:gap2 gap=8:gap8 pre=1:pre1 pre=3:pre3; do run f_win_${w#*:} '{}' 0 ${w%%:*}; done;;
 P)  python3 -W ignore src/merge_v3.py > logs/merge4.log 2>&1 && python3 -W ignore src/summary.py > logs/summary4.log 2>&1
     python3 -W ignore src/predict.py $FD e 80 > logs/ef_predict.log 2>&1 & python3 -W ignore src/recover.py $FD e 80 > logs/ef_recover.log 2>&1 & wait
     touch results/done_ef_pr;;
esac
