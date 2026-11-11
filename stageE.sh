#!/bin/bash
# Version 3: class reference models. Phase-to-phase loops are re-estimated (arc on the monitored feeder: Mayr equation
# with growing cooling power and the recorder anti-aliasing filter; arc behind the recorder: busbar-side arc branch
# with the feeder response). Ground loops keep the results of the previous stage. Tags are written as e_<tag>.
cd "$(dirname "$0")"; FD=$(cat results/files_feeder.txt); BH=$(cat results/files_behind.txt); mkdir -p logs
run(){ tag=$1; files=$2; opt=$3; seed=${4:-0}; [ -f results/done_e_$tag ] && return; rm -f results/fits_e_$tag.jsonl
  SEED=$seed python3 -W ignore src/fit.py $files e_$tag 80 "$opt" > logs/e_$tag.log 2>&1 && touch results/done_e_$tag; }
win(){ tag=$1; files=$2; set=$3; [ -f results/done_e_$tag ] && return; rm -f results/fits_e_$tag.jsonl
  NEARC_SET=$set python3 -W ignore src/fit.py $files e_$tag 80 > logs/e_$tag.log 2>&1 && touch results/done_e_$tag; }
for part in "$@"; do case $part in
 b1) run b_final "$BH" '{}' 0; for s in 1 2 3 4; do run b_seed$s "$BH" '{}' $s; done;;
 f1) run f_final "$FD" '{}' 0; for s in 1 2 3 4; do run f_seed$s "$FD" '{}' $s; done;;
 f2) for a in mayr resistor cassie schavemaker schwarz kizilcay habedank; do run f_arc_$a "$FD" "{\"arc\": \"$a\"}"; done;;
 f3) run f_abl_nolocalcap "$FD" '{"local_cap": false}'; run f_abl_novsensor "$FD" '{"vsensor": false}'; run f_abl_noct "$FD" '{"ct": false}'
     run f_abl_noaa "$FD" '{"f_aa": null}'; run f_abl_point "$FD" '{"point": true}'
     [ -f results/done_e_f_abl_nosrc ] || { rm -f results/fits_e_f_abl_nosrc.jsonl; NEARC_SRC=0 python3 -W ignore src/fit.py $FD e_f_abl_nosrc 80 > logs/e_f_abl_nosrc.log 2>&1 && touch results/done_e_f_abl_nosrc; };;
 f4) win f_win_kr05 "$FD" kr=0.05; win f_win_kr20 "$FD" kr=0.2; win f_win_gap2 "$FD" gap=2; win f_win_gap8 "$FD" gap=8; win f_win_pre1 "$FD" pre=1; win f_win_pre3 "$FD" pre=3;;
 b2) for a in resistor cassie mayr_g schavemaker schwarz kizilcay habedank; do run b_arc_$a "$BH" "{\"arc\": \"$a\"}"; done;;
 b3) run b_abl_nolocalcap "$BH" '{"local_cap": false}'; run b_abl_novsensor "$BH" '{"vsensor": false}';;
 b4) win b_win_kr05 "$BH" kr=0.05; win b_win_kr20 "$BH" kr=0.2; win b_win_bgap20 "$BH" bgap=20; win b_win_bgap82 "$BH" bgap=82; win b_win_pre1 "$BH" pre=1; win b_win_pre3 "$BH" pre=3;;
 p)  [ -f results/done_e_predict ] || { rm -f results/predict_e.jsonl; python3 -W ignore src/predict.py $FD,$BH e 80 > logs/e_predict.log 2>&1 && touch results/done_e_predict; };;
 r)  [ -f results/done_e_recover ] || { rm -f results/recover_e.jsonl; python3 -W ignore src/recover.py $FD,$BH e 80 > logs/e_recover.log 2>&1 && touch results/done_e_recover; };;
esac; done
