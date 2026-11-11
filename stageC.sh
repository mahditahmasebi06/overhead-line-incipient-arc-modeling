#!/bin/bash
# sensitivity to the pre-processing settings, prediction of later intervals, blind recovery
cd "$(dirname "$0")"; ALL=$(cat results/files_all.txt); GR=$(cat results/files_ground.txt); mkdir -p logs
win(){ tag=$1; set=$2; files=$3; [ -f results/done_$tag ] && return; rm -f results/fits_$tag.jsonl
  NEARC_SET=$set python3 src/fit.py $files $tag 80 > logs/$tag.log 2>&1 && touch results/done_$tag; }
for part in "$@"; do case $part in
 1) win win_kr05 kr=0.05 "$ALL"; win win_kr20 kr=0.2 "$ALL"; win win_gap2 gap=2 "$ALL";;
 2) win win_gap8 gap=8 "$ALL"; win win_pre1 pre=1 "$ALL"; win win_pre3 pre=3 "$ALL";;
 3) win win_slow31 slow=31 "$GR"; win win_slow61 slow=61 "$GR"
    python3 src/summary.py > logs/summary_pre.txt 2>&1
    [ -f results/done_predict ] || { rm -f results/predict_p.jsonl; python3 src/predict.py $ALL p 80 > logs/predict.log 2>&1 && touch results/done_predict; };;
 4) python3 src/summary.py > logs/summary_pre.txt 2>&1
    [ -f results/done_recover ] || { rm -f results/recover_r.jsonl; python3 src/recover.py $ALL r 80 > logs/recover.log 2>&1 && touch results/done_recover; };;
esac; done
