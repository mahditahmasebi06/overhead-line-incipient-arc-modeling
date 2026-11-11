#!/bin/bash
# reference estimation, five optimizer seeds, element removals
cd "$(dirname "$0")"; ALL=$(cat results/files_all.txt); GR=$(cat results/files_ground.txt)
run(){ tag=$1; files=$2; opt=$3; seed=${4:-0}; [ -f results/done_$tag ] && return; rm -f results/fits_$tag.jsonl
  SEED=$seed python3 src/fit.py $files $tag 80 "$opt" > logs/$tag.log 2>&1 && touch results/done_$tag; }
mkdir -p logs
for part in "$@"; do case $part in
 1) run final "$ALL" '{}' 0; run seed1 "$ALL" '{}' 1; run seed2 "$ALL" '{}' 2;;
 2) run seed3 "$ALL" '{}' 3; run seed4 "$ALL" '{}' 4;;
 3) run abl_nolocalcap "$ALL" '{"local_cap": false}'; run abl_novsensor "$ALL" '{"vsensor": false}'; run abl_noct "$ALL" '{"ct": false}';;
 4) run abl_aa1600 "$ALL" '{"f_aa": 1600}'; run abl_nonetwork "$GR" '{"network": false, "obj_u0": false}'; run abl_nou0 "$GR" '{"obj_u0": false}';;
esac; done
