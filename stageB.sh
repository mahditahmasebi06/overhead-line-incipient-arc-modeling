#!/bin/bash
# arc equations (same optimizer budget and seed as the reference)
cd "$(dirname "$0")"; ALL=$(cat results/files_all.txt)
run(){ tag=$1; arc=$2; seed=${3:-0}; [ -f results/done_$tag ] && return; rm -f results/fits_$tag.jsonl
  SEED=$seed python3 src/fit.py $ALL $tag 80 "{\"arc\": \"$arc\"}" > logs/$tag.log 2>&1 && touch results/done_$tag; }
mkdir -p logs
for a in "$@"; do run arc_$a $a 0; done
