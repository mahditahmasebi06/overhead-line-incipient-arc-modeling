#!/bin/bash
# sensitivity to the pre-processing / window settings: one setting changed at a time, 15 records, 40 generations
cd "$(dirname "$0")/.."
F=$(cat results/abl_files.txt)
for w in "$@"; do
  tag=win_$(echo $w | tr '=.' '__')
  rm -f results/fits_$tag.jsonl
  NEHDA_WIN=$w python3 src/fit.py $F $tag 40 > /dev/null 2>&1
done
echo WIN_DONE "$@"
