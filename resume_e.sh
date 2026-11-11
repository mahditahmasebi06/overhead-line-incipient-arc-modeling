#!/bin/bash
# resume partially finished P-B tags: estimate only the records missing from the tag file
cd "$(dirname "$0")"; BH=$(cat results/files_behind.txt)
miss(){ python3 -c "
import json,sys
have={json.loads(l)['file'] for l in open('results/fits_e_$1.jsonl')} if __import__('os').path.exists('results/fits_e_$1.jsonl') else set()
print(','.join(f for f in '$BH'.split(',') if int(f) not in have))"; }
go(){ tag=$1; opt=$2; set=$3; m=$(miss $tag); [ -z "$m" ] && { touch results/done_e_$tag; return; }
  NEARC_SET=$set python3 -W ignore src/fit.py $m e_$tag 80 "$opt" >> logs/e_$tag.log 2>&1 && touch results/done_e_$tag; }
case $1 in
 A) go b_abl_nolocalcap '{"local_cap": false}' ""; go b_win_pre3 '{}' pre=3;;
 B) go b_win_pre1 '{}' pre=1; go b_abl_novsensor '{"vsensor": false}' "";;
esac
