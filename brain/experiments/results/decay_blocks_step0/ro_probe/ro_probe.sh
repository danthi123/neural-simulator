#!/usr/bin/env bash
# EXPLORATORY ro-probe (12-10): day-5 branch off the retirement-only home, arms R X FR, reads at s=80 and s=240.
cd /home/dant123/Projects/sim/_scratch/wt-decay || exit 1
PY=/home/dant123/Projects/sim/.venv/bin/python; D=_scratch/ro_probe; X="--dir $D --model 1.5b --device cuda"
run() { local log=$1; shift; bash /home/dant123/Projects/sim/tools/memcap.sh 16 -- $PY -u _scratch/ro_probe.py "$@" $X > $D/logs/$log.txt 2>&1; echo "$log rc $?" >> $D/done.txt; }
: > $D/done.txt
run branch5 branch5 --seed 11
for a in R X FR; do
  run night_$a night --seed 11 --line $a --n 5 --snap 80
  run probe80_$a probe --seed 11 --line $a --n 5 --snap 80
  run probe_$a probe --seed 11 --line $a --n 5
done
echo "ALL done" >> $D/done.txt
