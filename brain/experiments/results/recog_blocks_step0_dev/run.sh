#!/bin/bash
# RGR dev read (exploratory, seeds 7/8, arms R NR FR) on the SSR run's trunk. Stops at the first failure.
set -e
cd /home/dant123/Projects/sim/_scratch/wt-mixday
PY=/home/dant123/Projects/sim/.venv/bin/python
D=_scratch/recog0dev
SRC=_scratch/silentblocks0
M="brain.experiments.recog_blocks_step0 --mode dev"
L=$D/run.log
step() {  # model step: wait for RAM, run under memcap 16G
  until bash /home/dant123/Projects/sim/tools/mem_ok.sh 16 >/dev/null; do sleep 60; done
  echo "$(date -Is) $*" >> $L
  bash /home/dant123/Projects/sim/tools/memcap.sh 16 -- $PY -u -m $M "$@" --dir $D >> $L 2>&1
}
[ -f $D/plan_7.json ] || $PY -m $M dev-init --dir $D --src $SRC >> $L 2>&1
for s in 7 8; do
  [ -f $D/branch5_all_${s}_5.json ] || step branch5 --seed $s
  for a in R NR FR; do
    [ -f $D/night_${a}_${s}_5.json ] || step night --seed $s --line $a --n 5 --snap 80
    [ -f $D/probe_${a}_${s}_5.json ] || step probe --seed $s --line $a --n 5
    [ -f $D/probe_${a}_${s}_5s80.json ] || step probe --seed $s --line $a --n 5 --snap 80
  done
done
$PY -m $M read --dir $D --src $SRC >> $L 2>&1
echo "$(date -Is) dev rc=0" >> $L
