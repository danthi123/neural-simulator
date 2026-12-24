#!/bin/bash
# BH round 3: co-trained fix arms from token 0 to 16M (reads step0.env written by r3_fix_s0_retro.sh). never edit after queueing.
export BH_R_INFANT=0.18 BH_INF_END=1953 BH_RAMP_END=2686 BH_CLEAN_INF=1 BH_INF_PANS=0.85 BH_INF_GAP0=1 BH_NEAR=1
PY=/home/dant123/Projects/sim/.venv/bin/python
cd /home/dant123/Projects/sim/_scratch/wt-mixday
R=_scratch_bh/results_r3; L=_scratch_bh/logs; S=_scratch_bh/states; D=$L/r3_fix.done
W="--ans-w 8 --ans-w-until 1953 --ans-w-ramp 2686 --ans-w-gapmax 1"
C="--capacity 0 --drift 0 --sleep-life 0"
source $R/step0.env
run() { local n=$1; shift; $PY -u _scratch_bh/bh_run.py train --seed 42 --out $R/$n.json $W $C --save-end 1 --save-path-end $S/r3_${n}.pt "$@" > $L/r3_$n.log 2>&1; echo "$n rc=$? $(date +%T)" >> $D; }
[ "$F1_RUN" = 1 ] && run CF1_s42_16M --arm A1-conj --kw "$KW_CONJ"
[ "$F12_RUN" = 1 ] && run CF12_s42_16M --arm A1-conj-reinst --kw "$KW_CONJ_REINST"
echo "r3_fix_cotrain ALL DONE $(date +%T)" >> $D
