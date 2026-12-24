#!/bin/bash
# BH round 3: Step 0 (no training) then the retrofit arms from the A0 8M state. never edit after queueing.
export BH_R_INFANT=0.18 BH_INF_END=1953 BH_RAMP_END=2686 BH_CLEAN_INF=1 BH_INF_PANS=0.85 BH_INF_GAP0=1 BH_NEAR=1
PY=/home/dant123/Projects/sim/.venv/bin/python
cd /home/dant123/Projects/sim/_scratch/wt-mixday
R=_scratch_bh/results_r3; L=_scratch_bh/logs; S=_scratch_bh/states; D=$L/r3_fix.done
W="--ans-w 8 --ans-w-until 1953 --ans-w-ramp 2686 --ans-w-gapmax 1"
C="--capacity 0 --drift 0 --sleep-life 0 --max-tokens 12000000 --start-window 1953"
A0S=$S/r3_A0_s42_8M.pt
$PY -u _scratch_bh/r3_step0.py --state $A0S --kind A0 --tag A0_8M --out $R/step0_A0.json > $L/r3_s0_A0.log 2>&1; echo "s0_A0 rc=$? $(date +%T)" >> $D
$PY _scratch_bh/r3_gate.py > $L/r3_gate.log 2>&1; echo "gate rc=$? $(date +%T)" >> $D
source $R/step0.env
$PY -u _scratch_bh/r3_step0.py --state $S/r3_A1_s42_4M.pt --kind A1 --tag A1_4M_census --variants prev --census 1 --dev-life 0 --out $R/step0_A1_4M.json > $L/r3_s0_A1_4M.log 2>&1; echo "s0_A1_4M rc=$? $(date +%T)" >> $D
$PY -u _scratch_bh/r3_step0.py --state $S/r3_A1_s42_8M.pt --kind A1 --tag A1_8M --variants prev,conj_l1_hab_homeo,conj_l1_hab --dev-life 0 --out $R/step0_A1_8M.json > $L/r3_s0_A1_8M.log 2>&1; echo "s0_A1_8M rc=$? $(date +%T)" >> $D
run() { local n=$1; shift; $PY -u _scratch_bh/bh_run.py train --seed 42 --out $R/$n.json $W $C --save-end 1 --save-path-end $S/r3_${n}.pt "$@" > $L/r3_$n.log 2>&1; echo "$n rc=$? $(date +%T)" >> $D; }
# the controls only matter as comparators for a fix arm: skipped when Step 0 killed both fixes
if [ "$F1_RUN" = 1 ]; then
run RA0_s42_12M --arm A0 --resume $A0S
run RA3_s42_12M --arm A3 --init $A0S
run RA4_s42_12M --arm A4 --init $A0S
fi
[ "$F1_RUN" = 1 ] && run RF1_s42_12M --arm R3-conj --init $A0S --kw "$KW_CONJ"
[ "$F12_RUN" = 1 ] && run RF12_s42_12M --arm R3-conj-reinst --init $A0S --kw "$KW_CONJ_REINST"
echo "r3_fix_s0_retro ALL DONE $(date +%T)" >> $D
