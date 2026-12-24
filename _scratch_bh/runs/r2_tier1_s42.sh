#!/bin/bash
# BH round 2, curriculum C1 (REMEDY.md). Self-gating: A0, A6, B0 gate, then (only if B0 a,b,e hold) the store arms, then s102 B0 read.
# never edit after queueing.
export BH_R_INFANT=0.18 BH_INF_END=1953 BH_RAMP_END=2686 BH_CLEAN_INF=1 BH_INF_PANS=0.85 BH_INF_GAP0=1 BH_NEAR=1
PY=/home/dant123/Projects/sim/.venv/bin/python
cd /home/dant123/Projects/sim/_scratch/wt-mixday
mkdir -p _scratch_bh/results_r2 _scratch_bh/logs _scratch_bh/states
W="--ans-w 8 --ans-w-until 1953 --ans-w-ramp 2686 --ans-w-gapmax 1"
R=_scratch_bh/results_r2; L=_scratch_bh/logs; S=_scratch_bh/states
run() { # name, args...
  local n=$1; shift
  $PY -u _scratch_bh/bh_run.py "$@" > $L/r2_$n.log 2>&1
  local rc=$?; echo "r2_$n rc=$rc $(date +%T)" >> $L/r2_tier1.done; return $rc
}
run A0_s42 train --arm A0 --seed 42 --out $R/A0_s42.json $W --save-at 1 --save-at-window 3515 --save-path $S/r2_A0_s42_w3515.pt --save-end 1 --save-path-end $S/r2_A0_s42_end.pt || exit 1
run A6_s42 battery --arm A6 --seed 42 --state $S/r2_A0_s42_end.pt --out $R/A6_s42.json || exit 1
$PY _scratch_bh/r2_gate.py 42 > $L/r2_gate_s42.log 2>&1; G=$?
echo "r2_gate_s42 rc=$G $(date +%T)" >> $L/r2_tier1.done
[ $G -eq 0 ] || exit 0
run A1_s42 train --arm A1 --seed 42 --out $R/A1_s42.json $W --save-end 1 --save-path-end $S/r2_A1_s42_end.pt
run A4_s42 train --arm A4 --seed 42 --out $R/A4_s42.json $W --drift 1
run A2_s42 train --arm A2 --seed 42 --out $R/A2_s42.json $W --start-window 3515 --init $S/r2_A0_s42_w3515.pt --battery-at 16 --capacity 0 --drift 0
run A3_s42 train --arm A3 --seed 42 --out $R/A3_s42.json $W --start-window 3515 --init $S/r2_A0_s42_w3515.pt --battery-at 16 --capacity 0 --drift 0
run A1shuf_s42 battery --arm A1-shuf --seed 42 --state $S/r2_A1_s42_end.pt --out $R/A1-shuf_s42.json
run A0_s102 train --arm A0 --seed 102 --out $R/A0_s102.json $W --save-end 1 --save-path-end $S/r2_A0_s102_end.pt && \
run A6_s102 battery --arm A6 --seed 102 --state $S/r2_A0_s102_end.pt --out $R/A6_s102.json
$PY _scratch_bh/r2_gate.py 102 > $L/r2_gate_s102.log 2>&1
echo "r2_gate_s102 rc=$? $(date +%T)" >> $L/r2_tier1.done
echo "ALL DONE $(date +%T)" >> $L/r2_tier1.done
