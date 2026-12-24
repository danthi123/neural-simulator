#!/bin/bash
# BH round 3: addressing diagnostic. Saves A0 8M and A1 4M/8M states (C1, s42), then measures addressing on A0-8M, A1 4M/8M/16M.
export BH_R_INFANT=0.18 BH_INF_END=1953 BH_RAMP_END=2686 BH_CLEAN_INF=1 BH_INF_PANS=0.85 BH_INF_GAP0=1 BH_NEAR=1
PY=/home/dant123/Projects/sim/.venv/bin/python
cd /home/dant123/Projects/sim/_scratch/wt-mixday
R=_scratch_bh/results_r3; L=_scratch_bh/logs; S=_scratch_bh/states
mkdir -p $R
W="--ans-w 8 --ans-w-until 1953 --ans-w-ramp 2686 --ans-w-gapmax 1"
C="--capacity 0 --drift 0 --sleep-life 0 --max-tokens 8000000"
$PY -u _scratch_bh/bh_run.py train --arm A0 --seed 42 --out $R/A0_s42_8M.json $W $C --save-end 1 --save-path-end $S/r3_A0_s42_8M.pt > $L/r3_A0.log 2>&1
$PY -u _scratch_bh/bh_run.py train --arm A1 --seed 42 --out $R/A1_s42_8M.json $W $C --save-at 1 --save-at-window 977 --save-path $S/r3_A1_s42_4M.pt --save-end 1 --save-path-end $S/r3_A1_s42_8M.pt > $L/r3_A1.log 2>&1
$PY -u _scratch_bh/addressing.py --kind A0 --state $S/r3_A0_s42_8M.pt --tag A0_8M --out $R/addr_A0_8M.json > $L/r3_addr_A0.log 2>&1
for t in 4M 8M; do $PY -u _scratch_bh/addressing.py --kind A1 --state $S/r3_A1_s42_$t.pt --tag A1_$t --out $R/addr_A1_$t.json > $L/r3_addr_A1_$t.log 2>&1; done
$PY -u _scratch_bh/addressing.py --kind A1 --state $S/r2_A1_s42_end.pt --tag A1_16M --out $R/addr_A1_16M.json > $L/r3_addr_A1_16M.log 2>&1
echo "r3 ALL DONE $(date +%T)" >> $L/r3.done
