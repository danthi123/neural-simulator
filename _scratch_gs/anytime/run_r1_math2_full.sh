#!/bin/bash
# r1_math2 full-stream confirmation (81.8M, seed 42, forks on, no shift).
cd /home/dant123/Projects/sim/_scratch/wt-mixday
A=/home/dant123/Projects/sim/_scratch/wt-mixday/_scratch_gs/anytime
PY=/home/dant123/Projects/sim/.venv/bin/python
P=$A/r1_math2.py
mkdir -p $A/smoke $A/res
$PY -u -m brain.experiments.growth_yardstick net --arm plugin --plugin $P --seed 42 --fork 1 --data _scratch_gy/data.npz --plugin-kw '{"size":"small","lr":0.001}' --max-tokens 100000 --shift-tokens 50000 --out $A/smoke/gpu_r1_math2_full.json > $A/smoke/gpu_r1_math2_full.json.log 2>&1
rc=$?
if [ $rc -ne 0 ]; then echo "rc=gpu_smoke_fail_$rc" > $A/res/r1_math2_full.done; exit 1; fi
$PY -u -m brain.experiments.growth_yardstick net --arm plugin --plugin $P --seed 42 --fork 1 --data _scratch_gy/data.npz --plugin-kw '{"size":"small","lr":0.001}' --out $A/res/r1_math2_full.json > $A/res/r1_math2_full.json.log 2>&1
echo "rc=$?" > $A/res/r1_math2_full.done
