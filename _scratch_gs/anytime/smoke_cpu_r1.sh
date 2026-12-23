#!/bin/bash
cd /home/dant123/Projects/sim/_scratch/wt-mixday
export PYTHONPATH=/home/dant123/Projects/sim/_scratch/wt-mixday
PY=/home/dant123/Projects/sim/.venv/bin/python
A=/home/dant123/Projects/sim/_scratch/wt-mixday/_scratch_gs/anytime
$PY -u -m brain.experiments.growth_yardstick net --arm plugin --plugin $A/r1_dyn2.py --plugin-kw '{"size": "tiny", "lr": 0.003, "rfg": true}' --data _scratch_gy/data.npz --seed 42 --fork 1 --max-tokens 20000 --shift-tokens 10000 --device cpu --out $A/smoke/cpu_r1.json > $A/smoke/cpu_r1.log 2>&1
echo "rc=$?"; tail -5 $A/smoke/cpu_r1.log
