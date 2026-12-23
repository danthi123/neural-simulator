#!/bin/bash
cd /home/dant123/Projects/sim/_scratch/wt-mixday
export PYTHONPATH=/home/dant123/Projects/sim/_scratch/wt-mixday
A=/home/dant123/Projects/sim/_scratch/wt-mixday/_scratch_gs/anytime
/home/dant123/Projects/sim/.venv/bin/python -u -m brain.experiments.growth_yardstick net --arm plugin --plugin $A/r1_bio2.py --plugin-kw '{"size": "tiny", "lr": 0.003, "hna": {}}' --data _scratch_gy/data.npz --seed 42 --fork 1 --max-tokens 20000 --shift-tokens 10000 --device cpu --out $A/smoke/cpu_r1_bio2.json > $A/smoke/cpu_r1_bio2.log 2>&1
echo "r1_bio2 rc=$?"; tail -4 $A/smoke/cpu_r1_bio2.log | cut -c1-600
