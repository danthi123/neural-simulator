#!/bin/bash
cd /home/dant123/Projects/sim/_scratch/wt-mixday
export PYTHONPATH=/home/dant123/Projects/sim/_scratch/wt-mixday
PY=/home/dant123/Projects/sim/.venv/bin/python
[ -f _scratch_gy/data.npz.json ] || cp _scratch_gs/late/data.npz.json _scratch_gy/data.npz.json
A=/home/dant123/Projects/sim/_scratch/wt-mixday/_scratch_gs/anytime
mkdir -p $A/smoke
$PY -u -m brain.experiments.growth_yardstick net --arm plugin --plugin $A/r1_bio1.py --plugin-kw '{"size": "tiny", "lr": 0.003, "tac": {"kappa": 4.0}}' --data _scratch_gy/data.npz --seed 42 --fork 1 --max-tokens 20000 --shift-tokens 10000 --device cpu --out $A/smoke/cpu_r1_bio1.json > $A/smoke/cpu_r1_bio1.log 2>&1
echo "r1_bio1 rc=$?"; tail -5 $A/smoke/cpu_r1_bio1.log
