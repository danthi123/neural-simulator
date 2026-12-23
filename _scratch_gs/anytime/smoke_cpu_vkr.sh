#!/bin/bash
cd /home/dant123/Projects/sim/_scratch/wt-mixday
export PYTHONPATH=/home/dant123/Projects/sim/_scratch/wt-mixday CPUSIM_REMOTE=0
PY=/home/dant123/Projects/sim/.venv/bin/python
[ -f _scratch_gy/data.npz.json ] || cp _scratch_gs/late/data.npz.json _scratch_gy/data.npz.json
A=/home/dant123/Projects/sim/_scratch/wt-mixday/_scratch_gs/anytime
mkdir -p $A/smoke
$PY -u -m brain.experiments.growth_yardstick net --arm plugin --plugin $A/r1_dyn1.py --plugin-kw '{"size": "tiny", "lr": 0.003, "vkr": true, "vkr_K": 4}' --data _scratch_gy/data.npz --seed 42 --fork 1 --max-tokens 40000 --shift-tokens 10000 --device cpu --out $A/smoke/cpu_vkr.json > $A/smoke/cpu_vkr.log 2>&1
echo "vkr rc=$?"; tail -5 $A/smoke/cpu_vkr.log
