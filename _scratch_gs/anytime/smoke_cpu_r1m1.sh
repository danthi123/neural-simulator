#!/bin/bash
# CPU smoke of r1_math1.py through the harness (tiny model, 20k tokens + 10k shift, forks on). Via tools/cpusim.sh.
cd /home/dant123/Projects/sim/_scratch/wt-mixday
export PYTHONPATH=/home/dant123/Projects/sim/_scratch/wt-mixday
PY=/home/dant123/Projects/sim/.venv/bin/python
[ -f _scratch_gy/data.npz.json ] || cp _scratch_gs/late/data.npz.json _scratch_gy/data.npz.json
A=/home/dant123/Projects/sim/_scratch/wt-mixday/_scratch_gs/anytime
mkdir -p $A/smoke
$PY -u -m brain.experiments.growth_yardstick net --arm plugin --plugin $A/r1_math1.py --plugin-kw '{"size": "tiny", "lr": 0.003}' --data _scratch_gy/data.npz --seed 42 --fork 1 --max-tokens 20000 --shift-tokens 10000 --device cpu --out $A/smoke/cpu_r1m1.json > $A/smoke/cpu_r1m1.log 2>&1
echo "r1m1 rc=$?"; tail -5 $A/smoke/cpu_r1m1.log
