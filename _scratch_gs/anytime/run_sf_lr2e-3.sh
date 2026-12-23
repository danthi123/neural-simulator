#!/bin/bash
# anytime-cooldown design round: sf_lr2e-3 (screen: 16M WikiText + 2M TinyStories shift), seed 42, forks on.
# Stage 0 = GPU smoke (100k tokens) so a CUDA-only crash costs ~1 min, not a slot.
# Queue: bash /home/dant123/Projects/sim/tools/gpu_queue.sh add "cd /home/dant123/Projects/sim/_scratch/wt-mixday && bash tools/memcap.sh 10 -- bash /home/dant123/Projects/sim/_scratch/wt-mixday/_scratch_gs/anytime/run_sf_lr2e-3.sh"
cd /home/dant123/Projects/sim/_scratch/wt-mixday
A=/home/dant123/Projects/sim/_scratch/wt-mixday/_scratch_gs/anytime
PY=/home/dant123/Projects/sim/.venv/bin/python
mkdir -p $A/smoke $A/res
$PY -u -m brain.experiments.growth_yardstick net --arm plugin --plugin /home/dant123/Projects/sim/_scratch/wt-mixday/_scratch_gs/anytime/sf.py --seed 42 --fork 1 --data _scratch_gy/data.npz --plugin-kw '{"size": "small", "lr": 0.002}' --max-tokens 100000 --shift-tokens 50000 --out $A/smoke/gpu_sf_lr2e-3.json > $A/smoke/gpu_sf_lr2e-3.json.log 2>&1
rc=$?
if [ $rc -ne 0 ]; then echo "rc=gpu_smoke_fail_$rc" > $A/res/sf_lr2e-3.done; exit 1; fi
$PY -u -m brain.experiments.growth_yardstick net --arm plugin --plugin /home/dant123/Projects/sim/_scratch/wt-mixday/_scratch_gs/anytime/sf.py --seed 42 --fork 1 --data _scratch_gy/data.npz --plugin-kw '{"size": "small", "lr": 0.002}' --max-tokens 16000000 --shift-tokens 2000000 --out $A/res/sf_lr2e-3.json > $A/res/sf_lr2e-3.json.log 2>&1
echo "rc=$?" > $A/res/sf_lr2e-3.done
