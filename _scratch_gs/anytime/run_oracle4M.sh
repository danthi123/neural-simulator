#!/bin/bash
# anytime-cooldown design round: oracle4M (oracle, cool_end=4000000), seed 42, forks on.
# Stage 0 = GPU smoke (100k tokens) so a CUDA-only crash costs ~1 min, not a slot.
# Queue: bash /home/dant123/Projects/sim/tools/gpu_queue.sh add "cd /home/dant123/Projects/sim/_scratch/wt-mixday && bash tools/memcap.sh 10 -- bash /home/dant123/Projects/sim/_scratch/wt-mixday/_scratch_gs/anytime/run_oracle4M.sh"
cd /home/dant123/Projects/sim/_scratch/wt-mixday
A=/home/dant123/Projects/sim/_scratch/wt-mixday/_scratch_gs/anytime
PY=/home/dant123/Projects/sim/.venv/bin/python
mkdir -p $A/smoke $A/res
$PY -u -m brain.experiments.growth_yardstick net --arm plugin --plugin /home/dant123/Projects/sim/_scratch/wt-mixday/_scratch_gs/plugins/tfm.py --seed 42 --fork 1 --data _scratch_gy/data.npz --plugin-kw '{"size": "small", "lr": 0.001, "cool_end": 100000, "cool_frac": 0.2}' --max-tokens 100000 --out $A/smoke/gpu_oracle4M.json > $A/smoke/gpu_oracle4M.json.log 2>&1
rc=$?
if [ $rc -ne 0 ]; then echo "rc=gpu_smoke_fail_$rc" > $A/res/oracle4M.done; exit 1; fi
$PY -u -m brain.experiments.growth_yardstick net --arm plugin --plugin /home/dant123/Projects/sim/_scratch/wt-mixday/_scratch_gs/plugins/tfm.py --seed 42 --fork 1 --data _scratch_gy/data.npz --plugin-kw '{"size": "small", "lr": 0.001, "cool_end": 4000000, "cool_frac": 0.2}' --max-tokens 4000000 --out $A/res/oracle4M.json > $A/res/oracle4M.json.log 2>&1
echo "rc=$?" > $A/res/oracle4M.done
