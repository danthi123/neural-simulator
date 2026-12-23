#!/bin/bash
# anytime-cooldown design round: ema (screen: 16M WikiText + 2M TinyStories shift), seed 42, forks on.
# Stage 0 = GPU smoke (100k tokens) so a CUDA-only crash costs ~1 min, not a slot.
# Queue: bash /home/dant123/Projects/sim/tools/gpu_queue.sh add "cd /home/dant123/Projects/sim/_scratch/wt-mixday && bash tools/memcap.sh 10 -- bash /home/dant123/Projects/sim/_scratch/wt-mixday/_scratch_gs/anytime/run_ema.sh"
cd /home/dant123/Projects/sim/_scratch/wt-mixday
A=/home/dant123/Projects/sim/_scratch/wt-mixday/_scratch_gs/anytime
PY=/home/dant123/Projects/sim/.venv/bin/python
mkdir -p $A/smoke $A/res
$PY -u -m brain.experiments.growth_yardstick net --arm plugin --plugin /home/dant123/Projects/sim/_scratch/wt-mixday/_scratch_gs/late/ema.py --seed 42 --fork 1 --data _scratch_gy/data.npz --plugin-kw '{"inner": "/home/dant123/Projects/sim/_scratch/wt-mixday/_scratch_gs/plugins/tfm.py", "inner_kw": {"size": "small", "lr": 0.001}, "half_life_tokens": 2000000}' --max-tokens 100000 --shift-tokens 50000 --out $A/smoke/gpu_ema.json > $A/smoke/gpu_ema.json.log 2>&1
rc=$?
if [ $rc -ne 0 ]; then echo "rc=gpu_smoke_fail_$rc" > $A/res/ema.done; exit 1; fi
$PY -u -m brain.experiments.growth_yardstick net --arm plugin --plugin /home/dant123/Projects/sim/_scratch/wt-mixday/_scratch_gs/late/ema.py --seed 42 --fork 1 --data _scratch_gy/data.npz --plugin-kw '{"inner": "/home/dant123/Projects/sim/_scratch/wt-mixday/_scratch_gs/plugins/tfm.py", "inner_kw": {"size": "small", "lr": 0.001}, "half_life_tokens": 2000000}' --max-tokens 16000000 --shift-tokens 2000000 --out $A/res/ema.json > $A/res/ema.json.log 2>&1
echo "rc=$?" > $A/res/ema.done
