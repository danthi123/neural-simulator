#!/bin/bash
# anytime-cooldown design round: r1_bio1 (screen: 16M WikiText + 2M TinyStories shift), seed 42, forks on.
# Stage 0 = GPU smoke (100k tokens) so a CUDA-only crash costs ~1 min, not a slot.
# Queue: bash /home/dant123/Projects/sim/tools/gpu_queue.sh add "cd /home/dant123/Projects/sim/_scratch/wt-mixday && bash tools/memcap.sh 10 -- bash /home/dant123/Projects/sim/_scratch/wt-mixday/_scratch_gs/anytime/run_r1_bio1.sh"
cd /home/dant123/Projects/sim/_scratch/wt-mixday
A=/home/dant123/Projects/sim/_scratch/wt-mixday/_scratch_gs/anytime
PY=/home/dant123/Projects/sim/.venv/bin/python
mkdir -p $A/smoke $A/res
$PY -u -m brain.experiments.growth_yardstick net --arm plugin --plugin /home/dant123/Projects/sim/_scratch/wt-mixday/_scratch_gs/anytime/r1_bio1.py --seed 42 --fork 1 --data _scratch_gy/data.npz --plugin-kw '{"size":"small","lr":0.001,"tac":{"H_m_windows":8,"H_u_tokens":1000000,"H_s_tokens":1000000,"ramp":0.25,"kappa":4.0,"c_cap":0.25,"floor_rel":1e-6,"probe_on":"read"}}' --max-tokens 100000 --shift-tokens 50000 --out $A/smoke/gpu_r1_bio1.json > $A/smoke/gpu_r1_bio1.json.log 2>&1
rc=$?
if [ $rc -ne 0 ]; then echo "rc=gpu_smoke_fail_$rc" > $A/res/r1_bio1.done; exit 1; fi
$PY -u -m brain.experiments.growth_yardstick net --arm plugin --plugin /home/dant123/Projects/sim/_scratch/wt-mixday/_scratch_gs/anytime/r1_bio1.py --seed 42 --fork 1 --data _scratch_gy/data.npz --plugin-kw '{"size":"small","lr":0.001,"tac":{"H_m_windows":8,"H_u_tokens":1000000,"H_s_tokens":1000000,"ramp":0.25,"kappa":4.0,"c_cap":0.25,"floor_rel":1e-6,"probe_on":"read"}}' --max-tokens 16000000 --shift-tokens 2000000 --out $A/res/r1_bio1.json > $A/res/r1_bio1.json.log 2>&1
echo "rc=$?" > $A/res/r1_bio1.done
