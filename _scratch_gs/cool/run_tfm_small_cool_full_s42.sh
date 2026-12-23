#!/bin/bash
# fairness run 4 (LR schedule matched to the read point; Hoffmann 2022 / Kaddour 2023): tfm_small full stream (cap 19972 windows = 81805312 tokens), schedule ends there (vs _scratch_gs/fill/tfm_small_full_s42.json)
# Linear cooldown of EVERY lr of the arm to 0 over the last 20% of cool_end stream tokens (_scratch_gs/cooldown.py;
# default-OFF kw, byte-identical when off: _scratch_gs/cool/test_cooldown.py). Seed 42, forks on (as the baselines).
# No TinyStories shift: after cool_end the lr is 0, so shift/uptake-at-the-last-checkpoint columns are not comparable;
# read held-out NLL (checkpoints before 0.8*cool_end are the uncooled trajectory).
# Stage 0 = GPU smoke (100k tokens, cool_end 100k, forks on) so a CUDA-only crash costs ~1 min.
# Queue (NOT queued yet): bash /home/dant123/Projects/sim/tools/gpu_queue.sh add "cd /home/dant123/Projects/sim/_scratch/wt-mixday && bash tools/memcap.sh 10 -- bash /home/dant123/Projects/sim/_scratch/wt-mixday/_scratch_gs/cool/run_tfm_small_cool_full_s42.sh"
cd /home/dant123/Projects/sim/_scratch/wt-mixday
PY=/home/dant123/Projects/sim/.venv/bin/python
OUT=/home/dant123/Projects/sim/_scratch/wt-mixday/_scratch_gs/cool/tfm_small_cool_full_s42.json
$PY -u -m brain.experiments.growth_yardstick net --arm plugin --plugin /home/dant123/Projects/sim/_scratch/wt-mixday/_scratch_gs/plugins/tfm.py --plugin-kw '{"size": "small", "lr": 0.001, "cool_end": 100000, "cool_frac": 0.2}' --data _scratch_gy/data.npz --seed 42 --fork 1 --max-tokens 100000 --out /home/dant123/Projects/sim/_scratch/wt-mixday/_scratch_gs/cool/smoke/gpu_tfm_small_cool_full_s42.json > /home/dant123/Projects/sim/_scratch/wt-mixday/_scratch_gs/cool/smoke/gpu_tfm_small_cool_full_s42.json.log 2>&1
rc=$?
if [ $rc -ne 0 ]; then echo "rc=gpu_smoke_fail_$rc" > /home/dant123/Projects/sim/_scratch/wt-mixday/_scratch_gs/cool/tfm_small_cool_full_s42.done; exit 1; fi
$PY -u -m brain.experiments.growth_yardstick net --arm plugin --plugin /home/dant123/Projects/sim/_scratch/wt-mixday/_scratch_gs/plugins/tfm.py --plugin-kw '{"size": "small", "lr": 0.001, "cool_end": 81805312, "cool_frac": 0.2}' --data _scratch_gy/data.npz --seed 42 --fork 1 --out $OUT > $OUT.log 2>&1
echo "rc=$?" > /home/dant123/Projects/sim/_scratch/wt-mixday/_scratch_gs/cool/tfm_small_cool_full_s42.done
