#!/bin/bash
# late-growth workflow 12-23: ema_g1c3, FULL stream (no --max-tokens), seed 42, forks on. One GPU queue job.
# Queue: bash /home/dant123/Projects/sim/tools/gpu_queue.sh add "cd /home/dant123/Projects/sim/_scratch/wt-mixday && bash tools/memcap.sh 10 -- bash /home/dant123/Projects/sim/_scratch/wt-mixday/_scratch_gs/late/run_ema_g1c3_full_s42.sh"
cd /home/dant123/Projects/sim/_scratch/wt-mixday
CMD=(/home/dant123/Projects/sim/.venv/bin/python -u -m brain.experiments.growth_yardstick net --arm plugin --plugin /home/dant123/Projects/sim/_scratch/wt-mixday/_scratch_gs/late/ema.py --plugin-kw '{"inner": "/home/dant123/Projects/sim/_scratch/wt-mixday/_scratch_gs/g1/c3.py", "inner_kw": {"n": 1024, "lr": 0.001, "wd": 0.05, "D2": 0.8, "D3": 0.8, "glr": 0.003}, "half_life_tokens": 2000000}' --data _scratch_gy/data.npz --seed 42 --fork 1 --out /home/dant123/Projects/sim/_scratch/wt-mixday/_scratch_gs/late/ema_g1c3_full_s42.json)
printf '%q ' "${CMD[@]}" > /home/dant123/Projects/sim/_scratch/wt-mixday/_scratch_gs/late/ema_g1c3_full_s42.json.log; echo >> /home/dant123/Projects/sim/_scratch/wt-mixday/_scratch_gs/late/ema_g1c3_full_s42.json.log
cat /home/dant123/Projects/sim/_scratch/wt-mixday/_scratch_gs/late/ema_g1c3_full_s42.json.log
"${CMD[@]}" >> /home/dant123/Projects/sim/_scratch/wt-mixday/_scratch_gs/late/ema_g1c3_full_s42.json.log 2>&1
echo "rc=$?" > /home/dant123/Projects/sim/_scratch/wt-mixday/_scratch_gs/late/ema_g1c3_full_s42.done
