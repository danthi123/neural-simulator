#!/bin/bash
# late-growth workflow 12-23: ema_eprop_n1024, FULL stream (no --max-tokens), seed 42, forks on. One GPU queue job.
# Queue: bash /home/dant123/Projects/sim/tools/gpu_queue.sh add "cd /home/dant123/Projects/sim/_scratch/wt-mixday && bash tools/memcap.sh 10 -- bash /home/dant123/Projects/sim/_scratch/wt-mixday/_scratch_gs/late/run_ema_eprop_n1024_full_s42.sh"
cd /home/dant123/Projects/sim/_scratch/wt-mixday
CMD=(/home/dant123/Projects/sim/.venv/bin/python -u -m brain.experiments.growth_yardstick net --arm plugin --plugin /home/dant123/Projects/sim/_scratch/wt-mixday/_scratch_gs/late/ema.py --plugin-kw '{"inner": "/home/dant123/Projects/sim/_scratch/wt-mixday/_scratch_gs/plugins/eprop_ref.py", "inner_kw": {"n": 1024, "lr": 0.001, "wd": 0.05}, "half_life_tokens": 2000000}' --data _scratch_gy/data.npz --seed 42 --fork 1 --out /home/dant123/Projects/sim/_scratch/wt-mixday/_scratch_gs/late/ema_eprop_n1024_full_s42.json)
printf '%q ' "${CMD[@]}" > /home/dant123/Projects/sim/_scratch/wt-mixday/_scratch_gs/late/ema_eprop_n1024_full_s42.json.log; echo >> /home/dant123/Projects/sim/_scratch/wt-mixday/_scratch_gs/late/ema_eprop_n1024_full_s42.json.log
cat /home/dant123/Projects/sim/_scratch/wt-mixday/_scratch_gs/late/ema_eprop_n1024_full_s42.json.log
"${CMD[@]}" >> /home/dant123/Projects/sim/_scratch/wt-mixday/_scratch_gs/late/ema_eprop_n1024_full_s42.json.log 2>&1
echo "rc=$?" > /home/dant123/Projects/sim/_scratch/wt-mixday/_scratch_gs/late/ema_eprop_n1024_full_s42.done
