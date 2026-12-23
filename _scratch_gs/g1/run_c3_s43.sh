#!/bin/bash
# growth search: ONE candidate at the search setting (16M WikiText stream + 2M TinyStories shift, seed 42, forks on).
# Fill by plain string replacement (not str.format: {"n": 1024, "lr": 0.001, "wd": 0.05, "D2": 0.8, "D3": 0.8, "glr": 0.003} is JSON): /home/dant123/Projects/sim/_scratch/wt-mixday/_scratch_gs/g1/c3.py abs path of the plugin .py,
# {"n": 1024, "lr": 0.001, "wd": 0.05, "D2": 0.8, "D3": 0.8, "glr": 0.003} JSON dict for --plugin-kw, /home/dant123/Projects/sim/_scratch/wt-mixday/_scratch_gs/g1/g1c3_s43.json abs path of the result json, /home/dant123/Projects/sim/_scratch/wt-mixday/_scratch_gs/g1/g1c3_s43.done abs path of the done marker.
# Queue: bash /home/dant123/Projects/sim/tools/gpu_queue.sh add "cd /home/dant123/Projects/sim/_scratch/wt-mixday && bash tools/memcap.sh 10 -- bash <this script>"
cd /home/dant123/Projects/sim/_scratch/wt-mixday
/home/dant123/Projects/sim/.venv/bin/python -u -m brain.experiments.growth_yardstick net --arm plugin --plugin /home/dant123/Projects/sim/_scratch/wt-mixday/_scratch_gs/g1/c3.py --plugin-kw '{"n": 1024, "lr": 0.001, "wd": 0.05, "D2": 0.8, "D3": 0.8, "glr": 0.003}' --data _scratch_gy/data.npz --seed 43 --fork 1 --max-tokens 16000000 --shift-tokens 2000000 --out /home/dant123/Projects/sim/_scratch/wt-mixday/_scratch_gs/g1/g1c3_s43.json > /home/dant123/Projects/sim/_scratch/wt-mixday/_scratch_gs/g1/g1c3_s43.json.log 2>&1
echo "rc=$?" > /home/dant123/Projects/sim/_scratch/wt-mixday/_scratch_gs/g1/g1c3_s43.done
