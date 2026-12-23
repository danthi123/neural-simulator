#!/bin/bash
# growth search: ONE candidate at the search setting (16M WikiText stream + 2M TinyStories shift, seed 42, forks on).
# Fill by plain string replacement (not str.format: {kw} is JSON): {plugin} abs path of the plugin .py,
# {kw} JSON dict for --plugin-kw, {out} abs path of the result json, {marker} abs path of the done marker.
# Queue: bash /home/dant123/Projects/sim/tools/gpu_queue.sh add "cd /home/dant123/Projects/sim/_scratch/wt-mixday && bash tools/memcap.sh 10 -- bash <this script>"
cd /home/dant123/Projects/sim/_scratch/wt-mixday
/home/dant123/Projects/sim/.venv/bin/python -u -m brain.experiments.growth_yardstick net --arm plugin --plugin {plugin} --plugin-kw '{kw}' --data _scratch_gy/data.npz --seed 42 --fork 1 --max-tokens 16000000 --shift-tokens 2000000 --out {out} > {out}.log 2>&1
echo "rc=$?" > {marker}
