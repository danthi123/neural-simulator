#!/bin/bash
# growth search BASELINE kn3 at the search setting (16M + 2M TinyStories shift, seed 42, forks on)
cd /home/dant123/Projects/sim/_scratch/wt-mixday
/home/dant123/Projects/sim/.venv/bin/python -u -m brain.experiments.growth_yardstick kn --data _scratch_gy/data.npz --seed 42 --max-tokens 16000000 --shift-tokens 2000000 --out /home/dant123/Projects/sim/_scratch/wt-mixday/_scratch_gs/baselines/kn3.json > /home/dant123/Projects/sim/_scratch/wt-mixday/_scratch_gs/baselines/kn3.log 2>&1
echo "rc=$?" > /home/dant123/Projects/sim/_scratch/wt-mixday/_scratch_gs/baselines/kn3.done
