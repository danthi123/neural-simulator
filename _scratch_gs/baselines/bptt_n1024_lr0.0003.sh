#!/bin/bash
# growth search BASELINE bptt_n1024_lr0.0003 at the search setting (16M + 2M TinyStories shift, seed 42, forks on)
cd /home/dant123/Projects/sim/_scratch/wt-mixday
/home/dant123/Projects/sim/.venv/bin/python -u -m brain.experiments.growth_yardstick net --arm bptt --n 1024 --lr 0.0003 --wd 0.01 --fork 1 --data _scratch_gy/data.npz --seed 42 --max-tokens 16000000 --shift-tokens 2000000 --out /home/dant123/Projects/sim/_scratch/wt-mixday/_scratch_gs/baselines/bptt_n1024_lr0.0003.json > /home/dant123/Projects/sim/_scratch/wt-mixday/_scratch_gs/baselines/bptt_n1024_lr0.0003.log 2>&1
echo "rc=$?" > /home/dant123/Projects/sim/_scratch/wt-mixday/_scratch_gs/baselines/bptt_n1024_lr0.0003.done
