#!/bin/bash
# bptt lr pick at V=16k on the first 2M stream tokens only (pick = lowest prequential loss over those 2M)
cd /home/dant123/Projects/sim/_scratch/wt-mixday
for lr in 0.0001 0.0003 0.001 0.003; do
  /home/dant123/Projects/sim/.venv/bin/python -u -m brain.experiments.growth_yardstick net --arm bptt --n 1024 --lr $lr --wd 0.01 --fork 0 --data _scratch_gy/data.npz --max-tokens 2000000 --out _scratch_gy/sweep_bptt_lr$lr.json > _scratch_gy/sweep_bptt_lr$lr.log 2>&1
done
echo done > _scratch_gy/sweep_bptt.done
