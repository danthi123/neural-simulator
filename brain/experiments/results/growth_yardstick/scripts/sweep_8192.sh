#!/bin/bash
# eprop_kp_E n=8192 diverged at lr 0.01 in the smoke: pick lr on the first 2M stream tokens only (prequential loss)
cd /home/dant123/Projects/sim/_scratch/wt-mixday
for lr in 0.0003 0.001 0.003; do
  /home/dant123/Projects/sim/.venv/bin/python -u -m brain.experiments.growth_yardstick net --arm eprop_kp_E --n 8192 --lr $lr --wd 0.05 --fork 0 --data _scratch_gy/data.npz --max-tokens 2000000 --out _scratch_gy/sweep_kpE8192_lr$lr.json > _scratch_gy/sweep_kpE8192_lr$lr.log 2>&1
done
echo done > _scratch_gy/sweep_8192.done
