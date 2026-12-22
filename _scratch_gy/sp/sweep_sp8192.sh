#!/bin/bash
# lr pick on first 2M stream tokens (prequential), sp8192
cd /home/dant123/Projects/sim/_scratch/wt-mixday
for lr in 0.0003 0.001 0.003 0.01; do
  /home/dant123/Projects/sim/.venv/bin/python -u -m brain.experiments.growth_yardstick net --arm eprop_kp_E_sparse --n 8192 --k 1024 --f 128 --block 64 --lr $lr --wd 0.05 --fork 0 --data _scratch_gy/data.npz --max-tokens 2000000 --out _scratch_gy/sp/sweep_sp8192_lr$lr.json > _scratch_gy/sp/sweep_sp8192_lr$lr.log 2>&1
done
echo done > _scratch_gy/sp/sweep_sp8192.done
