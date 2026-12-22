#!/bin/bash
# lr pick on first 2M stream tokens (prequential), sp65536
cd /home/dant123/Projects/sim/_scratch/wt-mixday
for lr in 0.0003 0.001 0.003 0.01; do
  /home/dant123/Projects/sim/.venv/bin/python -u -m brain.experiments.growth_yardstick net --arm eprop_kp_E_sparse --n 65536 --k 1024 --f 128 --block 64 --store bf16 --lr $lr --wd 0.05 --fork 0 --data _scratch_gy/data.npz --max-tokens 2000000 --out _scratch_gy/sp/sweep_sp65536_lr$lr.json > _scratch_gy/sp/sweep_sp65536_lr$lr.log 2>&1
done
echo done > _scratch_gy/sp/sweep_sp65536.done
