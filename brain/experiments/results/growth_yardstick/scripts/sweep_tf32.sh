#!/bin/bash
# does TF32 explain the bptt instability at V=16k? (first 2M tokens only)
cd /home/dant123/Projects/sim/_scratch/wt-mixday
for lr in 0.003 0.0003; do
  /home/dant123/Projects/sim/.venv/bin/python -u -m brain.experiments.growth_yardstick net --arm bptt --n 1024 --lr $lr --wd 0.01 --fork 0 --tf32 0 --data _scratch_gy/data.npz --max-tokens 2000000 --out _scratch_gy/sweep_bptt_fp32_lr$lr.json > _scratch_gy/sweep_bptt_fp32_lr$lr.log 2>&1
done
/home/dant123/Projects/sim/.venv/bin/python -u -m brain.experiments.growth_yardstick net --arm eprop_kp_E --n 1024 --fork 0 --tf32 0 --data _scratch_gy/data.npz --max-tokens 2000000 --out _scratch_gy/sweep_kpE_fp32.json > _scratch_gy/sweep_kpE_fp32.log 2>&1
echo done > _scratch_gy/sweep_tf32.done
