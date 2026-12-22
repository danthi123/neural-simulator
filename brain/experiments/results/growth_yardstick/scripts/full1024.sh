#!/bin/bash
# growth yardstick full streams, n=1024 arms, seeds 42 43 44. bptt lr picked on the first 2M (0.0003; 0.003 diverged
# at V=16k); eprop_kp_E keeps the Amendment B pick 0.01/0.05 (stable in the smoke).
cd /home/dant123/Projects/sim/_scratch/wt-mixday
PY=/home/dant123/Projects/sim/.venv/bin/python
for s in 42 43 44; do
  $PY -u -m brain.experiments.growth_yardstick net --arm eprop_kp_E --n 1024 --lr 0.01 --wd 0.05 --seed $s --data _scratch_gy/data.npz --out _scratch_gy/full/eprop_kp_E_n1024_s$s.json > _scratch_gy/full/eprop_kp_E_n1024_s$s.log 2>&1
  $PY -u -m brain.experiments.growth_yardstick net --arm bptt --n 1024 --lr 0.0003 --wd 0.01 --seed $s --data _scratch_gy/data.npz --out _scratch_gy/full/bptt_n1024_s$s.json > _scratch_gy/full/bptt_n1024_s$s.log 2>&1
done
echo done > _scratch_gy/full1024.done
