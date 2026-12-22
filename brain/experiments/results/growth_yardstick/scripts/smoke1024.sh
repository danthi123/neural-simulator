#!/bin/bash
# growth yardstick GPU smoke: 2M tokens (timing + divergence check at V=16k)
cd /home/dant123/Projects/sim/_scratch/wt-mixday
for a in bptt eprop_kp_E; do
  /home/dant123/Projects/sim/.venv/bin/python -u -m brain.experiments.growth_yardstick net --arm $a --n 1024 --data _scratch_gy/data.npz --max-tokens 2000000 --out _scratch_gy/smoke_${a}_n1024.json > _scratch_gy/smoke_${a}_n1024.log 2>&1
done
echo done > _scratch_gy/smoke1024.done
