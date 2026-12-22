#!/bin/bash
# growth yardstick full stream, eprop_kp_E n=8192 seed 42. lr 0.01 diverged in the smoke; pick on the first 2M stream
# tokens (prequential): 0.001 (grid 0.0003/0.001/0.003, wd 0.05)
cd /home/dant123/Projects/sim/_scratch/wt-mixday
/home/dant123/Projects/sim/.venv/bin/python -u -m brain.experiments.growth_yardstick net --arm eprop_kp_E --n 8192 --lr 0.001 --wd 0.05 --seed 42 --data _scratch_gy/data.npz --out _scratch_gy/full/eprop_kp_E_n8192_s42.json > _scratch_gy/full/eprop_kp_E_n8192_s42.log 2>&1
echo done > _scratch_gy/full8192.done
