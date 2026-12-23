#!/bin/bash
# growth yardstick full stream seed 42: eprop_kp_E_sparse_n65536_k1024
cd /home/dant123/Projects/sim/_scratch/wt-mixday
/home/dant123/Projects/sim/.venv/bin/python -u -m brain.experiments.growth_yardstick net --arm eprop_kp_E_sparse --n 65536 --k 1024 --f 128 --block 64 --store bf16 --lr 0.01 --wd 0.05 --seed 42 --data _scratch_gy/data.npz --out _scratch_gy/full/eprop_kp_E_sparse_n65536_k1024_s42.json > _scratch_gy/full/eprop_kp_E_sparse_n65536_k1024_s42.log 2>&1
echo done > _scratch_gy/sp/full_eprop_kp_E_sparse_n65536_k1024.done
