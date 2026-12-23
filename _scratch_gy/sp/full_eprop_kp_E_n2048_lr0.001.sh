#!/bin/bash
# width gap-filler (skeptic 88f3ccf28): dense n=2048 at lr 0.001, full stream, seed 42
cd /home/dant123/Projects/sim/_scratch/wt-mixday
/home/dant123/Projects/sim/.venv/bin/python -u -m brain.experiments.growth_yardstick net --arm eprop_kp_E --n 2048 --lr 0.001 --wd 0.05 --seed 42 --data _scratch_gy/data.npz --out _scratch_gy/full/eprop_kp_E_n2048_lr0.001_s42.json > _scratch_gy/full/eprop_kp_E_n2048_lr0.001_s42.log 2>&1
echo rc=$? > _scratch_gy/sp/full_eprop_kp_E_n2048_lr0.001.done
