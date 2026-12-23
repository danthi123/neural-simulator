#!/bin/bash
cd /home/dant123/Projects/sim/_scratch/wt-mixday
/home/dant123/Projects/sim/.venv/bin/python -u -m brain.experiments.growth_yardstick net --arm plugin --plugin /home/dant123/Projects/sim/_scratch/wt-mixday/_scratch_gs/plugins/tfm.py --plugin-kw '{"size": "medium", "lr": 0.0003}' --data _scratch_gy/data.npz --seed 42 --fork 1 --out /home/dant123/Projects/sim/_scratch/wt-mixday/_scratch_gs/abl/tfm_medium_lr3e-4_full_s42.json > /home/dant123/Projects/sim/_scratch/wt-mixday/_scratch_gs/abl/tfm_medium_lr3e-4_full_s42.json.log 2>&1
echo "rc=$?" > /home/dant123/Projects/sim/_scratch/wt-mixday/_scratch_gs/abl/tfm_medium_lr3e-4_full_s42.done
