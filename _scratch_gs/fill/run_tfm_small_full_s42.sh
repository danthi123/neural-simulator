#!/bin/bash
# full-stream (81.8M) streaming transformer reference for the search leader g1c3 (4.524 full); lr 0.001 as picked by the baseline
cd /home/dant123/Projects/sim/_scratch/wt-mixday
/home/dant123/Projects/sim/.venv/bin/python -u -m brain.experiments.growth_yardstick net --arm plugin --plugin /home/dant123/Projects/sim/_scratch/wt-mixday/_scratch_gs/plugins/tfm.py --plugin-kw '{"size": "small", "lr": 0.001}' --data _scratch_gy/data.npz --seed 42 --fork 1 --out /home/dant123/Projects/sim/_scratch/wt-mixday/_scratch_gs/fill/tfm_small_full_s42.json > /home/dant123/Projects/sim/_scratch/wt-mixday/_scratch_gs/fill/tfm_small_full_s42.log 2>&1
echo "rc=$?" > /home/dant123/Projects/sim/_scratch/wt-mixday/_scratch_gs/fill/tfm_small_full_s42.done
