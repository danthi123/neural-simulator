#!/bin/bash
# B0a remedy 1 (SPEC 5): denser infancy r_infant=0.4, infancy to 4M tokens (window 977), ramp to 0.10 by 3906
export BH_R_INFANT=0.4 BH_INF_END=977 BH_RAMP_END=3906
cd /home/dant123/Projects/sim/_scratch/wt-mixday
/home/dant123/Projects/sim/.venv/bin/python -u _scratch_bh/bh_run.py train --arm A0 --seed 42 --out _scratch_bh/results/B0fix1_A0_s42.json --save-end 1 --save-path-end _scratch_bh/states/B0fix1_A0_s42_end.pt > _scratch_bh/logs/B0fix1_A0_s42.log 2>&1
echo "rc=$?" >> _scratch_bh/logs/B0fix1_A0_s42.done
