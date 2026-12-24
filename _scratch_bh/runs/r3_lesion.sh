#!/bin/bash
# BH round 3: shuffled-values lesion on the CF1 end state (key=conj l_i=0 hab homeo). never edit after queueing.
export BH_R_INFANT=0.18 BH_INF_END=1953 BH_RAMP_END=2686 BH_CLEAN_INF=1 BH_INF_PANS=0.85 BH_INF_GAP0=1 BH_NEAR=1
cd /home/dant123/Projects/sim/_scratch/wt-mixday
/home/dant123/Projects/sim/.venv/bin/python -u _scratch_bh/bh_run.py battery --arm A1-shuf --seed 42 --state _scratch_bh/states/r3_CF1_s42_16M.pt --kw '{"key":"conj","l_i":0,"nu":"hab","homeo":1}' --out _scratch_bh/results_r3/CF1-shuf_s42.json > _scratch_bh/logs/r3_CF1shuf.log 2>&1
echo "CF1shuf rc=$? $(date +%T)" >> _scratch_bh/logs/r3_fix.done
