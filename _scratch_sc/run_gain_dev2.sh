#!/usr/bin/env bash
cd /home/dant123/Projects/sim/_scratch/wt-mixday || exit 1
env PYTHONPATH=. /home/dant123/Projects/sim/.venv/bin/python -u _scratch_sc/gain_dev2.py --gains 0.25,0.5,1,2,4 --out _scratch_sc/gain_dev2_29.json > _scratch_sc/gain_dev2_29.log 2>&1
