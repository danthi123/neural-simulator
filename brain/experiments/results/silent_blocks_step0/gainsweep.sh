#!/bin/bash
cd /home/dant123/Projects/sim/_scratch/wt-mixday
bash /home/dant123/Projects/sim/tools/mem_ok.sh 16 || exit 3
bash /home/dant123/Projects/sim/tools/memcap.sh 16 -- /home/dant123/Projects/sim/.venv/bin/python brain/experiments/results/silent_blocks_step0/gainsweep.py > brain/experiments/results/silent_blocks_step0/gainsweep.log 2>&1
echo "gainsweep rc=$?" >> brain/experiments/results/silent_blocks_step0/gainsweep.log
