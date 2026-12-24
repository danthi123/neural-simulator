#!/bin/bash
cd /home/dant123/Projects/sim/_scratch/wt-mixday
PY=/home/dant123/Projects/sim/.venv/bin/python
C="$PY -u _scratch_bh/controls.py"; R=_scratch_bh/results/ctrl; L=_scratch_bh/logs
run() { tag=$1; shift; $C rung --tag $tag --out $R/$tag.json "$@" > $L/ctrl_$tag.log 2>&1; }
run P4_clean_near --name P4 --tokens 16e6 --clean 1 --near 1 --p-gap0 1.0 --inf-end 1953
run P4_clean_far  --name P4 --tokens 16e6 --clean 1 --near 0 --p-gap0 1.0 --inf-end 1953
run P4_near_full  --name P4 --tokens 16e6 --clean 0 --near 1 --p-gap0 1.0 --inf-end 1953
run P4_long_dense --name P4 --tokens 16e6 --clean 0 --near 0 --inf-end 1953
run P2_dens0.1    --name P2 --tokens 16e6 --dens 0.1
run P2_dens0.03   --name P2 --tokens 16e6 --dens 0.03
run P2_dens0.3_s43 --name P2 --tokens 8e6 --dens 0.3 --seed 43
run P2_dens0.3_s44 --name P2 --tokens 8e6 --dens 0.3 --seed 44
echo done > $L/ctrl_batch2.done
