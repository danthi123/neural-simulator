#!/bin/bash
cd /home/dant123/Projects/sim/_scratch/wt-mixday
PY=/home/dant123/Projects/sim/.venv/bin/python
C="$PY -u _scratch_bh/controls.py"; R=_scratch_bh/results/ctrl; L=_scratch_bh/logs
run() { tag=$1; shift; $C rung --tag $tag --out $R/$tag.json "$@" > $L/ctrl_$tag.log 2>&1; }
for s in 43 44; do
run P4_clean_far_s$s  --name P4 --tokens 16e6 --clean 1 --near 0 --p-gap0 1.0 --inf-end 1953 --seed $s
run P4_clean_near_s$s --name P4 --tokens 16e6 --clean 1 --near 1 --p-gap0 1.0 --inf-end 1953 --seed $s
run P4_near_full_s$s  --name P4 --tokens 16e6 --clean 0 --near 1 --p-gap0 1.0 --inf-end 1953 --seed $s
run P4_long_dense_s$s --name P4 --tokens 16e6 --clean 0 --near 0 --inf-end 1953 --seed $s
done
echo done > $L/ctrl_batch3.done
