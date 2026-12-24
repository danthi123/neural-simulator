#!/bin/bash
export BH_R_INFANT=0.18 BH_INF_END=1953 BH_RAMP_END=2686 BH_CLEAN_INF=1 BH_INF_PANS=0.85 BH_INF_GAP0=1 BH_NEAR=1
PY=/home/dant123/Projects/sim/.venv/bin/python
cd /home/dant123/Projects/sim/_scratch/wt-mixday
W="--ans-w 8 --ans-w-until 1953 --ans-w-ramp 2686 --ans-w-gapmax 1"
C="--device cpu --max-tokens 300000 --battery-last 0 --capacity 0 --drift 0 --sleep-life 0 --battery-at 0.3 --tf32 0"
mkdir -p _scratch_bh/results_r2/smoke
$PY -u _scratch_bh/bh_run.py train --arm A0 --seed 42 --out _scratch_bh/results_r2/smoke/A0.json $W $C --kw '{"size":"tiny","L":6,"H":2,"d":32}' --save-end 1 --save-path-end _scratch_bh/results_r2/smoke/A0.pt 2>&1 | tail -8
$PY -u _scratch_bh/bh_run.py train --arm A1 --seed 42 --out _scratch_bh/results_r2/smoke/A1.json $W $C --kw '{"size":"tiny","L":6,"H":2,"d":32,"N_exp":128,"k":8,"qd":16,"m":4,"M":256,"l_w":2,"l_r":3}' --save-end 1 --save-path-end _scratch_bh/results_r2/smoke/A1.pt 2>&1 | tail -8
