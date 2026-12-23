#!/bin/bash
# CPU smokes (run ONLY via tools/cpusim.sh): smoke.sh <tag> <plugin> '<kw json>'
cd /home/dant123/Projects/sim/_scratch/wt-mixday
C=/home/dant123/Projects/sim/_scratch/wt-mixday/_scratch_gs/ctrl
/home/dant123/Projects/sim/.venv/bin/python -u -m brain.experiments.growth_yardstick net --arm plugin --plugin "$2" --plugin-kw "$3" --data _scratch_gy/data.npz --seed 42 --fork 1 --max-tokens ${MAXTOK:-100000} --device cpu --out $C/smoke_$1.json > $C/smoke_$1.log 2>&1
echo "$1 rc=$?" >> $C/smoke_status.txt
