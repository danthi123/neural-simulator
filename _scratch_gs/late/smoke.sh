#!/bin/bash
# CPU smoke of the late-growth plugins: 20k tokens, forks on, no shift. Run via tools/cpusim.sh (one group per call).
#   bash _scratch_gs/late/smoke.sh <group A|B|C>
cd /home/dant123/Projects/sim/_scratch/wt-mixday
export PYTHONPATH=/home/dant123/Projects/sim/_scratch/wt-mixday
PY=/home/dant123/Projects/sim/.venv/bin/python
# cpusim syncs data.npz but not its .json sidecar to the mini PCs: bring our copy
[ -f _scratch_gy/data.npz.json ] || cp _scratch_gs/late/data.npz.json _scratch_gy/data.npz.json
L=/home/dant123/Projects/sim/_scratch/wt-mixday/_scratch_gs/late
G=/home/dant123/Projects/sim/_scratch/wt-mixday/_scratch_gs
C3KW='{"n": 1024, "lr": 0.001, "wd": 0.05, "D2": 0.8, "D3": 0.8, "glr": 0.003}'
run() {  # name plugin kw
  echo "+ $PY -u -m brain.experiments.growth_yardstick net --arm plugin --plugin $2 --plugin-kw '$3' --data _scratch_gy/data.npz --seed 42 --fork 1 --max-tokens 20000 --device cpu --out $L/smoke/$1.json"
  $PY -u -m brain.experiments.growth_yardstick net --arm plugin --plugin "$2" --plugin-kw "$3" --data _scratch_gy/data.npz --seed 42 --fork 1 --max-tokens 20000 --device cpu --out $L/smoke/$1.json > $L/smoke/$1.log 2>&1
  echo "$1 rc=$?" >> $L/smoke/status_$GRP.txt
}
GRP=$1; : > $L/smoke/status_$GRP.txt
case $GRP in
  A) run c3 $G/g1/c3.py "$C3KW"
     run g1c3_usage $L/g1c3_usage.py "$C3KW"
     run ema_g1c3 $L/ema.py "{\"inner\": \"$G/g1/c3.py\", \"inner_kw\": $C3KW, \"half_life_tokens\": 2000000}" ;;
  B) run resid $L/resid.py '{"n": 1024, "lr": 0.001, "wd": 0.05, "D2": 0.8, "D3": 0.8}'
     run tfm_tiny $G/plugins/tfm.py '{"size": "tiny", "lr": 0.001}'
     run ema_tfm_tiny $L/ema.py "{\"inner\": \"$G/plugins/tfm.py\", \"inner_kw\": {\"size\": \"tiny\", \"lr\": 0.001}, \"half_life_tokens\": 2000000}" ;;
  C) run eprop_ref $G/plugins/eprop_ref.py '{"n": 1024, "lr": 0.001, "wd": 0.05}'
     run ema_eprop $L/ema.py "{\"inner\": \"$G/plugins/eprop_ref.py\", \"inner_kw\": {\"n\": 1024, \"lr\": 0.001, \"wd\": 0.05}, \"half_life_tokens\": 2000000}" ;;
esac
echo "group $GRP done" >> $L/smoke/status_$GRP.txt
touch $L/smoke/$GRP.done
