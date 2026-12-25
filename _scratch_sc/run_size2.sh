#!/usr/bin/env bash
# usage: run_size.sh <label> <model path> <gain_row|-> <weekly yes|no>
cd /home/dant123/Projects/sim/_scratch/wt-mixday || exit 1
L=$1; M=$2; G=$3; WK=$4
P=/home/dant123/Projects/sim/.venv/bin/python
KW='{"sleep_steps": 480, "sleep_lr": 0.0005, "sleep_kl_weight": 3.0, "adapter_rank": 8}'
GA=(); [ "$G" != "-" ] && GA=(--gain-row "$G")
R() { env PYTHONPATH=. $P -u _scratch_sc/replay_b.py --model "$M" --label "$L" --brain-kw "$KW" "${GA[@]}" "$@" > brain_data/_rp_out/sc_${L}_$(echo "$@" | tr ' -' '__').log 2>&1 || echo "FAIL $L $*"; }
mkdir -p brain_data/_rp_out
for s in 0 1 2 3 4; do R --variant main --force --seed $s; done
for s in 0 1 2; do R --variant cortex --force --seed $s; done
for s in 0 1 2; do R --variant main --seed $s; done
for s in 0 1 2; do env PYTHONPATH=. $P -u _scratch_sc/probes_b.py --model "$M" --label "$L" --seeds $s --brain-kw "$KW" "${GA[@]}" > _scratch_sc/probes_${L}_s$s.log 2>&1 || echo "FAIL probes $L $s"; done
if [ "$WK" = yes ]; then
  env PYTHONPATH=. $P -u _scratch_sc/weekly_wrap.py --device cuda --model "$M" --seed 42 --shared-sleep --homes brain_data/_sc_weekly_$L --out _scratch_sc/weekly_$L.md > _scratch_sc/weekly_$L.log 2>&1 || echo "FAIL weekly $L"
fi
echo "SIZE_DONE $L"
