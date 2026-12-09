#!/usr/bin/env bash
# Silent-synapse refill Step 0, SSR-2x2 (brain/research/2026-12-09-silent-synapse-refill-step0-prereg.md): dev seeds 7
# and 8, 1.5B, cuda, Brain(synapse_blocks="night"); night 1 = 300 steps, nights 2-5 = 240, night-5 snapshot at s=80.
# Phase 1, per seed: plan; trunk day 1, night 1, read n1; donor day 1, night 1 (exports block 1); trunk days 2-4 and
# nights 2-4 (day 2 marks A' silent and holds block 1 at 0); read n4; the oracle read (g1 forced to 1 on a copy).
# G0, the drift gate, on BOTH seeds before any day 5: STOP (rc 3) ends the run here (the reader then reads STOP).
# Phase 2, per seed: branch5 (split A1/A2; A- and E-script lived once each; T X F / N X0), then per arm night 5 with the
# s=80 snapshot, the s=240 read and the s=80 read. Then the reader.
# Every model step waits for tools/mem_ok.sh $MEM_GB, then runs under memcap $MEM_GB GB (MEM_GB: 16 full, 8 smoke).
# Resumable: a step whose output exists is
# skipped (a mutating stage also keeps its record inside the home, so a cut stage is never applied twice). done.txt is
# reset at start (rc per step, "skip"); its last line is "ALL failed=N" or "STOP (G0)". Homes live on disk under $D/homes.
# Launch through the GPU queue (one brain process on the 3090 at a time), never directly; a full run refuses to start
# unless the queue's gpu.running names this process group (SMOKE=1 is CPU only and skips the check):
#   tools/gpu_queue.sh add 'bash <repo>/brain/experiments/jobs/2026-12-09-silent-blocks-step0.sh'
# Read again any time (from the repo root):
#   .venv/bin/python -m brain.experiments.silent_blocks_step0 read --dir _scratch/silentblocks0
# plan, gate and read load no model (no mem_ok / memcap); every model step does.
# Plumbing smoke (0.1B, CPU, tiny; every file marked smoke, the gate never stops it, the reader VOIDs it):
#   SMOKE=1 bash brain/experiments/jobs/2026-12-09-silent-blocks-step0.sh   (writes _scratch/silentblocks0/smoke)
#   SMOKE=1 SEEDS=7 bash ...   (one seed, about half the time; G0 and the reader on seed 7 only; a full run needs both)
#   SMOKE_DIR=<dir> picks another smoke directory (a fresh one per smoke)
cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/../../.." || exit 1   # the checkout's root
COMMON=$(git rev-parse --path-format=absolute --git-common-dir) || exit 1
PY=$(dirname "$COMMON")/.venv/bin/python   # the main checkout's venv (worktrees have none)
M=brain.experiments.silent_blocks_step0
if [ -n "${SMOKE:-}" ]; then
  D=${SMOKE_DIR:-_scratch/silentblocks0/smoke}; EXTRA="--smoke --model 0.1b --device cpu"; SNAP=1; RX="--smoke"
  MEM_GB=${MEM_GB:-8}; export CUDA_VISIBLE_DEVICES=""
else
  D=_scratch/silentblocks0; EXTRA="--model 1.5b --device cuda"; SNAP=80; RX=""; MEM_GB=${MEM_GB:-16}
fi
SEEDS="${SEEDS:-7 8}"
if [ -z "${SMOKE:-}" ]; then   # the full run: only from tools/gpu_queue.sh (its gpu.running pid leads our process group)
  QR=$(dirname "$COMMON")/research/queue/gpu.running
  PG=$(ps -o pgid= -p $$ | tr -d ' ')
  if [ ! -f "$QR" ] || [ "$(cut -f1 "$QR")" != "$PG" ]; then
    echo "refused: launch the full run through tools/gpu_queue.sh (gpu.running does not name process group $PG)" >&2
    exit 2
  fi
fi
SEEDS_CSV=$(echo $SEEDS | tr ' ' ',')
mkdir -p $D/logs
: > $D/done.txt
FAIL=0
one() {   # one <output> <log> <subcommand args...>
  local out=$1 log=$2; shift 2
  if [ -s "$out" ]; then echo "$(basename "$out") skip (exists)" >> $D/done.txt; return 0; fi
  until bash tools/mem_ok.sh $MEM_GB; do sleep 60; done
  local t0=$SECONDS
  bash tools/memcap.sh $MEM_GB -- $PY -u -m $M "$@" --dir $D $EXTRA > "$log" 2>&1
  local rc=$?
  echo "$(basename "$out") rc $rc wall $((SECONDS - t0))s" >> $D/done.txt
  [ $rc -eq 0 ] || { FAIL=$((FAIL + 1)); rm -f "$out"; }
  return $rc
}
for s in $SEEDS; do
  $PY -m $M plan --seed $s --dir $D $EXTRA > $D/logs/plan_${s}.txt 2>&1 || { echo "plan_${s} FAILED" >> $D/done.txt; FAIL=$((FAIL + 1)); continue; }
  one $D/day_trunk_${s}_1.json $D/logs/day_trunk_${s}_1.txt day --seed $s --line trunk --n 1 || continue
  one $D/night_trunk_${s}_1.json $D/logs/night_trunk_${s}_1.txt night --seed $s --line trunk --n 1 || continue
  one $D/probe_trunk_${s}_1.json $D/logs/probe_trunk_${s}_1.txt probe --seed $s --line trunk --n 1 || continue
  one $D/day_donor_${s}_1.json $D/logs/day_donor_${s}_1.txt day --seed $s --line donor --n 1 && \
    one $D/night_donor_${s}_1.json $D/logs/night_donor_${s}_1.txt night --seed $s --line donor --n 1
  for n in 2 3 4; do
    one $D/day_trunk_${s}_${n}.json $D/logs/day_trunk_${s}_${n}.txt day --seed $s --line trunk --n $n || break
    one $D/night_trunk_${s}_${n}.json $D/logs/night_trunk_${s}_${n}.txt night --seed $s --line trunk --n $n || break
  done
  one $D/probe_trunk_${s}_4.json $D/logs/probe_trunk_${s}_4.txt probe --seed $s --line trunk --n 4
  one $D/probe_oracle_${s}_4.json $D/logs/probe_oracle_${s}_4.txt probe --seed $s --line trunk --n 4 --oracle
done
if [ $FAIL -ne 0 ]; then
  echo "ALL failed=$FAIL (phase 1; G0 not run)" >> $D/done.txt; exit 1
fi
$PY -m $M gate --dir $D --seeds $SEEDS_CSV $EXTRA > $D/logs/gate.txt 2>&1
GRC=$?
if [ $GRC -eq 3 ]; then
  $PY -m $M read --dir $D --seeds $SEEDS_CSV $RX --json $D/read.json > $D/read.txt 2>&1
  echo "STOP (G0)" >> $D/done.txt; exit 0
fi
[ $GRC -eq 0 ] || { echo "gate rc $GRC" >> $D/done.txt; echo "ALL failed=1" >> $D/done.txt; exit 1; }
for s in $SEEDS; do
  one $D/branch5_all_${s}_5.json $D/logs/branch5_${s}.txt branch5 --seed $s || continue
  for a in T X F N X0; do
    one $D/night_${a}_${s}_5.json $D/logs/night_${a}_${s}_5.txt night --seed $s --line $a --n 5 --snap $SNAP || continue
    one $D/probe_${a}_${s}_5.json $D/logs/probe_${a}_${s}_5.txt probe --seed $s --line $a --n 5
    one $D/probe_${a}_${s}_5s${SNAP}.json $D/logs/probe_${a}_${s}_5s${SNAP}.txt probe --seed $s --line $a --n 5 --snap $SNAP
  done
done
$PY -m $M read --dir $D --seeds $SEEDS_CSV $RX --json $D/read.json > $D/read.txt 2>&1
echo "ALL failed=$FAIL" >> $D/done.txt
[ $FAIL -eq 0 ]
