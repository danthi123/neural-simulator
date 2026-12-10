#!/usr/bin/env bash
# Use-gated expression decay with consolidation retirement (UGE-CR) Step 0 (design brain/research/2026-12-10-expression-decay-
# design.md; DRAFT prereg brain/research/2026-12-11-uge-cr-step0-prereg.md): seeds 11 then 12 (12 only if 11 is neither
# STOP nor KILL), 1.5B, cuda. Trunk lines full / h0 / nu + the donor line, the trunk gate, the report-only ablations (seed 11,
# only if full passes F1), then the day-5 arms R X T FR NR. Modelled on 2026-12-10-recog-blocks-step0.sh (same stage
# helper, resumable, memcap, queue-only full run). Launch: tools/gpu_queue.sh add 'bash <repo>/brain/experiments/jobs/
# 2026-12-11-decay-blocks-step0.sh'. Read: .venv/bin/python -m brain.experiments.decay_blocks_step0 read --dir _scratch/decay0full
# Smoke (0.1B CPU, one seed): SMOKE=1 SEEDS=11 bash brain/experiments/jobs/2026-12-11-decay-blocks-step0.sh
cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/../../.." || exit 1   # the checkout's root
COMMON=$(git rev-parse --path-format=absolute --git-common-dir) || exit 1
PY=$(dirname "$COMMON")/.venv/bin/python   # the main checkout's venv (worktrees have none)
M="brain.experiments.decay_blocks_step0"
if [ -n "${SMOKE:-}" ]; then
  D=${SMOKE_DIR:-_scratch/decay0full/smoke}; EXTRA="--smoke --model 0.1b --device cpu"; SNAP=1; SX="--smoke"
  MEM_GB=${MEM_GB:-8}; export CUDA_VISIBLE_DEVICES=""
else
  D=_scratch/decay0full; EXTRA="--model 1.5b --device cuda"; SNAP=80; SX=""; MEM_GB=${MEM_GB:-16}
fi
SEEDS="${SEEDS:-11 12 13 14}"   # 13, 14 only replace a seed VOID on the night-1 A′ clause (prereg); two registered seeds run
NREG=0
if [ -z "${SMOKE:-}" ]; then   # the full run: only from tools/gpu_queue.sh (its gpu.running pid leads our process group)
  QR=$(dirname "$COMMON")/research/queue/gpu.running
  PG=$(ps -o pgid= -p $$ | tr -d ' ')
  if [ ! -f "$QR" ] || [ "$(cut -f1 "$QR")" != "$PG" ]; then
    echo "refused: launch the full run through tools/gpu_queue.sh (gpu.running does not name process group $PG)" >&2
    exit 2
  fi
fi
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
dn() {   # dn <line> <n>: the day and the night of one line
  one $D/day_$1_${s}_$2.json $D/logs/day_$1_${s}_$2.txt day --seed $s --line $1 --n $2 && \
    one $D/night_$1_${s}_$2.json $D/logs/night_$1_${s}_$2.txt night --seed $s --line $1 --n $2
}
FIRST=""
for s in $SEEDS; do
  [ "$NREG" -ge 2 ] && break
  if [ -n "$FIRST" ]; then   # seed 12 only if seed 11 is neither STOP nor KILL
    $PY -m $M status --seed $FIRST --dir $D $SX > $D/logs/status_${FIRST}.txt 2>&1 || {
      echo "seed $s not run: $(cat $D/logs/status_${FIRST}.txt)" >> $D/done.txt; break; }
  fi
  $PY -m $M plan --seed $s --dir $D $EXTRA > $D/logs/plan_${s}.txt 2>&1 || { echo "plan_${s} FAILED" >> $D/done.txt; FAIL=$((FAIL + 1)); continue; }
  dn full 1 && one $D/probe_full_${s}_1.json $D/logs/probe_full_${s}_1.txt probe --seed $s --line full --n 1 || continue
  if ! $PY -m $M n1 --seed $s --dir $D $SX > $D/logs/n1_${s}.txt 2>&1; then   # night-1 A′ clause: replace this seed
    echo "seed $s replaced: $(cat $D/logs/n1_${s}.txt)" >> $D/done.txt; continue
  fi
  FIRST=${FIRST:-$s}; NREG=$((NREG + 1))
  dn h0 1 && one $D/probe_h0_${s}_1.json $D/logs/probe_h0_${s}_1.txt probe --seed $s --line h0 --n 1 || continue
  dn donor 1 || continue
  for n in 2 3; do dn full $n || continue 2; dn h0 $n || continue 2; done
  dn nu 4 && one $D/probe_nu_${s}_4.json $D/logs/probe_nu_${s}_4.txt probe --seed $s --line nu --n 4 || continue
  dn full 4 && one $D/probe_full_${s}_4.json $D/logs/probe_full_${s}_4.txt probe --seed $s --line full --n 4 || continue
  dn h0 4 && one $D/probe_h0_${s}_4.json $D/logs/probe_h0_${s}_4.txt probe --seed $s --line h0 --n 4 || continue
  $PY -m $M gate --seed $s --dir $D $SX > $D/logs/gate_${s}.txt 2>&1
  GRC=$?
  [ $GRC -eq 0 ] || [ $GRC -eq 3 ] || { echo "gate $s rc $GRC" >> $D/done.txt; FAIL=$((FAIL + 1)); continue; }
  echo "gate $s rc $GRC: $(head -1 $D/logs/gate_${s}.txt)" >> $D/done.txt
  if [ "$s" = "$FIRST" ] && { [ -n "${SMOKE:-}" ] || $PY -m $M f1 --seed $s --dir $D $SX; }; then   # report-only ablations
    for ab in ro do; do
      for n in 1 2 3 4; do dn $ab $n || break; done
      one $D/probe_${ab}_${s}_4.json $D/logs/probe_${ab}_${s}_4.txt probe --seed $s --line $ab --n 4
    done
  fi
  [ $GRC -eq 0 ] || continue   # STOP / KILL / VOID at the trunk: no day 5
  one $D/branch5_all_${s}_5.json $D/logs/branch5_${s}.txt branch5 --seed $s || continue
  for a in R X T FR NR; do
    one $D/night_${a}_${s}_5.json $D/logs/night_${a}_${s}_5.txt night --seed $s --line $a --n 5 --snap $SNAP || continue
    one $D/probe_${a}_${s}_5.json $D/logs/probe_${a}_${s}_5.txt probe --seed $s --line $a --n 5
    one $D/probe_${a}_${s}_5s${SNAP}.json $D/logs/probe_${a}_${s}_5s${SNAP}.txt probe --seed $s --line $a --n 5 --snap $SNAP
  done
done
$PY -m $M read --dir $D $SX > $D/read.txt 2>&1   # a smoke read (--smoke: the s=1 snapshot files) is VOID by design
echo "ALL failed=$FAIL" >> $D/done.txt
[ $FAIL -eq 0 ]
