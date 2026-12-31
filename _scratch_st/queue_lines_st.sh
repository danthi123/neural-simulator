#!/bin/bash
# Insert the 3 ST stack-screen jobs (one per life) at the FRONT of the shared GPU queue, under the queue's own flock.
# Refuses a second insert. Never touches GPU_PAUSE or the daemon.
set -euo pipefail
WT=/home/dant123/Projects/sim/_scratch/wt-mixday
QDIR=/home/dant123/Projects/sim/research/queue
QUEUE=$QDIR/gpu.queue
PY=/home/dant123/Projects/sim/.venv/bin/python
source /home/dant123/Projects/sim/tools/queue_job_shape_check.sh

LINES=()
for L in L-dev-03 L-dev-04 L-dev-05; do
  line="cd $WT && mkdir -p _scratch_st/res && bash tools/mem_ok.sh 16 && bash tools/memcap.sh 16 -- $PY -u _scratch_st/stack_screen.py --life $L --seed 42 --device cuda > _scratch_st/res/STACK_${L}_s42.log 2>&1"
  queue_job_runnable_check "$line"
  LINES+=("$line")
done

(
  flock 9
  if grep -q '_scratch_st/stack_screen.py' "$QUEUE" "$QDIR/gpu.running" 2>/dev/null; then
    echo "ST lines already queued or running; nothing inserted" >&2
    exit 1
  fi
  cp "$QUEUE" "$QUEUE.before-st-1231"
  { printf '%s\n' "${LINES[@]}"; cat "$QUEUE"; } > "$QUEUE.st.tmp"
  mv "$QUEUE.st.tmp" "$QUEUE"
) 9>"$QDIR/.gpu_queue.lock"

printf '%s\n' "${LINES[@]}"
