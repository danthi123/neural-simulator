#!/usr/bin/env bash
# Insert queue_lines.sh <stage> lines at the FRONT of the shared GPU queue (after the running job, before the remaining lines).
# flock research/queue/.gpu_queue.lock on fd 9 (the dispatcher's own lock), temp file + mv; the inserted lines are logged.
set -eu
WT=/home/dant123/Projects/sim/_scratch/wt-mixday
Q=/home/dant123/Projects/sim/research/queue
STAGE=$1
LINES=$(bash $WT/_scratch_dn/queue_lines.sh "$STAGE")
(
  flock 9
  cp $Q/gpu.queue $Q/gpu.queue.before-dn-$STAGE-$(date +%m%d%H%M)
  tmp=$(mktemp $Q/.gpu.queue.dn.XXXXXX)
  { printf '%s\n' "$LINES"; cat $Q/gpu.queue; } > "$tmp"
  mv "$tmp" $Q/gpu.queue
) 9>$Q/.gpu_queue.lock
{ echo "# $(date -Is) stage $STAGE"; printf '%s\n' "$LINES"; } >> $WT/_scratch_dn/queue_inserted.txt
wc -l $Q/gpu.queue
