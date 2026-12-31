#!/usr/bin/env bash
# Seed-42 mixed-dream-night (MX, rebuild_mix) EXPLORE queue lines (_scratch_dn/DR_BARS.md). usage: queue_lines_dr.sh print|diff|insert
# The lines are the four DV-dedup lines of `queue_lines_dd.sh print` (lives x3, weekly) with only the mode, homes, out paths
# and tags changed. No S0 (report only, when idle) and no MX-m (conditional trigger). insert = FRONT of the shared GPU queue
# (after the running job), flock fd 9, temp + mv.
set -eu
WT=/home/dant123/Projects/sim/_scratch/wt-mixday
Q=/home/dant123/Projects/sim/research/queue

dd4() { bash $WT/_scratch_dn/queue_lines_dd.sh print | sed -n 1,4p; }
dr_lines() {
  dd4 | sed -e 's#--dream-nights rebuild_dedup #--dream-nights rebuild_mix #' \
    -e 's#_scratch_dn/res_dd#_scratch_dn/res_dr#g' \
    -e 's#/DV_L-dev#/MX_L-dev#g' \
    -e 's#brain_data/_dd_DV_#brain_data/_mx_#g' \
    -e 's#brain_data/_dd_DVW_#brain_data/_mx_MXW_#g' \
    -e 's#weekly_DVW_#weekly_MXW_#g'
}
toks() { tr ' ' '\n' <<<"$1"; }

case "${1:-}" in
print) dr_lines ;;
diff)
  mapfile -t A < <(dd4)
  mapfile -t B < <(dr_lines)
  for i in "${!B[@]}"; do
    echo "== line $((i + 1)): tokens DD -> MX =="
    diff <(toks "${A[$i]}") <(toks "${B[$i]}") || true
  done
  ;;
insert)
  LINES=$(dr_lines)
  [ "$(wc -l <<<"$LINES")" = 4 ] || { echo "expected 4 lines" >&2; exit 1; }
  (
    flock 9
    if grep -qF 'brain_data/_mx_' $Q/gpu.queue; then echo "already queued" >&2; exit 1; fi
    cp $Q/gpu.queue $Q/gpu.queue.before-dr-1231
    tmp=$(mktemp $Q/.gpu.queue.dr.XXXXXX)
    { printf '%s\n' "$LINES"; cat $Q/gpu.queue; } > "$tmp"
    mv "$tmp" $Q/gpu.queue
  ) 9>$Q/.gpu_queue.lock
  { echo "# $(date -Is) stage mix"; printf '%s\n' "$LINES"; } >> $WT/_scratch_dn/queue_inserted.txt
  ;;
*) echo "usage: $0 print|diff|insert" >&2; exit 2 ;;
esac
