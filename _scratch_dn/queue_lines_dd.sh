#!/usr/bin/env bash
# Seed-42 DV-dedup EXPLORE queue lines (_scratch_dn/DEDUP_BARS.md). usage: queue_lines_dd.sh print|diff|insert
# The lines are the DV seed-42 lines of `queue_lines.sh real` with only the mode (--dream-nights) and the homes/out paths
# changed: DV-dedup lives x3, weekly DV-dedup-W, S0, then one DV-contrast life (L-dev-03, last). The SMOKE_DV_OK and
# DREAM_READ_OK gates stay on res/. insert = FRONT of the shared GPU queue (after the running job), flock fd 9, temp + mv.
set -eu
WT=/home/dant123/Projects/sim/_scratch/wt-mixday
Q=/home/dant123/Projects/sim/research/queue

dv() { bash $WT/_scratch_dn/queue_lines.sh real; }
dd_lines() {
  dv | sed -e 's#--dream-nights rebuild #--dream-nights rebuild_dedup #' \
    -e 's#mkdir -p _scratch_dn/res #mkdir -p _scratch_dn/res_dd #' \
    -e 's#\(--out\|--json\|>\) _scratch_dn/res/#\1 _scratch_dn/res_dd/#g' \
    -e 's#_scratch_dn/res/DV_L#_scratch_dn/res_dd/DV_L#g' \
    -e 's#brain_data/_dn_DV_#brain_data/_dd_DV_#g' \
    -e "s#$WT/_scratch/weekly_dn_DVW_s42#$WT/brain_data/_dd_DVW_s42#"
}
contrast_line() {
  dv | sed -n 1p | sed -e 's#--dream-nights rebuild #--dream-nights rebuild_contrast #' \
    -e 's#mkdir -p _scratch_dn/res #mkdir -p _scratch_dn/res_dd #' \
    -e 's#\(--out\|>\) _scratch_dn/res/DV_L#\1 _scratch_dn/res_dd/DC_L#g' \
    -e 's#brain_data/_dn_DV_#brain_data/_dd_DC_#g'
}
all() { dd_lines; contrast_line; }
toks() { tr ' ' '\n' <<<"$1"; }

case "${1:-}" in
print) all ;;
diff)
  mapfile -t A < <(dv; dv | sed -n 1p)
  mapfile -t B < <(all)
  for i in "${!B[@]}"; do
    echo "== line $((i + 1)): tokens DV -> new =="
    diff <(toks "${A[$i]}") <(toks "${B[$i]}") || true
  done
  ;;
insert)
  LINES=$(all)
  (
    flock 9
    if grep -qF 'brain_data/_dd_' $Q/gpu.queue; then echo "already queued" >&2; exit 1; fi
    cp $Q/gpu.queue $Q/gpu.queue.before-dd-$(date +%m%d%H%M)
    tmp=$(mktemp $Q/.gpu.queue.dd.XXXXXX)
    { printf '%s\n' "$LINES"; cat $Q/gpu.queue; } > "$tmp"
    mv "$tmp" $Q/gpu.queue
  ) 9>$Q/.gpu_queue.lock
  { echo "# $(date -Is) stage dedup"; printf '%s\n' "$LINES"; } >> $WT/_scratch_dn/queue_inserted.txt
  ;;
*) echo "usage: $0 print|diff|insert" >&2; exit 2 ;;
esac
