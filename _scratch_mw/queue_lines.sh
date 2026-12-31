#!/usr/bin/env bash
# MW queue lines (MW_BARS.md). Prints them; `queue_lines.sh insert` puts them at the FRONT of the shared GPU queue.
set -euo pipefail
WT=/home/dant123/Projects/sim/_scratch/wt-mixday
QD=/home/dant123/Projects/sim/research/queue
PY=/home/dant123/Projects/sim/.venv/bin/python
lines() {
  local arm S KW
  for arm in mxr mxn; do
    for S in 42 102; do
      KW='{"dream_nights":"rebuild_mix"}'
      [ "$arm" = mxr ] && KW="{\"dream_nights\":\"rebuild_mix\",\"reader_path\":\"brain_data/_tu_reader2_g1l15_s$S\"}"
      printf '%s\n' "cd $WT && mkdir -p _scratch_mw/res && bash tools/mem_ok.sh 16 && bash tools/memcap.sh 16 -- $PY -u -m brain.eval.life_weekly --seed $S --split dev --model 1.5b --device cuda --brain-kw '$KW' --homes brain_data/_mw_${arm}_s$S --out _scratch_mw/res/${arm}_s$S > _scratch_mw/res/${arm}_s$S.log 2>&1"
    done
  done
}
if [ "${1:-}" = insert ]; then
  (
    flock 9
    if grep -q "brain_data/_mw_" "$QD/gpu.queue"; then echo "MW lines already queued: nothing done" >&2; exit 1; fi
    cp "$QD/gpu.queue" "$QD/gpu.queue.before-mw-1231"
    { lines; cat "$QD/gpu.queue"; } > "$QD/gpu.queue.mw.tmp"
    mv "$QD/gpu.queue.mw.tmp" "$QD/gpu.queue"
  ) 9>"$QD/.gpu_queue.lock"
else
  lines
fi
