#!/usr/bin/env bash
# CS queue lines (bars: _scratch_cs/BARS.md). Prints the lines in run order; insert into research/queue/gpu.queue
# (flock research/queue/.gpu_queue.lock fd 9; temp file + mv). One process per run (the reader merge is in place); memcap 16.
# RC = reader v2 s42 + --carry-state, DC = default + --carry-state (5 probe arms incl. intact-birth), R2 = reader v2 s42 reset.
# D reset is reused from _scratch_tu/res_d3b/D_L-dev-0{3,4,5}_s42.json (harness unchanged since its code_commit d00ad4079).
WT=/home/dant123/Projects/sim/_scratch/wt-mixday
PY=/home/dant123/Projects/sim/.venv/bin/python
RD=brain_data/_tu_reader2_g1l15_s42
ARMS5=intact,intact-birth,hippocampus-off,consolidated-off,both-off
s=42
for L in 03 04 05; do
  for arm in RC DC R2; do
    kw=""; fl=""
    [ $arm != DC ] && kw=" --brain-kw '{\"reader_path\": \"$RD\"}'"
    [ $arm != R2 ] && fl=" --carry-state --arms $ARMS5"
    echo "cd $WT && mkdir -p _scratch_cs/res && bash tools/mem_ok.sh 16 && bash tools/memcap.sh 16 -- $PY -u -m brain.eval.life_long --device cuda --model 1.5b --seed $s --life _scratch_data/lives/L-dev-$L.json --max-days 14 --uu auto$kw$fl --homes brain_data/_cs_${arm}_L-dev-${L}_s${s} --out _scratch_cs/res/${arm}_L-dev-${L}_s${s} > _scratch_cs/res/${arm}_L-dev-${L}_s${s}.log 2>&1"
  done
done
for arm in RC DC; do
  kw=" --carry-state"; [ $arm = RC ] && kw=" --reader-path $RD --carry-state"
  echo "cd $WT && mkdir -p _scratch_cs/res && bash tools/mem_ok.sh 16 && bash tools/memcap.sh 16 -- $PY -u -m brain.eval.weekly --device cuda --model 1.5b --shared-sleep --seed $s$kw --homes $WT/_scratch/weekly_cs_${arm}_s${s} --out _scratch_cs/res/weekly_${arm}_s${s}.md > _scratch_cs/res/weekly_${arm}_s${s}.log 2>&1"
done
