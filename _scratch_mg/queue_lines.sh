#!/usr/bin/env bash
# MG queue lines (bars: _scratch_mg/BARS.md). Prints the lines in run order; insert into research/queue/gpu.queue
# (flock research/queue/.gpu_queue.lock fd 9; temp file + mv). One process per run (the reader merge is in place); memcap 16.
# RG = reader v2 s42 + --morning-gist, DG = default + --morning-gist (5 probe arms incl. intact-nogist).
# R2 (reader v2 reset) and D (default reset) are reused: _scratch_cs/res/R2_*, _scratch_tu/res_d3b/D_* (harness unchanged, switch byte-identical off).
WT=/home/dant123/Projects/sim/_scratch/wt-mixday
PY=/home/dant123/Projects/sim/.venv/bin/python
RD=brain_data/_tu_reader2_g1l15_s42
ARMS5=intact,intact-nogist,hippocampus-off,consolidated-off,both-off
s=42
P="cd $WT && mkdir -p _scratch_mg/res && bash tools/mem_ok.sh 16 && bash tools/memcap.sh 16 -- $PY -u -m"
# GPU smoke first (1.5B mechanics + first gists, day 2, not a read)
echo "$P brain.eval.life_long --device cuda --model 1.5b --seed $s --life _scratch_data/lives/L-dev-03.json --max-days 2 --uu auto --brain-kw '{\"reader_path\": \"$RD\"}' --morning-gist --arms intact,intact-nogist --homes brain_data/_mg_smoke_RG --out _scratch_mg/res/smoke_RG_L-dev-03_s$s > _scratch_mg/res/smoke_RG_L-dev-03_s$s.log 2>&1"
for L in 03 04 05; do
  for arm in RG DG; do
    kw=""; [ $arm = RG ] && kw=" --brain-kw '{\"reader_path\": \"$RD\"}'"
    echo "$P brain.eval.life_long --device cuda --model 1.5b --seed $s --life _scratch_data/lives/L-dev-$L.json --max-days 14 --uu auto$kw --morning-gist --arms $ARMS5 --homes brain_data/_mg_${arm}_L-dev-${L}_s${s} --out _scratch_mg/res/${arm}_L-dev-${L}_s${s} > _scratch_mg/res/${arm}_L-dev-${L}_s${s}.log 2>&1"
  done
done
for arm in RG DG; do
  kw=" --morning-gist"; [ $arm = RG ] && kw=" --reader-path $RD --morning-gist"
  echo "$P brain.eval.weekly --device cuda --model 1.5b --shared-sleep --seed $s$kw --homes $WT/_scratch/weekly_mg_${arm}_s${s} --out _scratch_mg/res/weekly_${arm}_s${s}.md > _scratch_mg/res/weekly_${arm}_s${s}.log 2>&1"
done
