#!/usr/bin/env bash
# D3-B queue lines (bars: _scratch_tu/D3_BARS.md section B). Prints the lines in run order; insert them into research/queue/gpu.queue after the running job
# (flock research/queue/.gpu_queue.lock fd 9; temp file + mv). WT is the worktree; every job is memcap 16 and one process per arm (the merge is in place).
WT=/home/dant123/Projects/sim/_scratch/wt-mixday
PY=/home/dant123/Projects/sim/.venv/bin/python
RD=brain_data/_tu_reader_g1l15
echo "cd $WT && mkdir -p _scratch_tu/res && bash tools/mem_ok.sh 16 && bash tools/memcap.sh 16 -- $PY -u _scratch_tu/merge_equiv.py --model 1.5b --device cuda --reader $RD --out _scratch_tu/res/d3b_merge_equiv_g1l15 > _scratch_tu/res/d3b_merge_equiv_g1l15.log 2>&1"
for s in 42 102; do
  for L in 03 04 05; do
    for arm in R D; do
      kw=""; [ $arm = R ] && kw=" --brain-kw '{\"reader_path\": \"$RD\"}'"
      echo "cd $WT && mkdir -p _scratch_tu/res_d3b && bash tools/mem_ok.sh 16 && bash tools/memcap.sh 16 -- $PY -u -m brain.eval.life_long --device cuda --model 1.5b --seed $s --life _scratch_data/lives/L-dev-$L.json --max-days 14 --uu auto$kw --homes brain_data/_d3b_${arm}_L-dev-${L}_s${s} --out _scratch_tu/res_d3b/${arm}_L-dev-${L}_s${s} > _scratch_tu/res_d3b/${arm}_L-dev-${L}_s${s}.log 2>&1"
    done
  done
done
for s in 42 102; do
  for arm in R D; do
    kw=""; [ $arm = R ] && kw=" --reader-path $RD"
    echo "cd $WT && mkdir -p _scratch_tu/res_d3b && bash tools/mem_ok.sh 16 && bash tools/memcap.sh 16 -- $PY -u -m brain.eval.weekly --device cuda --model 1.5b --shared-sleep --seed $s$kw --homes $WT/_scratch/weekly_d3b_${arm}_s${s} --out _scratch_tu/res_d3b/weekly_${arm}_s${s}.md > _scratch_tu/res_d3b/weekly_${arm}_s${s}.log 2>&1"
  done
done
