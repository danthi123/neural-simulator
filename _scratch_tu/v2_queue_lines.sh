#!/usr/bin/env bash
# Reader v2 queue lines (bars: _scratch_tu/V2_BARS.md). Prints the lines in run order (train x2, weekly x6, C1 x12); insert into
# research/queue/gpu.queue (flock research/queue/.gpu_queue.lock fd 9; temp file + mv). One process per arm (the weekly merge is in place).
WT=/home/dant123/Projects/sim/_scratch/wt-mixday
PY=/home/dant123/Projects/sim/.venv/bin/python
G="cd $WT && bash tools/mem_ok.sh 16 && bash tools/memcap.sh 16 --"
KW='{"sleep_steps":480,"sleep_lr":0.0005,"sleep_kl_weight":3.0,"adapter_rank":8}'
for t in 42 102; do
  echo "$G env PYTHONPATH=. $PY -u _scratch_tu/train_reader_v2.py --model 1.5b --device cuda --seed $t --out brain_data/_tu_reader2_g1l15_s$t > _scratch_tu/res_v2/train_reader2_s$t.log 2>&1"
done
for t in 42 102; do
  for s in 42 102; do
    echo "$G $PY -u -m brain.eval.weekly --device cuda --model 1.5b --shared-sleep --seed $s --reader-path brain_data/_tu_reader2_g1l15_s$t --homes $WT/_scratch/weekly_v2_r${t}_s$s --out _scratch_tu/res_v2/weekly_v2r${t}_s$s.md > _scratch_tu/res_v2/weekly_v2r${t}_s$s.log 2>&1"
  done
done
for s in 42 102; do   # report only: v1 reader of training seed 102
  echo "$G $PY -u -m brain.eval.weekly --device cuda --model 1.5b --shared-sleep --seed $s --reader-path brain_data/_tu_reader_g1l15_s102 --homes $WT/_scratch/weekly_v1r102_s$s --out _scratch_tu/res_v2/weekly_v1r102_s$s.md > _scratch_tu/res_v2/weekly_v1r102_s$s.log 2>&1"
done
for t in 42 102; do
  for life in L-dev-03 L-dev-04 L-dev-05; do
    for s in 42 102; do
      o=_scratch_tu/res_v2/${life}_c1_g1l_v2r${t}_s$s
      echo "$G env PYTHONPATH=. $PY -u _scratch_uc/run_arms.py --mode c1 --life _scratch_data/lives/$life.json --model 1.5b --device cuda --seed $s --cps 7,14 --twins --brain-kw '$KW' --arm-suffix @g1l_v2r$t --reader brain_data/_tu_reader2_g1l15_s$t --out $o > $o.log 2>&1"
    done
  done
done
