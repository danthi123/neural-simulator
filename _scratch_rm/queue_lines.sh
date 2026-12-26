#!/usr/bin/env bash
# RM queue lines for the workstation 3090 (bars: _scratch_rm/BARS.md). Prints the lines in run order; they are inserted AFTER the
# morning-gist (MG) lines of research/queue/gpu.queue (flock research/queue/.gpu_queue.lock fd 9; temp file + mv; never reorder).
# Two 1.5B GPU smokes first (day 2, not a read); every real line runs only if its smoke wrote its OK flag.
# RN = reader v2 s42 + natural reminding, RO = reader v2 s42 + oracle reminding at the UU pass (lives as R2).
# DN (default + natural) and its D rerun go to AWS (both arms of that comparison on one instance type); see aws_jobs_L*.txt.
WT=/home/dant123/Projects/sim/_scratch/wt-mixday
PY=/home/dant123/Projects/sim/.venv/bin/python
RD=brain_data/_tu_reader2_g1l15_s42
s=42
P="cd $WT && mkdir -p _scratch_rm/res && bash tools/mem_ok.sh 16 && bash tools/memcap.sh 16 -- $PY -u -m"
LL="brain.eval.life_long --device cuda --model 1.5b --seed $s"
KW="--brain-kw '{\"reader_path\": \"$RD\"}'"
echo "$P $LL --life _scratch_data/lives/L-dev-03.json --max-days 2 --uu auto $KW --remind-every-turn natural --arms intact,intact-noremind --homes brain_data/_rm_smoke_RN --out _scratch_rm/res/smoke_RN_L-dev-03_s$s > _scratch_rm/res/smoke_RN_L-dev-03_s$s.log 2>&1 && touch _scratch_rm/res/SMOKE_RN_OK"
echo "$P $LL --life _scratch_data/lives/L-dev-03.json --max-days 2 --uu auto $KW --remind-every-turn oracle --arms intact --homes brain_data/_rm_smoke_RO --out _scratch_rm/res/smoke_RO_L-dev-03_s$s > _scratch_rm/res/smoke_RO_L-dev-03_s$s.log 2>&1 && touch _scratch_rm/res/SMOKE_RO_OK"
for L in 03 04 05; do
  echo "test -f $WT/_scratch_rm/res/SMOKE_RN_OK && $P $LL --life _scratch_data/lives/L-dev-$L.json --max-days 14 --uu auto $KW --remind-every-turn natural --arms intact,intact-noremind,hippocampus-off --homes brain_data/_rm_RN_L-dev-${L}_s$s --out _scratch_rm/res/RN_L-dev-${L}_s$s > _scratch_rm/res/RN_L-dev-${L}_s$s.log 2>&1"
  echo "test -f $WT/_scratch_rm/res/SMOKE_RO_OK && $P $LL --life _scratch_data/lives/L-dev-$L.json --max-days 14 --uu auto $KW --remind-every-turn oracle --arms intact,intact-noremind --homes brain_data/_rm_RO_L-dev-${L}_s$s --out _scratch_rm/res/RO_L-dev-${L}_s$s > _scratch_rm/res/RO_L-dev-${L}_s$s.log 2>&1"
done
echo "test -f $WT/_scratch_rm/res/SMOKE_RN_OK && $P brain.eval.weekly --device cuda --model 1.5b --shared-sleep --seed $s --reader-path $RD --remind-every-turn natural --homes $WT/_scratch/weekly_rm_RN_s$s --out _scratch_rm/res/weekly_RN_s$s.md > _scratch_rm/res/weekly_RN_s$s.log 2>&1"
echo "test -f $WT/_scratch_rm/res/SMOKE_RN_OK && $P brain.eval.weekly --device cuda --model 1.5b --shared-sleep --seed $s --remind-every-turn natural --homes $WT/_scratch/weekly_rm_DN_s$s --out _scratch_rm/res/weekly_DN_s$s.md > _scratch_rm/res/weekly_DN_s$s.log 2>&1"
