#!/usr/bin/env bash
# Dream nights v2 queue lines for the workstation 3090 (design brain/research/2026-12-26-dream-nights-v2-design.md sections 7-8;
# round dir _scratch_dn, amendments _scratch_dn/AMENDMENTS.md). usage: queue_lines.sh smoke|real  (prints the lines in run order)
#   smoke: the 1.5B GPU smoke (L-dev-03, day 2; mechanics and the dream read, not a result); writes res/SMOKE_DV_OK
#   real : DV lives x3 (14 days, all four probe arms, --uu auto, cp copies, night log), the weekly DV-W, then S0. Each line runs only
#          if the smoke wrote SMOKE_DV_OK AND the hand read of 20 bank dreams wrote res/DREAM_READ_OK (risk R2, DREAM_READ.md).
# Inserted by _scratch_dn/insert.sh: AFTER the running job, BEFORE the remaining queue lines (flock fd 9, temp file + mv).
WT=/home/dant123/Projects/sim/_scratch/wt-mixday
PY=/home/dant123/Projects/sim/.venv/bin/python
RD=brain_data/_tu_reader2_g1l15_s42
s=42
P="cd $WT && mkdir -p _scratch_dn/res && bash tools/mem_ok.sh 16 && bash tools/memcap.sh 16 -- $PY -u"
LL="-m brain.eval.life_long --device cuda --model 1.5b --seed $s"
KW="--brain-kw '{\"reader_path\": \"$RD\"}'"
G="test -f $WT/_scratch_dn/res/SMOKE_DV_OK && test -f $WT/_scratch_dn/res/DREAM_READ_OK &&"
case "${1:-}" in
smoke)
  echo "$P $LL --life _scratch_data/lives/L-dev-03.json --max-days 2 --uu auto $KW --dream-nights rebuild --night-log --keep-cp-copies --arms intact,hippocampus-off --homes brain_data/_dn_smoke_DV --out _scratch_dn/res/smoke_DV_L-dev-03_s$s > _scratch_dn/res/smoke_DV_L-dev-03_s$s.log 2>&1 && touch _scratch_dn/res/SMOKE_DV_OK"
  ;;
real)
  for L in 03 04 05; do
    echo "$G $P $LL --life _scratch_data/lives/L-dev-$L.json --max-days 14 --uu auto $KW --dream-nights rebuild --night-log --keep-cp-copies --arms intact,hippocampus-off,consolidated-off,both-off --homes brain_data/_dn_DV_L-dev-${L}_s$s --out _scratch_dn/res/DV_L-dev-${L}_s$s > _scratch_dn/res/DV_L-dev-${L}_s$s.log 2>&1"
  done
  echo "$G $P -m brain.eval.weekly --device cuda --model 1.5b --shared-sleep --seed $s --reader-path $RD --dream-nights rebuild --homes $WT/_scratch/weekly_dn_DVW_s$s --out _scratch_dn/res/weekly_DVW_s$s.md > _scratch_dn/res/weekly_DVW_s$s.log 2>&1"
  echo "$G test -f $WT/_scratch_dn/res/DV_L-dev-03_s$s.json && test -f $WT/_scratch_dn/res/DV_L-dev-04_s$s.json && test -f $WT/_scratch_dn/res/DV_L-dev-05_s$s.json && $P _scratch_dn/s0_distill.py --device cuda --homes 'brain_data/_dn_DV_{life}_s$s' --json _scratch_dn/res/s0_DV_s$s.json > _scratch_dn/res/s0_DV_s$s.log 2>&1"
  ;;
*) echo "usage: $0 smoke|real" >&2; exit 2 ;;
esac
