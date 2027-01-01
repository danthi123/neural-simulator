#!/usr/bin/env bash
# Waiter for the branch R stage 1/2/4 lines (armR_stage124.txt). Exit 0 with LANDED when every log exists and no
# _armR_ job is queued or running. A log exists from job start, so both conditions are needed.
cd /home/dant123/Projects/sim/_scratch/wt-mixday || exit 2
Q=/home/dant123/Projects/sim/research/queue
LOGS="_scratch_mw/armR/on_dev_s43.log _scratch_mw/armR/on_dev_s44.log _scratch_mw/armR/on_dev_s100.log _scratch_mw/armR/on_dev_s101.log _scratch_mw/armR/off_dev_s42.log _scratch_mw/armR/off_dev_s43.log _scratch_mw/armR/off_dev_s44.log _scratch_mw/armR/off_dev_s100.log _scratch_mw/armR/off_dev_s101.log _scratch_mw/armR/off_dev_s102.log _scratch_mw/armR/weekly_on_s42.log _scratch_mw/armR/weekly_off_s42.log _scratch_mw/armR/weekly_on_s43.log _scratch_mw/armR/weekly_off_s43.log _scratch_mw/armR/weekly_on_s44.log _scratch_mw/armR/weekly_off_s44.log _scratch_mw/armR/weekly_on_s100.log _scratch_mw/armR/weekly_off_s100.log _scratch_mw/armR/weekly_on_s101.log _scratch_mw/armR/weekly_off_s101.log _scratch_mw/armR/weekly_on_s102.log _scratch_mw/armR/weekly_off_s102.log _scratch_mw/armR/shuf_dev_s42.log _scratch_mw/armR/shuf_dev_s43.log _scratch_mw/armR/shuf_dev_s44.log _scratch_mw/armR/shuf_dev_s100.log _scratch_mw/armR/shuf_dev_s101.log _scratch_mw/armR/shuf_dev_s102.log"
while true; do
  missing=0
  for f in $LOGS; do [ -f "$f" ] || missing=$((missing+1)); done
  if [ "$missing" = 0 ] && ! cat "$Q/gpu.queue" "$Q/gpu.running" 2>/dev/null | grep -q '_armR_'; then echo LANDED; exit 0; fi
  sleep 60
done
