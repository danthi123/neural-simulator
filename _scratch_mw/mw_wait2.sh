#!/bin/bash
Q=/home/dant123/Projects/sim/research/queue
while true; do
  n=0; for a in mxr_s42 mxr_s102 mxn_s42 mxn_s102 plain_s42 plain_s102 rdr_s42 rdr_s102; do [ -f _scratch_mw/res/$a.log ] && n=$((n+1)); done
  busy=$(cat $Q/gpu.queue $Q/gpu.running $Q/gpu.queue.running 2>/dev/null | grep -c '_mw_')
  if [ "$n" = 8 ] && [ "$busy" = 0 ]; then echo LANDED; exit 0; fi
  sleep 60
done
