#!/bin/bash
Q=/home/dant123/Projects/sim/research/queue
while true; do
  n=0; for l in L-dev-03 L-dev-04 L-dev-05; do [ -f _scratch_st/res/STACK_${l}_s42.log ] && n=$((n+1)); done
  busy=$(cat $Q/gpu.queue $Q/gpu.running $Q/gpu.queue.running 2>/dev/null | grep -c stack_screen)
  if [ "$n" = 3 ] && [ "$busy" = 0 ]; then echo LANDED; exit 0; fi
  sleep 60
done
