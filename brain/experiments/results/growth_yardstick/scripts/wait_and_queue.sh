#!/bin/bash
# poll mem_ok every 60 s; queue the given script on the GPU queue once host RAM allows
NEED=$1; SCRIPT=$2
until bash /home/dant123/Projects/sim/tools/mem_ok.sh $NEED >/dev/null 2>&1; do sleep 60; done
bash /home/dant123/Projects/sim/tools/gpu_queue.sh add "cd /home/dant123/Projects/sim/_scratch/wt-mixday && bash tools/memcap.sh $NEED -- bash $SCRIPT"
date > ${SCRIPT}.queued
