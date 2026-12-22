#!/usr/bin/env bash
# Capability: Lifelong learning
# Record: brain/research/2026-12-22-growth-native-architecture-design.md (VALENCE-2 §9.3 + Amendment G)
# Expected-fail: Lifelong learning NOT-READY (brain/PREREQUISITES.md); added at commit time, after the run.
# VALENCE-2 Step 0 launcher (CPU only). Each job under its own memcap scope, nice 5, 4 arm jobs at a time.
set -u
WT=/home/dant123/Projects/sim/_scratch/wt-mixday
PY=/home/dant123/Projects/sim/.venv/bin/python
LOG=$WT/brain/experiments/results/valence2_step0/logs
cd "$WT"
export PYTHONPATH=$WT
job() {  # job <seed> <arm|base>
  local s=$1 a=$2
  if [ "$a" = enum ]; then
    while [ ! -f "$WT/brain/experiments/results/valence2_step0/raw/$s/full/ck_4000000.json" ]; do sleep 20; done
  fi
  if [ "$a" = base ]; then
    bash /home/dant123/Projects/sim/tools/memcap.sh 8 -- nice -n 5 $PY -m brain.experiments.valence2.run_step0 base --seed "$s" > "$LOG/base_$s.log" 2>&1
  else
    bash /home/dant123/Projects/sim/tools/memcap.sh 9 -- nice -n 5 $PY -m brain.experiments.valence2.run_step0 arm --seed "$s" --arm "$a" > "$LOG/${a}_$s.log" 2>&1
  fi
  echo "$(date +%T) done $s $a rc=$?" >> "$LOG/launcher.log"
}
export -f job
export WT PY LOG
( job 42 base; job 43 base ) &
printf '%s\n' "42 full" "43 full" "42 frozen_growth" "43 frozen_growth" "42 no_consume" "43 no_consume" \
  "42 greedy" "43 greedy" "42 no_merge" "43 no_merge" "42 shuffled" "43 shuffled" "42 enum" "43 enum" \
  | xargs -P 4 -L 1 bash -c 'job "$0" "$1"'
wait
echo "$(date +%T) ALL DONE" >> "$LOG/launcher.log"
