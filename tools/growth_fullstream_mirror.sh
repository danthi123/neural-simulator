#!/usr/bin/env bash
# growth_fullstream_mirror.sh -- off-Claude loop: every ~10 min mirror new growth-search candidates (_scratch_gs/g<N>/c<k>.py,
# N>=6, smoke-ran or 16M result present) onto AWS as full-stream seed-42 jobs via tools/aws_growth_batch.sh, pull them to
# _scratch_gs/fill/<cand>_full_s42.{json,done}, rerun _scratch_gs/fullstream.py (-> FULLSTREAM.md). Logic: growth_fullstream_mirror.py.
#   bash tools/growth_fullstream_mirror.sh dry-run   # one pass, no AWS calls: eligible candidates + `plan` output
#   bash tools/growth_fullstream_mirror.sh start     # nohup loop under tools/memcap.sh 1 (pid in research/queue/growth_mirror.pid)
#   bash tools/growth_fullstream_mirror.sh status    # pid + state json + log tail
#   bash tools/growth_fullstream_mirror.sh stop      # touch STOP file (no new launches; running batches still get pulled by a
#                                                    #   later `start`) AND kill the loop by PID
#   bash tools/growth_fullstream_mirror.sh once      # one real cycle in the foreground
# Guards: aws_budget.sh check before every launch; <=4 project instances (aws_growth_batch.sh enforces, and we size K to the
# free slots); hard daily job cap MIRROR_DAILY_JOBS (24, state file research/queue/growth_mirror_state.json); STOP file
# research/queue/growth_mirror.STOP; log research/queue/growth_mirror.log. Type g5.2xlarge (count tables exceed the g5.xlarge's RAM).
# Env: MIRROR_MIN_GEN (6) MIRROR_DAILY_JOBS (24) MIRROR_GROUP_MAX (6) MIRROR_GROUP_WAIT_MIN (15) AWS_GROWTH_TYPE MIRROR_INTERVAL_MIN (10).
set -uo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd); cd "$ROOT" || exit 1
PYTHON=${PYTHON:-/home/dant123/Projects/sim/.venv/bin/python}; export PYTHON
Q=research/queue; PIDF=$Q/growth_mirror.pid; STOPF=$Q/growth_mirror.STOP
case "${1:-status}" in
dry-run) "$PYTHON" tools/growth_fullstream_mirror.py dry-run ;;
once)    "$PYTHON" tools/growth_fullstream_mirror.py once ;;
start)
  rm -f "$STOPF"
  if [ -f "$PIDF" ] && kill -0 "$(cat "$PIDF")" 2>/dev/null; then echo "already running pid $(cat "$PIDF")"; exit 0; fi
  nohup bash tools/memcap.sh 1 -- "$PYTHON" -u tools/growth_fullstream_mirror.py loop --interval-min "${MIRROR_INTERVAL_MIN:-10}" \
    > "$Q/growth_mirror.out" 2>&1 < /dev/null &
  echo $! > "$PIDF"; echo "started (pid $(cat "$PIDF")); log $Q/growth_mirror.log" ;;
stop)
  touch "$STOPF"
  if [ -f "$PIDF" ]; then P=$(cat "$PIDF"); kill "$P" 2>/dev/null && echo "killed wrapper pid $P"; pkill -P "$P" 2>/dev/null; rm -f "$PIDF"; fi
  echo "STOP file set ($STOPF); remove it (or run start) to resume. Live AWS instances self-stop; pull with: bash tools/aws_growth_batch.sh pull <batch>" ;;
status)
  [ -f "$PIDF" ] && kill -0 "$(cat "$PIDF")" 2>/dev/null && echo "running pid $(cat "$PIDF")" || echo "not running"
  [ -f "$STOPF" ] && echo "STOP file present"
  "$PYTHON" tools/growth_fullstream_mirror.py status | head -60; tail -15 "$Q/growth_mirror.log" 2>/dev/null ;;
*) echo "usage: $0 {dry-run|start|stop|status|once}"; exit 2 ;;
esac
