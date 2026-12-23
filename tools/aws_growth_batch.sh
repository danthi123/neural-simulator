#!/usr/bin/env bash
# aws_growth_batch.sh -- run N growth-yardstick jobs (brain/experiments/growth_yardstick.py) on up to K parallel AWS
# GPU instances (default g5.xlarge, K = min(4, ceil(N/2))), each instance running its share SERIALLY and stopping
# itself, then pull the results back to the EXACT local --out paths the jobs name: <out>.json (with meta.where_ran:
# instance id/type/AMI/brain batch/commit), <out>.json.log, <out>.json.partial and <out>.done ("rc=N", like the fill
# scripts; "rc=aws_lost" if the instance is gone and the job never ended). The local 3090 runs one job at a time;
# this is the parallel lane (owner 12-22 "we need faster progress").
#
#   bash tools/aws_growth_batch.sh plan   <jobs.txt>            # dry run: split + job lines + uploads, no AWS calls
#   bash tools/aws_growth_batch.sh launch <jobs.txt> [batch]    # gated: budget check, <= 4 running, worst case <= cap
#   bash tools/aws_growth_batch.sh status [batch]               # per instance state + run.log tail, jobs pulled
#   bash tools/aws_growth_batch.sh pull   [batch]               # copy finished jobs home (idempotent); terminates an
#                                                               # instance once its jobs are all done
#   bash tools/aws_growth_batch.sh watch  [batch]               # pull every AWS_GROWTH_POLL_MIN (5) until complete
#   bash tools/aws_growth_batch.sh terminate [batch]            # emergency: terminate every live instance (pull first!)
# [batch] defaults to the newest batch under _scratch/aws_growth/.
#
# Jobs file, one per line ("#" comments; shell quoting as in the fill scripts):
#   <out_json_abs_path> <plugin_py_abs_path or -> <growth_yardstick args...>
#   /abs/wt/_scratch_gs/fill/g4c4_full_s42.json /abs/wt/_scratch_gs/g4/c4.py net --arm plugin \
#       --plugin-kw '{"rep": 1.0}' --data _scratch_gy/data.npz --seed 42 --fork 1
# Paths in args are relative to this worktree (as the fill scripts, which cd here) or absolute under it. --out and
# --plugin come from the columns. --plugin-kw is re-serialised as compact JSON (the node runner splits on spaces).
#
# REUSES tools/aws_brain_batch.sh (one instance per AWS_BRAIN_STATE file in research/queue/, so aws_budget/idle-stop
# see them like any brain batch): its launch makes the SG/instance (stop on shutdown), arms the dead-man BEFORE any
# job, provisions (/opt/pytorch, asserts CUDA), and its pull/terminate do the rest. What ships per instance:
#   - code: git archive HEAD ':(glob)brain/**/*.py' (8 MB; AWS_BRAIN_CODE_PATHSPEC) -- launch refuses if brain/ has
#     uncommitted changes (AWS_GROWTH_ALLOW_DIRTY=1 overrides), because HEAD is what ships;
#   - plugins: every *.py under each plugin's top-level directory (e.g. all of _scratch_gs/**.py: c4.py loads
#     ../g3/mixcore.py), staged in _scratch/aws_growth/<batch>/stage/ and rsynced (AWS_BRAIN_UPLOAD);
#   - data: each --data file (+ .json), and ts.npz (+ .json) when a job has --shift-tokens: ONCE per instance by
#     rsync over SSH (AWS_BRAIN_UPLOAD; no S3, no IAM role needed). 338 MB + 16 MB per instance.
# On the instance the relative tree sits under ~/brainv2/code (the runner's cwd), so relative paths and plugin
# sibling imports resolve as they do here. Every job gets --device cuda. A tiny preflight job (the instance's first
# job at --max-tokens 100000, +50000 shift tokens if it shifts) runs first on each instance so a CUDA/torch problem
# shows in minutes (k<k>_preflight.log in the pulled results dir; AWS_GROWTH_PREFLIGHT=0 skips it).
#
# Safety (always on): refuse unless tools/aws_budget.sh check passes; refuse if pending+running project instances
# + this batch would exceed 4 (K shrinks to the free slots; 0 free = refuse); refuse if the worst case (every
# dead-man fires) plus today's spend exceeds AWS_DAILY_CAP_USD (50). Dead-man per instance = 20 + 5 (preflight) +
# 1.25 x its estimated minutes (AWS_GROWTH_FULL_MIN 90 per full-stream job, AWS_GROWTH_SCREEN_MIN 30 per job with
# --max-tokens <= 32M), capped at 720; AWS_GROWTH_MAX_MIN overrides. AWS_GROWTH_GRACE_MIN (20) keeps an instance up
# after its jobs so `pull`/`watch` copies results without a restart (a stopped g5 cannot always restart).
# The last 5 min of that grace refuse SSH (systemd writes /run/nologin 5 min before a scheduled shutdown), so keep
# GRACE >= POLL + 5. Smoke 12-23: A10G ran tfm_small at 1.4-1.5x the 3090's s/Mtok; NLL matched within 0.006 nats. A launch
# that fails before its jobs start is terminated at once (no results to keep).
# Env: AWS_GROWTH_K, AWS_GROWTH_TYPE (g5.xlarge), AWS_GROWTH_AMI (pin; default the newest "Deep Learning OSS Nvidia
# Driver AMI GPU PyTorch 2.11 (Ubuntu 24.04)", the local torch 2.11), AWS_GROWTH_OVERWRITE=1 (allow out paths that
# already exist locally), and test hooks AWS_GROWTH_{ROOT,DIR,RESULTS_ROOT,STATE_DIR,BRAIN_TOOL,BUDGET_TOOL}.
set -uo pipefail
REGION="${AWS_REGION:-us-east-1}"
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd); cd "$ROOT" || exit 1
LROOT="${AWS_GROWTH_ROOT:-$ROOT}"                                  # local root the job paths are mapped against
GDIR="${AWS_GROWTH_DIR:-$ROOT/_scratch/aws_growth}"
RESULTS_ROOT="${AWS_GROWTH_RESULTS_ROOT:-$ROOT/_scratch/brainv2/aws}"   # where aws_brain_batch.sh pull puts <batch>/
STATE_DIR="${AWS_GROWTH_STATE_DIR:-$ROOT/research/queue}"
BRAIN_TOOL="${AWS_GROWTH_BRAIN_TOOL:-$ROOT/tools/aws_brain_batch.sh}"
BUDGET_TOOL="${AWS_GROWTH_BUDGET_TOOL:-$ROOT/tools/aws_budget.sh}"
PY="${PYTHON:-python3}"
LIB="$ROOT/tools/aws_growth_lib.py"
TYPE="${AWS_GROWTH_TYPE:-g5.xlarge}"
MAXI=4                                                                # hard: at most 4 instances running at once
CAP="${AWS_DAILY_CAP_USD:-50}"
GRACE="${AWS_GROWTH_GRACE_MIN:-20}"
AMI_FILTER="Deep Learning OSS Nvidia Driver AMI GPU PyTorch 2.11 (Ubuntu 24.04)*"
CODE_SPEC=':(glob)brain/**/*.py'

bdir_of() {   # batch name -> dir; default the newest manifest
  if [ -n "${1:-}" ]; then echo "$GDIR/$1"; return; fi
  ls -1td "$GDIR"/*/ 2>/dev/null | while read -r d; do [ -f "$d/manifest.json" ] && { echo "${d%/}"; break; }; done
}
need_bdir() { [ -n "$BD" ] && [ -f "$BD/manifest.json" ] || { echo "⛔ no growth batch found (${BD:-none})"; exit 1; }; }

do_pull() {
  while IFS=$'\t' read -r k sf _jf _mm _up; do
    [ -f "$sf" ] || continue
    echo "[aws-growth] k$k: pull"
    AWS_BRAIN_STATE="$sf" bash "$BRAIN_TOOL" pull 2>&1 | sed "s/^/  [k$k] /"
  done < <("$PY" "$LIB" instances --bdir "$BD")
  "$PY" "$LIB" collect --bdir "$BD" --results-root "$RESULTS_ROOT"
}

case "${1:-status}" in
plan)
  JOBS="${2:?usage: aws_growth_batch.sh plan <jobs.txt>}"
  BD="$GDIR/plan-$(date +%Y%m%d-%H%M%S)-$$"
  "$PY" "$LIB" plan "$JOBS" --root "$LROOT" --bdir "$BD" --batch "$(basename "$BD")" ${AWS_GROWTH_K:+--k "$AWS_GROWTH_K"} \
    --max-instances "$MAXI" --type "$TYPE" --full-min "${AWS_GROWTH_FULL_MIN:-90}" --screen-min "${AWS_GROWTH_SCREEN_MIN:-30}" \
    --preflight "${AWS_GROWTH_PREFLIGHT:-1}" ${AWS_GROWTH_MAX_MIN:+--max-min "$AWS_GROWTH_MAX_MIN"} --grace-min "$GRACE" \
    --cap "$CAP" --state-dir "$BD" --allow-existing "${AWS_GROWTH_OVERWRITE:-0}" || exit 1
  for f in "$BD"/jobs_k*.txt; do echo "== $f"; cat "$f"; done
  "$PY" "$LIB" instances --bdir "$BD" | awk -F'\t' '{print "== k"$1" uploads: "$5}'
  ;;
launch)
  JOBS="${2:?usage: aws_growth_batch.sh launch <jobs.txt> [batch-name]}"
  BATCH="${3:-growth-$(date +%Y%m%d-%H%M%S)}"
  [[ "$BATCH" =~ ^[A-Za-z0-9._-]+$ ]] || { echo "⛔ batch name must be [A-Za-z0-9._-]"; exit 1; }
  BD="$GDIR/$BATCH"
  [ -e "$BD/manifest.json" ] && { echo "⛔ batch $BATCH already exists ($BD)"; exit 1; }
  if [ "${AWS_GROWTH_ALLOW_DIRTY:-0}" != 1 ] && [ -n "$(git -C "$ROOT" status --porcelain -- brain)" ]; then
    echo "⛔ brain/ has uncommitted changes; HEAD is what ships (commit, or AWS_GROWTH_ALLOW_DIRTY=1)"; exit 1
  fi
  # Always-on safety 1: the daily cap gate.
  BUD=$(bash "$BUDGET_TOOL" check "$TYPE" 2>&1); brc=$?; echo "$BUD"
  [ $brc -eq 0 ] || { echo "⛔ refused by tools/aws_budget.sh (daily cap)"; exit 1; }
  SPEND=$(printf '%s\n' "$BUD" | grep -o 'spend_today≈\$[0-9.]*' | head -1 | tr -dc '0-9.')
  [ -n "$SPEND" ] || { echo "⛔ could not read today's spend from aws_budget.sh check"; exit 1; }
  # Always-on safety 2: at most 4 project instances pending/running, this batch included.
  DJ=$(aws ec2 describe-instances --region "$REGION" --filters "Name=instance-state-name,Values=pending,running" --output json) \
    || { echo "⛔ describe-instances failed; refusing"; exit 1; }
  NRUN=$(printf '%s' "$DJ" | "$PY" "$ROOT/tools/aws_cost_lib.py" project-ids | grep -c .)
  FREE=$((MAXI - NRUN))
  [ "$FREE" -ge 1 ] || { echo "⛔ $NRUN project instances already pending/running (max $MAXI); refusing"; exit 1; }
  AMI="${AWS_GROWTH_AMI:-$(aws ec2 describe-images --region "$REGION" --owners amazon \
    --filters "Name=name,Values=$AMI_FILTER" "Name=state,Values=available" \
    --query 'sort_by(Images,&CreationDate)[-1].ImageId' --output text)}"
  [[ "$AMI" == ami-* ]] || { echo "⛔ no AMI matching '$AMI_FILTER' (pin one with AWS_GROWTH_AMI)"; exit 1; }
  # Always-on safety 3 (inside plan): worst case of every dead-man firing + today's spend <= cap.
  "$PY" "$LIB" plan "$JOBS" --root "$LROOT" --bdir "$BD" --batch "$BATCH" ${AWS_GROWTH_K:+--k "$AWS_GROWTH_K"} \
    --max-instances "$FREE" --type "$TYPE" --full-min "${AWS_GROWTH_FULL_MIN:-90}" --screen-min "${AWS_GROWTH_SCREEN_MIN:-30}" \
    --preflight "${AWS_GROWTH_PREFLIGHT:-1}" ${AWS_GROWTH_MAX_MIN:+--max-min "$AWS_GROWTH_MAX_MIN"} --grace-min "$GRACE" \
    --spend-today "$SPEND" --cap "$CAP" --state-dir "$STATE_DIR" --allow-existing "${AWS_GROWTH_OVERWRITE:-0}" \
    --git-head "$(git -C "$ROOT" rev-parse HEAD)" --ami "$AMI" --region "$REGION" \
    || { rm -rf "$BD"; exit 1; }
  echo "[aws-growth] batch $BATCH: $NRUN project instance(s) already up, AMI $AMI, type $TYPE; launching"
  declare -A PID
  while IFS=$'\t' read -r k sf jf mm up; do
    [ -e "$sf" ] && { echo "⛔ k$k: state file $sf already exists; skipping"; continue; }
    AWS_BRAIN_STATE="$sf" AWS_BRAIN_MAX_MIN="$mm" AWS_BRAIN_GRACE_MIN="$GRACE" AWS_BRAIN_UPLOAD="$up" \
      AWS_BRAIN_AMI="$AMI" AWS_BRAIN_AMI_RECORD=1 AWS_BRAIN_CODE_PATHSPEC="$CODE_SPEC" AWS_REGION="$REGION" \
      bash "$BRAIN_TOOL" launch "$jf" "$TYPE" > "$BD/launch_k$k.log" 2>&1 < /dev/null &
    PID[$k]=$!
    # Stagger: the next launch (and its own budget check) starts once this one has its instance recorded.
    for _ in $(seq 1 120); do [ -f "$sf" ] && break; kill -0 "${PID[$k]}" 2>/dev/null || break; sleep 2; done
    echo "[aws-growth] k$k: launching ($(sed -n 's/^instance=//p' "$sf" 2>/dev/null | grep . || echo 'no instance yet'))"
  done < <("$PY" "$LIB" instances --bdir "$BD")
  OK=0
  while IFS=$'\t' read -r k sf _jf _mm _up; do
    [ -n "${PID[$k]:-}" ] || continue
    wait "${PID[$k]}"; rc=$?
    if [ $rc -eq 0 ] && grep -q "running .* job(s)" "$BD/launch_k$k.log"; then
      OK=$((OK + 1)); echo "[aws-growth] k$k: $(grep 'running .* job(s)' "$BD/launch_k$k.log" | tail -1)"
    else
      echo "⛔ k$k: launch failed (rc $rc); tail of $BD/launch_k$k.log:"; tail -5 "$BD/launch_k$k.log" | sed 's/^/    /'
      if [ -f "$sf" ]; then   # its jobs never started: nothing to keep; terminate so pull never restarts it
        AWS_BRAIN_STATE="$sf" bash "$BRAIN_TOOL" terminate 2>&1 | sed "s/^/  [k$k] /"
      fi
    fi
  done < <("$PY" "$LIB" instances --bdir "$BD")
  "$PY" "$LIB" record --bdir "$BD"
  echo "[aws-growth] $OK instance(s) running batch $BATCH. Next: bash tools/aws_growth_batch.sh watch $BATCH (or pull)"
  [ "$OK" -ge 1 ] || exit 1
  ;;
status)
  BD=$(bdir_of "${2:-}"); need_bdir
  while IFS=$'\t' read -r k sf _jf _mm _up; do
    if [ -f "$sf" ]; then echo "k$k: $(AWS_BRAIN_STATE="$sf" bash "$BRAIN_TOOL" status 2>&1 | tr '\n' ' ')"
    else echo "k$k: gone (terminated or never launched)"; fi
  done < <("$PY" "$LIB" instances --bdir "$BD")
  "$PY" "$LIB" summary --bdir "$BD"
  ;;
pull)
  BD=$(bdir_of "${2:-}"); need_bdir
  do_pull
  ;;
watch)
  BD=$(bdir_of "${2:-}"); need_bdir
  END=$(( $(date +%s) + ${AWS_GROWTH_WATCH_MAX_H:-24} * 3600 ))
  while :; do
    OUT=$(do_pull 2>&1); echo "$(date '+%F %T')"; echo "$OUT"
    echo "$OUT" | grep -q -- "-- COMPLETE" && { echo "[aws-growth] batch $(basename "$BD") complete"; break; }
    echo "$OUT" | grep -q " 0 instance(s) live" && { echo "[aws-growth] no live instances left; stopping the watch"; break; }
    [ "$(date +%s)" -lt "$END" ] || { echo "[aws-growth] watch timed out"; break; }
    sleep $(( ${AWS_GROWTH_POLL_MIN:-5} * 60 ))
  done
  ;;
terminate)
  BD=$(bdir_of "${2:-}"); need_bdir
  while IFS=$'\t' read -r k sf _jf _mm _up; do
    [ -f "$sf" ] && AWS_BRAIN_STATE="$sf" bash "$BRAIN_TOOL" terminate 2>&1 | sed "s/^/  [k$k] /"
  done < <("$PY" "$LIB" instances --bdir "$BD")
  "$PY" "$LIB" collect --bdir "$BD" --results-root "$RESULTS_ROOT"
  ;;
*) echo "usage: aws_growth_batch.sh {plan <jobs>|launch <jobs> [batch]|status [batch]|pull [batch]|watch [batch]|terminate [batch]}"; exit 2 ;;
esac
