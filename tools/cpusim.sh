#!/usr/bin/env bash
# cpusim.sh: run one CPU exploration sim in a shared, globally capped pool. Agents MUST use this instead of
# launching their own parallel jobs (2026-12-22 global OOM: 6 agents x several 2.5 GB sims killed the Claude session).
#   tools/cpusim.sh <max_gb> -- <command...>
# - waits for a free slot: the mini PCs first (pool40 x3, pool41 x2, pool42 x2), then the workstation (5 slots);
# - workstation: nice 10, 3 BLAS threads, inside jobs-cpusim.slice (14 GB TOTAL for all sims; the largest dies first);
# - mini PC (12-23, owner OK): the design dir the command names (_scratch_arch/hybrid/<d> or _scratch_gs/<d>) plus all
#   small code is rsynced to the node, the command runs there under a per-sim MemoryMax scope inside a mount namespace
#   that maps the node mirror onto /home/dant123/Projects/sim (so absolute paths in code still work), then the design
#   dir is rsynced back (--update, files <= 300 MB). Import/syntax errors there fall back to a local run.
#   Remote is skipped when: no design dir is named, cwd is outside the worktree, the design dir is too big for the node,
#   or CPUSIM_REMOTE=0.
# - per-sim cap <max_gb> (at most 6).
set -uo pipefail
GB="${1:?usage: tools/cpusim.sh <max_gb> -- <command...>}"; shift
[ "${1:-}" = "--" ] && shift
[ "$GB" -gt 6 ] 2>/dev/null && { echo "[cpusim] per-sim cap $GB > 6 GB refused" >&2; exit 2; }
DIR="$(cd "$(dirname "$0")" && pwd)"
WT="${CPUSIM_WT:-$(dirname "$DIR")}"
LOCKD="${CPUSIM_LOCKDIR:-/home/dant123/Projects/sim/research/queue/cpusim_slots}"; mkdir -p "$LOCKD"
N="${CPUSIM_SLOTS:-5}"
REMOTE="${CPUSIM_REMOTE:-1}"
# node:slots:max design-dir MB (pool41/42 have ~20 GB free disk)
NODES="${CPUSIM_NODES:-pool40:3:20000 pool41:2:2500 pool42:2:2500}"
SSH="ssh -o BatchMode=yes -o ConnectTimeout=8 -o ServerAliveInterval=30"
MIR=/home/node/wsmirror
NPY=/home/node/derisk-pool/sim/.venv

# design dir named by the command (relative to the worktree)
CMDSTR="$*"
DD="$(grep -oE '(_scratch_arch/hybrid|_scratch_gs)/[A-Za-z0-9_.-]+' <<<"$CMDSTR" | head -1)"
[ -z "$DD" ] && DD="$(grep -oE '(_scratch_arch/hybrid|_scratch_gs)/[A-Za-z0-9_.-]+' <<<"$PWD" | head -1)"
case "$PWD/" in "$WT"/*) ;; *) DD="" ;; esac
[ -n "$DD" ] && [ ! -d "$WT/$DD" ] && DD="$(dirname "$DD")"
[ -n "$DD" ] && [ "$DD" = "_scratch_arch/hybrid" -o "$DD" = "_scratch_gs" -o "$DD" = "." ] && DD=""
DDMB=0; [ -n "$DD" ] && DDMB=$(du -sm "$WT/$DD" 2>/dev/null | cut -f1)

run_remote() {  # $1 node; returns command rc (or 254 = fall back to local)
  local node=$1 rel q err rc; shift
  rel="${PWD#/home/dant123/Projects/sim/}"
  local R="node@$node:$MIR/_scratch/wt-mixday"
  sync_up() {
  $SSH node@$node "mkdir -p $MIR/_scratch/wt-mixday && ln -sfn $NPY $MIR/.venv" || return 1
    R="node@$node:$MIR/_scratch/wt-mixday"
    rsync -a -e "$SSH" --include='*/' --include='*.py' --exclude='*' "$WT/brain/" "$R/brain/" >/dev/null 2>&1 || return 1
    rsync -a -e "$SSH" "$WT/tools/" "$R/tools/" >/dev/null 2>&1
    $SSH node@$node "mkdir -p $MIR/_scratch/wt-mixday/_scratch_gy $MIR/_scratch/wt-mixday/_scratch_arch/hybrid $MIR/_scratch/wt-mixday/_scratch_gs $MIR/_scratch/wt-mixday/$DD" || return 1
    rsync -a -e "$SSH" "$WT/_scratch_gy/data.npz" "$WT/_scratch_gy/ts.npz" "$R/_scratch_gy/" >/dev/null 2>&1 || return 1
    for top in _scratch_arch/hybrid _scratch_gs; do
      [ -d "$WT/$top" ] && rsync -a -e "$SSH" --max-size=20M --include='*/' --include='*.py' --include='*.sh' --include='*.json' --exclude='*' "$WT/$top/" "$R/$top/" >/dev/null 2>&1
    done
    { rsync -a --update -e "$SSH" "$WT/$DD/" "$R/$DD/" >/dev/null 2>&1; r=$?; [ $r = 0 ] || [ $r = 24 ]; } || return 1
    return 0
  }
  local ok=0 t
  for t in 1 2 3; do
    if ( flock 7; sync_up ) 7>"$LOCKD/sync_$node"; then ok=1; break; fi
    sleep $((t*5))
  done
  [ $ok = 1 ] || { echo "[cpusim] sync to $node failed 3x" >&2; return 254; }
  q="$(printf '%q ' "$@")"
  local inner
  inner="$(printf '%s\n' \
    'o=/tmp/oh_$$; mkdir -p $o && mount --bind /home $o && mount -t tmpfs none /home || exit 254' \
    'mkdir -p /home/node /home/dant123/Projects/sim && mount --bind $o/node /home/node || exit 254' \
    "mount --bind $MIR /home/dant123/Projects/sim && cd /home/dant123/Projects/sim/$rel || exit 254" \
    "${PYTHONPATH:+export PYTHONPATH=$(printf %q "$PYTHONPATH")}" \
    "export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 CUDA_VISIBLE_DEVICES= CPUSIM_HOST=$node" \
    "exec $q" | base64 -w0)"
  err="$(mktemp -p "$LOCKD" err.XXXXXX)"
  $SSH node@$node "systemd-run --user --scope -q -p MemoryMax=${GB}G -p MemorySwapMax=0 nice -n 10 unshare -rm bash -c \"\$(echo $inner | base64 -d)\"" 2> >(tee "$err" >&2)
  rc=$?
  sleep 1
  rsync -a --update --max-size=300M -e "$SSH" "$R/$DD/" "$WT/$DD/" >/dev/null 2>&1
  if [ $rc -eq 254 ] || { [ $rc -ne 0 ] && grep -qE 'ModuleNotFoundError|ImportError|SyntaxError|mount: |unshare: ' "$err"; }; then rc=254; fi
  rm -f "$err"
  return $rc
}

while :; do
  if [ "$REMOTE" = 1 ] && [ -n "$DD" ]; then
    for spec in $NODES; do
      IFS=: read -r node slots maxmb <<<"$spec"
      [ "$DDMB" -gt "$maxmb" ] && continue
      for i in $(seq 1 "$slots"); do
        exec 8>"$LOCKD/remote_${node}_$i"
        if flock -n 8; then
          echo "[cpusim] -> $node slot $i ($DD, ${DDMB} MB)" >&2
          run_remote "$node" "$@"; rc=$?
          flock -u 8; exec 8>&-
          if [ $rc -eq 254 ]; then echo "[cpusim] $node could not run it; falling back to the workstation" >&2; REMOTE=0; continue 3; fi
          exit $rc
        fi
        exec 8>&-
      done
    done
  fi
  for i in $(seq 1 "$N"); do
    exec 9>"$LOCKD/slot$i"
    if flock -n 9; then
      export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 MEMCAP_SLICE=jobs-cpusim.slice
      nice -n 10 bash "$DIR/memcap.sh" "$GB" -- "$@"; rc=$?
      flock -u 9; exit $rc
    fi
    exec 9>&-
  done
  sleep 10
done
