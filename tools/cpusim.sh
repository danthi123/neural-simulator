#!/usr/bin/env bash
# cpusim.sh: run one CPU exploration sim in a shared, globally capped pool. Agents MUST use this instead of
# launching their own parallel jobs (2026-12-22 global OOM: 6 agents x several 2.5 GB sims killed the Claude session).
#   tools/cpusim.sh <max_gb> -- <command...>
# - waits for one of CPUSIM_SLOTS (default 5) slots (flock), so at most 5 sims run at once machine-wide;
# - runs nice 10 with 3 BLAS threads, inside jobs-cpusim.slice (14 GB TOTAL for all sims; the largest dies first);
# - per-sim cap <max_gb> (at most 6).
set -uo pipefail
GB="${1:?usage: tools/cpusim.sh <max_gb> -- <command...>}"; shift
[ "${1:-}" = "--" ] && shift
[ "$GB" -gt 6 ] 2>/dev/null && { echo "[cpusim] per-sim cap $GB > 6 GB refused" >&2; exit 2; }
DIR="$(cd "$(dirname "$0")" && pwd)"
LOCKD="${CPUSIM_LOCKDIR:-/home/dant123/Projects/sim/research/queue/cpusim_slots}"; mkdir -p "$LOCKD"
N="${CPUSIM_SLOTS:-5}"
while :; do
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
