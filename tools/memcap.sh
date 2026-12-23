#!/usr/bin/env bash
# memcap.sh — run a command under a HARD, kernel-enforced cgroup memory cap, so a ballooning job
# dies in ITS OWN cgroup instead of triggering a GLOBAL OOM that takes down the Claude session or
# the live training.
#
# WHY (2026-09-18, the incident this exists to prevent): an UNCAPPED flip no-regression battery
# spawned a full-brain build that ballooned to ~28 GB RSS. On a 46 GB box, alongside the running
# decisive training (~9 GB) + the session + desktop, that tripped the global OOM-killer, which
# killed the battery AND the Claude session (oom_score_adj=200 => highly killable). The training
# survived and completed, but ~7 h of oversight were lost. Advisory swap-monitoring did NOT prevent
# it — only a hard cap does.
#
# Usage:
#   tools/memcap.sh <max_gb> [--swap <gb>] -- <command...>
# Examples:
#   tools/memcap.sh 20 -- .venv/bin/python -m research.runners.onebrain_regression_battery --flag X
#   tools/memcap.sh 12 --swap 0 -- .venv/bin/python -u -m research.runners._some_heavy_derisk
#
# Behavior: the command runs in a transient systemd --user scope with MemoryMax=<max_gb>G and
# MemorySwapMax=<swap>G (default 0 -> no swap, so it can't thrash swap either). If it exceeds the
# cap, the KERNEL OOM-kills THIS scope only. Exit code is the command's.
#
# NO MemoryHigh BY DEFAULT (2026-10-11/12). It used to be 90% of the cap "for a softer landing". With no swap,
# anonymous memory cannot be reclaimed, so crossing MemoryHigh does not shrink the job: the kernel throttles every
# allocation instead and the job sits in D-state (mem_cgroup_handle_over_high) for hours, never reaching the cap
# that would kill it. Three C5 battery groups wedged that way overnight 10-11/12 and had to be killed by hand. A
# clean OOM kill at MemoryMax is the honest landing. MEMCAP_HIGH_PCT=<1-99> restores a throttle zone on purpose.
set -uo pipefail

MAX_GB="${1:?usage: tools/memcap.sh <max_gb> [--swap <gb>] -- <command...>}"; shift
SWAP_GB=0
if [ "${1:-}" = "--swap" ]; then SWAP_GB="${2:?--swap needs a value}"; shift 2; fi
[ "${1:-}" = "--" ] && shift
[ -n "${1:-}" ] || { echo "memcap: no command given" >&2; exit 2; }

# Daemons started outside the login session (the gpu_queue dispatcher runs from a boot-time unit) inherit no
# XDG_RUNTIME_DIR, so `systemd-run --user` cannot find the user bus and every memcapped GPU-queue job died
# instantly with rc=3 (2026-09-23: all 6 queued battery seeds failed in the same second). The user manager's
# bus lives at the standard path whenever the user is lingering/logged in — point at it.
if [ -z "${XDG_RUNTIME_DIR:-}" ] && [ -d "/run/user/$(id -u)" ]; then
  export XDG_RUNTIME_DIR="/run/user/$(id -u)"
fi
# Fall back to running UNCAPPED with a loud warning only if systemd --user is unavailable, rather
# than silently dropping the cap (a silent no-cap is exactly the failure mode we're closing).
if ! systemctl --user is-system-running >/dev/null 2>&1 && ! systemd-run --user --scope --quiet true >/dev/null 2>&1; then
  echo "[memcap] ⛔ systemd --user unavailable — cannot enforce a cap. REFUSING to run uncapped." >&2
  echo "[memcap]    (run the job yourself only if you accept the OOM risk; this guard exists on purpose)" >&2
  exit 3
fi

HIGH=infinity
if [ -n "${MEMCAP_HIGH_PCT:-}" ]; then
  HIGH_GB=$(( MAX_GB * MEMCAP_HIGH_PCT / 100 )); [ "$HIGH_GB" -lt 1 ] && HIGH_GB=1; HIGH="${HIGH_GB}G"
fi
echo "[memcap] MemoryMax=${MAX_GB}G MemoryHigh=${HIGH} MemorySwapMax=${SWAP_GB}G :: $*" >&2
# MEMCAP_UNIT=<prefix> names the scope <prefix>-<pid>, so whoever launched it can stop it by pattern. The local model
# server's Strata engine uses it: a scope is NOT in its launcher's cgroup, so SIGKILLing the launcher left the engine
# holding 21 GB of VRAM and deadlocked the GPU queue for 5 h (2026-10-31); llm.sh now stops local-llm-backend-*.scope.
NAME_ARGS=()
[ -n "${MEMCAP_UNIT:-}" ] && NAME_ARGS=(--unit="${MEMCAP_UNIT}-$$")
# systemd >= 254 expands $VAR in the command line itself (an unset $A became "" and broke `--arm $A`, 2026-11-28 on
# the workstation; the pools' systemd 249 does not). Pass the command through verbatim wherever the flag exists.
systemd-run --help 2>/dev/null | grep -q -- '--expand-environment' && NAME_ARGS+=(--expand-environment=no)
# ALL jobs share one parent slice with a TOTAL cap (2026-12-22: six agents each ran several 2.5 GB CPU sims at once;
# every job was under its own cap but the SUM tripped a global OOM that killed the Claude session). Slices live in
# ~/.config/systemd/user/: jobs.slice MemoryMax=30G, jobs-cpusim.slice 14G (tools/cpusim.sh). MEMCAP_SLICE overrides.
SLICE="${MEMCAP_SLICE:-jobs.slice}"
systemctl --user cat "$SLICE" >/dev/null 2>&1 && NAME_ARGS+=(--slice="$SLICE") || echo "[memcap] warning: slice $SLICE not defined; per-job cap only" >&2
exec systemd-run --user --scope --quiet "${NAME_ARGS[@]}" \
  -p MemoryMax="${MAX_GB}G" -p MemoryHigh="${HIGH}" -p MemorySwapMax="${SWAP_GB}G" \
  -- "$@"
