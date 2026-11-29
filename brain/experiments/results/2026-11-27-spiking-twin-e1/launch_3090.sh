#!/usr/bin/env bash
# E1 spiking twin on the workstation RTX 3090 (prereg: brain/research/2026-11-27-spiking-twin-e1-prereg.md).
# Every GPU job goes through tools/gpu_queue.sh (one job at a time, yields VRAM) under tools/memcap.sh.
# Stages, run one at a time and in order; each is idempotent (units resume / skip):
#   bash launch_3090.sh kernel   # writes OUT/KERNEL = the owner-approved training kernel (prereg section 7 item 1:
#                                #   fla-core 0.6.0 chunk_rwkv7, off the shelf, from FLA_LIB) and queues its GPU parity
#                                #   test (brain/tests/test_spiking_twin_fla.py, BRAIN_REQUIRE_GPU=1 so a skip FAILS).
#                                #   Only a passing run writes OUT/PARITY_OK, keyed to the sha256 of the twin code and
#                                #   the test. prep and smoke refuse without KERNEL, and for kernel=fla also without a
#                                #   PARITY_OK whose hashes match the current files (a code change re-requires parity).
#                                #   KERNEL_CHOICE=loop writes the in-repo loop decision instead (no parity; the gate is
#                                #   then expected to stop). WKV_DTYPE=bf16 hands bf16 tensors to the kernel (default
#                                #   fp32); the parity test covers both. S1_REPEAT=1 (prereg 7.1 A2, once only): after
#                                #   a rerun whose only failure was the S1 mean rule, keeps that run in parity/rerun_draw1/
#                                #   and reruns with BRAIN_S1_REPEAT=1 (S1-mean then decided by draw 2 + pooled 128).
#                                #   S3_A3=1 (prereg 7.1 A3; default off = the A1 S3 rule): S3 runs six seeds and is
#                                #   judged by the paired A3 rule (BRAIN_S3_A3=1), on a FREE GPU (BRAIN_GPU_EXCLUSIVE=1;
#                                #   the queued job first waits, up to WAIT_FREE_S, until no other python/cuda/llama/
#                                #   ollama/vllm job holds the card). The current parity evidence is copied to
#                                #   parity/pre_a3_<time>/ first. Refused (with or without S3_A3) after an A3 S3
#                                #   decision of fail (final) or not_shown (owner decides); an S1_REPEAT must use the
#                                #   S3 rule of the run it repeats. Valid only on the workstation 3090 (FLA_LIB path).
#                                #   A FAILED log with no A3 teacher_on_train.json, or with teacher_on_train_a3.partial
#                                #   .json left behind, is UNDEFINED, not an S3 fail; the next A3 run resumes its seeds.
#                                #   A3 hard requirements: the per-layer kernel-bias check must pass in the same job
#                                #   (the S3 test case fails without it; PARITY_OK also needs `a3ok`). A3_USED (a marker
#                                #   in OUT, written once an A3 job is queued, never removed or rewritten, KERNEL_CHOICE=
#                                #   loop included) makes every later fla run need S3_A3=1, as do parity/pre_a3_* and
#                                #   parity/teacher_on_train.stale_*. An S3_A3 job is refused (exit 13, PIDs printed) while
#                                #   another python/cuda GPU process runs, unless WAIT_BUSY_OK=1 (the old queued-waitfree
#                                #   behaviour, which holds the single queue slot while it waits). It is also refused
#                                #   (exit 14) until the `a3smoke` stage has passed for the current code.
#   bash launch_3090.sh a3smoke  # required once before the real A3 run, on a free card: ONE unregistered seed, 5 steps,
#                                #   the whole A3 path (+ the per-layer check), in OUT/a3smoke/ only; never counted
#   bash launch_3090.sh a3ok     # exit 0 only if OUT/parity/teacher_on_train.json is an A3 pass AND its kernel_bias passed
#   bash launch_3090.sh waitfree # (used by the S3_A3 job) wait until no other GPU job; exit 11 after WAIT_FREE_S
#   bash launch_3090.sh prep     # tokenise fineweb (first 0.3B tokens) + WT103 val, teacher-written chat pools (queued)
#   bash launch_3090.sh smoke    # 200 optimizer steps of arm a, seed 7, in OUT/smoke: measures tok/s and the time of
#                                #   one a2 refill (queued)
#   bash launch_3090.sh gate     # reads the smoke tok/s; queues seed-7 dev (a, a2, b train; a, a2, b, c eval) only
#                                #   if tok/s >= MIN_TOK_S (projected seed-7 total <= about 30 GPU-h); else stops
#   bash launch_3090.sh score7   # dev reading (not a claim)
#   bash launch_3090.sh six      # six seeds; refuses unless OUT/REGISTERED exists (pre-data review done) and the
#                                #   seed-7 dev verdict is not VOID
#   bash launch_3090.sh score    # the registered six-seed verdict -> OUT/verdict.json
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../../../.." && pwd)"
cd "$REPO"; export PYTHONPATH="$REPO"   # every module call below runs THIS checkout's harness, from any cwd
PY=/home/dant123/Projects/sim/.venv/bin/python
OUT="${E1_OUT:-$HERE/run}"   # ~0.6 GB token arrays + 21 fp32 twins (~0.4-0.8 GB each) + one live resume ckpt per
                             # training job (weights + AdamW, ~1.2-2.3 GB; removed when its twin is final):
                             # about 15-20 GB in all [E]; outside git (.gitignore)
MIN_TOK_S="${MIN_TOK_S:-10000}"
FLA_LIB="${FLA_LIB:-/home/dant123/Projects/sim/_scratch/pylib_fla}"   # fla-core 0.6.0 (--no-deps) + einops; twin only
MEM_GB="${MEM_GB:-16}"
SEEDS_SIX="42 43 44 100 101 102"
WAIT_FREE_S="${WAIT_FREE_S:-21600}"   # S3_A3: the longest the queued parity job waits for a free GPU (6 h)
GPU_QUEUE_SH="${GPU_QUEUE_SH:-$REPO/tools/gpu_queue.sh}"   # tests point this at a stub; never needed otherwise
mkdir -p "$OUT"
[ -f "$HERE/.gitignore" ] || printf 'run/\n' > "$HERE/.gitignore"
mod="-m brain.experiments.spiking_twin_e1"
job() {   # job '<args to the module>' : one queued GPU job, in this checkout, capped
  local cmd="cd $REPO && BRAIN_ALLOW_W3090=1 OMP_NUM_THREADS=4 PYTHONPATH=.${2:-} bash tools/memcap.sh $MEM_GB -- $PY -u $mod $1 >> $OUT/log.txt 2>&1"
  bash "$GPU_QUEUE_SH" add "$cmd"
}
kv() { sed -n "s/^$1=//p" "$OUT/KERNEL" | head -1; }
code_hash() {   # everything the parity verdict depends on: twin, cortex math, E1 harness, the test, the fla install
  local rec="$FLA_LIB/fla_core-0.6.0.dist-info/RECORD"
  [ -s "$rec" ] || { echo "missing-$rec"; return; }
  (cd "$REPO" && sha256sum brain/spiking_twin.py brain/plastic_cortex.py brain/experiments/spiking_twin_e1.py \
     brain/tests/test_spiking_twin_fla.py brain/experiments/spiking_twin_fla_bias_diag.py "$rec" | sha256sum | cut -c1-64); }
need_kernel() {
  [ -s "$OUT/KERNEL" ] || { echo "refuse: run 'bash launch_3090.sh kernel' first (writes $OUT/KERNEL)"; exit 7; }
  if [ "$(kv kernel)" = "fla" ]; then
    [ -s "$OUT/PARITY_OK" ] || { echo "refuse: fla parity has not passed (no $OUT/PARITY_OK; see $OUT/parity/log.txt)"; exit 8; }
    [ "$(sed -n 's/^code=//p' "$OUT/PARITY_OK")" = "$(code_hash)" ] || {
      echo "refuse: PARITY_OK is for other twin/test code; re-run 'bash launch_3090.sh kernel'"; exit 8; }
  fi
}
train_args() {   # extra train flags + PYTHONPATH suffix from OUT/KERNEL
  if [ "$(kv kernel)" = "fla" ]; then WKV_FLAGS="--wkv fla --wkv-dtype $(kv wkv_dtype)"; WKV_PATH=":$FLA_LIB"
  else WKV_FLAGS=""; WKV_PATH=""; fi
}
a3_state() {   # the A3 S3 decision recorded in a teacher_on_train.json: pass | fail | not_shown | none (absent or not A3)
  [ -s "$1" ] || { echo none; return; }
  $PY -c "import json,sys;d=json.load(open(sys.argv[1]));v=d.get('s3_a3') or {}
r=(v.get('decision') or ('pass' if v.get('pass') else 'fail')) if d.get('amendment')=='A3' else 'none'
kb=d.get('kernel_bias')   # A3: a failed per-layer kernel-bias check is a final fail as well
print('fail' if r=='pass' and isinstance(kb,dict) and kb.get('fails') else r)" "$1"
}
other_gpu_jobs() {   # same rule as brain/tests/test_spiking_twin_fla.py _other_gpu_jobs: executable basename only
  nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader 2>/dev/null \
    | awk -F', ' '{ split($2, a, " "); n = split(a[1], b, "/"); e = tolower(b[n]);
        if (e ~ /python|cuda|llama|ollama|vllm/) print $0 }'
}
a3_used_marker() {   # 0 if A3 was ever used for S3 in this OUT (the marker, a pre_a3 copy, a set-aside stale file)
  [ -e "$OUT/A3_USED" ] || compgen -G "$OUT/parity/pre_a3_*" >/dev/null || compgen -G "$OUT/parity/teacher_on_train.stale_*" >/dev/null
}
busy_refusal() {   # S3_A3 only: do not queue behind another GPU job (a queued waitfree holds the one queue slot)
  [ "${WAIT_BUSY_OK:-0}" = "1" ] && return 0
  local jobs; jobs=$(other_gpu_jobs)
  [ -z "$jobs" ] && return 0
  echo "refuse: another GPU compute process is running; an S3_A3 job queued now would hold the queue's single slot while it waits (up to ${WAIT_FREE_S}s)."
  echo "  PIDs: $(printf '%s\n' "$jobs" | awk -F', ' '{print $1}' | tr '\n' ' ')"
  printf '%s\n' "$jobs" | cut -c1-140 | sed 's/^/  /'
  echo "  queue it when the card is free, or set WAIT_BUSY_OK=1 to accept the wait"
  return 13
}
smoke_ok_refusal() {   # S3_A3 only: the A3 path must have run once on a free card (stage a3smoke) for the current code
  local f="$OUT/a3smoke/SMOKE_OK"
  [ -s "$f" ] && [ "$(sed -n 's/^code=//p' "$f")" = "$(code_hash)" ] && return 0
  echo "refuse: the A3 smoke has not passed for the current code (no valid $f); run 'bash launch_3090.sh a3smoke' on a free card first"
  return 14
}
[ "${LAUNCH_3090_SOURCE_ONLY:-0}" = "1" ] && return 0 2>/dev/null   # tests source the functions above; no stage runs
case "${1:-}" in
  a3ok)
    $PY -c "import json,sys;d=json.load(open(sys.argv[1]));v=d.get('s3_a3') or {};kb=d.get('kernel_bias')
sys.exit(0 if d.get('amendment')=='A3' and v.get('decision')=='pass' and isinstance(kb,dict) and not kb.get('fails') else 1)" "$OUT/parity/teacher_on_train.json" \
      || { echo "a3ok: no A3 S3 pass with a passing per-layer kernel-bias check in $OUT/parity/teacher_on_train.json"; exit 1; } ;;
  a3smoke)
    S="$OUT/a3smoke"
    busy_refusal || exit $?
    ver=$(PYTHONPATH="$FLA_LIB" $PY -c "import importlib.metadata as m;print(m.version('fla-core'))" 2>/dev/null || true)
    [ "$ver" = "0.6.0" ] || { echo "refuse: fla-core 0.6.0 not found in $FLA_LIB (got '$ver')"; exit 9; }
    rm -rf "$S"; mkdir -p "$S"   # its own directory: never parity/, never PARITY_OK, never KERNEL
    ch=$(code_hash)
    cmd="cd $REPO && BRAIN_S3_A3=1 BRAIN_S3_A3_SMOKE=1 BRAIN_GPU_EXCLUSIVE=1 BRAIN_ALLOW_W3090=1 BRAIN_REQUIRE_GPU=1 BRAIN_PARITY_OUT=$S OMP_NUM_THREADS=4 PYTHONPATH=.:$FLA_LIB bash tools/memcap.sh $MEM_GB -- $PY -m pytest -q -p no:cacheprovider -rA brain/tests/test_spiking_twin_fla.py -k 'training_run_teacher or kernel_bias_per_layer' > $S/log.txt 2>&1 && ! grep -qi skipped $S/log.txt && [ -s $S/teacher_on_train_a3_smoke.json ] && printf 'code=$ch\\npassed=%s\\nnote=smoke only; never counted\\n' \"\$(date -Iseconds)\" > $S/SMOKE_OK"
    bash "$GPU_QUEUE_SH" add "$cmd"
    echo "A3 smoke queued -> $S/log.txt; SMOKE_OK only on a pass (one seed, 5 steps, never counted)" ;;
  waitfree)
    waited=0
    while [ -n "$(other_gpu_jobs)" ]; do
      if [ "$waited" -ge "$WAIT_FREE_S" ]; then
        echo "$(date -Iseconds) waitfree: GPU still not free after ${waited}s: $(other_gpu_jobs | cut -c1-120 | tr '\n' ';')"
        exit 11
      fi
      [ $((waited % 1800)) -eq 0 ] && echo "$(date -Iseconds) waitfree: waiting for $(other_gpu_jobs | cut -c1-120 | tr '\n' ';')"
      sleep 60; waited=$((waited + 60))
    done
    echo "$(date -Iseconds) waitfree: GPU free after ${waited}s" ;;
  kernel)
    choice="${KERNEL_CHOICE:-fla}"; dt="${WKV_DTYPE:-fp32}"
    if [ "$choice" = "fla" ]; then   # A3 refusals first, before anything is written, whatever S3_A3 says
      a3_now=$(a3_state "$OUT/parity/teacher_on_train.json")
      [ "$a3_now" = "fail" ] && { echo "refuse: the A3 S3 decision in $OUT/parity/teacher_on_train.json is fail; under A3 that is final (fla is out; KERNEL_CHOICE=loop is the fallback)"; exit 12; }
      [ "$a3_now" = "not_shown" ] && { echo "refuse: the A3 S3 decision is not_shown; prereg 7.1 A3: per-layer diagnosis, then the owner decides in writing"; exit 12; }
      a3_used=no; a3_used_marker && a3_used=yes   # the marker survives KERNEL_CHOICE=loop (which rewrites KERNEL)
      # once A3 has been used for S3, the weaker A1 rule is never run again (no re-roll, no mixing)
      [ "$a3_now" != "none" ] && a3_used=yes
      [ "$a3_now" = "none" ] && [ -s "$OUT/parity/teacher_on_train.json" ] && $PY -c "import json,sys;d=json.load(open(sys.argv[1]));sys.exit(0 if d.get('fails') and 'amendment' not in d else 1)" "$OUT/parity/teacher_on_train.json" \
        && a3_used=yes   # an A1 S3 miss is on record (run 3): A3 replaces A1 for S3, so no A1 re-roll
      [ -e "$OUT/parity/teacher_on_train_a3.partial.json" ] && a3_used=yes
      [ -s "$OUT/KERNEL" ] && grep -q '^s3_rule=A3' "$OUT/KERNEL" && a3_used=yes
      [ "$a3_used" = "yes" ] && [ "${S3_A3:-0}" != "1" ] && { echo "refuse: A3 has been used for S3 here, or an A1 S3 miss is on record; the A1 S3 rule is not run again (set S3_A3=1)"; exit 12; }
      if [ "${S1_REPEAT:-0}" = "1" ] && [ "${S3_A3:-0}" = "1" ] && [ "$a3_now" != "pass" ]; then
        echo "refuse: S3_A3=1 with S1_REPEAT=1 needs a run to repeat whose S3 passed under A3"; exit 12
      fi
      if [ "${S3_A3:-0}" = "1" ]; then   # (S1_REPEAT carries the first A3 S3; the smoke and the free-card rule apply to every A3 job)
        smoke_ok_refusal || exit $?
        busy_refusal || exit $?
      fi
    fi
    rm -f "$OUT/PARITY_OK"
    if [ "$choice" = "loop" ]; then
      printf 'kernel=loop\nwkv_dtype=fp32\ndecision=in-repo per-token loop (measure only; the gate is expected to stop)\n' > "$OUT/KERNEL"
      echo "KERNEL = loop"; exit 0
    fi
    [ "$choice" = "fla" ] || { echo "KERNEL_CHOICE must be fla or loop"; exit 1; }
    case "$dt" in fp32|bf16) ;; *) echo "WKV_DTYPE must be fp32 or bf16"; exit 1 ;; esac
    ver=$(PYTHONPATH="$FLA_LIB" $PY -c "import importlib.metadata as m;print(m.version('fla-core'))" 2>/dev/null || true)
    [ "$ver" = "0.6.0" ] || { echo "refuse: fla-core 0.6.0 not found in $FLA_LIB (got '$ver')"; exit 9; }
    { echo "kernel=fla"; echo "wkv_dtype=$dt"; echo "fla_core=$ver"; echo "fla_lib=$FLA_LIB"
      echo "op=fla.ops.rwkv7.chunk_rwkv7 (training only: student + teacher targets inside train; eval/prep/T=1 = loop)"
      echo "f32_dot=ieee (TRITON_F32_DEFAULT, set by brain.spiking_twin.fla_import; prereg 7.1 amendment A2)"
      [ "${S3_A3:-0}" = "1" ] && echo "s3_rule=A3 (six seeds, paired; BRAIN_S3_A3=1, prereg 7.1 amendment A3); gpu=exclusive"
      echo "decision=owner-approved off-the-shelf training kernel, 2026-11-27 (prereg section 7 item 1)"
      echo "parity=brain/tests/test_spiking_twin_fla.py (bars in its docstring and the prereg); throughput gate unchanged"
      echo "written=$(date -Iseconds)"; } > "$OUT/KERNEL"
    mkdir -p "$OUT/parity"
    rep_env=""
    if [ "${S1_REPEAT:-0}" = "1" ]; then   # A2: one repeat, only after a rerun that failed the S1 mean rule alone
      P="$OUT/parity"
      [ ! -e "$P/rerun_draw1" ] || { echo "refuse: the A2 repeat has already run ($P/rerun_draw1 exists)"; exit 10; }
      $PY -c "import json,sys;d=json.load(open('$P/teacher_on_stat.json'));f=d['fails'];sys.exit(0 if d.get('amendment')=='A2' and 'repeat' not in d and f and all('fails the A2 rule' in x for x in f) else 1)" \
        && grep -Eq '(^|[^0-9])1 failed' "$P/log.txt" \
        || { echo "refuse: the A2 repeat needs an A2 rerun whose only failure is the S1 mean rule"; exit 10; }
      mkdir "$P/rerun_draw1" && cp -p "$P"/*.json "$P/log.txt" "$P/rerun_draw1/"
      rep_env="BRAIN_S1_REPEAT=1 "
    fi
    a3_pre=""; a3_ok=""
    if [ "${S3_A3:-0}" = "1" ]; then   # A3: S3 by the paired six-seed rule, on a free GPU
      P="$OUT/parity"   # (the final-decision refusals ran at the top of this stage)
      [ -e "$OUT/A3_USED" ] || printf 'a3_used=%s\nnote=S3 amendment A3 was started here; the A1 S3 rule is never run again (prereg 7.1 A3 item 9). Do not delete.\n' "$(date -Iseconds)" > "$OUT/A3_USED"
      ts=$(date +%Y%m%dT%H%M%S); mkdir -p "$P/pre_a3_$ts"
      cp -p "$P"/*.json "$P"/log.txt "$P/pre_a3_$ts/" 2>/dev/null || true
      [ -f "$P/STATUS.md" ] && cp -p "$P/STATUS.md" "$P/pre_a3_$ts/"
      rep_env="${rep_env}BRAIN_S3_A3=1 BRAIN_GPU_EXCLUSIVE=1 "
      # waitfree holds the queue's one slot while it waits (bounded by WAIT_FREE_S, passed explicitly: the queue
      # daemon's environment is not this shell's). Queue this only when no long GPU job (e.g. mix_night) is running.
      a3_ok="bash $HERE/launch_3090.sh a3ok >> $P/log.txt 2>&1 "   # A3: S3 pass AND the per-layer check, both on record
      a3_pre="WAIT_FREE_S=$WAIT_FREE_S bash $HERE/launch_3090.sh waitfree >> $P/waitfree.log 2>&1 && "
    fi
    ch=$(code_hash)
    cmd="cd $REPO && ${a3_pre}${rep_env}BRAIN_ALLOW_W3090=1 BRAIN_REQUIRE_GPU=1 BRAIN_PARITY_OUT=$OUT/parity OMP_NUM_THREADS=4 PYTHONPATH=.:$FLA_LIB bash tools/memcap.sh $MEM_GB -- $PY -m pytest -q -p no:cacheprovider -rA brain/tests/test_spiking_twin_fla.py > $OUT/parity/log.txt 2>&1 && ! grep -qi skipped $OUT/parity/log.txt && ${a3_ok}&& printf 'code=$ch\\npassed=%s\\n' \"\$(date -Iseconds)\" > $OUT/PARITY_OK"
    bash "$GPU_QUEUE_SH" add "$cmd"
    echo "KERNEL = fla ($ver, wkv_dtype $dt); parity test queued -> $OUT/parity/log.txt; PARITY_OK only on a pass" ;;
  prep)
    need_kernel
    bash "$REPO/tools/mem_ok.sh" "$MEM_GB" || { echo "mem_ok refuses: not enough free RAM"; exit 3; }
    job "prep --out-dir $OUT --device cuda" ;;
  smoke)
    need_kernel
    for f in fineweb.npy chat_train.npy; do [ -f "$OUT/$f" ] || { echo "run prep first ($f missing)"; exit 2; }; done
    mkdir -p "$OUT/smoke"
    for f in fineweb.npy chat_train.npy; do ln -sf "$OUT/$f" "$OUT/smoke/$f"; done
    train_args
    job "train --arm a --seed 7 --out-dir $OUT/smoke --device cuda --precision bf16 --max-steps 200 $WKV_FLAGS" "$WKV_PATH" ;;
  gate)
    need_kernel
    # the smoke must have been measured under the kernel in OUT/KERNEL (records carry 'wkv' only for a non-loop kernel)
    sk=$($PY -c "import json;w=json.load(open('$OUT/smoke/train_a_s7.partial.json')).get('wkv');print('loop' if w is None else w['kernel']+':'+w['dtype'])")
    if [ "$(kv kernel)" = "fla" ]; then want="fla:$(kv wkv_dtype)"; else want="loop"; fi
    [ "$sk" = "$want" ] || { echo "refuse: smoke was measured with kernel '$sk' but OUT/KERNEL says '$want'; re-run smoke"; exit 8; }
    tps=$($PY -c "import json;print(int(json.load(open('$OUT/smoke/train_a_s7.partial.json'))['tok_per_s']))")
    rs=$($PY -c "import json;print(json.load(open('$OUT/smoke/train_a_s7.partial.json'))['refill_s'])")
    $PY $mod estimate --tok-per-s "$tps" --refill-s "$rs" | tee "$OUT/estimate_measured.json"
    if [ "$tps" -lt "$MIN_TOK_S" ]; then
      echo "GATE STOP: measured $tps tok/s < $MIN_TOK_S. Do not launch; get an off-the-shelf WKV7 training kernel"
      echo "(prereg section 7, pre-data review item 1) or re-plan the token budget in a NEW prereg."
      exit 4
    fi
    train_args
    for arm in a a2 b; do job "train --arm $arm --seed 7 --out-dir $OUT --device cuda --precision bf16 $WKV_FLAGS" "$WKV_PATH"; done
    for arm in a a2 b c; do job "eval --arm $arm --seed 7 --out-dir $OUT --device cuda"; done ;;
  score7)
    $PY $mod score --out-dir "$OUT" --seeds 7 --out "$OUT/verdict_dev7.json" ;;
  six)
    [ -f "$OUT/REGISTERED" ] || { echo "refuse: prereg not registered (touch $OUT/REGISTERED after the pre-data review)"; exit 5; }
    v=$($PY -c "import json;print(json.load(open('$OUT/verdict_dev7.json'))['verdict'])")
    [ "$v" != "VOID" ] || { echo "refuse: seed-7 dev verdict is VOID; fix the instrument first"; exit 6; }
    need_kernel; train_args
    for s in $SEEDS_SIX; do
      for arm in a a2 b; do job "train --arm $arm --seed $s --out-dir $OUT --device cuda --precision bf16 $WKV_FLAGS" "$WKV_PATH"; done
      for arm in a a2 b c; do job "eval --arm $arm --seed $s --out-dir $OUT --device cuda"; done
    done ;;
  score)
    $PY $mod score --out-dir "$OUT" --out "$OUT/verdict.json" ;;
  *) sed -n 2,45p "$0"; exit 1 ;;
esac
