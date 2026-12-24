# Speed-ups, ranked (12-24)

Inputs: `LIFE.md`, `SMALL.md`, `ORCH.md` (all from 12-23) and `PROFILE.md`. PROFILE.md is still a stub: `profile_life.py` is 5th of 8 in
`gpu.queue`, behind three 1.5B `life_long` d1b lives of about 2.9 h each. So every per-kernel number below is still an estimate (e).
I added one new measurement (m) by reading the life that is running now (pid 853256, `life_long --life L-dev-04 --seed 42`, day 10
of 29, 12-24 08:50). It was a read-only sample: `nvidia-smi`, `/proc/<pid>/status` and the job's cgroup `memory.peak`.

| measured now (3090, 1.5B life_long) | value |
|---|---|
| night wall, days 1-8 | 297, 296, 301, 373, 353, 364, 276 s; mean 5.4 min (life_weekly was 240 s) |
| pace | 7 sessions + 1 checkpoint in 41.6 min = 5.9 min/session; nights 91%; 29 sessions = about 2.9 h per life |
| GPU utilisation during a night | 34-42% (30 samples, 2 s apart), 165 W of 350 W |
| host CPU | 102%: main thread 38% + autograd device thread 62%, both on P-cores |
| VRAM per life process | 12.7 GB (`nvidia-smi`, includes CUDA context and allocator cache; plus 1.1 GB desktop) |
| host RAM per life | cgroup `memory.peak` 3.39 GB, VmHWM 4.04 GB, RSS 3.1 GB at day 10 |
| 3090 mix, last 23.5 h (queue log) | busy 23.2 h: lives 9.8 h (42%), growth_yardstick 9.4 h (40%), BH 2.4 h, `_scratch_mn` 1.7 h |

The GPU is idle 60% of the time during a night while one core is saturated. That confirms LIFE.md's diagnosis with a measurement:
lives are bound by kernel launches, not by the GPU. The small-model harness is the opposite: it is GPU-bound at about 35 TFLOP/s
(SMALL.md).

Columns: **(a)** one full multi-week life = a 29-session `life_long` on the 3090 (about 2.9 h today). **(b)** one 16M small-model run
(tfm_small 259 s; a BH A1 16M run is about 850 s, e). **(c)** one day of our pipeline = 3090 hours freed per 24 h at the mix above.
Classes: EXACT = bit-identical outputs; NUMERIC = float drift, needs re-baselining; BEHAVIOUR = changes the brain.

## Top 10 (gain per effort, NUMERIC and BEHAVIOUR excluded; ORCH rows are scheduling changes, so EXACT too)

| # | change | class | (a) life | (b) 16M run | (c) 3090 h/day | effort | risk |
|---|---|---|---|---|---|---|---|
| 1 | Put the two speed jobs at the front of the queue: `prove_exact_gpu.py` (3 min) and `profile_life.py` (about 15 min) | ORCH | unblocks #2 | 0 | 0.3 h cost; unblocks about 5 h/day | 1 flock'd line move | none |
| 2 | E1: hoisted `PlasticCortex._tmix` (outer products out of the T-loop, `unbind`); 3.0x fewer aten ops | EXACT on CPU (proven); GPU proof pending | 2.9 h -> about 1.3 h (2.2x); A10G night 12.4 -> about 5.3 min | 0 | about 5 h | proof 3 min; landing about 1 h + test, at a round boundary | low; if the GPU proof fails it becomes NUMERIC |
| 3 | Dedupe at enqueue (hash of the command minus the memcap prefix; `--force` to rerun) | ORCH | 0 | 0 | about 1.6 h (153 min in 37 h) | 1-2 h; restart the dispatcher (never edit it while it runs) | an intended rerun is blocked without `--force` |
| 4 | Pre-registered chain lines (write "if the leader beats X, add Y" when queuing the screen) | ORCH | 0 | 0 | about 1.4 h when rounds run back to back | about 10 min per round | wrong rule -> wasted job (no worse than today) |
| 5 | Wake on event instead of `sleep 595` polls (background `until [ -f X.done ]` / Monitor) | ORCH | 0 | 0 | about 0.5-1 h of critical-path lag; about 275 fewer agent turns/day | 1 rule line in the ops skill | none |
| 6 | `--ckpts 4,16` flag for explore runs in growth_yardstick (kept checkpoints unchanged) | EXACT | 0 | tfm 259 -> about 204 s (-21%); BH about -25% | about 0.5-1 h | 10 lines, default = today's list | none if the default is unchanged |
| 7 | Fix rc masking (`exit $rc` in job scripts; dispatcher FAIL line for rc != 0 or under 60 s when more than 5 min was expected) | ORCH | 0 | 0 | about 0.2 h, plus no silent failures (112/112 jobs logged rc=0) | 30 min | none |
| 8 | AWS pull timer (`systemd --user`, every 3 min) and grace 20 -> 8 min | ORCH | 0 | 0 | 0 on the 3090; about $2-3/day of the $190, 74-107 min less lag | 1 h | none (pull is idempotent) |
| 9 | `--fork 0` for every LR/size pick and smoke (flag already exists) | EXACT | 0 | -17 s (-7%) | about 0.2-0.4 h | none (usage) | none |
| 10 | Standing filler tier (`add --idle`, preemptible) stocked with the missing six-seed runs | ORCH | 0 | 0 | 0-0.3 h now (queue was full for the last 24 h); up to 4 h when it drains | half a day | filler holds the GPU when an urgent job arrives; mitigated by `pause --now` requeue |

## 1. EXACT code changes, by gain/effort

| # | change | (a) life | (b) 16M | (c) h/day | effort | risk | proof / re-baseline |
|---|---|---|---|---|---|---|---|
| X1 | **E1 hoisted `_tmix`** (`_scratch_speed/hoist_tmix.py`) | 2.2x (night 5.4 -> about 2.3 min, e: 0.05 s floor + 0.45/3.0 per step); plastic reads 1.2-1.5x | 0 | about 5.3 (lives 9.8 h x 91% nights x (1 - 1/2.4)) | 3-min proof + about 1 h to move into `brain/plastic_cortex.py` with a test | low | CPU `torch.equal` on logits, state and grads (m). GPU: `prove_exact_gpu.py` (logits, grads, 24-step `sleep()` losses, adapter sha256). Then one `--b0` replicate life per device, which must give 30/30 identical replies. Nothing is re-baselined if it passes. |
| X2 | S1 `--ckpts` flag | 0 | -21% tfm, about -25% BH | 0.5-1 | 10 lines | none | retained checkpoint records byte-equal to a full run |
| X3 | S2 `--fork 0` for picks | 0 | -7% | 0.2-0.4 | none | none | already in the code |
| X4 | E4 sleep: keep losses as tensors, one `float()` per 20 steps (sleep.py:808 syncs twice a step today); cache `torch.tensor(ids)` per episode | 1-2% of nights (about 2-3 min) | 0 | 0.1-0.2 | 15 min | none | the losses list is identical |
| X5 | S3 persist the dense one-hot code in BH `HStore` (no 537 MB `zeros`+scatter per read) | 0 | BH A1 train -12-15% (about -8% of the run) | 0.1-0.2 | 2 h | +4.3 GB VRAM, and the same again per `clone()` for forks; check against memcap | `o` equality over 20 windows |
| X6 | Pin the life to P-cores (`taskset -c 0-15` in the queue line) and keep CPU-pool jobs off them while a life runs | 0-5% (unmeasured; the threads are on P-cores now, so this is insurance) | 0 | 0-0.4 | 1 line | none | scheduling only |
| X7 | E2 read the B* prompt once per question, not 8 times (and the cue read once per turn) | under 1% (life_long probes are a small share); life_weekly about 1% | 0 | under 0.1 | 1-2 h | low | cached logits/state equal a fresh read on question 1 of each arm |
| X8 | S5 share layers 1-4 between the live and empty passes of BH `eval_pair` | 0 | about -4% of a BH run | under 0.1 | half a day (refactor) | moderate | the same ops on the same inputs; bit-compare `eval_pair` |
| X9 | E5 CUDA-graph the single-token forward (raw and plastic) | under 2% | 0 | under 0.1 | 1-2 days, fragile around `LiveCortex`/`Blend` patching | medium | 1k-token logits bit-compare; if cuBLAS picks other algorithms under capture it is NUMERIC. Only worth it for probe-heavy lives (probes 55 -> 25-30 s). |
| X10 | E6 `cp --reflink=always` for probe-arm trunk copies | under 1% now; 5-10 s/arm at 300 episodes; stops 2 GB copies landing in snapper snapshots | 0 | about 0 | 30 min | none (never hardlink) | sha256 list of the copy |
| X11 | S8 KN count tables by sorted merge, not `np.unique` | 0 | 0 on the GPU (kn3 82M 394 -> about 100 s on the CPU pool) | 0 | 2 h | none | `array_equal` on keys and counts |
| X12 | E3 `index_put_` for the repetition penalty | under 1% | 0 | about 0 | 15 min | none | elementwise bit-identical |

Code under `brain/`, `tools/` and `_scratch_*` in this worktree must not change while rounds run from it. X1, X4, X7, X9 and X12 land in
`brain/` and X2 in `brain/experiments/`, so they go in at a round boundary or on a fresh branch and worktree.

## 2. ORCH (scheduling; outputs unchanged)

ORCH.md measured a 37 h window (12-22/23) with 24% of 3090 time lost: 6.2 h idle and 2.7 h duplicated. In the last 23.5 h the queue
stayed stocked (23.2 h busy), so the idle-gap fixes are worth less today than ORCH.md implied. The duplicate, lag and failure fixes
still apply.

| # | fix | (c) per day | effort |
|---|---|---|---|
| O1 | **Short-job front lane**: jobs of 5 min or less go to the head of the queue (a `--front` flag, or a manual move under flock). The E1 proof and the profile have waited more than 24 h behind 2.9-h lives, and about 5 h/day (X1) depends on that 3-min job. | unblocks X1 | 30 min |
| O2 | Dedupe at enqueue, plus one `--b0` per home/kw per commit | about 1.6 h | 1-2 h |
| O3 | Chain lines from the prereg decision rules | about 1.4 h on sequential rounds | 10 min/round |
| O4 | Wake on event, not 600 s polls | 0.5-1 h of lag; about 275 turns | 1 line |
| O5 | rc masking fix + FAIL line + fast-fail | about 0.2 h plus correctness | 30 min |
| O6 | AWS pull timer + grace 8 min | $2-3/day, no data-loss risk | 1 h |
| O7 | Filler tier, preemptible | 0-4 h depending on drains | half a day |
| O8 | mem_ok at dispatch, not at add | about 0.2 h | 30 min |
| O9 | AWS placement: refuse a job whose local peak VRAM x 1.15 exceeds 21 GB; lives to AWS only when the local wait is over 1 h; never the same life on both devices without a reason | $1-2 per avoided OOM or duplicate | 1 h |
| O10 | Smoke discipline: 2 min or less, CPU or AWS preflight for crash-finding | about 0.3 h | rule |

## 3. NUMERIC (float drift; each needs re-baselining, cost stated)

| # | change | (a) life | (b) 16M | (c) h/day beyond X1 | effort | re-baseline cost |
|---|---|---|---|---|---|---|
| N1 | S4 sync-free eval accumulation (slice `keep`, sum on the GPU in fp64) | 0 | -4-9% (eval 6 -> 4.5-5 us/token) | 0.3-0.6 | 1 h | negligible: evals move at the 1e-12 level; only bitwise run-to-run checks of eval jsons change |
| N2 | Chunked WKV scan in PlasticCortex (`fla` `chunk_rwkv7`, off the shelf, not installed; or our own chunk-16/32 scan) + batch the episode and keep text into one B=2 forward | night 6-10x vs today (2.5-4x over X1): life about 2.9 h -> about 0.4-0.5 h | 0 | about 2-3 | 2-4 days | c6 lives (24 lives, about 4 h of 3090 at today's speed, about 1 h after), the null bands, the six-seed `--b0` replicates, and every life comparison in flight (the d1b life_longs, about 9 h) plus the AWS baseline. In total about 1-1.5 days of 3090 once, and knife-edge replies may flip. |
| N3 | Batched B* gate (K=8 candidates decoded in lock-step) | under 2% for life_long; life_weekly probe 55 -> about 15 s | 0 | under 0.2 | 2 days (needs a batched raw forward) | gate decisions near the 0.873 bar; re-run c6 and the probe null bands |
| N4 | `RWKV_CUDA_ON=1` (wkv7s kernel for raw multi-token reads; cortex.py:16 sets it to 0) | 1-3% | 0 | under 0.2 | 1 h plus an nvcc check on the AWS AMI | the same set as N2 (all replies can drift) |
| N5 | `torch.compile` of the tfm train step | 0 | net LOSS at 16M (40-90 s warm-up vs about 20 s saved); 82M finals about -1 min of 15 | under 0.3 | 1 h | every loss curve; skip unless `profile_small.py` shows more than 10% |
| N6 | Fused linear + CE for the 16000-way head | 0 | -3-4% of a step | about 0.3 | half a day | loss curves |
| N7 | compile the plastic forward, bf16 or TF32 off for sleep | none while launch-bound; not before N2 | | | | everything |

N2 is the only large lever after X1. Run it as one deliberate re-baselining event, after X1 has landed, never during a verdict round.

## 4. BEHAVIOUR (brain candidates with their own checks, not speed fixes)

| # | change | speed effect | what it needs |
|---|---|---|---|
| B1 | Sleep steps scaled to pending content (today 480 steps flat: a 4-turn day still costs a 353 s night) | about 30-60% of nights on sparse schedules (e) | a dose-matched recall check per episode, six seeds, prereg |
| B2 | Skip empty nights | **already the behaviour**: `Brain.close()` sleeps only if `pending()`. Nothing left to gain. "Sleep every k-th day" would be a new behaviour. | as B1 |
| B3 | 480 -> 240 steps | nights 2x | savings, cued recall and language-protection checks |
| B4 | B* K=8 -> 4, or exit early at the first candidate over the bar | probe gate about 2x | which episode wins changes; probe battery, six seeds |
| B5 | KL keep term every other step | about 20% of a night | language-protection check |
| B6 | Stop-grad or cached prefix K/V in tfm windows | 28-42% of train FLOPs | a new arm only; invalidates every tfm baseline |
| B7 | Fewer probe arms | c6 4-arm is 1.2x intact-only | already done for EXPLORE (`--arms intact`) |

## 5. Two lives at once on one 3090: not safe today

- **VRAM is the binding limit, not host RAM.** One life process uses 12.7 GB on the card (m). Two lives plus the desktop's 1.1 GB come
  to 26.5 GB, against 24.6 GB on the card. Whether torch's allocated peak (as opposed to its cached reservation) is low enough to
  squeeze two lives in is the `night_peak_vram_gb` key of the pending profile. Fitting would also need a per-process cap
  (`PYTORCH_CUDA_ALLOC_CONF` / `set_per_process_memory_fraction`), with a parity check that the allocator setting leaves outputs
  identical.
- **Host RAM would fit.** The cgroup peak is 3.4 GB at day 10 (VmHWM 4.0 GB) against LIFE.md's 12 GB threshold. Two lives under
  `memcap 12` each = 24G, which is under the 30G `jobs.slice`. The store adds about 7 MB per episode (about +2 GB at 300 episodes).
- **The gain would shrink anyway.** With the GPU busy only 34-42% of a night, two interleaved lives might reach 1.4-1.7x throughput
  today. After X1 the GPU is busier, which leaves about 1.1-1.3x (e). X1 gives 2.2x per life with no VRAM risk.
- Verdict: keep "one brain job at a time". Revisit only if the profile shows an allocated peak under about 11 GB and X1 is in.
  Co-running a life with a GPU-bound growth job is unmeasured. Without MPS the time-slicing would likely stall the life's
  tiny-kernel loop, so do not try it without a measured pilot.

## 6. Pending measurements (both queue lines exist; neither has run)

- `profile_life.py` (5th in `gpu.queue`): top night kernels, utilisation per phase, peak VRAM (allocated), RSS, seconds per component.
  It settles the 0.5 s/step decomposition and section 5.
- `prove_exact_gpu.py` (**not queued**; line in `LIFE.md` section 6): PASS EXACT or not for X1 on the 3090. It runs in 3 min, and
  X1, the biggest item in this file, waits on it.
- `profile_small.py` (not queued): the matmul roofline. It decides N5 and N6.
- Note: `tools/cpusim.sh` named in the task does not exist in `tools/` (CPU-pool scripts are `pool_queue.sh`, `aws_cpu_*.sh`).
