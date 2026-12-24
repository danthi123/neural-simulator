# Where a brain life's time goes (and what to do about it)

Scope: read-only audit of `brain/{brain,cortex,plastic_cortex,sleep,hippocampus,blend,recollection,recall_choice}.py` and
`brain/eval/{life,life_weekly,life_long}.py`, the c6 / EXPLORE life jsons (`_scratch_ll/lives/*.json`, 3090, 12-23),
`_scratch_ll/HARNESS.md` (c6 timing, 24 lives) and `_scratch_data/AWS_LIVES.md` (A10G smoke). No GPU job was run (the card was busy
and the queue is serial); no file under `brain/`, `tools/`, `_scratch_*` was edited. Every number is MEASURED (m) from those logs or an
ESTIMATE (e) with its basis. Classes: EXACT = bit-identical outputs, NUMERIC = float drift, needs re-baselining (c6 lives, null bands),
BEHAVIOUR = changes the brain.

## 0. Answer in four lines

1. No, the life code is not optimised. A life is 87% (3090) to 97% (A10G) sleep, and the sleep is a Python loop over TOKENS inside every
   layer: about 113,000 aten ops (about 2 x 10^5 kernel launches with autograd) per 0.5 s step, a 1.5B model reading its 6 GB of weights
   at about 135 tokens/s. The GPU is launch-bound, not compute- or bandwidth-bound (floor about 0.04 s/step, observed 0.5 s).
2. The RWKV-7 CUDA kernel is NOT used anywhere. `brain/cortex.py:16` sets `RWKV_CUDA_ON=0`, so even the speaking path runs the rwkv
   package's Python `for t in range(T)` WKV loop; the sleep's PlasticCortex has its own per-token loop (autograd, no kernel exists for
   it). No torch.compile, no CUDA graphs, no autocast, no fla/triton in the venv. TF32 is on process-wide (rwkv sets it at import).
3. One EXACT change is already built and proven bit-equal on the CPU: hoisting the loop-invariant outer products and using `unbind`
   instead of `t`-indexing in `PlasticCortex._tmix` cuts aten ops 3.0x (fwd+bwd). Estimate: night 4.0 -> about 1.7 min on the 3090,
   12.4 -> about 5.3 min on the A10G, life 560 s -> about 290 s. GPU proof script ready (section 6).
4. NUMERIC changes (chunked WKV scan, batching the two sequences of a step, batching the B* candidates) are worth 6-10x on the night and
   about 3x on the probes, but they invalidate c6; `--b0` replicate lives (HARNESS.md section 2) are the re-baseline path.

## 1. Where the seconds go

### 1a. A 3-day dev life, `life_weekly --arms intact`, RTX 3090 (m: 9 lives, `_scratch_ll/lives/_ll_*.json`, timing fields)

| component | seconds | share | basis |
|---|---|---|---|
| model load (rwkv, fp16 to GPU) | 2.6-4.0 | 0.5% | m `model_load_s` |
| day 1 + day 2 living (9 + 10 turns) | 7.2-8.6 + 9.0-9.9 = about 16.5 | 3% | m `live_s`; about 0.87 s/turn |
| night 1 (6 pending, 9 stored) | 240-260 (one 310 outlier) | 44% | m `nights_s` |
| night 2 (8 pending, 17 stored) | 237-277 | 43% | m; flat in pending and in store size |
| day-3 probe, 30 questions, intact | 54.9-62.9 (mean 57) | 10% | m `probe_s` |
| total | 555-636 (c6 4-arm: 618-649) | | m `total_s` |

c6 4-arm lives add the other three arms: adapters-off 54 s, hippocampus-off 9 s, both-off 10 s (HARNESS.md section 3, m).

### 1b. Same life on an AWS A10G (g5.xlarge)

Night 740/761/745 s = 12.4 min flat (m, smoke 12-23, pilot1 3 days, pending 8/13/5); live turn about 2.6 s (3.0x the 3090);
life_weekly intact arm 153.5 s vs 55.6 s (2.76x). The A10G has 0.64x the 3090's memory bandwidth and about 0.9x its TF32 rate, so a
bandwidth/FLOP-bound job would be about 1.5x slower, not 3x: the job is bound by the host core's launch rate (e: g5 Xeon/EPYC core
vs a desktop core), which is exactly what a 100k-launch step looks like. Every launch removed gains MORE on AWS than on the 3090.

### 1c. Inside one night (480 steps, 1.5B)

Defaults at 1.5B (`brain.SLEEP_DEFAULTS`): 480 steps, lr 5e-4, kl_weight 3.0, adapter rank 8. Per step (`brain/sleep.py:600-770`):
one episode drawn with replacement by effective strength + one of 3 ORDINARY keep texts (`rng.choices`), each its own batch-1 forward
(T = (T,C) tensors, no batch dimension), one summed loss, one backward, one `Adam.step` (about 96 tensors, no clipping, no schedule).
Token lengths (m, tokenised from the life jsons): episodes 23-48, mean 36; keep texts 44 / 26 / 23, mean 31; so about 67 tokens/step,
about 32k tokens/night. No gradient checkpointing, no recomputation across steps (the adapters-off reference log-probs of the 3 keep texts
are computed once per night, before the loop).

| item | measured / estimated | basis |
|---|---|---|
| step time | 0.50 s (240 s / 480) | m |
| aten compute ops per step, L=24 (e from the 0.1B CPU count x2) | about 113k (fwd about 17k, bwd about 96k incl. autograd nodes) | `count_ops.py`: 0.1B T=67 fwd+bwd 56.7k at L=12 |
| per-op cost implied | about 4.4 us | = 0.5 s / 113k: eager PyTorch dispatch rate |
| share of ops in the per-token WKV loop | about 80% (110 non-loop ops/layer vs 13 loop ops/token/layer) | `count_ops.py` T=36: 578 ops/layer/fwd |
| keep-term (KL guard) share | about 46% = 31/67 tokens: about 110 s/night | e; no `near_miss` guard texts by default (`guard=[]`), `sleep_rehearse` off |
| GPU floor, batched | about 0.04 s/step (weights 6 GB fp32 read 4x = 24 GB at 936 GB/s = 26 ms; about 0.4 TFLOP TF32 = 16 ms) | e |
| episode choice, tokenise, H2D of targets, 2 `float()` syncs per step | under 2% (CPU-bound, so syncs hide) | e |
| `Adam.step` | about 1% | e |
| save / adapters write / `refresh()` / `_plastic()` (6 GB fp32 weight copy) per night | 2-5 s total | e (16 MB adapters, 6-8 new episodes x 7 MB) |

Answers to your questions on the sleep:
- Whether nights with no new episodes still sleep: NO. `Brain.close()` sleeps only `if self.sleep_on_restart and self.pending()`
  (episodes with `created > last_sleep`; `brain.py:3342`). A day of questions only, or a skipped day in life_long, has no night. But
  one pending episode costs the full 480 steps: night cost is flat in pending count (m: 6 vs 8 pending, 242 vs 240 s; A10G 740/761/745).
- Whether all episodes are replayed every night: the whole non-silent store is the replay pool (`_night_episodes`), sampled 480 times with
  replacement, weight = strength x (1 + age_days)^-0.5 (permanent >= 3). Not a pass over all episodes, so cost does not grow with the
  store; the dose per episode dilutes as the store grows (a behaviour question, not a speed one).
- KL guard cost: the keep forward+backward, about 46% of the night (above). It cannot be cached (the adapters change every step).
- Data prep per step: `rng.choices` O(N episodes), python-trie tokenise (about 0.1 ms), `torch.tensor(ids)` H2D. Negligible.
- Optimizer: `torch.optim.Adam` over about 96 fp32 tensors (A_k, B_k, A_v, B_v per layer, 3.9M params), default foreach.
- dtype: speaking path = rwkv `cuda fp16` (fp16 weights, fp32 matrix state, RESCALE_LAYER 6); sleep and, once any adapter is non-zero,
  ALL speaking (`LiveCortex.active`, `brain.py:464-510`) run PlasticCortex: fp32 copy of the weights (`z`), fp32 compute with TF32
  matmuls (`cuda_precision` default "fp16" leaves rwkv's `allow_tf32=True` on), fp32 state. No cudnn flag matters (no convs).

### 1d. Generation (day turns) and probes

- Tokens: `Cortex.speak` max 120, stops at a blank line; measured replies average 15.8 tokens (day) and 10.6 tokens (probe), max 56.
- Loop per token (`cortex.py:speak`, `blend.py:blend_speak`): per-token `for t, c in counts.items(): logits[t] -= ...` (about 3 launches per
  token already generated), `pipe.sample_logits` (CUDA path: `argsort` over the 65k vocab, `cumsum().cpu()` = a D2H sync, `multinomial`,
  `int()` = a second sync), `pipe.decode(out)` of the whole reply each token, then ONE single-token forward. Per-token host syncs: yes,
  2-3. One forward_one is about 1.5k-3k aten ops (e: 1472 ops at L=12 measured on the CPU, `count_ops.py`), about 10-16 ms (the HIL 0b
  record says about 16 ms at 1.5B on the 3090) vs a bandwidth floor of about 3.3 ms (3 GB fp16 / 936 GB/s): launch-bound again.
- State handling: `copy.deepcopy(state)` at the start of every `speak` and of every `Cortex.read` (72 tensors, about 13 MB, GPU); the
  plastic path adds `s.to(dt)` x72, `s.clone()` x72 and `n.to(s.dtype)` x72 per token. Cheap next to the 1.5k+ forward ops.
- Day turn (m about 0.87 s; e split): speak about 0.2 s, 4-5 reads of the same short prompt/exchange (cue, heard turn, commit, store) about
  0.3 s, `rc.observe` 0.034-0.082 s (m `recall_choice_ms.observe`), on question turns `rc.choose` 0.16-0.34 s (m `choose`, grows with the
  store: 156 ms at 1 episode, 338 ms at 9-17).
- Probe, 30 questions: 55.6 s (m) = 1.85 s/question. DECOMPOSITION (e, from the c6 arm times): hippocampus-off 9.3 s and both-off 10 s vs
  adapters-off 54 s vs intact 55 s. Adapters-off runs the raw fp16 path and costs the same as intact, so the plastic path is not the cost;
  turning the hippocampus off removes about 45 s. That 45 s is the default stack's per-question machinery:
  - B* gate (`recollection.bstar`, blend gate): 28 of 30 questions end in "?" and run it (m `read: true`). For each of K=8 candidate
    episodes it builds a state, reads the prompt, greedily decodes up to 12 tokens (`_greedy`, a forward_one + `float`/`argmax`/`decode`
    per token), then teacher-forces the same ids again from the birth state (`_lp`, another prompt read + a forward_one per token).
    About 8 x (2 reads + 2 x len(ids)) = 120-130 forward_ones + 16 short reads per question: about 1.2-1.5 s = 65-75% of a probe
    (e; this is the largest single item that is not sleep).
  - `rc.choose` reads about 0.29 s x 28 = about 8 s (m on day-2 question turns, scaled).
  - pass 1 + pass 2 for the 13 turns where the gate fired (draft, `_ir_read`, 2 frozen read streams, blended reply with THREE streams per
    token: slept speaker + frozen+trace + frozen), `commit_exchange`, `rc.observe`: about 8 s (m: 74 blended steps in 13 turns).
- Probes are sequential, one fresh Brain per arm (`probe_arm`), one question at a time with a `_snapshot`/`_restore` of Python state (cheap)
  and `_fresh(b)` clones of the base state (72 tensors). No state is carried between questions (by design), so questions could run in
  parallel in principle but share the single GPU stream.

### 1e. Disk, save, load (m sizes from `brain_data/_ll_b0_ss42_s42/trunk`)

Trunk at 17 episodes = 151 MB: adapters 15.8 MB (fp32 state_dict, rewritten after every night), inquiry episode 6.8 MB, episodes about 7 MB
each (fp16 deltas of all 24 layers: 24 x 32 x 64 x 64 x 2 B), `recall_stats.pt` 85 KB, small json. Per night: `save()` writes the new
episodes once (atomic tmp + replace), adapters once; about 60-70 MB, under 1 s. Per probe arm: `shutil.copytree(trunk)` (151 MB) +
`Brain.__init__` (torch.load of every episode, `weights_only=False`) + `rmtree`: est. 0.3-1 s of the arm's 55 s. Per day: Brain load of
the whole store. All of it scales linearly with the store: at 300 episodes a trunk is about 2.1 GB (copytree + load + 2.1 GB of host RAM
per Brain, against memcap 16G) and /home is btrfs with snapper (a deleted probe copy frees no space until snapshots roll off).
Not a bottleneck for 3-day lives; a few percent of a 60-day life and a RAM risk.

### 1f. Projection for life_long (formula, 3090)

seconds = (session days with pending episodes) x about 245 + turns x 0.87 + per checkpoint per arm: questions x 1.85 s (hippocampus-on
arms) or x 0.3 s (hippocampus-off arms) + about 1-5 s copy/load. A 30-session life with 4 checkpoints x 60 questions x 1 arm = 2.0 h of
nights + 7 min of live + 7 min of probes: nights are still about 90%. On the A10G multiply by about 3.

## 2. Is the RWKV-7 custom CUDA kernel used?

No. `brain/cortex.py:14-16` sets `RWKV_V7_ON=1`, `RWKV_JIT_ON=1`, `RWKV_CUDA_ON=0` (setdefault). In the rwkv package (0.8.32,
`rwkv/model.py:491-575`) `RWKV_CUDA_ON != 1` selects `RWKV_x070_TMix_seq` with `for t in range(T)` over per-token `bmm`s (it is
`torch.jit.script`ed, so no Python dispatch, but still one kernel group per token per layer); `RWKV_CUDA_ON=1` would JIT-compile
`rwkv/cuda/rwkv7.cu` (`wkv7s`, forward only, fp16/bf16/fp32; nvcc is at /opt/cuda/bin/nvcc on this host; unchecked on the AWS AMI).
PlasticCortex re-implements the sequence math in plain autograd Python (`plastic_cortex.py:_tmix`, same loop), so no inference kernel
could serve it anyway. `fla` (flash-linear-attention) is imported lazily by `brain/spiking_twin.py` but is not installed in `.venv`
(pip list: torch 2.11.0+cu128, triton 3.6.0, rwkv 0.8.32, no fla).
Flags: no `torch.compile`, no `CUDAGraph`, no `autocast`, no `set_float32_matmul_precision`, no `cudnn.benchmark` anywhere in `brain/`
(grep). TF32 matmul/cudnn ON (rwkv import, `model.py:11-12`), turned off only with `--cuda-precision fp32`.

## 3. EXACT speed-ups (bit-identical outputs; proof stated)

| # | change | est. gain | proof |
|---|---|---|---|
| E1 | `PlasticCortex._tmix`: hoist the loop-invariant `vk = v (x) k`, `ab = -kk (x) kk*a` out of the T-loop as ONE batched `bmm` each (same op, K=1, one product per element), `.unbind(0)` the per-token views instead of `x[t]` indexing (T `SelectBackward` zero-fills of the full (T,...) tensor become one `UnbindBackward`), keep the recurrence `state*w + state@ab + vk` and `state@r` op for op. Prototype: `_scratch_speed/hoist_tmix.py` (in-process patch). | aten fwd+bwd ops 27,040 -> 8,992 (3.0x, m on CPU, 0.1B, T=36). Night 4.0 -> about 1.7 min (e: 0.05 s GPU floor + 0.45 s / 3.0 = 0.2 s/step, 2.4x), life 560 -> about 290 s (1.9x); A10G night 12.4 -> about 5.3 min. Also speeds every PlasticCortex read (cue reads, `rc` rows, speaking after a night) by 1.2-1.5x. | CPU fp32: logits, state, all adapter grads `torch.equal` (m, `python hoist_tmix.py`). GPU/TF32 is NOT yet proven: cuBLAS may pick a different (non-TF32) kernel for batch 1152 than for batch 32 at K=1. `prove_exact_gpu.py` checks logits, grads, 24-step `sleep()` losses and adapters sha256 on the 1.5B/3090. Not EXACT -> NUMERIC. |
| E2 | Probe: `bstar` reads the SAME prompt from `base` in all 8 `_lp` calls (`recollection.py:_lp`, `cx.read(prompt, base)`); read once, deep-copy the state per candidate. Same for the cue read `similarities()` run by the gate and again by `recall`/`_recall_plain` in one turn. | 7 of 16 short reads per question: about 0.15-0.2 s of 1.85 s = 8-10% of a probe (e) | the reads are deterministic given (text, state, weights); assert the cached logits/state equal a fresh read on the first question of each arm. |
| E3 | Probe/day: replace the per-token `for t,c in counts.items(): logits[t] -= presence + c*frequency` by one `index_put_` of the same fp32 values (unique indices, one fp32 subtraction each). | under 1% (replies are 10-16 tokens) | bit-identical elementwise; unit test. Only worth it with long replies. |
| E4 | Sleep loop: keep the two per-step losses as tensors and sync once per 20 steps (log cadence); cache `torch.tensor(ids[1:])` and the encoded episode per index. | 1-2% (CPU-bound so syncs hide) | losses list identical (store tensors, `float()` at the end). |
| E5 | CUDA-graph the single-token forward (raw fp16 path and the plastic path) with static state buffers; sampler stays outside. The B* gate is about 70% of a probe and is all single-token forwards: 10-16 ms -> about 4-5 ms. | probes 55 -> about 25-30 s (e: 2.5-3x on decode-bound parts); day turns 5-10%. NOT worth it for sleep (shapes vary per step; 100k kernels still cost about 2.5 us each in-graph = 0.25 s, so graphs without E1/N1 give under 2x). | EXACT only if capture does not change cuBLAS algorithm choice (private workspace under capture) or the TorchScript fuser plan; prove with a 1k-token logits bit-compare, else NUMERIC. Medium effort, fragile with `LiveCortex`/`Blend` monkey-patching. |
| E6 | `probe_arm`/`live_reasks`: `cp -a --reflink=always` (btrfs) instead of `shutil.copytree`, `rmtree` after. Never hardlink (files are replaced atomically but a probe Brain that writes in place would corrupt the trunk). | 0.3-1 s per arm now; about 5-10 s per arm at 300 episodes; also stops duplicating 2 GB of blocks into snapper snapshots | byte-compare the copy's sha256 list. |
| E7 | Scheduling (no code): run 2 lives at once on the 3090. A life is one host core launching tiny kernels; VRAM is 9.7 GB of 24. Needs a measured peak host RSS per life (memcap 16G x 2 = 32G > jobs.slice 30G; `/usr/bin/time -v` on one life; if <= 12 GB it fits) and the CUDA time-slicing to interleave (no MPS: kernels do not overlap, but idle gaps are used). | 1.2-1.7x aggregate lives/hour (e; hard to bound: after E1 the GPU is busier, so the gain shrinks) | outputs are per-process deterministic; verify with the B0 replicate parity check run concurrently (a2_score.py parity). Do after E1, measure first. |

Recommended order: E1 (largest, cheapest, provable), E4+E2+E6 (free), E5 only for probe-heavy long lives, E7 as an ops experiment.

## 4. NUMERIC speed-ups (needs `--b0` re-baselining; c6 lives and null bands are not comparable afterwards)

| # | change | est. gain | why NUMERIC |
|---|---|---|---|
| N1 | Replace the per-token WKV loop in PlasticCortex by a chunked parallel scan (own torch implementation with chunk 16-32, or flash-linear-attention `chunk_rwkv7` with its own backward; `spiking_twin.py` already wraps it, off the shelf, but fla is not installed in `.venv` and is Triton/CUDA only) | ops per layer-forward 578 -> about 130 (T=36); sleep 3-5x over today, 1.5-2x over E1; also kills the loop in every plastic read | different summation order and the state@ab TF32 rounding of today's loop disappears (more accurate, not the same); 480 Adam steps can amplify the difference into a different reply on knife-edge items (c6 reproduced 718/720 replies run to run on the same code) |
| N2 | Batch the episode and the keep text into one right-padded (B=2, T=max) forward with a loss mask (PlasticCortex is (T,C) only; needs a batch dimension). Causal, so right padding cannot change earlier positions | halves the non-loop ops and the weight reads (24 GB -> 12 GB per step), loop steps 67 -> 44: about 1.5-1.8x on top of N1 | matmul shapes change (M=2T rows), different cuBLAS kernels |
| N1+N2 | | night about 25-40 s on the 3090 (6-10x), life 560 -> 120-150 s; A10G night about 1.5-2 min | |
| N3 | B* gate: decode the K=8 candidates in lock-step as a batch of 8 (greedy argmax, same stop rule per row), one batched `_lp` | gate 1.3 s -> about 0.25 s; probe 55 -> about 15 s | needs a batched raw forward (the rwkv package has none; PlasticCortex with batch from N2 could serve with adapters off, but it is fp32 not the fp16 raw path, a second numeric change); fp16 batch-8 gemm vs gemv changes logits by about 1e-3 and can flip a greedy argmax, hence a rho, hence a gate decision near the 0.873 bar |
| N4 | `RWKV_CUDA_ON=1` for the raw cortex (wkv7s forward kernel for every multi-token read: gate prompt reads, `store`, `frozen_streams`, `_ir_read`, `commit_exchange` when adapters are off) | 5-10% of a probe; 1-3% of a day | kernel arithmetic differs from the loop (fp16 inputs); nvcc/ninja JIT on every AWS boot (unchecked) |
| N5 | `torch.compile(mode="reduce-overhead")` of the plastic forward/backward | unclear: TorchDynamo unrolls the Python T-loop (compile time grows with T, recompiles per T); not recommended before N1 | fusion changes rounding |
| N6 | bf16 / TF32 off for the sleep matmuls | none while launch-bound | would change everything |

## 5. BEHAVIOUR changes (do NOT do as speed fixes; listed for the owner's decision)

- Sleep steps 480 -> 240 (halves nights; dose per episode halves), or steps proportional to the number of pending episodes (the night is
  flat today, so a 1-episode night over-doses and a 13-episode night under-doses relative to each other), or sleeping every k-th day.
- Fewer B* candidates (K=8 -> 4) or early exit at the first candidate over the bar (`best` = max over all 8 today): about 2x on the gate;
  changes which episode wins.
- Dropping the keep (KL) term every other step: about 20% of the night; changes language protection.
- Probe arms: the c6 4-arm life costs 1.2x the intact-only life; EXPLORE already uses `--arms intact`.
Each needs prereg + six seeds + the usual verdict path.

## 6. What was built and how to prove it on the GPU

Files (all new, under `_scratch_speed/`; nothing in `brain/` touched):
- `count_ops.py`: aten-op counts per PlasticCortex forward / forward+backward / single token (CPU, 0.1B; x2 for L=24).
- `hoist_tmix.py`: E1 as an in-process monkeypatch; `python hoist_tmix.py` (via `tools/cpusim.sh 4 --`) prints the bit-equality check and
  op ratio. Result: logits/state/grads bit-equal, 27,040 -> 8,992 ops.
- `time_hoist_cpu.py`: CPU wall (compute-bound there: 322 -> 272 ms, so the CPU number says nothing about the GPU).
- `prove_exact_gpu.py`: the GPU proof + ms/step + `sleep()` 24-step end-to-end sha compare. Queue (about 3 min, not yet queued):
  `bash /home/dant123/Projects/sim/tools/gpu_queue.sh add 'cd /home/dant123/Projects/sim/_scratch/wt-mixday && bash tools/memcap.sh 16 -- /home/dant123/Projects/sim/.venv/bin/python -u _scratch_speed/prove_exact_gpu.py > _scratch_speed/prove_exact_gpu.out 2>&1'`
  PASS line = "PASS EXACT". To adopt E1 for real: move `_tmix_hoisted` into `brain/plastic_cortex.py` as the default-branch loop, add a
  test (original vs new, `torch.equal` on logits/state/grads, adapters on and off, T=1 and T>1, deposit/gate branches untouched), and
  re-run one `--b0` life per device to show the c6 band is unchanged (it must be bit-identical, so replies should match 30/30).

## 7. Caveats

- The decomposition of the 55 s probe and of the 0.5 s step is an ESTIMATE (op counts + the arm-time contrasts); a 3090 profile
  (`torch.profiler` on one night and one probe) would settle it and is the first thing to queue after `prove_exact_gpu.py`.
- Op counts are from the 0.1B CPU model (L=12) scaled x2; the per-layer structure is identical at 1.5B (L=24), only widths differ.
- The 4.4 us/op figure treats the step as purely CPU-bound; part of it is GPU time for tiny kernels (about 2-4 us each), so removing
  launches helps up to the point where the matmul/bandwidth floor (about 0.04 s) shows.
- 3090 night measured 237-277 s here; the "4.6 min" in the task facts was an estimate and is 15% high.
