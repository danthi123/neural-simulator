# Small-model harness speed (growth_yardstick tfm_small, born-with-hippocampus)

Scope: read-only audit of `brain/experiments/growth_yardstick.py`, `_scratch_gs/plugins/tfm.py`, `_scratch_bh/` (bh_run, plugins/hctx.py, bhcommon.py)
and the result jsons. Nothing under brain/, tools/ or _scratch_* was edited and no GPU job was run (the 3090 showed 98% use from a
running round). Every "gain" below is an ESTIMATE from the jsons and FLOP counts unless it says measured. The one new file besides
this report, `profile_small.py`, measures the open questions on an idle 3090 (queue line at the end). Classes: EXACT = bit-identical
outputs (and how to prove it), NUMERIC = float drift, needs re-baselining, BEHAVIOUR = changes what the brain learns.

## 1. Where the time goes (measured, from jsons)

| run | wall | train | eval+fork | note |
|---|---|---|---|---|
| tfm_small 16M (baselines/tfm_small.json) | 259 s | 167 s (10.45 s/Mtok) | 92 s = 36% (5 ckpts x 18.4 s) | |
| tfm_small 82M (fill/) | 995 s | 850 s | 144 s = 14% (8 ckpts x 18.3 s) | |
| tfm_small 2M on AWS A10G (awssmoke) | 78 s | 29 s | 50 s = 64% (2 ckpts x 24.8 s) | A10G train 14.5 s/Mtok = 1.4x slower than the 3090 |
| tfm_replay 82M | 2687 s | 2371 s | 316 s | eval 39.5 s/ckpt (fork replays) |
| BH A0 1M smoke (tfm cortex) | 19 s | 10.4 s | 9.0 s | GPU was shared, a second smoke gave 4.3 s |
| BH A1 1M smoke (hippocampal read) | 116 s | 24.4 s (2.3x A0) | 91.5 s (3.8x the train time) | GPU was shared; at 16M with 5 ckpts eval would be ~half the run |
| kn3 (CPU count tables) 82M | 394 s | | | 16M ckpt 74 s vs 8M 20 s: superlinear |

- Data time is zero. `S` is a GPU int64 tensor, a window is a slice, there is no DataLoader and no host copy per step.
- No per-step host sync: `ce.double()` accumulates on the GPU, `clip_grad_norm_` has no `error_if_nonfinite`, lr is a python float into
  fused AdamW. The loop is GPU-bound, not launch-bound (42.6 ms/step for roughly 500 kernels).
- Already done (nothing to gain): bf16 autocast, SDPA (flash path for `is_causal`), fused QKV, fused AdamW, head only on scored positions
  (`keep_from`), tied embedding, data on device, `set_to_none`.
- Achieved: 1489.8 GFLOP/step (validated by FlopCounterMode, `_scratch_gs/FLOPS.md`) / 42.6 ms = about 35 TFLOP/s. The 3090 peak with fp32
  accumulation is 71 TFLOP/s on the nominal sheet, but I recall GeForce Ampere running fp32-accumulate at half rate (about 35.6). If that is
  true the step is already at the roofline and kernel-level work (compile, fusion) can gain at most the elementwise share. `profile_small.py`
  settles this with an 8192^3 bf16 matmul, so do not build on either number before it runs.
- FLOP anatomy of a step: 83% layer matmuls (25M params x 8192 tokens, because every window recomputes the 64-token prefix WITH gradient),
  13% the 16000-way head (only the 4096 scored tokens), 4% attention and the rest. Half of the layer compute is the prefix.
- Eval anatomy: 3 matrices per checkpoint (heldout about 0.5M, control 1M, first1M 1M tokens) at about 6 us/token, against about 3.5 us/token
  for an ideal forward at 35 TFLOP/s. Pure eval is about 15 s of the 18.4 s (the rest is the uptake fork: deepcopy, 244+ steps, 3 probes).

## 2. Proposals

Ranked by (gain x safety). "Gain" = share of the run it removes.

| # | proposal | class | est. gain | proof / cost |
|---|---|---|---|---|
| 1 | Fewer checkpoints for EXPLORE/dev runs: a `--ckpts 4,16` flag (today the list `CKPTS_M` is a constant). Eval is a no_grad pass and the fork is a deepcopy, so the training trajectory and every KEPT checkpoint are unchanged. | EXACT | 16M tfm: 5 -> 2 ckpts saves 55 s of 259 s (21%); BH A1 saves about 25% (3 x ~90 s of ~850 s est.). Zero for 82M finals that need the curve. | diff the retained checkpoint records against a full run: byte-equal. 10 lines. |
| 2 | `--fork 0` ("lr pick only", already exists) for every lr/size pick and smoke: drops the uptake fork (about 3.5 s/ckpt) and the 3 probes. | EXACT | 3.5 of 18.4 s per ckpt (19% of eval), plus nothing for finals | already in the code, just use it for picks |
| 3 | Persist the dense one-hot code matrix in `HStore` (BH sep=rand). Today every `_read` builds `zeros(rb=8, cap=16384, N=2048)` fp16 (537 MB) and scatters into it, 8 times per forward, then bmm. Keep `Dn` [B,cap,N] fp16 (4.3 GB, +4.3 GB VRAM, +4.3 GB per `clone()` for forks) and update the 127 written rows in `commit`. | EXACT | removes about 13 GB of memory traffic per read, about 12-15 ms of ~100 ms/step (A1 24.4 s/Mtok): 12-15% of A1 train; eval reads too | bit-identical because the same 0/1 fp16 values enter the same `bmm`; assert `o` equality for 20 windows. VRAM check against memcap 16G first. |
| 4 | Sync-free eval accumulation in `TfmLearner.eval_mat` and `bhcommon.eval_mat2`: boolean-mask `nl[:, keep]` and `.item()` force 2 syncs per 64-token chunk (about 700-2000 chunks per matrix). `keep` is a column suffix, so slice it and sum on the GPU in float64. | NUMERIC (double-ulp, order of the reduction over a slice vs a copied mask) | est. 10-25% of eval (6 -> 4.5-5 us/token); `profile_small.py` measures it and prints the absolute difference (expect <1e-12) | eval-only, state untouched. Run old and new on one frozen checkpoint, compare to 1e-10. No re-baselining of anything trained; evals shift by double rounding only. |
| 5 | Share layers 1-4 between `heldout_live` and `heldout_empty` in `eval_pair` (read is at layer l_r=4, everything before it is identical for both passes). | EXACT (same ops, same inputs) | 4/8 of one cortex pass out of three passes: about 10% of BH eval | needs a refactor of `HModel.forward`, moderate risk for the gain; do after 1 and 3 |
| 6 | torch.compile of the train step (model only). Fuses LN+residual+GELU+casts (autocast runs LN in fp32 then re-casts to bf16). Compile warm-up is 40-90 s per process and the first window (no prefix) and eval shapes would each recompile, so compile train only and `dynamic=False`. | NUMERIC | 0-15% of step time; ~0% if the 3090 is on the matmul roofline. Net loss on a 16M run (40-90 s warm-up vs 20 s saved); a win only for 82M finals (about 1 min saved of 15) | would re-baseline every loss curve by float noise; null bands for c6 lives would need re-measure. Do not take unless profile_small shows >10%. |
| 7 | Chunked fused linear + cross-entropy for the 16000-way head (no fp32 [4096,16000] logits, 262 MB written, read, saved, grad). | NUMERIC | about 3-4% of step | skip for now |
| 8 | KN count tables: replace `np.unique` over concatenate(old, new) per step by a sorted merge (`searchsorted` + `np.add.at` into the table, append new keys, one sort of the small new part). Counts are int64, so identical tables. | EXACT (prove with `array_equal` on k and c, all 3 orders) | kn3 82M 394 s -> about 100 s (CPU only, runs under tools/cpusim.sh, not on the GPU lane) | pure CPU; saves nothing on the GPU queue but frees pool time |
| 9 | Skip prefix work in the LAST layer at eval (only K,V of the prefix are needed): about 5% of an eval forward. | NUMERIC (different matmul shapes) | about 4% of eval | not worth the risk |
| 10 | Stop-grad or cached prefix K/V (Transformer-XL style) instead of recomputing the 64-token prefix with gradient. | BEHAVIOUR | stop-grad: about 28% of train FLOPs; cached K/V: about 42% | changes the gradient / context the model trains on; invalidates every tfm baseline (c6, null bands). Only as a NEW arm, never as a speed fix. |
| 11 | Two queue jobs at once on the 3090. | none | about 0% | the step is GPU-bound at 35 TFLOP/s; concurrency only shares the same SMs. The one-job rule (host RAM) costs nothing in throughput here. |

Not worth doing: tf32 (the tfm and BH paths use bf16 autocast; `--tf32` only touches the fp32 net arms), SDPA/flash (already), fused AdamW
(already), a DataLoader (data is on the GPU), CUDA graphs (the loop is not launch-bound).

## 3. Honest summary

- The training step itself is close to what this hardware gives; the harness is not wasteful there. The two real, safe levers are on the
  EVAL side and in the BH read path:
  1. 16M/EXPLORE runs spend 36% (tfm) to about 50% (BH est.) of wall time in eval and fork. Fewer checkpoints (#1) and `--fork 0` for
     picks (#2) are EXACT and take about 20-25% off an explore round for free.
  2. BH A1 trains at 2.3x the tfm step because the read densifies a 16384x2048 one-hot code per call; persisting it (#3, EXACT) is the
     biggest single code win, 12-15% of A1 train.
- Cumulative if #1-#5 land: tfm 16M explore about 25-30% shorter, BH 16M explore about 35-40% shorter, finals (82M) about 5% shorter, and
  all recorded numbers unchanged apart from #4 at the 1e-12 level.
- Finals do not get faster from any EXACT change; that needs #6 (NUMERIC, maybe 0-15%) or #10 (BEHAVIOUR, not a speed fix).
- The AWS A10G is 1.4x slower per step than the 3090 and the 2M smoke spent 64% in eval: for smokes and picks, `--fork 0` and one
  checkpoint matter more than any kernel work.

## 4. Open measurements (one queue job, nothing in-flight is touched)

`_scratch_speed/profile_small.py` is a new file outside brain/ and tools/; it only imports `_scratch_gs/plugins/tfm.py`. It reports bf16/fp16
matmul TFLOP/s (is the step at the roofline?), step ms and TFLOP/s, the top kernels and CPU time per step, eval us/token current vs sync-free
with the absolute NLL difference, and compiled step ms. NOT queued by me (a round is running). Queue line, to add under flock when the 3090 is
free (est. 3 min):

    bash tools/gpu_queue.sh add 'cd /home/dant123/Projects/sim/_scratch/wt-mixday && bash tools/memcap.sh 8 -- python -u _scratch_speed/profile_small.py'

If the roofline probe shows matmul well above 35 TFLOP/s, rows 6-7 become worth a measured try; if it shows about 35, drop them.
