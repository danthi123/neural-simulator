# 7.2B (g1n) feasibility on the 3090 (24 GiB), 2026-12-25

Script `_scratch_sc/feas.py` (fresh home, cuda fp16, explicit sleep 480 steps / lr 5e-4 / KL 3 / rank 8, 5 generic chat turns,
hoisted tmix default ON). Raw JSON/logs: `_scratch_sc/feas_*.json|log`. Peak VRAM = torch max_memory_allocated. No brain default changed.

| run | load GiB | chat peak GiB | raw decode ms/tok | mean turn s (5 turns) | night 480 steps, rank 8 |
|---|---|---|---|---|---|
| g1n-1.5B | 8.7 | 8.71 | 7.2 | 0.72 | OK: 117.6 s, peak 10.63 GiB, loss 3.21 -> 0.14, recalls the told fact |
| g1n-7.2B | 13.9 | 13.69 | 25.0 | 0.81 (0.52-1.4, reply-length dependent) | OOM at once (0.0 s), peak 20.1 GiB |
| 7.2B, probe: frozen copy kept fp16 + fp16 autocast | same | 13.7 | 25.0 | 1.4 | runs: 212 s, peak 19.64 GiB, but loss goes to NaN (fp16 overflow, no scaling) |
| 7.2B, probe: same + bf16 autocast | same | 13.7 | 25.5 | 1.0 | OOM (peak 20.2 GiB; autocast weight-cast copies) |
| 7.2B, probe: fp16 copy, no autocast | same | 13.7 | 25.3 | 0.5 | fails: fp32 adapters x fp16 weights dtype mismatch in _tmix |

(The 1.5B load figure of 8.7 GiB is larger than its fp16 weights alone; the 7.2B load is the plain fp16 cortex, 13.9 GiB. The
GPU was shared with a ~3 GB desktop/other-process floor, so ~20.5 GiB was usable.)

## Findings
- Hoisted tmix path (default ON, `PlasticCortex.hoist_tmix` True) ran at 7.2B in the chat and night paths without error.
  Not checked for bit-equality at 7.2B (the 12-24 exactness proof is at smaller sizes).
- Chat/inference at 7.2B fits easily: 13.7 GiB peak, 25 ms/token raw decode (3.5x the 1.5B), turns about 1 s. 0 empty replies in
  these 5 turns (too few to speak to the 2.9B empty-reply issue). Replies at 7.2B with a fresh home were a little odd
  (turns 2-3 echo the earlier user line, turns 4-5 "I don't know what you mean"), a fresh-home quality note, not a measurement.
- The night does not fit. Cause: `PlasticCortex.__init__` makes `self.z = {k: v.to(torch.float32)}`, a full fp32 copy of the
  cortex weights, next to the fp16 cortex that stays resident for speaking: 14.4 GiB fp16 + about 29 GiB fp32 = ~43 GiB at
  7.2B (1.5B: 3 + 6 GiB, fine). Rank and step count do not touch this: the OOM is in constructing the plastic cortex, so
  rank 4 / fewer steps cannot help (not run, same allocation). Host RAM was not the limit (memcap 26 sufficed).
- Leaving the frozen copy fp16 (no copy, ~19.6 GiB peak with the resident cortex) makes the night run (212 s) but the
  adapters/grad path then needs mixed precision; plain fp16 autocast gives NaN losses, bf16 autocast re-OOMs.

## Verdict: NOT FEASIBLE for the nightly sleep as the code stands (chat feasible)
Limit: 24 GiB VRAM vs the fp32 weight copy in PlasticCortex (about 43 GiB needed). A route that might fit: a default-OFF
`PlasticCortex` dtype switch with the frozen weights shared in fp16 and the matmuls cast per-layer (or bf16 weights
stored once) plus loss scaling or fp32 accumulation, sized by a SLEEP_DEFAULTS row for 7.2B; the probe shows ~19.6 GiB
peak is reachable, leaving about 1 GiB of headroom on this card, so it is marginal on the 3090. No AWS launched.
