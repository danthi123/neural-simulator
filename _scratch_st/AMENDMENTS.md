# ST amendments (to STACK_DESIGN.md / STACK_BARS.md)

## A1, 2026-12-31, BEFORE any screen data (build step). No bar, threshold or label changes.
1. **Three queue jobs, one per life** (workflow task), not one. The 45-minute hard stop becomes 15 minutes per life
   (`--deadline-s 900`); an arm not started by then is not run, and counts as missing (VOID).
2. **Processes.** Design s3 says `cortex.plastic` is built once per `Cortex`. In the code it is built once per `Brain`
   (`self.cortex = LiveCortex(raw_cortex)`), so only the reader forces a fresh `Cortex`. Each life runs two child
   processes: REF-R first (reader1), then REF-MX, XFER-R, STACK, STACK-h, STACK-n (reader2). Every probe reseeds per
   question, so the order changes no reply.
3. **Early stop is per life.** XFER and STACK arms are skipped on a life whose REF-MX LL-R is not the stored numbers
   (S4a), or whose R home asserts fail or REF-R is off by more than 1 (S4b).
4. **Files.** One combined `res/STACK_<life>_s42.json` (donor D: `STACK_D_...`) plus the design's per-arm
   `res/<ARM>_<life>_s42.json`. The bar table is `stack_bars.py` (the design's `stack_table.py`).
5. **D fallback** (`--donor D`) reruns REF-MX beside the D arms.
6. **S3c** is applied literally to STACK (a = 1); STACK-h and STACK-n logit differences are recorded, not barred.
7. **Queue.** The design says the queue was paused. At build time `research/queue/GPU_PAUSE` did not exist and the
   queue was running (it had been resumed outside this step), so the three lines are inserted at the front of a live
   queue. This step did not pause or resume anything.

Checked on CPU before launch: `test_stack_blob.py` (synthetic tensors and the real MX / R / D adapter files),
`test_stack_bars.py` (the stored reference table and each label), `dryrun.py` (the full screen on a synthetic 2-layer
RWKV-7 with random weights; no cortex weights loaded).

## A2 (2026-12-31, before any screen data; skeptic FLAGS on cc281018e)
- File layout only: per-arm files move to `res/arms/<donor>_<arm>_<life>_s42.json` (the "STACK" arm's per-arm file had the combined file's path; a D fallback would also have overwritten R-run files).
- Per-life wall stop raised 900 s -> 1800 s (L-dev-05 MX probes ~109 s/arm vs ~50 s on L-dev-03); no bar depends on it.
- A missing donor arm with home asserts passing is plain VOID (fix and rerun), not an S4b fallback trigger, as STACK_BARS.md already says.
- If the recomputed wrong-winner set is not 14 items, stack_bars.py flags it and S1c is not read until an amendment.
No bar, threshold or label changes.
