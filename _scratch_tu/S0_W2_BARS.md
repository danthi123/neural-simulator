# S0 W2 bars (committed 2026-12-25 BEFORE the g1n 1.5B W2 read)

Bars: IDENTICAL to `S0_BARS.md` / PLAN.md 4.5 (same decide(), same gated grid g in {0.5, 1, 2, 4}, same probes, same arms, same
M_ctx instrument check, same dNLL cap 0.10, same Q/ID/CI thresholds, extra gains 0.1 and 0.25 report-only and never gated).
The only change is the write. Verdict label is KILL W2 / WEAK / PASS. If W2 also KILLs, the bank-write family (raw
user-turn state written into a slow bank, read by the base cortex without a reader) is KILLED; it may be retried only after a reader exists.

W2 write (brain/tonic_bank.py replay_text / common_mode_w2 / bank_w2), choices fixed before the read (0.1B CPU smoke only checked mechanics):
- Each user turn up to cp is read from the birth state ("User: <text>\n\n") with the write tap on (PlasticCortex.kv_tap); every token's
  write is replayed into ONE running bank B per layer (H,N,N fp32) in life (time) order with the cortex's delta rule and the decay forced
  to 1:  B <- B + B @ (-kk (x) (kk*a)) + v (x) k.  A later telling with the same key overwrites; nothing decays.
- Centring: mu_W2 = mean over the same 500 Switchboard lines (seed 0) of the replay of ONE line from an empty bank; subtracted ONCE
  (not n times: with overwrite the common keys saturate instead of accumulating). Then per-head Frobenius normalisation to
  rho * budget, rho = 1, budget = the W1 budget (200 Chronicles contexts, cached). Same gains g on the same read path.
- No strength weighting, no self/superseded handling (S0 uses all user turns at strength 1, as W1 did).
- Oracle bank: replay of the relevant tellings only, in time order, same centring and norm. Report-only.
- Result JSON now stamps host, gpu, git commit and write ("w2").
