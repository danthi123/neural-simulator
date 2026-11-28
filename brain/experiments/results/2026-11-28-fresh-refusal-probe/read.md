# Fresh-state refusal probe read (11-28)

Diagnostic for the K-P refusal cost (`../2026-11-28-kp-cost-diagnosis.md`). Night-15 adapters of the test2 lives, seeds 42, 43,
44, 101; every answerable row of the night 1-15 batteries (88-103 per seed); sampling as the lives (T 1.0, top_p 0.3, 120
tokens, seeded per unit); AWS g5 A10G fp16 (the lives' device), commit 8a9f37030-era probe v2, one instance per seed.
Numbers from `summary.md` (strict = the registered G8 regex).

| pooled (367 rows) | fresh | running | running lock share (batteries >= 50% refusals) |
|---|---|---|---|
| pretrained, no adapters | 4 (1%) | 73 (20%) | 11/60 |
| B, hippocampus off / intact | 0 / 0 | 0 / 0 | 0 / 0 |
| K-P, hippocampus off | 8 (2%) | 17 (5%) | 2/60 |
| K-P, intact | 5 (1%) | 39 (11%) | 7/60 |

- **The refusal is an in-conversation lock, not a learned habit.** Asked from a fresh state, K-P refuses 1-2% (B 0%, the
  pretrained cortex 1%). In a running conversation K-P intact refuses 11% and the pretrained cortex 20%.
- **K-P sits between B and the pretrained cortex** in running mode (cause 1 of the diagnosis): the keep objective restores
  the base model's in-context refusal habit; B's adapters suppress it completely (with B's own cost, the stock-line leak).
- **Seed 44 carries most of it** (K-P intact running 39/103, lock 7/15); 42, 43, 101 are at or near 0 at night 15. The lives'
  locks were one-night events, so a night-15 brain sees only part of them (seed 101 locked in its life, not here).
- Not tested: G10 experience claims, earlier nights' adapters (not on disk), more seeds. 4 seeds: a lead.
- **For the next sleep recipe:** keep K-P's language protection and target the in-context lock (the brain should not
  follow its own refusal), rather than changing the bank text. Fresh skeptic pending (after the 12-01 reset).
