# Fresh-state refusal probe read (11-28)

Diagnostic for the K-P refusal cost (`../2026-11-28-kp-cost-diagnosis.md`). Night-15 adapters of the test2 lives, seeds 42, 43,
44, 101; every answerable row of the night 1-15 batteries (88-103 per seed); sampling as the lives (T 1.0, top_p 0.3, 120
tokens, seeded per unit); AWS g5 A10G fp16 (the lives' device), commit unrecorded (`prov.code_commit` is None in all 20 units), one instance per seed.
Numbers from `summary.md` (strict = the registered G8 regex).

| pooled (367 rows) | fresh | running | running lock share (batteries >= 50% refusals) |
|---|---|---|---|
| pretrained, no adapters | 4 (1%) | 73 (20%) | 11/60 |
| B, hippocampus off / intact | 0 / 0 | 0 / 0 | 0 / 0 |
| K-P, hippocampus off | 8 (2%) | 17 (5%) | 2/60 |
| K-P, intact | 5 (1%) | 39 (11%) | 7/60 |

- **The lock only appears in a running conversation; the K-P weights set the propensity.** Asked from a fresh state, K-P
  refuses 1-2% (B 0%, the pretrained cortex 1% strict, 13% extended = 46/367). In a running conversation K-P intact refuses 11% and the pretrained cortex 20%.
- **K-P sits between B and the pretrained cortex** in running mode pooled, but not on seed 44 (K-P intact 0.379 against
  pretrained 0.340): the keep objective moves the model toward the base model's in-context refusal habit; B's adapters
  suppress it completely (with B's own cost, the stock-line leak). The hippocampus raises it: K-P running refusals 17 (off)
  against 39 (intact), all on seed 44.
- **Seed 44 carries all of it** (K-P intact running 39/103, lock 7/15; 39 of the pooled 39, and 0/264 on 42, 43, 101).
  The pooled 11% is one seed. The lives'
  locks were one-night events, so a night-15 brain sees only part of them (seed 101 locked in its life, not here).
- Not tested: G10 experience claims, earlier nights' adapters (not on disk), more seeds. 4 seeds: a lead. No causal control yet (propose: prepend one forced refusal to a fresh question, or shuffle the
  battery order); the lives' 0.89 against 0.007 persistence is not from this probe. K-P also answers less than B on 5 of 6
  lives (running refusals K-P intact vs B 0): an answer-rate NEEDS line before any K-P default-on.
- **For the next sleep recipe:** keep K-P's language protection and target the in-context lock (the brain should not
  follow its own refusal), rather than changing the bank text. Fresh skeptic pending (after the 12-01 reset).

Skeptic (12-01, sonnet): PARTLY-REFUTED. The pooled table recomputes exactly from the 20 units. Corrected above: (1) seed 44 carries all the running K-P refusals (39/39 intact, 0/264 on 42, 43, 101), not "most"; (2) "between B and pretrained" fails on s44 (0.379 against 0.340); (3) the fresh pretrained rate is cited as strict 1% (4/367) and extended 13% (46/367, K-P fresh extended 2%); (4) headline reworded from "in-conversation lock, not a learned habit" (it contradicted the keep-objective line) to "the lock only appears in a running conversation; the K-P weights set the propensity"; (5) intact raises K-P running refusals (17 off to 39 intact); (6) no causal control yet (proposed: prepend one forced refusal, or shuffle order); (7) the commit "8a9f37030-era probe v2" was the T2 read commit, probe commit is unrecorded (`code_commit` None). Added: K-P answers less than B on 5 of 6 lives (s43 18/88, s44 19/96, s100 3/97, s101 6/88, s102 1/88; B 0), so an answer-rate NEEDS line is required before any K-P default. where_ran reports unknown (no .prov.json sidecar or runs.jsonl entry); the recorded fields give host ip-172-31-* (AWS g5, A10G, cuda fp16, one instance per seed).
