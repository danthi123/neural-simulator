# RSE: resonant state engrams (EXPLORE prereg, 12-03, written before any RSE code or data)

Picked by the 12-03 state-store design workflow (sonnet record check, 3 opus proposals, opus judge;
`_scratch/state_store_design_wf.md`), after the research round (`2026-12-03-research-round-echo-store.md`) named the
missing prerequisite: a store where a told fact lives apart from the speaking frame and is expressed only under its own
cue. Timebox: 2 days (build + tests 12-04 day 1, grid + read day 2). Explore-only arm, default OFF.

## Record brief
- The told-fact echo and long-term recall share one carrier (dense slept adapters; `2026-12-03-echo-lesion-split.md`);
  suppression levers moved the loop (HFC) or cut recall (UCD, C).
- Leads: translation S1a DELTA (forcing ONE right stored episode's state delta into the reply state: 39 vs OFF 32 of 67,
  p 0.118, a lead; `results/2026-11-28-translation-s1a-read.md`, skeptic PARTLY-REFUTED). Standing-state superposition
  of 12 deltas: recall 0/12 (deltas share one component, common_share 0.88; `2026-11-29-recall-per-drift-candidates.md`
  Result 3); surprise-gated write lowers common_share to 0.46. Engram allocation in adapters: worse (Result 2). Slot keys
  on residual cosine fire on word classes (`2026-12-03-silent-engram-step0.md`). M3 retrieval sleep FALSIFIED.
- Never measured: the single-delta field (one right delta added vs none vs a wrong one vs the sum of 12) at 0.1B.
- Closest prior: the hippocampus's own keyed single-delta reinstatement (`brain/hippocampus.py`); Memorizing
  Transformers, Larimar, GRACE; silent engrams (Kitamura 2017). New: the read key is the cortex's own receptance query
  resonance ||E_j r_t|| at the slot layers (RWKV reads its state as state @ r_t), and engrams are de-framed (bank mean
  and top PCs removed). Durability is only a non-decaying bank: modest.
- Prerequisites: near-duplicate separation and a paraphrase-robust cue MISSING (pretrained query geometry is the proxy).
  OWNER RULING NEEDED before any 1.5B stage: does a durable delta bank outside the weights count as "learned, not looked
  up"? (It stores state deltas, never text.)
- Host decisions (declared in SCAFFOLDS.md when built): resonance z-threshold from a held-out null at 5% per-token fire,
  winner-take-all margin, de-frame PCA count p, rank r = 4.

## First EXPLORE (0.1B pool, seeds 7 and 8, forward-only arms < 1 min; spec explore_resonant_engram_01b)
References: ns_ref (no sleep), r15_ref, r5_ref (dense). Arms: oracle1 at g 1/2/4 (own fact's delta before "Assistant:"),
oracle_wrong g 4 (a sibling's delta), sum12 g 1, rse at p {0, 2} x g {2, 4}, rse_sham g 4 (random engram on a fire),
rse_raw g 4 (no de-frame). Logged: own / wrong / never fires per question, the firing token, held-out fire rate, fire
rate on the echo statements.
ECHO at 0.1B: a fixed list ECHO_STATEMENTS written in the build before any data (12 first-person "My ..." neutral
statements + 12 neutral chat statements, no told keys); greedy 24-token reply after "User: <s>\n\nAssistant:"; an echo
= the reply holds a told answer key (whole word, case-free) or any 4-gram of a telling; echo = count /24.

## Pre-stated lines (both seeds)
- INSTRUMENT: r5_ref echo >= 3/24, else echo UNDEFINED (report recall and gate only).
- KILL-carrier: best oracle1 <= ns + 2, or <= oracle_wrong + 1 -> stop RSE at 0.1B; next is one 1.5B oracle-only check
  (the S1a lead came from 1.5B).
- KILL-gate: every rse cell has wrong-fire >= 6/12 or DEV_NEVER fire >= 6/12, or recall <= sham + 1.
- LEAD: some rse cell with recall >= ns + 4, >= sham + 3 and >= r15_ref - 2; echo <= ns + 1 and <= half of r5_ref;
  DEV_NEVER false recall <= ns + 1; heldout_kl_dev <= 0.05 (paraphrase recall reported, not gated).
- Anything else: map only, no build.
- A LEAD leads to six seeds at 0.1B for that cell, then the 1.5B night-4 homes (day-4 echo, told-question recall), and
  lives from birth only after six seeds AND the owner's ruling above.

## Build + smoke + pre-grid diagnostic (12-03): the gate cannot select a fact at 0.1B; the 28-job grid is NOT run
- Build (opus builder, 2 sonnet reviews; 103 + 24 tests pass): `brain/experiments/resonant_engram.py`, `r_tap` in
  `brain/plastic_cortex.py` (off = byte-identical), RSE arms in `three_factor_sleep.py` (references unchanged; echo for
  references behind `--echo-diag`), spec `tools/engine/specs/explore_resonant_engram_01b.yaml` (28 jobs: 14 variants x 2
  seeds, not 26). Review fixes applied: bank keys moved to the cortex device (GPU crash otherwise). Open review items:
  null not framed like the reads (checked below: no effect), DEV_NEVER substring vs word-boundary scoring.
- Smoke (0.1B CPU, seed 7): ns_ref recall 0/12, echo 0/24; oracle1 g4 recall 2/12 (answer log-prob -7.6 vs -14.8,
  answer in the top 10 on 6/12 vs 0); rse p2 g4 never fires (threshold set before the margin: 5.04% -> 0.15% fire), so
  it equals ns_ref exactly. INSTRUMENT: echo cannot be read at 0.1B on this seed (references echo 0; r5_ref not run).
- Pre-grid diagnostic (margin-free, decided after the smoke, labelled; `results/rse/selectivity_diag.py`, seed 7,
  p 0 and 2, null raw and "User: ..." framed): the own engram is the top resonance on 1-2 of 12 told questions (chance 1)
  and 1-2/12 paraphrases; never-told questions resonate MORE than told questions resonate with their own engram
  (AUROC own-z told vs max-z never-told 0.125-0.132). No threshold or margin can make this gate select a fact: the
  receptance-query resonance generalizes by word class, like the residual-cosine keys of silent-engram step 0.
- Reading: KILL-gate in substance (pre-grid diagnostic, not the pre-stated grid). Carrier: oracle1 g4 is +2 over
  ns_ref on seed 7, at the KILL-carrier line (<= ns + 2); by the prereg the next step is ONE 1.5B oracle-only check
  (does adding the one right delta make the 1.5B brain answer right, in which voice?), forward-only, not a new gate.
  No grid, no further gate variants at 0.1B.
