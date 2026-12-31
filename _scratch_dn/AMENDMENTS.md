# Dream nights v2: build amendments (dated 2026-12-29, written during the build, BEFORE any DV run, smoke, dream or result was read)

Design: `brain/research/2026-12-26-dream-nights-v2-design.md`. Nothing below changes a bar in section 8. Nothing had been read
when these were written (no DV life, smoke, bank dream or S0 number existed). The 0.1B CPU mechanics check (`_scratch_dn/quick.py`,
sizes cut to 2/4/8) had printed six 0.1B dreams on the screen; none of those choices depends on them.

- A1. Round dir: `_scratch_dn/` (the workflow task's dir), not `_scratch_rm/dn2/`. Homes `brain_data/_dn_*`.
- A2. Clash list (section 9 item 3) extended with every other episode-replay night lever (sleep_route, slept_gate, sleep_hold,
  replay_release, near_miss, sleep_rehearse, sleep_assembly_replay, replay_priority, sleep_basin_homeostasis, sleep_trace,
  expression_mode, replay_strengthen, strength_setpoint, block_recog, teacher_context): they act on the replay that a dream
  night does not run. Also checked at the night (levers a home restores in load()).
- A3. The forbidden-prompt filter (no weekly / open_conv / teacher prompt text) is applied to G1 as well as G2 (eval
  contamination hygiene; counted, never a content selection).
- A4. "Teacher = raw_cortex, adapters off" is run as the PlasticCortex with `enabled=False`: the same reader-merged weights in
  the student's fp32 arithmetic, so where the facts do not bear the target equals the untrained student exactly (no fp16-vs-fp32
  floor). The dreams themselves come from `raw_cortex` (`_sample_prior`, as designed).
- A5. Unspecified details fixed: (a) the self items' prefix is the other self episodes, then that permanent episode, then
  `User:` (no neighbour); (b) G2 runs only on a night with at least one new telling (its weight is defined by them); (c) the
  1024-token cap is applied on ACTUAL token counts: the tellings alone are built first (the oldest dropped until they fit),
  then the neighbours are added (estimated at prompt + 49 tokens, the tellings at their measured length; the last-placed
  neighbour dropped first), the full context built, and rebuilt without the last neighbour while it still runs over (a first
  version estimated every exchange at prompt + 49 and dropped a telling on the 0.1B CPU smoke's night 1 at 619 actual tokens;
  revised for that mechanical reason, before any 1.5B run); (d) a neighbour = any live non-permanent user-told episode other than the telling (old or
  new); in the context a neighbour that is itself a new telling is not placed twice; (e) interim replies are generated in the
  running context and the exchange read as commit_exchange writes it; a G1 neighbour outside the context gets its greedy reply
  after the self episodes; (f) episodes are identified by creation time + text hash.
- A6. KNOWN LIMIT, stated before any run: the shipped stack has `supersede` OFF, so no lived episode becomes silent and the
  superseded-item deletion (section 2 step 4, E7 first half) will count 0 in the DV lives. U-b (clean updates) is therefore not
  tested by this run; stale-flag guards (G1) still read the update probes.
- A7. The uncued label uses the R2_RETRIEVAL content-word rule over the current store; on a store under 11 episodes every word
  is a frame word and every dream is labelled uncued. Record only (E2 is report-only); E2 is read on the full life.
- A8. E5 bank-deleted sub-arm: automatic with `--dream-nights` when the hippocampus-off arm and `--uu` run: the first 12 UU
  turns of each checkpoint on a trunk copy without `dream_bank.jsonl`, hippocampus off, compared byte for byte (`cp[d]["e5"]`).
- A9. S0 (`_scratch_dn/s0_distill.py`): the probe frame is the DV brain's own (`User: q\n\nAssistant:` + " " + ref, fake_think
  off; `s0_bank.py` used the fake_think frame); the margin is log p(informed) as section 7 words it; s0_bank's inf - gen delta
  is reported beside it (report only). The birth state is read by the adapters-off plastic.
- A10. Queue: the lines go after the running job and before the remaining d1s lines (the task), not after MG/RM (done). The real
  lines run only if the 1.5B smoke wrote `res/SMOKE_DV_OK` and the hand read of 20 bank dreams wrote `res/DREAM_READ_OK`
  (risk R2 read before any DV line runs).
- A11 (12-29, AFTER reading the 0.1B CPU smoke's night records, BEFORE any 1.5B run): on 0.1B the night context's greedy interim
  replies were one stock line ("I'm sorry, but I can't help you." on 15 of 15 exchanges of a 12-telling context), and the
  teacher's sampled replies then collapsed too (night 1: 143 of 178 identical; night 2: 118 of 128). Sampled interim replies on
  the same 0.1B home were also templated ("That's right, you're a ..."). 0.1B is not the test cortex (no reader, 0.1B is weak
  in long contexts); the lived 1.5B R2 replies in a running context are varied and use the context. A module knob
  `dream_nights.INTERIM_SAMPLER` (default None = greedy, the design) was added so the 1.5B smoke can be read first; it stays
  OFF. The identical-teacher-reply share is now a read of the 1.5B smoke (R1/R2): if it is high, STOP and report.
- A12 (12-30, AFTER the DV lives, weekly and S0 had been read; no bar changed, no reply judged). (a) S0 = KILL-DISTILL (Q -0.050 at
  cp7, 0.014 at cp14; ID 0.521), so by section 8 the bundle is not judged; `judge/` is built (the round task asked) and left
  unread by judges, `dn2_table.py` not run. (b) The A11 read that was clean on the smoke (identical teacher share 0.0/0.036) is NOT
  clean in the full lives: the share is above 0.25 on 14 of 36 DV nights (max 0.78, stock lines such as "That's a nice feeling.");
  the lives ran to the end because the stop rule was worded for the smoke. (c) The workstation was rebooted on 12-29 after DV
  L-dev-05 finished, cutting the weekly; the dispatcher reran that line on 12-30 (fresh homes files), then S0.
- A13 (12-30, written BEFORE the judge verdicts were unblinded or scored). The scoring step of the workflow ran three blind judges on
  `judge/` although A12(a) says a KILL-DISTILL bundle is not judged. Read at this point: S0, DV run records, weekly, LL-R, the
  mechanical guard reads, and the first few raw verdict lines of judge1/judge3 (candidate labels only, no key). Handling: the
  section-8 verdict stays NULL (DISTILL); the judged numbers and `dn2_table.py` output are POST HOC, report only, and cannot produce a
  LEAD, NARROWED or any other verdict. No bar changed.
- A14 (12-31, written BEFORE any MX result exists; skeptic of the DR build). DR_BARS B-a and B-h are ALSO held to the fixed
  DEDUP_BARS numbers: broken intact <= .336 and broken hippocampus-off <= .478, in addition to the bundle-relative rules.
  This only tightens (the stricter of the two applies). Also: the first MX life's night-1 record is checked for
  `mix.steps_with_replay == train.steps` and `mix.n_episodes > 0` before the later MX lines are trusted (1.5B engagement).
