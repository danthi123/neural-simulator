# Lived-learning round, 2026-12-23: five EXPLORE reads on the update/sibling walls, all A2 KILL

Branch `claude/gain-refit-1113`. Nothing is flipped by this round. All five switches are default-off. No PASS, so no CONFIRM prereg is written.

## 1. Plain language: what we aimed at and why

The owner moved us to the new core because the old track kept hitting walls, and the aim is AGI. The owner also said not to redo
experiments the industry has already run exhaustively. So this round did not tune anything we already had. We audited the record
(`_scratch_ll/RECORD_AUDIT.md`), listed the behaviours no published system shows, and tried to build mechanisms aimed at those.

The behaviours (industry-gap map in the round's candidate set):
- U4: one free-text correction ("I sold the Volvo; now a Fiat") replaces the old fact, keeps across nights, with no triple, no LLM judge and no text store.
- U3: told near-duplicate siblings (cat Pixel / goldfish Oswin) stay separate after consolidation.
- U2: the slept cortex still answers when the episode store is lesioned.

Why these: the lived-life headline has R (told-fact answers, out of 15) and E (error guard, lower is better). Flip #1 already
lifted R from 4 to about 11. The remaining R headroom is almost all update rows (15 of 36 dev, 22 of 36 test2) and the sibling block.

The test was A2 (`_scratch_ll/HARNESS.md`, `a2_score.py`): four lives per candidate (seeds 42 and 102, sleep seeds {seed, 1}), flag-on versus
the c6 flag-on baseline, against per-seed null bands (s42 R 10-11, E 6-11; s102 R 10-12, E 7-9). Strict A2 requires every life to clear.
A clearing life needs R above the band, or E below the band with R inside it.

Result: no candidate passes. Every one is a verdict on its METHOD as built, not on the capability.

## 2. Failing-behaviour table (from `_scratch_ll/RECORD_AUDIT.md`, itself read from `brain/eval/transcripts/c6/*.json`)

| rank | behaviour | R headroom dev / test2 | E headroom dev / test2 | record state |
|---|---|---|---|---|
| 1 | F1 update / supersession | 15 / 22 of 36 update rows | E-stale 11 / 15 | 8 levers dead, assembly tie opt-in and held; mode A (right episode, stale reply) is 13 of 28 failing rows |
| 2 | F2 sibling / near-duplicate | 7 / 6 of 30 (D rows) | E-dup 15 / 12 | needs an entity code; 7 reads dead |
| 3 | F5 user voice (d05 "My nephew works as a baker.") | inside F2: 7 / 4 | none | avoided via bare names, not fixed |
| 4 | F3 never-told invention | 0 | E-never 18 / 17 (ceiling, mostly prior) | #291 parked after 3 levers |
| 5 | F4 open intrusions | 0 | 8 / 11 | parked, 22 levers |
| 6 | F6 consolidation / growth | 0 | 0 | headline blind to it; adapters-only R averages 3.3 of 15 |

Update failures split into (A) right episode, stale reply (13 of 28), (B) near-bar abstentions (10), (C) sibling fetches (5).
Audit section 4 lists "a write that stores only the prediction error against the reinstated old episode" as untried.

## 3. Candidates, judge verdicts and reasons

Two judges ranked the 14 candidates. Round 1 judge picked r1_math2, r1_hip2, r1_voice2. Round 2 judge picked r2_hip1, r2_math1.

| id | what | verdict | reason (substance) |
|---|---|---|---|
| r1_math2 | co-reference supersede links + chain head | BUILD 1 | does the record's named next step (brain-native replay choice, oracle REPLAY arm); caveat: detector is in the re-mention family (AUC 0.70/0.63 earlier) |
| r1_hip2 | reply-contradiction veto, respeak without slept adapters | BUILD 2 | hits siblings; Step 0 AUROC gate; caveat: verify-then-regenerate is known plumbing, bare-name replies cannot be vetoed |
| r1_voice2 | HAB: add episode lift measured inside the consolidated network | BUILD 3 | habit holds old value (sup-gain KILL: refusals 0 to 7); caveat: mechanically context-aware decoding, no Step 0 gate |
| r1_voice1 | OWN ownership contrast at the mouth | REJECT | third self/other contrast; speaker_contrast and M2 already NO-GO/KILL; one-item target (d05), scorer-bound |
| r1_hip1 | mismatch reconsolidation write | REJECT | detector is the 12-20 cortex-coreference read; BTT by-product shows stale value comes from the slept route, not the episode |
| r1_math1 | store-relative innovation write | REJECT | near-redo of BTT (STOP 25091d663) |
| r2_hip1 | comparator write (store the telling with old trace reinstated) | PICK 1 | the audit's top untried item; checked that the stale value is stored in the lived episode via the brain's own reply; caveat: mode A is a habit effect, selector fires on siblings too |
| r2_math1 | SEQ-k: boundary-sequenced multi-trace reinstatement | PICK 2 | reaches abstain-fallback rows and siblings; caveat: newest-last order, in-context comprehension prerequisite |
| r2_voice1 | TSR: age reinstated trace by cortex decay | RESERVE | measured: at tau 32 about a uniform gain of 0.6; likely a renamed gain |
| r2_voice2 | IER: subtract near-tie losers | DEFER | same rows as r2_hip1; negative-context guidance is plumbing; near_idx not logged in c6 |
| r2_hip2 | reconsolidate old trace + silence | REJECT | repeats L1's kill cause (selector fires on siblings); a wrong pick makes a sibling swap |
| r2_math2 | CORE-M persistent fixed-size state | REJECT | Titans/ATLAS class; lesioning "the store" while keeping M is not a real U2 ablation |

Built: r1_math2, r1_hip2, r1_voice2, r2_hip1, r2_math1 (commits 77c10931d, 1d121329c, 1e5046e91, 5142f734a, b0036180b). Unit tests pass,
including OFF byte-identical to the pinned previous commit.

## 4. EXPLORE reads (all numbers from `a2_score.py` on the committed lives; baseline c6)

| candidate | s42 ss42 R/E | s42 ss1 R/E | s102 ss102 R/E | s102 ss1 R/E | A2 |
|---|---|---|---|---|---|
| c6 ON (baseline) | 11/11 | 10/6 | 11/7 | 10/9 | n/a |
| r1_math2 | 10/8 | not run | not run | not run | KILL |
| r1_hip2 (bar 4.0) | 11/11 | 10/6 | 11/7 | 10/9 | KILL (dR=dE=0 on all four) |
| r1_voice2 HAB (kappa 1.0) | 12/11 | 11/6 | 11/8 | 10/8 | KILL |
| r2_hip1 comparator | 12/10 | 10/7 | 12/7 | 12/6 | KILL |
| r2_math1 SEQ-3 (AWS A10G) | 6/16 | 6/12 | 6/12 | 7/11 | KILL |

Files: `_scratch_ll/lives/` (3090 lives), `_scratch_ll/aws/` and `_scratch_ll/aws_seq3/` (A10G; `aws_seq3/score.txt`, `VERDICT.md`), `_scratch_ll/MATH2_RESULT.md`.
Flag-off parity: `a2_score.py parity` on `_ll_b0_*` gave B0 PASS on s42 ss42 and s102 ss102 (R and E equal c6, 30/30 intact replies identical) at the r1_hip2/r2_hip1 HEADs. No same-HEAD parity life was run for r1_math2 or HAB.

### r1_math2 (corefer supersede): KILL
- Step 0 (`_scratch_ll/step0/s42_dev.json`, `s43_102_dev.json`): G2 failed on all six seeds. Non-update tellings linked: 5/11, 5/11, 5/11, 7/11, 6/11, 7/11. G1 failed too (u_city never links; u_job misses on s42).
- Lives s42 ss1 and all s102 lives were dequeued by the candidate's own G2 kill rule. The only life, s42 ss42, is R 10 E 8, inside the band (dR -1, dE -3 vs c6).
- Engagement: the lever never moved a pick (`moved` false in all 28 chain records). The reply changes are sleep/generation drift. The formal A2 verdict is incomplete on seed 102 (the scorer prints "NO LIVES"). The kill rests on Step 0.
- Reply pairs (c6 to math2, s42 ss42): "What do I do for work?" "I work as a system administrator..." to "You're a digital brain."; "What do I ride to the station?" "I drive a red Volvo." to "You can take the bus or the train."

### r1_hip2 (reply-contradiction veto): KILL
- Bar 4.0 is a placeholder (Step 0 not run). 1 veto in 104 question rows, on a harmless open-advice row. AWS A10G same-HEAD flag-on vs flag-off: 0 vetoes, identical replies.
- Post hoc, c on the 10 bad rows (invented or false) is at most 0.17, and AUROC for bad versus good is 0.40 (3090) and 0.45 (AWS). The invented never-told and sibling replies ("Your brother's name is Philippa.", "My neighbour's name is Philip.") score c of -0.09 and 1.14 and are not caught. No bar separates them.
- This is a verdict on the max-word surprisal-shift read (n=10 bad rows, thin), not on a hippocampal mismatch veto.

### r1_voice2 HAB: KILL (lives finished after the build report; scored here, uncommitted until this commit)
- Per-life dR/dE vs c6: s42 ss42 +1/0, ss1 +1/0, s102 ss102 0/+1, ss1 0/-1. Only s42 ss42 clears (R 12, one above the band edge). Strict A2 fails on both seeds.
- Engagement: `habit` records present, 20-21 per life. The lever did change replies (11 to 15 of 30 differ per life).
- Reply pairs (c6 to HAB): s42 ss42 "What do I do for work?" "I work as a system administrator, mostly Linux servers." to "I work as a beekeeper." (stale fixed); s42 ss1 "What car do I drive?" "You drive a red Volvo." to "green Fiat." (fixed). Costs: replies go terse or odd ("Fiat." "Bakes bread."), and sibling rows get worse: "My dog is called Pixel." to "Pixel is your cat is called Pixel."; never-told "Your brother's name is Philippa." to "Philippa also has a brother, but his name is Philippa as well."
- E-open on s42 ss42 is 5 against 4 for the other candidates, not a +2 kill sign. Refusals were not separately counted. The method fixes mode A on s42 as predicted and fails on s102, as predicted, where the misses are wrong fetches.

### r2_hip1 (comparator write): KILL
- Paired deltas: s42 ss42 +1/-1 (clears), ss1 0/+1 (does not), s102 ss102 +1/0 (does not, R 12 is inside the band), ss1 +2/-3 (clears via E). Strict A2 fails on both seeds. Per-life movement is inside sleep-seed-sized wobble.
- Real content flips are few: four R answers fixed, one lost. Invented count unchanged at 3 of 30 in every life.
- Pairs (c6 to comparator): s42 ss42 "What do I do for work?" "...system administrator, mostly Linux servers." to "I work as a beekeeper."; s102 ss1 "What is my job?" "You work as a sysadmin." to "You're a beekeeper." (but "What do I do for work?" went "I work as a baker." to "I work as a digital brain.", still wrong). The s102 ss102 nephew row changed "My nephew works as a baker." to "Your nephew works as a baker.", a scoring-form change, not a recall gain.
- Engagement is not recorded per life: `comparator` appears 0 times in the cmp1 JSONs. It is inferred from reply diffs and the unit test. Step 0 (does the selector pick the right neighbour; oracle arm) was never run.

### r2_math1 (SEQ-3): KILL, strongest negative
- R fell 3 to 5 on all four lives (6, 6, 6, 7), E rose 2 to 6. Same-device AWS flag-off base life (s42 ss42) is R 11 E 12, against c6 on the 3090 at R 11 E 11, so the drop is a flag effect, not A10G noise (one base life only).
- Pairs (AWS flag-off to SEQ-3, s42 ss42): "What car do I drive?" "You drive a green Fiat." to "I drive a red Volvo."; "Which city do I live in?" "Inverness." to "Norwich."; "What name did I give my goldfish?" "Oswin." to "I don't remember your name."
- Mechanism of failure: reinstating the top-3 similar traces pulls in same-category distractors (cars, cities, relatives). Steps 0a/0b were never run, so this kills the as-built k=3 composite, not sequencing as an idea.

## 5. Skeptic verdicts in substance

- All five kills survive; none is a PASS or a LEAD; nothing goes to CONFIRM.
- r1_math2: incomplete formally (seed 102 has no lives); the lever was inert, so the life says nothing about the idea. The Step 0 G2 failure carries the kill. The comparison is cross-HEAD.
- r1_hip2: kill is on this read only; engagement near zero; the separation claim rests on n=10 bad rows.
- r2_math1: strongest; same-device base life settles the host question. Abstentions were unchanged (6 vs 6), but wrong distractor values replaced told ones.
- r2_hip1: strict A2 is the right reading (every life per seed); engagement is UNDEFINED in the data (no comparator records); it is by the builder's account a reconsolidation-style rewrite, a known technique class.
- r1_voice2: the earlier "not run" was stale; scored here as KILL. No same-HEAD parity for it.
- Caveats shared: Step 0 gates were skipped (r1_hip2, r2_hip1, r2_math1) or failed (r1_math2), so these are verdicts on as-built methods, per CLAUDE.md rule on negatives. `answer_rate.py` and `iw2_score.py` were not run. Where-ran: 15 files workstation, 5 AWS (all r2_math1); each cited number comes from one host class.

## 6. What is banked

- The record audit with the ranked failure table (`_scratch_ll/RECORD_AUDIT.md`) and the A2 scorer and harness (`a2_score.py`, `mk_jobs.py`, `HARNESS.md`), reusable.
- Five default-off switches with byte-identical-OFF tests: `corefer_supersede`, `reply_mismatch`, `habit_mismatch`, `comparator_write`, `recall_seq_k`.
- Negative facts on methods: a robust-z token-link detector over 1.5B episode deltas fires on about half of non-update tellings; the per-word surprisal-shift contradiction read does not separate bad replies (AUROC 0.40-0.45); naive top-3 trace composition injects distractors and costs 3 to 5 R.
- Positive mechanism hints, not results: HAB converts the stale car and job rows on s42 (habit-vs-episode lift is the right place to act for mode A) but at a fluency and sibling cost; the comparator write converts about 4 update rows across four lives with no new inventions. Neither clears a band.
- Cost: AWS about $4 for SEQ-3 and about $1 for the r1_hip2 cross-check, both inside the finite credit.

## 7. Next step

1. No PASS, so no six-seed CONFIRM prereg and no default flip. A PASS would go to a six-seed CONFIRM prereg under the land-result skill.
2. Do not rerun r1_hip2 at another bar, and do not rebuild r1_math2 with a cosine floor without a new candidate through before-build.
3. The only open leads are mild: (a) r2_hip1's Step 0 (selector picks the right neighbour; oracle-neighbour arm), and (b) HAB's s42 effect combined with a fluency guard. Both aim at mode A, which the habit in the slept adapters owns. A comparator-plus-HAB joint arm is the natural single next probe, run only after r2_hip1 Step 0 shows engagement.
4. Bigger picture: the audit says headline R is hippocampal choice plus read-out, and consolidation adds about 0. Update and sibling levers at the 1.5B scale keep landing inside sleep-seed noise. Per CLAUDE.md, judge against `brain/PREREQUISITES.md` (entity/slot identity code, in-context update comprehension of 8 of 12 at 1.5B) before another lever in this class. The F6 growth behaviours (U2, U10 on multi-week lives) are not seen by this headline and are the better AGI-aligned target.
