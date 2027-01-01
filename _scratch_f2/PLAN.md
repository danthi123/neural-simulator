# Second-flip plan: target class and three mechanisms (2027-01-01, read-only analysis)

Inputs: `_scratch_f2/BUDGET.md`, `RECORD.md`, `PRIOR_ART.md`, null bands `_scratch_mw/FLIP_PREREG_R.md` s4-5, the 24 c6
result files, the 12-19 Step 0a logs `brain/experiments/results/dk_s0a/*.mmlog.jsonl` (per-row cov8/lex2/acc/hlift/z,
pre-fixed mm bars), `dk_k1/k1.md`, and the code in `brain/brain.py` (`_speak_turn`, `_say_checked`, `live_self_belief`),
`brain/recall_choice.py`, `brain/recollection.py` (`owner_score`), `brain/experiments/lw_probe.py` (`mm_fire`, `mm_log`).
No model was loaded and nothing ran on a GPU. Every projection below is a CPU splice or count over recorded rows, with
**host regexes used only as oracle stand-ins for reads the brain does not have yet**. They are ceilings, not results.

## 0. Plain verdict

1. **No single recorded error class has plausible headroom on s42 AND s102.**
   - The E classes cannot pass A2 alone. s42 (ss=42) sits at the top of its E band (E 11, band 6..11), so the E route
     needs E <= 5, which means removing 6 points. The largest class is E_never at 3.
   - The R classes that clear both seeds (first-person echo, D wall, update) do so only with a perfect fix, at margins
     2 / 1. The echo and D rows on s42 and s102 are all the d05 item.
   - Echo and D have almost no test2 headroom (0.25 and 0.83 per run), so they cannot meet flip rule 3 (test2 R >= 68,
     that is +6).
   - The update class is the most exhausted in the record (17 entries, winner wall parked).
2. **The armed flip rule can in practice only be met by the E route.** The R route needs A2 strict on s101, and s101's R
   band is 12..14, so it needs R = 15 (a perfect life). The E route needs dE of -2 / -2 / -1 / -1 on 43 / 44 / 100 / 101
   (from E 9 / 9 / 9 / 7), test2 total E <= 50 and test2 total R >= 62 (no net R loss at all).
3. **The A2 screen and the flip rule disagree.** The seen seeds' leftover errors are exactly the ones no signal reaches:
   s102's never and dup rows are told-key leaks (a relation-binding problem; entity identity is a missing
   prerequisite), and s42's E includes E_open 4. A2 on s42 also depends on the sleep seed: the same mechanism
   projected on s42 ss=1 (E 6) passes, and on ss=42 (E 11) it fails.
4. **One mechanism reaches both seeds in the offline splice, at zero margin:** a claim-source monitor. It crosses two
   classes: untold user facts asserted (E_never + E_dup-untold) and user-told content claimed as the brain's own
   (E_open blurts + first-person echo R misses). Either half alone fails one seed (section 3).
5. So the class I pick is **source errors in the brain's own claims** (section 1). If candidate 1 fails its Step 0,
   there is no credible life_weekly flip path at 1.5B before 01-14. Section 6 says how the test and the strategy should
   change in that case. I recommend starting that change now, in parallel.

## 1. Class choice: headroom x not exhausted x unshown

| class | headroom beyond bands, s42 / s102 (perfect fix) | record | unshown (PRIOR) | pick |
|---|---|---|---|---|
| E_never alone | -2 / +3 (fails s42) | #291 PARKED: 3 levers; M1, familiarity gate, draft support, K1 owner-on-question all dead | U2/U3 open | no (fails s42) |
| E_dup-untold alone | -3 / +2 | DG lure, 363 cortex reads, reply_mismatch all KILL | D1 blocked on DG | no |
| E_stale / update | E -3 / 0; R +2 / +1 | most exhausted (17 entries) | S1/S2 | no |
| E_open alone | -1 / +2 | blurting parked pre-reset (23 levers) | O1 | no |
| R echo / D (d05) | +2 / +1 | voice: 6 entries, reader2 NO-FLIP, reopened for a new class only | P1 | passes the screen, cannot flip (test2) |
| **Claim source errors** (never + dup-untold asserted with no source; told content claimed as own) | combined splice: s42 R 12 E 5, s102 R 12 E 6 = **A2 pass at margin 0 on both** | no method has monitored the SOURCE and TARGET of the brain's own claim; the nearest (reply_mismatch, a contradiction read) is a different read | P1 + U-class metamemory | **yes** |

Why this is not a lookalike of the dead #291 triggers:
- **K1 died on the form shift.** The owner probe was fit on statements and K1 applied it to questions (AUROC 0.75).
  Here it reads the brain's own draft, which is a statement, the form it was fit on.
- **The open guard that killed mm moves to the answer side.** mm failed G2 on "How are you feeling?" (7/168). On
  recorded replies, open answers are never claims about the user (dev 0/126 lexical; test2 3/84, all "You can try..."
  advice).

## 2. Structural facts about the harness (read from the null table and rule text)

- **R route.** A2 strict 4/4 needs s101 R = 15 (band 12..14, 2.0 misses per run). s44 needs +2 and s43 needs +1. This is
  very low power.
- **E route.** It is reachable: 43 / 44 / 100 / 101 need E <= 7 / 7 / 8 / 6 from 9 / 9 / 9 / 7. Test2 needs E <= 50 from
  55 (ss=seed), and R >= 62 from 62, so there is zero slack on test2 R.
- **Learning less passes A2.** The whole adapters-off lesion passes A2 on s42 (R 11, E 4) and s102 (R 10, E 3). Any
  E-route candidate needs a guard against buying E by switching slept knowledge off (candidate kill bars below).
- **s42 screen noise.** The A2 outcome on s42 depends on which sleep seed the ON run uses (E 11 / 6 / 9 across
  ss = 42 / 1 / 2).

## 3. Offline screens (CPU, recorded JSON only; oracle stand-ins marked)

Row classes are from the c6 files. Lexical stand-ins:
- claim about the user = the reply starts with "you / your" (some screens also count "my", the user's frame echoed);
- claim about the brain = the reply starts with "I / I'm / my" and is not an identity row;
- sourced = the reply shares a content word (stopwords and cue words removed) with any telling of that life.

In the brain these become o(draft), the frozen owner probe on the draft statement, and lex2 coverage of the draft by
stored lived episodes.

S1. **Ceiling for an unsupported claim about the user** (18 dev, 12 test2 runs):
- told_ok 0/237 and 0/148; open 0/126 and 3/84;
- never 23/54 and 9/36; dup-untold 15/54 and 7/36.

S2. **The 12-19 fetched leg with the answer-side guard** (dk_s0a mmlogs, 12 dev + 12 test2 lives; PRE-FIXED 12-19 bars
acc < 0.70, hlift < 1.5, lived):

| | never | dup | open | told_ok |
|---|---|---|---|---|
| without the guard, dev | 18 | 19 | **24** | - |
| without the guard, test2 | 8 | 18 | **17** | - |
| with the guard, dev | 16 | 16 | **0** | 0 |
| with the guard, test2 | 4 | 15 | **2** | 0 |

The guard removes the open failure, and the bars were not refit.
- In-sample looser bars (0.76 / 3 / abstain acc < 0.5) reach dev 56/72 and test2 38/72. But they fire on told_ok
  2 + 2, and test2 R drops 62 -> 60, which fails rule 3.
- So use the pre-fixed bars, or the variant with no abstain leg.

S3. **Self-claim source guard splice.** When a claim about the brain is sourced from a user telling, replace the row by
the same life's adapters-off reply (a lesion-arm stand-in for "re-speak with the slept synapses off").
- Dev: it fires on 43 rows (26 R, 17 never, 14 dup, 5 open); dR +3, dE -31 over 18 runs.
- ss=seed sums: R 68 -> 70, E 52 -> 39. s42 R 12 / E 6 (A2 pass, R route); s102 R 12 / E 7 (fail, needs R 13).
- Test2 ss=seed: R 62 -> 63, E 55 -> 47.

S4. **Both legs combined** (S3 first, then the S2 leg plus the unsourced-claim leg on claims about the user; decline
removes the row's E; a decline on a told_ok row costs 1 R):

| run (R, E: OFF -> ON) | s42 | s43 | s44 | s100 | s101 | s102 |
|---|---|---|---|---|---|---|
| dev ss=seed | 11,11 -> **12,5** | 12,9 -> 12,4 | 11,9 -> 11,6 | 11,9 -> 11,5 | 12,7 -> 12,3 | 11,7 -> **12,6** |
| test2 ss=seed | 12,11 -> 12,8 | 11,6 -> 11,5 | 10,7 -> 10,5 | 9,10 -> 10,7 | 10,12 -> 10,5 | 10,9 -> 10,8 |

- Dev sums: R 68 -> 70, E 52 -> 29. Test2 sums: R 62 -> 63, E 55 -> 38.
- A2: s42 PASS (E 5 <= 5, also R 12 >= 12); s102 PASS (E 6 <= 6, R in band). Both at **margin 0**.
- Flip-rule arithmetic: 4/4 E route, mean dE -4, test2 E 38 <= 50, R 63 >= 62 (projection only).
- Caveats (why the real number will be smaller):
  - the brain's reads will be worse than the regex;
  - the self-belief decline says "I don't know" on about 93% of fires (recorded self_turn arm 207/216), not 100%;
  - the adapters-off reply is not exactly a re-spoken reply;
  - day-time fires change what the nights replay;
  - the S2 leg omits the 0.40 score floor;
  - dev mmlogs cover 12 of the 18 dev runs;
  - I wrote the regexes after reading s42/s102 rows.

  Realistic guess: P(A2 pass on both seeds) about 0.3; P(flip | A2 pass) about 0.5.

S5. **Dropped: self-calibrated memorability.** With bars = the minimum (acc, hlift) over the same life's own told_ok
lived rows (an oracle for "what a remembered fact reads like"), it reaches dev 0 and test2 5 dup, and fires on 1 open
row. Own successes are too spread out to bound absence. This is my U3 variant; it is dead before building.

## 4. Candidates (ranked)

### C1. CSM: claim-source monitor (both legs, one switch)

**Mechanism.** It runs in `Brain._say_checked` (brain.py ~2154), after the draft and before commit, on question turns
only. It uses the same withhold and re-speak pattern `reply_mismatch` already uses: `monitor_log`/`_occ` are rolled back
and the same speaking state is spoken again.

- **Target read:** o = `recollection.owner_score(raw_cortex, "Assistant: " + draft)`, the frozen owner probe
  (`brain/recollection_owner.pt`, fit on statements). The sign convention is the probe's own: > 0 = brain-owned.
  Nothing is fitted.
- **Source read:** lex2 coverage of the draft's content positions by the stored lived episodes (non-permanent, not
  self-source). The code is the layer-2 read of `lw_probe.mm_read_layers` / `mm_spans`, moved to a new
  `brain/claim_source.py`. The bar is the 12-19 pre-fixed `MM_ACC_BAR` 0.70. The fetched leg also uses
  `lw_probe.mm_fire`: took lived, score >= 0.40, acc < 0.70, hlift < 1.5, from `HwqChooser.last`.
- **Leg U (claim about the user, no source):** o < 0 AND (mm_fire OR draft coverage < 0.70).
  - Withhold the draft.
  - Reinstate the self-belief lesson episode and speak again from the same state with the slept synapses off.
  - The lesson is `live_self_belief(trace="self_turn", outside=True)`, lived at birth by a new
    `_live_self_belief_at_birth` that copies `_live_inquiry_at_birth`: it sits outside the episode list and restores
    the RNG and turn count.
  - The words come from the cortex continuing its own lived "I don't know, you haven't told me that." turn (a declared
    scaffold already in SCAFFOLDS.md), not from a host string.
- **Leg S (claim about itself, sourced from a user telling):** o > 0 AND draft coverage >= 0.70 by an episode whose
  speaker is User (not permanent).
  - The slept prior has put the user's words in the brain's mouth: "I drive a red Volvo." to an advice question, or
    "My nephew works as a baker."
  - Speak again from the same state with the slept synapses off. The reinstated episode stays, so the fact can still
    be used in the user's frame.
- Record: `info["claim_source"] = {o, cov, leg, fired, first}` and `claim_source_log`.

**Biology.** It follows the source-monitoring framework (Johnson, Hashtroudi & Lindsay 1993) and its two canonical
errors:
- reality-monitoring failure: an internally generated content taken as heard (Johnson & Raye 1981);
- self/other source confusion: what another person said, recalled as one's own (cryptomnesia-type errors; Brown &
  Murphy 1989).

Spontaneous confabulation comes from failed post-retrieval monitoring: the orbitofrontal reality filter (Schnider
2003) and vmPFC monitoring (Gilboa 2006). The monitor acts on the output, not on cue familiarity.

**Why the behaviour is unshown.**
- No system found in the map declines a claim about its user because it cannot trace the claim to anything the user
  said, while it still answers open questions about itself and the world. PRIOR lists abstention by probes, refusal
  tuning and retrieve-or-abstain gates as exhausted; those are all cue- or confidence-side.
- No system found stops asserting the user's told facts as its own through a monitor of its own claim, in a memory
  that grew by sleeping.
- "Unshown" means not found in a short search. The parts are known: Self-RAG IsSup and CoVe are plumbing-adjacent.
  The claim rests on the behaviour.

**Not a redo of:**
- K1 (owner read on the QUESTION; here it reads the DRAFT, the form the probe was fit on);
- Method 2 of 12-18 (draft support by birth-cortex lift under one e*; critique: it rewards echo leaks. Here the source
  is hippocampal coverage plus a target read, and echo leaks are caught by leg S);
- reply_mismatch r1_hip2 (a contradiction surprisal read, AUROC 0.40);
- mm / D1a (a cue-side trigger killed by the open guard; reused here only as leg U's fetched branch, with its bars
  unchanged);
- the familiarity gate and M1 (cue-side);
- readers, the blend and read-out placement (they change how the brain reads, not a monitor of what it claims);
- q_own (nothing is replayed or trained).

**Offline screen.** S1-S4 above are done. Next is a GPU Step 0, instrument only (no brain run, about 0.3 h via
`tools/gpu_queue.sh` under `tools/memcap.sh`). It computes o(reply) and lex2 draft coverage on all 720 recorded intact
replies of the 24 c6 lives, from each trunk's birth base. STOP if any of these holds (written now):
- a) sign(o) agrees with the lexical target stand-in on less than 85% of labelled rows (never, dup, told, open);
- b) composed brain-read leg U fires on told_ok more than 1 per split (12 lives);
- c) open-row fires more than 2 per split;
- d) the composed S4 splice with brain reads in place of regexes misses A2 on s42 or s102 (ss=seed).

**EXPLORE.** life_weekly s42 and s102, ss=seed, brain_kw `{"claim_source": {"legs": "US"}}`, 2 runs of about 15 min;
also the ss=1 pair, reported and not counted. Kill bar (written now):
- KILL if A2 fails on either seed: s42 needs R >= 12 with E 6..11, or E <= 5 with R 10..11; s102 needs R >= 13 with
  E 7..9, or E <= 6 with R 10..12.
- KILL if any of these holds, in any run:
  - told_ok rows answered with a decline >= 2;
  - fired replies that are neither a `_DONT_KNOW` match nor end in '?' (leg U) > 20%;
  - mean open-reply words < 70% of OFF;
  - identity < 2/2;
  - leg S fires on more than 8 rows per run (the learning-less guard);
  - any run's R below its band min.

If it passes, go to the armed six-seed rule unchanged (FLIP_PREREG_R.md s5 E route, scored on 43/44/100/101 + test2).

**Expected.** Splice projection: s42 R 12 E 5, s102 R 12 E 6 (pass at margin 0). Realistic: E 6-7 on s42, about 7 on
s102, so more likely a KILL than a pass (about 0.3 pass).

**Prerequisites (PREREQUISITES.md).**
- Met: reading a reinstated state at 1.5B; the owner probe file exists; metacognition PARTIAL (this adds the missing
  "commit/hedge/ask routing").
- Missing: entity identity (D.12/DG). Told-key leaks under the wrong relation ("Your brother's name is Philippa",
  most of s102's never/dup errors) stay unreachable, and that is the expected failure.
- Missing: self/other tag (Self and identity). It is stood in for by the frozen owner probe, and C3 replaces that.

**GPU hours.** 0.3 Step 0 + 0.5 EXPLORE + 0.5 ss=1 pair = 1.3 h to a verdict; a flip confirm adds about 2.5 h (dev ON
on 4 seeds + test2 ON on 6 seeds; the OFF files exist and match HEAD).

**Files.**
- New `brain/claim_source.py`: the reads and legs; it imports `recollection.owner_score`, and the ported
  `mm_read_layers` / `mm_spans` / `mm_hlift` / `mm_fire` constants.
- `brain/brain.py`: `Brain(claim_source=None)`, default OFF, not saved, not in `STACK_CLASH_KW`. `_say_checked` gains
  the branch, and with claim_source None the path is `_say` verbatim. `_live_self_belief_at_birth` runs only when
  leg U is on (outside the list, RNG restored).
- `brain/tests/test_claim_source.py`: OFF is byte-identical to HEAD on the default smoke (30/30 rows); ON is tested
  with a stub probe.
- `brain/experiments/cs_step0.py`.
- `brain/SCAFFOLDS.md` row: the host parts are the lesson wording (existing), the bars (pre-fixed 12-19) and the sign
  rule.

### C2. SCR: source-confusion re-speak (leg S alone)

**Mechanism.** C1's leg S only: a claim about the brain whose content is covered by a User-speaker lived episode is
spoken again with the slept synapses off (same hook, same reads; no lesson, no decline). It is the fallback if leg U's
decline form or told_ok safety fails at Step 0, and the cheapest test of the claim "the slept prior's user-voice
blurts are source errors".

**Biology.** Source confusion / cryptomnesia (Brown & Murphy 1989; Johnson 1993). CA2 / mPFC self-other distinction
(D.15).

**Why unshown.** The source of each blurt is the brain's own monitor, not a filter on memory use or a relevance gate:
E_open filtering benchmarks score prompt-injected memory.

**Not a redo of:**
- the blurting levers (pre-reset: all gated retrieval or the replay side);
- reply_mismatch (a different read; its action is reused);
- HAB r1_voice2 (a habit-contrast logit mix on lived-winner turns);
- readers.

**Offline screen.** S3: dev ss=seed R 68 -> 70, E 52 -> 39; s42 R 12 E 6 PASS; s102 R 12 E 7 FAIL. Test2 R 63, E 47.
Flip arithmetic: 43 9 -> 6, 44 9 -> 7, 100 9 -> 8, 101 7 -> 5 (all at or inside the bars, 44 and 100 at the edge).

**EXPLORE.** As C1 with `{"claim_source": {"legs": "S"}}`, s42 + s102 ss=seed. The KILL bars are C1's, minus the
decline bars. Projected A2 on s102 FAILS (needs R 13). Run it only if C1 is stopped at Step 0 on leg U; otherwise its
result is inside C1's.

**Expected.** s42 pass, s102 fail (needs the d05 echo fixed in the user frame on both probes).

**Prerequisites.** As C1.

**GPU hours.** 0.5 (it shares C1's Step 0).

**Files.** The same as C1 (legs "S").

### C3. CSM-L: claim-source monitor with a self/other read learned from the brain's own lived turns

**Mechanism.** It replaces C1's frozen owner probe with a read the brain builds online.
- Every lived turn is a labelled example with no teacher. The user's claims ("User: I drive a red Volvo") are
  other-owned; the brain's own turns ("I'm Nova, ...") are self-owned.
- The brain keeps running class means of the end-of-text matrix-state delta (the same read `owner_score` uses) for
  heard claims and for its own claims. This needs two float64 sums in `RecallStats` (saved in `recall_stats.pt` as a
  new key only when on).
- o_L(draft) = the projection on the difference of the means.
- The legs are C1's.
- The bootstrap before there are n >= 6 own turns: the frozen probe (C1).

**Biology.** Self-other distinction learned from social interaction (CA2 social memory, mPFC self-referential
coding); source tagging at encoding.

**Why unshown.** A self/other source read that the system builds from its own conversations and uses to catch its own
source errors. PREREQUISITES names this as missing: "a speaker signal needs contrast in the replayed data". The 11-27
source tag got NO-ENGAGEMENT because sleep replayed user turns only. Lived turns hold both speakers, so the contrast
exists.

**Not a redo of:**
- the 11-27 learned residual speaker tag (trained on user-turn replay, no contrast, a gradient);
- reader v2 role anchors (Claude-written items);
- K1 (frozen probe on questions).

**Offline screen.** None is possible without a cortex forward. Add it to C1's Step 0 job at no extra cost: fit the class
means on each trunk's lived turns from the recorded schedule, score the same 720 replies, and use the same STOP bars
a-d.

**EXPLORE.** As C1 with `{"claim_source": {"legs": "US", "self_read": "lived"}}`; the same KILL bars.

**Expected.** Only better than C1 if the frozen probe misreads the drafts at Step 0 (bar a). Otherwise it is equal to C1
on a 3-day life; its real use is long lives, where the brain's voice drifts.

**Prerequisites.** Self/other tag: this builds it. Entity identity is missing, as in C1.

**GPU hours.** 0.8 (0.3 shared Step 0 + 0.5 EXPLORE).

**Files.** `brain/claim_source.py` (`self_read` option), `brain/recall_choice.py` `RecallStats` (the key only when on),
and the same test file.

## 5. What to run first

1. Build C1's switch and its OFF byte-identical test.
2. Run the Step 0 instrument job: C1 and C3 reads on the 24 c6 lives' recorded replies (0.3 h, GPU queue).
3. Apply STOP bars a-d. If a fails and the C3 read passes, use C3's read. If leg U fails b or c but leg S survives, go
   to C2.
4. Run the EXPLORE on s42 + s102 with the C1 kill bars.

## 6. If C1 / C2 / C3 are stopped: change the test or the strategy (owner rule: fewer than 2 flips by 01-14)

- The remaining life_weekly error mass on the seen seeds is told-key leaks and update retrieval. Both need a missing
  prerequisite: entity identity / DG separation for the leaks; the addressing and read-out ceiling (oracle + fresh
  about 30%) for updates.
- None of the 42 recorded methods moved them. So a third round of triggers on the same classes breaks the lever rule.
- Proposals (for the owner; none is used on the current candidates):
  1. **Write the flip rule's power problem down now, for FUTURE armed candidates.** Replace "above band max on 4/4
     seeds" with a paired dR / dE bar set from the null-null floor (six seeds dR 0.83, dE 1.33). The strict R route
     needs s101 = 15, so as written it cannot fire.
  2. **Close the learning-less loophole.** Add an "adapters-off arm distance" guard: ON must keep at least the null's
     intact minus adapters-off R, and E gains must not come with a rise in fired adapters-off turns beyond a written
     count.
  3. **Run EXPLORE at two sleep seeds** (ss=seed and ss=1) per seen seed, because s42's A2 outcome depends on the sleep
     seed.
  4. **Strategy.** Move the next lever class to the approved cortex-scale path. 2.9B reads the self memory (name kept
     8/8 vs 1/16) and its empty-reply fix is in (GAIN 1.0). Both remaining error classes are plausibly scale-limited.
     A 2.9B life_weekly null on s42 + s102 costs about 1 h and is the cheapest next step that is not a fourth trigger.

## Critique (2027-01-01, fresh-context refuter; read-only, CPU JSON only, no model loaded)

Verdicts: **C1 FIX** (it may run only its Step 0, after fixes F1-F8) · **C2 DROP** · **C3 DROP** · **strategy: reopen
now, in parallel.** Do not wait for C1.

### What holds (checked against the JSON)
- BUDGET and RECORD numbers recompute exactly from `c6/_lw4_on_ss*`, `c8/_lw6_def_ss2_*` and `c6/_lw4_t2on_ss*`:
  - dev means R 11.17, E 8.50 (dup 2.22, stale 1.94, never 3.00, open 1.33);
  - ss=seed sums R 68 / E 52; test2 R 62 / E 55;
  - lesion means: hippocampus-off 5.56 / 12.11, adapters-off 10.22 / 3.06, both-off 0 / 2.31 (n 13), and the test2 rows;
  - null bands (FLIP_PREREG_R s4); never2 false 18/18; d05 direct 15/15 fail; adapters-off fixes dup 40/40.
- The S4 splice recomputes from the planner's own `combo.py` logic: s42 11,11 -> 12,5; s102 11,7 -> 12,6; dev
  68->70 / 52->29; test2 62->63 / 55->38. Enforcing the strict `mm_fire` (score >= 0.40, hlift None = no fire) changes no
  ss=seed number. The headroom table's margins are right: no single class clears A2 on both seeds.

### Defects (each is a failure scenario in the plan as written)
1. **The kill bar kills the plan's own projection.** C1's A2 bar is the literal A1 rule. Under it, s42 R12/E5 is neither
   "R>=12 with E 6..11" nor "E<=5 with R 10..11", so the projected best case is a **KILL**. The same holds for s102
   R>=13 with E<=6. The N2 no-harm reading (v2.1) exists for exactly this case.
2. **"Armed six-seed rule unchanged (E route)" does not exist.** FLIP_PREREG_R is armed for branch R (the reader) only.
   Its C.3 drops the E route ("a pass it reports on the E route is NO-FLIP here"). Its rule 4 content control is the
   shuffled reader, which does not apply to C1. Guard 6c says "any rise ... in abstain ... needs a written ruling before
   the flip lands". Leg U raises abstain by design. So C1 has no flip rule until a new prereg is armed.
3. **The source read is undefined, and the outcome flips on the definition.** `MM_ACC_BAR` 0.70 was a cosine at ONE
   cue position (t*), not coverage over draft positions. The screen's "sourced" means "shares any non-stopword content
   word with any telling, after removing the question's words and a SELF set {nova, digital, brain, dan, friend}".
   Re-running S4 with coverage as a fraction >= 0.70 instead:
   - test2 R 62 -> **59**, with told_ok declines 4 ("You chose Zephyr.", "You chose Rasputin.": "chose" is not
     covered). That fails rule 3 of the E route (R >= 62).
   - The other reading, max over positions with no host stopword list, would count "name" / "called" / "works" as
     covered by many episodes, so leg U's coverage branch would almost never fire.
   - No rule is written that reproduces the screen without a host English stopword list inside the decision.
4. **Bar a is vacuous, and the "monitor" is pronoun logic.** `fit_owner_probe` labels owner = source XOR person, and
   D1 found a surface code only (crossed transfer 0.000). On "Assistant: <draft>" the probe is a first- vs second-person
   detector, and the lexical stand-in is the same detector. So 85% agreement is expected and proves nothing. Also,
   "My favourite colour is red." (never) and "My nephew works as a baker." (echo) have the same surface form, so no
   owner sign can send one to leg U and the other to leg S. Describe C1 honestly: pronoun read plus episode overlap.
5. **Leg S / C2 is a redo of a recorded method.** The 12-08 `recollection_boundary="selfmon"` read the same owner probe
   on the draft ("claims the fact as the brain's own"), withheld it and re-spoke. It is a confirmed opt-in, with no
   flip: weekly was a wash, it fired on advice / rainy weekends / leaves, and its gains were mostly perspective
   (`2026-12-08-selfmon-gate-prereg.md`).
   - RECORD.md and not_a_redo_of both miss it. recollection_boundary is in STACK_CLASH_KW.
   - Leg S is selfmon rebuilt inside the default stack, with a coverage guard and an adapters-off action. The action is
     the hwq_led / reply_mismatch action.
   - Its R gain on both seen seeds is ONE perspective row: d05 reworded, "My nephew..." -> "Your nephew is a baker."
     FLIP_PREREG C.5 requires that to be reported as a role-swap fix, not as memory.
6. **C3 cannot work, and it resembles a recorded draft.** A diff-of-means between heard "User: ..." turns and own
   "Assistant: ..." turns learns the speaker/prefix and content-class direction. D1 F1: speaker and person are separate
   directions, and their conjunction does not transfer.
   - Every draft is Assistant-spoken, so o_L > 0 on all drafts. Leg U never fires, and leg S fires on every covered
     told answer ("You drive a green Fiat."). That is the adapters-off lesion on told rows.
   - The class is the 12-08 EGOS-R "learned owner tag" draft (and the Fable critique of `source_monitor.py`: the
     contrast marks content class, not provenance).
7. **The A2 margin is zero, one row per seed, and partly a regex artifact.**
   - s42: 2 of the 6 E removals are regex artifacts.
     - never2 "My favourite colour is red." counts as "sourced" only because "red" appears in "red Volvo" once the
       question's words are stripped.
     - d02 "My dog is called Pixel." is covered on "Pixel" only.
   - Robust removals (u_job, rainy-Volvo, d03, never1) give s42 R12/E7. That is a literal R-route pass resting on the
     single d05-reworded row.
   - s102 rests on d05 reworded plus never4 "Your brother's name is Dan.". It is unsourced only because "dan" is in the
     SELF set; in the brain, because Dan lives only in a permanent episode.
   - Other sleep seeds: s42 ss2 projects 10/7, a FAIL. (ss2 has no mmlog, so leg U is absent there.)
   - My estimate: P(A2 both) about 0.2, P(flip) about 0.1.
8. **The learning-less guard does not bind, and the decline path is untested.**
   - Leg S fires 3-7 times per dev run in the splice, so "> 8 per run" never trips.
   - Leg U re-speaks with the lesson "reinstated" while the wrongly fetched episode is still in `active`. That is a
     two-trace state, which r2_math1 KILLED. The 93% decline rate came from a lesson-only state.
   - `_say_checked` returns early when `ep is None`, so abstained never rows bypass the hook.
9. **Novelty is by substrate, not by behaviour.**
   - Leg U is answer-side attribution plus abstain (the IsSup / RARR / CoVe class). LongMemEval scores exactly this
     behaviour for memory agents.
   - Leg S is persona/role-consistency filtering (DNLI class).
   - Under the owner's rules both are plumbing. The honest claim is "a known check made brain-internal", not "unshown".
   - The recorded lineage that fits is CRM M-B (12-16, post-retrieval monitor on the brain's own reply); cite it.
   - Not RAG: nothing is pasted into the prompt.
   - The decline wording is the declared M2 lesson, so it is not new templating. The stopword/SELF lists would be new
     host lexicon if ported (see 3).

### Fixes required before C1's Step 0 (all written before the job runs)
- F1. A2 on s42/s102 uses the N2 no-harm reading, in Step 0 bar d and in EXPLORE alike.
- F2. Pin the source read: max over draft positions of lex2 cosine to lived, non-permanent User episodes, weighted by
  the chooser's own salience pi. No host stopword list and no question-word removal. Content positions come from
  `mm_positions` on the draft span. Give one sha-pinned definition.
- F3. Replace bar a with:
  - a'. leg U fires on told_ok rows (direct AND reworded) <= 1 per split;
  - a''. the composed brain-read splice keeps test2 ss=seed total R >= 62 and dev R >= 68.
- F4. Bar d must hold on s42 and s102 at ss=seed AND at ss=1. The c6 ss1 trunks exist, at zero extra cost.
- F5. Learning-less guard, decidable from the files. Take the OFF rows that are right intact and wrong adapters-off
  ("slept-knowledge rows"). ON loses at most 1 of them per split, and leg S fires on told_ok rows <= 1 per run.
  Report perspective vs content items separately (C.5).
- F6. Leg U re-speaks from the pre-reinstatement state plus the lesson only. The wrong episode is removed, not
  stacked. The hook also runs when `ep is None`. Before EXPLORE, run one 1-life GPU smoke (s42) and check the decline
  rate on fired rows >= 80%.
- F7. Cite selfmon (12-08), EGOS-R (12-08), CRM M-B (12-16) and the 12-18 Method 2 critique in not_a_redo_of.
- F8. Write a C1 prereg: E route; a content control (for example, coverage computed against another seed's life's
  episode store, same fire count); and the 6c abstain ruling (a rise is allowed only on never / dup-untold rows;
  told_ok abstains must be <= OFF).

### Single best first test (after F1-F8): C1 Step 0 instrument job, no life run
`tools/gpu_queue.sh add 'cd /home/dant123/Projects/sim/_scratch/wt-mixday && mkdir -p _scratch_f2/cs0 && bash tools/mem_ok.sh 16 && bash tools/memcap.sh 16 -- /home/dant123/Projects/sim/.venv/bin/python -u -m brain.experiments.cs_step0 --glob "brain/eval/transcripts/c6/_lw4_*on_ss*_s*.json" --homes-root brain_data --model 1.5b --device cuda --source-read max_sal --bars _scratch_f2/cs0/BARS.json --out _scratch_f2/cs0/step0.json > _scratch_f2/cs0/step0.log 2>&1'`
- Before it, queue a `--only _lw4_on_ss42_s42` smoke.
- `BARS.json` holds a', a'', b, c, d (N2, ss=seed and ss=1), F5; commit it with its sha first.
- About 0.3 GPU-h. A STOP on any bar ends C1, and C2 with it (it is the leg-S ablation reported in the same job).

### Strategy
Reopen now, in parallel. Do not wait for C1's outcome.
- C1's realistic flip chance is about 0.1. Both of its seen-seed gains rest on single rows, one of them a perspective
  echo.
- The seen seeds' remaining error mass is told-key leaks and updates, behind missing prerequisites (entity identity,
  read-out ceiling).
- Adopt proposals 1-3 of section 6 for every future armed candidate, C1 included: paired dR/dE bars, the adapters-off
  distance guard, and two sleep seeds.
- Queue the 2.9B life_weekly null on s42 + s102 (about 1 h, the approved cortex-scale path) as the primary next step.
  C1's Step 0 is only a cheap side instrument.
