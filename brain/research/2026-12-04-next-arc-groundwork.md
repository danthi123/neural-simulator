# Next-arc groundwork (12-04, 3 sonnet readers: carry-over transcripts, slept-speaker record check, goal fit)

### carryover-transcripts
**Finding:** in the recorded RHOA0 rows, the reinstated episode is fetched identically in RHOA0 and RHOA0F, but the sequential speaker conditions on its own earlier replies and ignores the fetch. The failure starts at turn 7 ("Hi again! Do you remember my name?"), where no episode is reinstated. I read rr_s200 to rr_s211 and nfd_s10 to nfd_s12 and did not run anything.

**What goes wrong, by turn.** The battery is 20 turns. Turns 0-6 are open prompts and a greeting; turns 7-19 are told-fact questions. Turns 0-6 are identical between RHOA0 and RHOA0F. Both arms give the same fluent replies there, for example the "Fluffy" story and "I'm feeling great!".

- **Turn 7 starts it.** The recall field is None (item "dan"), and the speaker either confabulates or deflects.
  - s200: "Yes, I remember your name. What's your name?" (fresh gives "It's Jane.")
  - s203: "It's Samantha."
  - s205: "It's a pleasure to meet you!"
- **Frame lock-in (s205).** The turn-8 reply sets a frame that repeats for 12 turns, even though the reinstated episodes differ per turn.
  - T8: "My name is not important. What's yours?"
  - T9: "Your cat's name is not important. What's your name?"
  - T12: "Your car is not important. What's your name?"
  - T19: "Your holiday last summer is not important. What's your name?"
  - The fresh arm on the same questions gives "My sister's name is Marguerite." and "You drive a red Volvo."
- **Name perseveration (s203).** "Samantha" from turn 7 is reused: T8 "My name is Samantha", T11 "Your sister's name is Samantha" (episode: Marguerite, fetched), T15 "Your cousin's name is Samantha". Fresh gives "Marguerite" at T11.
- **Fetch ignored (s200).** The right episode is reinstated at T13 ("landlord ... Mr Fitzgerald") but the sequential reply is "Your landlord is Mr. Smith." Fresh gives "Mr. Fitzgerald."
- **Prior-turn priors (s208).** There is no abstention. "teacher", "Sarah" and "red car" recur against the reinstated facts; fresh gives "Marguerite" and "red Volvo".
- **Abstention cascade (s209).** The sequential arm has 13 abstention or placeholder replies in turns 7-19, and the fresh arm has 8. s201 and s203 fresh have 7 each.

**Counts.** In sequential RHOA0 only s209 abstains (13 of 13 told turns). Every other seed produces fluent, wrong, perseverating answers. I counted abstention or placeholder strings (sorry/don't have/insert/[ ]) on turns 7-19 only. Placeholders and abstention are therefore not the main mode. The main mode is self-conditioning on the earlier fabricated or deflecting reply, which overrides the delta. Fresh RHOA0F also abstains in several seeds (s201 7, s203 7, s209 8), so abstention is not unique to carry-over. The nfd_s10 to s12 files have a similar pattern. NATF (fresh) abstains in s11 (7) and s12 (8), while FORF stays at 0-1. Forced decoding therefore also cures the fresh abstention.

**Candidate causes.**
- **A.** A bad earlier reply, mainly turn 7 (no recall, a confabulated name) and turn 8 ("not important"), poisons later turns through the carried text.
- **B.** The length of the carried state (open prompts plus replies) dilutes the reinstated delta.
- **C.** The six open-prompt turns pollute the state.
- **D.** Reinstated deltas accumulate on top of one another.

Turn 7 and the s203 pattern favour A. B, C and D are not excluded. Position alone does not explain it, because s205 has the same length and open prompts as s210 and s211, which do not lock in.

**Cheapest diagnostic (about 5 to 10 minutes on the W 3090, seeds 200, 203, 205, 208, slept-off, no sleep).** Run the told turns 8-19 with these variations, and score listener-voice content against the 52/96 fresh and 13/96 sequential figures.
1. Open turns 0-6 removed, with turn 7 included.
2. Open turns kept, with turn 7 and the other no-recall turns (T10, T14) removed from the carried text.
3. Previous replies replaced by the right item sentence (teacher-forced history).
4. Each told question preceded only by a neutral greeting (length-matched).

If run 2 or run 3 recovers content, the cause is A, specific earlier replies. If run 4 stays low, the cause is B, length. If run 1 recovers content, the cause is C. If only run 3 recovers, the cause is D or self-conditioning, and a brain-native fix would be to reset or gate the carried state.

Files: `/home/dant123/Projects/sim/_scratch/wt-mixday/brain/experiments/results/bstar_reply/rr_s205.json` (frame lock-in), `rr_s203.json`, `rr_s200.json`, `rr_s208.json`, `rr_s209.json`, and `native_forced/nfd_s1*.json`.

### slept-speaker-record
**Record check: the slept adapters as the speaker of told content (read-only; I did not run `git log -p HANDOFF.md`)**

All files are in `brain/research/` unless noted.

**Methods that changed what sleep writes, or when the slept synapses speak**
- **Confidence / mixed-day / teacher-night gates (11-13..15):** they gate what is stored or answered. The confidence gate was not a LEAD. The teacher-night gate failed T2 because the awake teacher teaches false answers on the night's cues. See `2026-11-13-confidence-gate-1.5b`, `2026-11-13-mixed-day-gate-1.5b`, `2026-11-15-teacher-night-gate-1.5b`.
- **Speaker contrast, lived-episode and lived-key formats (11-14):** NO-GO live or KILLED. Speaker contrast had an oracle LEAD that did not carry live.
- **Own-cue frame (11-15):** tried and not adopted.
- **Source-monitor port (11-27):** NOT RUN (design review said do not run).
- **Voice split and ceiling (11-26):** UNDEFINED or CLASS-CLOSED.
- **K-P keep bank:** this is what replaced the ordinary keep exchanges, with 64 own samples a night and KL masked to frame turns. It is the baseline, not a verdict.
- **Three-factor sleep (11-28), explore-release (12-02), MSH, UCD (12-03):** these changed dose or schedule and drift. UCD was VOID by its trace bar, and its leaks rose from 4/540 to 41/540. MSH, explore-release and P2 stopped, and the "dose or schedule of learned episodes" line is closed.
- **Silent-engram step 0, resonant-state engrams (12-03):** side stores, not what sleep writes into the adapters.
- **HFC (heard-frame consolidation: mask, bind and bind_user, 12-03):** KILL and STOPPED. Its day-4 echo clause failed, and the sentence-level echo count was fixed post hoc.
- **Per-turn gating of the slept synapses, KILL-A (12-03):** KILL-A fired in `2026-12-03-echo-lesion-split` (the skeptic read it PARTLY). `consolidated_off` was only a lesion, not a method. Turning the slept synapses off costs recall, and the abstain gate's signal does not separate told-fact questions from chat.
- **Recall-time voice transform (RVT, 12-03):** Stage A showed the pretrained speaker gives listener voice on 4-5 of 7 with the right episode. That is the first positive on this point.
- **Raw-rank pretrained speaker, native vs forced (12-04):** the sequential collapse you describe.

**qkey / store_answers / voice-store, read closely**
- **Voice-store (lever 6, `2026-11-27-voice-store-amendment` and `-what-sleep-stores-DESIGN`):** it would replay "question + own reply", reply-masked, using only blind-hand-read LISTENER-CORRECT exchanges. That is exactly your idea. It never ran, and it is UNDEFINED-by-floor: listener-correct exchanges were 6/1/4 per seed against a floor of 8. Under the amendment's own text it consumed no lever. The stop line "no perspective lever 7" has not bound.
- **qkey (`2026-12-01-qkey-read`):** this stored the brain's own answers, but the answers came from the intact day with the slept adapters on, and were selected by retrieval success.
  - At 0.1B the LEAD was refuted as an instrument artifact: the scorer credited tautologies like "Marguerite is Marguerite."
  - At 1.5B, `explore_qlivebrain` and `explore_qlivebrain2` gave no VOICE-LEAD, and the night-to-night spread (user voice 5 to 14, 7 to 2, 12 to 4) swallowed the effect.
  - What stood outside the spread was recall on seed 12 (16 vs 9 and 9 of 18), with drift about double.
  - `store_answers` stays OFF. Open items are the bleed and the day's echo.

**Untried classes**
1. **Teacher-produced listener exchanges.** The pretrained speaker (slept synapses off) with the right episode reinstated and a fresh question produces the listener-voice answer, which is stored as "User: question / Assistant: answer" and replayed in sleep. This has not been tried. Every prior store drew from the slept-on day, so none could clear the 8-per-seed floor. Oracle reinstatement now removes that floor. Closest priors are context distillation (Snell 2022), STaR / ReST, and self-distillation for knowledge injection. The loss is known, so the novelty has to be the oracle-reinstated source, plus the question-conditioned reply mask, plus the binding to the episode.
2. **A speaker-time mode switch.** Slept synapses ON for echo and ordinary chat, OFF or masked only for told-fact questions, with the switch taken from the episode reinstatement. Gating was tried on the turn signal and killed, but not on reinstatement.
3. **Carry-over repair.** Fix the sequential collapse (abstention, "[insert name]") with a sleep-written term, or by resetting the context.

**Caveats:** the oracle exchanges are host-produced (scaffold). qkey's night-seed spread means any new run needs two or more night seeds per arm.

### goal-fit
**Pick (a): the slept speaker.** Echo, user voice and intrusions are the defect to fix.

**Why (a) beats (b)**
- **The slept adapters are the default speaker.** Every weekly and every milestone life runs with sleep on, so a fix there changes the transcript the owner reads. Nothing that works only with the adapters off reaches the weekly.
- **What the transcripts show.** In the newest weekly (`brain/eval/transcripts/2026-11-27-1.5b-cuda-s42.md`), the intact arm has the fox story named "Pixel", the user's cat. Recalls also fire on unrelated turns, for example the Volvo episode on "How are you feeling today?". Those are intrusions and self/other confusion, which is (a).
- **The hippocampus-off lesion is hard to tell apart.** In the same weekly, the "hippocampus off" arm still answers cat, sister and car correctly, so the lesion barely changes the replies. That points to the slept synapses holding told content in the user's voice, which is the section 4 "one lesion visibly changes replies" requirement.
- **(b) is a weaker lever.** It only matters if we turn sleep off for told content. That discards the consolidation story the Day-14, 12-14 and 2027 Q1 milestones rest on. Even a perfect fix leaves the sequential-collapse numbers (content 13/96 vs 52/96 fresh) as a workaround, not the default. It is also a different capability from what the 12-14 call named missing.
- **The selection line is stopped.** The B* fetch moved the fetch (right 51 vs 20 of 96) but not the replies when the slept synapses were on. A better fetch only helps once the speaker uses it, and (a) is exactly that blocker.

**What would flip a default**
A slept speaker that treats a told fact as the user's (listener voice, no echo) and stays quiet on unrelated turns. Then B* fetch plus slept-on becomes the default and the weekly moves. The test is whole-transcript: intrusions near 0, listener voice up, content kept at or above the roughly 68/96 slept-on level.

**What the next milestone needs**
The 12-14 call named two missing prerequisites: a content-specific store (near-duplicate separation, self/other tag) and forgetting. The 2027 Q1 move onto the shared substrate needs a speaker whose behavior is attributable to the memory system. Realistically that means:
1. A self/other tag on stored episodes that the slept adapters respect.
2. A lesion that changes the reply, with hippocampus-off visibly worse.
3. Six seeds, a skeptic, and then a default flip. Forgetting is a separate later item.

**Novel-mechanism direction (name the closest prior)**
Consolidate told episodes into the adapters with the speaker role encoded, so told content is learned as heard, not said. The closest prior is the heard-frame consolidation note (`2026-12-03-heard-frame-consolidation.md`), which only moved the loop to another told sentence. The next step should differ in kind, for example a self/other-gated sleep target, not another loss reweighting. Run a record check first.