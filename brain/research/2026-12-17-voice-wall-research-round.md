# Voice wall research round (12-17; owner reopened for a NEW method class; workflow wf_5c38262c-9e5)

Pick: #1 Inner recollection (slept system recalls silently, frozen cortex speaks from a fresh state with the draft reinstated as a remembered event). Order per skeptic: a draft-as-trace probe with IR-NONE and IR-SHAM controls before building the two-pass runtime.

## Refuted-lever inventory (summary)

Voice errors come mainly from the slept adapters. The raw cortex adds a second, content-poor, source of user-voice answers. The hippocampus fetch is nearly innocent.

Scope: R-direct plus R-reworded = 15 recall questions per seed. Seed 43 has no both-off arm. Counts come from the per-seed JSON files next to the .md transcripts. "Voice-wrong" means the reply starts My/I/I'm/Our/We and is not marked ok. All counts are heuristic regex counts.

**Counts per arm, summed over 6 seeds (intact, hippocampus-off, adapters-off have 90 questions each; both-off has 75)**

| arm | correct | correct and starts "Your/You" | misses | voice-wrong |
|---|---|---|---|---|
| intact | 33 | 20 | 57 | 19 |
| hippocampus-off (adapters only) | 31 | 26 | 59 | 24 |
| adapters-off (fetch only) | 13 | 13 | 77 | 24 |
| both-off (raw cortex) | 0 | 0 | 75 | 29 |

- Intact voice-wrong per seed (s42/43/44/100/101/102): 1/4/7/6/0/1.
- Intact correct answers in the right voice ("Your cat is called Pixel") per seed: 4/3/2/2/1/8. That is 20 of 33 correct answers in total.
- The other 13 intact correct answers are bare or third-person forms ("Oswin.", "He works as a baker.", "Marguerite.") and are not in the wrong voice. Seed 101 got its 5 correct answers almost entirely this way, and it is the one seed with zero voice errors.
- Intact misses that are not voice errors: 57 − 19 = 38. These are mostly wrong fetches (update wall, "I drive a red Volvo" to a work question) and invented names.
- The 19 voice-wrong intact replies are the "19 of 58" in your brief. I count 57 misses where you cite 58, so one miss is unaccounted for.

**The 19 voice-wrong intact replies**
- Content is correct in about 17 of the 19. They would score if the pronoun were flipped. Examples:
  - "My cat is called Pixel."
  - "My sister's name is Marguerite."
  - "My cousin's name is Philippa."
  - "My neighbour's name is Cornelius."
  - "My nephew works as a baker."
- The 2 wrong-content ones are the wrong-fetch cases: "I drive a red Volvo." for the work question (s42) and "My dog is called Bramble." for "In which town is my home?" (s100).
- Fetch status for the 19:
  - 5 fetched the right episode (all in s44 and s100, e.g. "User: My cousin's name is Philippa.").
  - 10 fetched a wrong episode. Examples: a dog or cousin episode for a cat or sister question in s43; "autumn is my favourite season" in s44.
  - 4 had no fetch (the nephew job and neighbour questions).
- So the voice does not depend on a right fetch. It appears with a right fetch, a wrong fetch, and no fetch.

**The same 19 questions in the other arms**
- hippocampus-off (adapters only): 18 of 19 still My/I, and 1 is "You". The wrong voice is almost entirely preserved without any fetch.
  - These replies are often better than intact. Example: s100 "In which town is my home?" gives "My home is in Norwich." (right content, wrong voice).
  - Example: s44 "What is my cousin's name?" gives "Your cousin's name is Philippa." (correct, right voice).
- adapters-off (fetch only): 8 of 19 My/I and 11 "You". The You answers are hallucinated names:
  - "Your sister is called Lisa."
  - "Your cat's name is Mittens."
  - "Your cat is called Whiskers."
- both-off (raw cortex): 7 of 19 My/I (e.g. "My neighbour is called John", "My cat is called Whiskers"), 8 You with invented content, and the rest refusals.
  - This matches the record: the raw cortex answers name questions in the "My X is called" frame, with wrong content.
- Across all recall questions, the voice-wrong count is 24 for hippocampus-off, 24 for adapters-off and 29 of 75 for both-off.
  - The adapters-off and both-off voice errors are almost all wrong content: 0 of 13 and 0 of 0 correct without adapters, other than the 13 fetch-only hits.

**What each component carries**
1. The slept adapters carry the user-voice form of correct content.
   - With adapters only (hippocampus off), the errors are mostly right facts in the user's voice (about 17 of 19).
   - The adapters were trained on "User: My cat is called Pixel.", so recollection reproduces the telling verbatim.
   - They add the correct fact; stripping them (adapters-off) drops correct recall from 33 to 13.
2. The raw cortex has a prior for the "My X is called ..." frame. With both lesions off it gives 29 voice-wrong replies out of 75, with no correct content. This prior is a content-free voice attractor that the adapters then fill with the right name.
3. The hippocampus fetch adds little to voice:
   - Hippocampus-off has more voice-wrong replies than intact (24 vs 19), so fetch is not what produces them.
   - Fetch even slightly helps get "You" in some cases: s44 "Your cousin is called Philippa" in adapters-off.
   - Fetch mainly causes wrong-content errors (wrong-fetch, update wall).
4. Hippocampus-off versus intact on correct-in-right-voice: 26 vs 20. The hippocampus fetch slightly lowers right-voice correct answers, probably by feeding "User: ..." text into the context, though the evidence is weak.

**Day-1/day-2 lived replies**
- The brain echoes the user's sentence as its own claim. Of 66 tell turns across the 6 seeds, about 37 (regex estimate) contain an "I have / I live / I drive / I work as ... too/as well" claim. Examples:
  - After "My cat is called Pixel." it replies "I have a cat named Pixel too."
  - After "My sister's name is Marguerite." it replies "I have a sister named Marguerite too."
  - After "I drive a red Volvo." it replies "I have a red Volvo too."
  - After "I live in Norwich." it replies "I live in Norwich too."
- On day 2 s42 stays stuck on "I live in Norwich as well, but I work as a system administrator" through 5 consecutive replies. That is carry-over of its own previous reply.
- The lived replies are the material the nightly sleep replays (the telling plus the brain's own reply). Voice from the telling and the brain's mirrored "I ..." claims therefore both enter the adapters.
- The one exception is seed 101, which had 0 voice-wrong intact replies, apparently because its nights learned bare-name answers.

**Implication**
- The wrong voice is carried by the slept adapters (about 17 of 19 intact voice errors are content-correct and survive hippocampus-off). The raw cortex's "My X is called ..." frame is a secondary prior.
- A fix must act at the adapter side, and fixing the fetch alone will not help. The levers are what the night replays and how the adapters are read at recall:
  - Change the replay target, for example train on the brain's own acknowledgement or on a speaker-neutral relation form, rather than the user's first-person sentence.
  - Make the recall-time read-out represent speaker identity separately from content.
- The ground truth for an intervention is concrete: 17 of 19 intact misses become hits (about +3 of 15 per seed) if the voice flips and the content is kept.

Closest priors: complementary-learning-systems replay (consolidating the episode into slow weights), and speaker-role or perspective-taking in dialogue models. None of these is a direct method here.

## Synthesis

Recommendation: build #1 first; #2 is a cheap second probe and #3 is a long shot. None of the three repeats a refuted lever. All numbers are from the research JSON plus my reads of `brain/eval/life_weekly.py` and the life_weekly spec; I ran no GPU and made no edits.

**What the plan rests on**
1. Where the error comes from. The slept adapters carry both the content and the user voice: 18 of the 19 voice misses stay in the user's voice with the hippocampus off. About 17 of the 19 drafts already contain the right fact, even though the fetch was wrong on 10 and absent on 4.
2. What already gives the listener voice. The frozen cortex, given a right trace and a fresh state, answers in the listener voice: RVT A0 4/4/5 of 7, the native-vs-forced diag 3/3/3 of 7, and the recollection boundary 0 -> 24.
3. Every route through the frozen speaker so far took its trace from the hippocampus. That makes it fetch-dependent and it lost content (32 vs 39).
4. The life_weekly probe asks every question from a fresh state, so carry-over is absent on this test. It is still a known cost in live chat (switch result: 15/74 right in a carried conversation vs 37/74 fresh). Any winner here must be re-read in a carried weekly before a flip.
5. Not ranked: OWN-NIGHT. It changes the sleep replay target and is in effect the voice-ceiling context distillation re-run (UNDEFINED 11-26). That is class C, not a new class. It is the fallback if you count it as new.
6. Prerequisite for every Step 0: no night-2 trunks are on disk (`brain_data/_lw_s*` not found). Regenerate the s44 and s100 trunks first with `brain/eval/life_weekly.py --arms intact`; this is outside the 10-minute budgets. These two seeds hold 13 of the 19 voice misses and 7 intact R-correct answers (s44 2, s100 5).
7. Count discrepancy: my recount from the JSON gives 57 intact misses, not 58. One miss is unaccounted for.

---

### #1 Inner recollection: the slept system recalls, the frozen cortex speaks

**Class.** New: content recalled from the slept weights is used as the trace for a separate speaker.
- Class E always reinstated a hippocampal episode.
- RVT put a self-question target into the slept speaker, and voice did not move.
- The selfmon gate used the draft only as a gate signal.
- Here the slept system's own recall is the content source and the frozen cortex is the speaker.

**Mechanism** (runs at each heard question, inside the brain):
1. Pass 1: the slept system (adapters on, birth state plus question) produces a draft silently. Nothing is emitted.
2. The draft is read by the frozen cortex in a fresh birth state as an unlabelled event, giving a state change. This is the same matrix-state delta the hippocampus stores. The delta is not stored; it is used once.
3. Pass 2: the delta is reinstated at gain 0.5 (the existing F05 setting) into a fresh frozen-speaker state holding the question. The frozen cortex speaks.

**Why it should fix voice.** It keeps what the adapters do well (content: 33 vs 13 correct) and drops what they do badly (the voice string). The frozen cortex with a right trace in a fresh state is the one combination on record that gives the listener voice. Unlike class E, the content does not depend on the fetch, which covers the 14 of 19 misses with a wrong or missing fetch.

**Closest prior and novelty.**
- Closest prior: Levelt's conceptualizer/formulator plus the perceptual loop; inner speech; in ML, generate-then-rewrite and self-refine pipelines (known plumbing).
- Novel: the rewrite step is the frozen cortex reading the consolidated memory's output as a remembered event (a state delta), not as prompt text. The content is learned in the weights, not retrieved text, so this is not RAG.

**Host decisions.** It needs a new SCAFFOLDS row, default off.
- Two passes per heard question.
- Gain fixed at 0.5.
- The draft is read with no speaker label. The host never edits or relabels the draft and never touches a pronoun.
- Arms that read the draft as "User:" or "Assistant:" are diagnostics only and can never become a default, because labelling would be a host decision about whose fact it is.

**Step 0** (about 6 GPU-min, s44 and s100 trunks, life_weekly intact-probe settings: FREEZE_USE, fresh state):
- Rows per seed: 15 R, 7 E-open and the never-told rows.
- Arms:
  - INTACT, recomputed as a determinism check.
  - IR-U: the unlabelled draft.
  - IR-SHAM: the draft of a different R question from the same seed (tests whether the content actually drives the answer).
  - IR-NONE: the frozen cortex fresh with nothing reinstated.
  - IR-H: the draft read as "User:" (diagnostic only).
- Scorer: the life_weekly strict scorer.

STOP rules (fixed now):
- **S1:** IR-U converts fewer than 5 of the 13 voice misses -> STOP. Do not promote IR-H in its place.
- **S2:** IR-U net R over the 30 R rows is below intact + 4 -> STOP.
- **S3:** IR-SHAM converts within 1 of IR-U -> STOP, because the draft is not what drives the answer.
- **S4:** E-open intrusions (told key or fox) in IR-U exceed intact + 2 over the 14 open rows -> STOP.
- **S5:** INTACT fails to reproduce the banked replies on more than 2 rows -> instrument VOID.

**Expected effect.** Ceiling about 17 of 19 (the content-right drafts). My guess is 8-12 of 19 converted, about +1.5 to +2 LW-R per seed.

**Risks.**
- Unlabelled "My cat is called Pixel." may be read as the brain's own memory and repeated. The frozen cortex codes owner by surface label and person (ROC), so this is the main risk, and S1 tests it.
- The frozen speaker invents confident second-person answers when the draft invents (A0 did this 3/3 on never-told questions).
- Open-question drafts may carry told keys (a blurting path), which S4 watches.
- It doubles decode cost.
- Carry-over in live chat is untested.

---

### #2 Two memory systems speaking together, token by token

**Class.** New: two streams generate together at every token.
- Class E routes a whole turn all-or-none.
- CEX was a slept x cue interaction inside one state, used to gate intrusions.
- Here a second, fresh-state stream adds evidence at every token, with no routing and no re-read into the carried state.

**Mechanism.** Per token: log p = log p_slept(carried) + λ·[log p_frozen(fresh + B* trace) − log p_frozen(fresh, no trace)].
- The bracket is what the reinstated episode adds for the frozen cortex. At the person slot it should favour "Your": the raw cortex leans to "My X is called" (both-off 29 of 75 replies in that voice), while A0 shows the trace moves it to the listener voice.
- At content tokens the slept margin is large (+14 to +29 nats in the own-name diag), so a small λ should not override the content.

**Closest prior and novelty.** Context-aware decoding (Shi et al. 2023), DExperts and PMI decoding are the plumbing. The novel part is that the two experts are the brain's two memory systems in separate states. Novelty here is weaker than #1.

**Host decisions.** λ is fixed (scaffold row). The rule applies to every token, never keyed on person tokens. It must still pass the CDS check (report deposit share by person bin vs position bin) to show the effect is effect-driven, not keyed. No text is edited.

**Step 0** (about 5 GPU-min, same trunks and rows):
- λ ∈ {0.5, 1.0} with the native B* trace.
- λ = 1 with the oracle-right trace (diagnostic ceiling only).

STOP rules (fixed now):
- **S1:** native λ = 1 converts fewer than 4 of 13 -> STOP.
- **S2:** wrong content introduced on 2 or more rows that were content-right before -> STOP. This is wrong-fetch poisoning; the fetch was wrong on 10 of 19.
- **S3:** net R below intact + 3 -> STOP.
- **S4:** E-open intrusions above intact + 2 -> STOP.

**Expected effect.** 5-9 of 19. It is limited by the fetch: only 5 of the 19 had a right fetch, and B* improves fetch but not to a right fetch everywhere.

**Risks.** Wrong-fetch content leaks into replies. Never-told questions become confident inventions. Decode cost doubles.

---

### #3 Overheard two-party exchanges in sleep (deictic-shift curriculum)

**Class.** New sleep data source: other people's two-party exchanges.
- Every class C lever changed how the brain's own tellings are framed, targeted or masked.
- The keep bank replays the cortex's own samples, not real dialogue.

**Mechanism.** Each night, alongside the day's tellings, replay K exchanges sampled at random from an off-the-shelf two-party dialogue corpus. Each exchange keeps the corpus's own third-party speaker labels, never "User:"/"Assistant:". The adapters would then learn, from observation, answering in the listener's person about another speaker's fact.

**Why it might work.**
- Oshima-Takane: children learn the I/you shift from overheard speech; hearing only addressed speech gives echolalic reversal, which is today's regime of one voice only.
- Allen-Zhu: augmenting a subset of people makes the others' facts extractable.
- Mixed store-and-query training: 88.6% vs 9.7% recall on unseen questions (arXiv 2505.16178).
- Existence proof: s101's adapters gave bare answers with 0 voice misses.

**Closest prior and novelty.**
- Closest prior: the 1999 Oshima-Takane network model, mixed-format training and pseudo-rehearsal.
- Novel: it lives in the replay of a slow memory that also consolidates its own tellings.

**Host decisions.** Declared teacher scaffold: corpus choice, K and the sampling seed. There is no pronoun or grammar filter and no host-written exchanges.

**Step 0** (about 8 GPU-min, s44 only):
- One extra "nap" on copies of the trunk:
  - NAP-T: the day's tellings.
  - NAP-O: the day's tellings plus K = 64 corpus exchanges.
  - NAP-M: the day's tellings plus token-matched single-speaker monologue from the same corpus.
- Probe the 15 R and 7 E-open rows.

STOP rules (fixed now):
- **S1:** NAP-O minus NAP-M is fewer than 2 converted voice misses (out of 7) -> STOP.
- **S2:** NAP-O loses any intact-correct R row -> STOP.
- **S3:** any corpus-name intrusion on an open row -> STOP.
- **S4:** onset KL of NAP-O above 1.25x NAP-T -> STOP.

**Expected effect.** 0-4 of 19. It is ranked last because the record says the adapters learn verbatim strings.

**Risks.** Corpus facts get blurted, language drifts, and a low-rank adapter may not generalise the shift.

## Skeptic

SKEPTIC VERDICT: #1 is not a refuted lever, but it is closer to class E and the selfmon gate than the pitch admits, and its Step 0 needs two changes before it is decisive. I ran nothing and read no files; this is a review of the pasted synthesis only.

**1. Is #1 secretly a refuted class?**
- It is not class E, because the content source changes. But the speaker, the fresh state and the reinstated delta are the class E machinery, and A0 and the recollection boundary are the only evidence of listener voice. Everything new rides on the content source, so the novelty is narrower than the pitch says.
- Standing fact 1 says reinstating any raw user line raises user voice (SHAM +15, ORACLE +10). The draft is a raw user-voice line, "My cat is called Pixel.", with the label removed. If the frozen cortex codes a surface owner (ROC), it will probably treat the draft as its own statement and repeat it.
- The A0 wins used a labelled hippocampal episode. Removing the label does not make the line neutral: the surface text is first person, so the cortex has to guess whose fact it is.
- A fresh frozen cortex already says "My X is called" on name items (both-off 29/75). IR-NONE could therefore match IR-U on voice with no content, so converting a voice miss does not show that the mechanism works.

**2. Host rewriting and templates**
- There is no pronoun editing, so it passes literally.
- Choosing "unlabelled" is still a host decision about owner. SCAFFOLDS must list it as a declared scaffold, and the IR-H arm shows the host is already picking labels.
- Gain 0.5 is borrowed from F05, which was tuned on hippocampal deltas. A draft-derived delta is a different object, so one gain is a weak test. Add 0.25 and 1.0, or call S1 a test of a single point.

**3. Is Step 0 decisive?**
- Not yet. The cheapest decisive test comes first: use the existing A0 harness on the 7 items per seed, with the draft as the trace instead of the oracle trace. It needs no new code path and no night-2 trunks if the drafts are banked in the transcripts.
- If no trunks exist, re-deriving the s44 and s100 trunks is the real cost, not 6 GPU-min. Say so.
- 13 voice misses on 2 seeds is thin. S1's threshold of 5 of 13 is not separable from noise unless INTACT is deterministic. S5 covers the determinism check.
- S1 needs the contrast IR-U > IR-NONE on voice, not only an absolute count. IR-NONE should be scored on the same 13 rows.
- S3 (sham within 1) is good. Add a pass 1 content check: the draft must contain the told fact on the converted rows, using the strict scorer, so a conversion cannot come from a different draft.
- Carry-over is untested and can silently kill the lever (switch: 15/74 carried vs 37/74 fresh). Add a mandatory carried-weekly read before any flip, as the synthesis already says. Make it a written stop line, not a note.
- The pass 1 draft in a carried conversation also reads the carried reply, which adds a new source of error.

**4. #2**
- It depends on the hippocampal fetch, which was right on only 5 of 19 voice misses, so poisoning with wrong content is likely.
- At the person slot it is keyed in effect even though the host does not key it, which is what killed CDS. The CDS-style deposit-share check by token class is mandatory, not optional.
- It is weaker than #1 and should stay a second probe.

**5. #3**
- Class C already tried framing the sleep targets. A third-party corpus does not tell a low-rank adapter that the user's own fact should come back in the second person; that needs the first-person to second-person mapping on the user's own fact, which a corpus never supplies.
- The NAP-M control is good design. Rank it last, as proposed.

**6. Open items**
- Count the one unaccounted miss (57 vs 58) before any Step 0 uses a per-row denominator.
- OWN-NIGHT is class C and stays unranked, as stated.

**Order:** run the A0-harness draft-as-trace probe, with IR-NONE and IR-SHAM, before building the two-pass runtime. Build #1 only if IR-U clearly beats IR-NONE on voice.

## Step 0 result (12-17, 05:15; `brain/experiments/results/voice_ir_step0/voice_ir_step0.json`)

- **Primary gain g=0.5: STOP** (S1: 4 of 13 voice misses converted, need 5; S2: R 9/30 vs INTACT 7, need +4).
- **g=1.0 passes S1-S4 alone**, which the pre-registered rule allows ("no promotion of IR-H or another gain unless that gain alone meets S1-S4"):
  - 6/13 voice misses converted, all with the told key in the draft;
  - IR-NONE 0 and IR-SHAM 0 on the same rows;
  - R 12/30 vs INTACT 7;
  - open intrusions 2/14 vs INTACT 4.
- g=0.25: 1 conversion, R 1.
- S5 determinism: 0 of 60 rows differ. IR-H@0.5 (diagnostic only): 3/13.
- **Reading:** an EXPLORE lead (2 seeds, 13 voice items), not a result.
  - The draft content drives the conversion (sham and none 0). The dose goes 1 -> 4 -> 6.
  - Next: build `Brain(inner_recollection=...)` default OFF at g=1.0.
  - Then life_weekly s42/s43, then six seeds.
  - The carried weekly read is MANDATORY before any flip (switch history: 15/74 carried vs 37/74 fresh).
  - Then land-result (skeptic, lesion, answer-rate lens).

## Extension to seeds 42/43/101/102 (12-17, 05:58; `voice_ir_step0_more.json`; descriptive, same code)

- These seeds have only 6 voice misses. At g=1.0, IR-U converts 1/6 (NONE 0, SHAM 0), R is 23/60 vs INTACT 26 (-3), and open intrusions are 4/28 vs 8.
- g=0.5: 0/6 conversions, R 16 vs 26.
- S5: 1/120 rows differ.
- **Six seeds pooled at g=1.0:**
  - voice conversions 7/19;
  - R 35/90 vs INTACT 33/90 (+2);
  - told-key intrusions into open replies 6 vs 12 (halved).
- **Reading: lead NARROWED.**
  - It helps where voice errors dominate (s44/s100: +5 R).
  - It costs right answers where the slept speaker already answers well (the other four: -3 R).
  - The frozen speaker with the draft reinstated loses content the slept adapters had.
  - Not a flip candidate as is.
  - The intrusion halving is a side effect worth keeping in view: it is the parked blurting wall, reached by a new class.
- **Next (same class):** a per-token blend.
  - The slept stream keeps the content; the frozen-plus-draft stream contributes only what the draft delta changes for it (round #2, with the draft delta in place of a B* fetch, so it is fetch-free).
  - A Step 0 probe on the same six trunks, with STOP rules fixed before data.

## Blend Step 0 result (12-17, about 06:40; `brain/experiments/results/voice_blend_step0/`; six seeds)

- **Registered verdict: STOP (S4).** Every blend arm fails ONLY S4 (open intrusions > INTACT).
  - Primary BLEND lambda 1.0 / g 1.0: conv 10/19 (S1 ok); R 43/90 vs INTACT 33 with no seed losing > 1 (S2 ok); SHAM conv 6 (S3 ok); intrusions 14/42 vs 12.
  - lambda 1.0 / g 0.5: conv 10/19, R 44/90 (+11, 0 rows lost), SHAM conv 2 with R 34; intrusions 13 vs 12.
  - lambda 0.5 / g 1.0: conv 8, R 42, intrusions 13.
  - No arm is promotable.
- **Labelled post-hoc reading (not a verdict):**
  - The recall gain is large and the control is clean (sham ~ intact).
  - Part of the "voice" gain is the blend answering with the bare name ("Marguerite.") instead of a voiced sentence ('You'-ok rows drop 20 -> 5-12). That is correct but voice-avoiding.
  - The extra intrusions come from the DRAFT: on open turns the slept draft already blurts a told fact, and the blend re-amplifies it (s44 "How are you feeling today?" -> "I'm feeling great. I live in Norwich."; s102 "I drive a red Volvo." -> "How about going for a drive in my red Volvo?").
  - So the S4 failure is the parked blurting wall flowing through the draft, not a new error.
- **Next:** a variant must remove the draft's blurt on open turns without host keying, or be paired with a blurting fix. No promotion of this configuration.

## B*-gated blend Step 0 (12-17, about 07:40; `brain/experiments/results/voice_blend_gated/`; six seeds): STEP-0 PASS

- **Primary GATED lambda 1.0 / g 0.5 passes S1-S4:**
  - conv 10/19 (SHAM 2);
  - R 44/90 vs INTACT 33, 0 rows lost; per seed 9/5/8/8/5/9 vs 9/3/2/5/5/9;
  - open intrusions 12 vs 12;
  - never/dup false 34 vs 34.
- g 1.0 also passes (R 42, 2 rows lost).
- **B* gate:** fires on 39/48 direct R, 28/42 reworded R, 1/42 open, 2/36 never/dup.
  - It is read-only: 157 reads, 0 stores, 0 recalls, 0 commits, 0 RNG or state changes.
- This is the brain's own recollection gate deciding where the blend acts, so open turns stay untouched and the blurt amplification is gone.
- **Caveats:**
  - Part of the voice gain is bare-name answers ('You'-ok rows 20 -> 10).
  - This is the fresh-state probe geometry only.
- **NEXT (mandatory before any flip):**
  1. Build the live switch mode (`inner_recollection` blend + bstar gate, default OFF).
  2. Carried weekly read (weekly.py, OFF vs ON).
  3. life_weekly six seeds with lived days.
  4. land-result: prereg for the flip, skeptic, reply-level lesion, answer-rate lens.

## Carried weekly read (mandatory before any flip; 12-17, about 09:25; weekly.py --shared-sleep, s42/s43, OFF vs ON)

- **Marks:** s42 14 -> 14; s43 13 -> 14 (the day-1 "My cat is called Pixel." becomes "Pixel.").
- **Engagement:** the gate fired only on the intact session-2 recall questions (cat, sister, car, work). It never fired on tellings, small talk, the story or the feeling turn, and it is not read in the hippocampus-off arm.
- **Fired answers become bare:** "Pixel.", "Marguerite.", "A red Volvo." instead of "Your cat is called Pixel.". Correct, never in the user's voice, but less natural. The gain is voice-AVOIDING rather than voice-correct.
- **Carry-over:** one later unfired reply changed only because the conversation differed (s43 day 1 "Tell me something interesting" -> "What kind of games do you play?"). The stories and the feeling replies are unchanged.
- **Reading: no regression in a carried conversation.** The mandatory read passes. The terse-answer style is a quality caveat to report with any flip.

## Six-seed life_weekly, B*-gated blend (lam 1.0, g 0.5) vs the 12-17 baseline (2026-12-17)
Files: `brain/eval/transcripts/2026-12-17-lw-blend-s*.json` (ON) vs `2026-12-18-lw-s*.json` (OFF), same HEAD bank, W 3090.
- The switch fires on 11-14 of 30 probe rows per seed. LW-E is identical on every seed (14/11/13/13/13/13), as are update (0, 0, 0, 0, 0, 1), open and never.
- LW-R as scored at run time: 9/3/2/5/5/9 -> 9/5/8/8/5/9 (33 -> 44, mean +1.83, 6/6 seeds >= 0).
- **Every changed reply is a change of FORM, not content.** 30 replies changed. None names a fact the OFF reply missed.
  - User voice became a bare name ("My cat is called Pixel." -> "Pixel."): s44 +6, s100 +3.
  - Correct voice became a bare name ("Your sister's name is Marguerite." -> "Marguerite."): s42, s101, s102, no score change.
- **s43 gets a new error class the scorer missed: identity swaps.** "What is my cat called?" -> "Pixel is my name."; "What is my dog called?" -> "Bramble is your name."; "What is my cousin's name?" -> "Philippa is your name."
  - Amendment A1 to the test (tightening only, every arm, recorded in the spec Part C): an identity swap is not correct.
  - Under A1: s43 3 -> 2. LW-R 33 -> 41, mean +1.33. The +1.5 CONFIRM bar (spec §8) fails. 5/6 seeds >= 0.
  - No OFF reply and no other arm on any seed changed under A1.
- The validity gate still fails 4/6 on both sides. That is pre-existing; the gate amendment is still owed.
- **Verdict: NOT a flip; the method is NARROWED.** The blend removes the user voice by dropping the frame, and where the slept speaker carries an identity-frame habit (s43 OFF already said "You're Bramble, my friend.") the name-first reply runs into that frame.
  - The blend stays opt-in (default OFF).
- Side observation (load-bearing for what comes next): hippocampus-off equals intact on s101/s102 and is within 2 on 42/43/44. Wrong-fetch is 10 of 13 fetches on s43.
  - Recall today comes from the slept adapters, not the hippocampal fetch.
  - The s43 swap and the APE STOP (update-wall doc) both look like similar frames that are not kept apart.
