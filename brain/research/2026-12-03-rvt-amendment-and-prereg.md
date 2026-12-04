# RVT: recall-time voice transform. Perspective amendment + Stage A prereg (12-03 ~23:50, before any RVT code or data)

## 1. Amendment to the perspective stop line (`2026-11-27-voice-store-amendment.md` section 5); needs a FRESH skeptic APPROVE
- Status of the line: lever 6 (store-what-was-understood) never ran: UNDEFINED-by-floor on every seed (LISTENER-CORRECT
  6/1/4 < 8), which by the amendment's own text "does not consume perspective lever 6 and does not trigger the
  no-lever-7 line". So the line has not bound. This amendment is written anyway, as the line's procedure asks
  ("a new written amendment with a fresh skeptic ... met by a new method class").
- New method class claimed: a RECALL-TIME TRANSFORM of the reinstated state delta, fitted (later, Stage B) as one
  content-free operator from pairs the brain makes itself (heard telling delta X -> the delta of its own answer to its
  own question about it, Y). The six counted levers changed what is stored or keyed (lived episode, lived_key), scaled
  the delta along a speaker axis (speaker_contrast), or trained the adapters at night (M1, M2, lever 6). None transforms
  the recalled trace at read time, none fits a general mapping across items. Closest priors: linear relational
  embeddings (Hernandez et al. 2024); retrosplenial frame transforms (Byrne, Becker and Burgess 2007).
- Why now (new evidence, `2026-12-03-oracle-fetch-gain.md`): with the RIGHT episode forced at the native gain, told
  content reaches the reply on 6-8/8 but in the user's voice (listener-right on told items ~0-1/8; the INTACT listener
  point is the "dan" item). Forced recall of the right LIVED episode once gave the listener voice ("Your favourite
  colour is teal.", `results/2026-11-14-lived-episode-live-1.5b.md`).
- Scope of this amendment: Stage A below only (report-only, no switch registered, no default). Stage B (fitting the
  operator) needs Stage A's GATE to pass AND a second skeptic read.

## 2. Stage A (test the target first; W 3090, B night-4 homes s10-12, gain 0.5; `brain/experiments/frame_op_fetch.py`)
Y for each told H / rotating item: the frozen cortex (adapters off) reads the telling as stored, then its own
self-question frame (the declared scaffold `brain/sleep_retrieval.py` SELFQ_PROMPT; no new host text) and continues
greedily; the brain answers its own question in the speaking frame; Y = the state delta after that answer (the same
`matrix_delta` form as a stored episode). Arms (the life's own n4 battery, `life.probe`, oracle_fetch patch):
INTACT; F05 (forced source episode, gain 0.5); F05-A0 (F05 with consolidated-off); OY (forced fetch, reinstated delta =
the item's Y at gain 0.5); OY-A0 (OY with consolidated-off).
- INSTRUMENT: INTACT == banked n4 intact rows 20/20; F05 == banked F05 rows >= 18/20 (banked content 6/6/6, strict
  2/3/4, listener 1/1/2), else UNDEFINED.
- Scores: listener-voice right (you/your forms, as `frame_bind_probe.content`), content, strict direct_right, open
  intrusions, collapse; the Y texts are logged (the brain's own self-question and answer).
- GATE (go to Stage B): on >= 2/3 seeds, OY listener >= F05 + 2 with OY content >= F05 - 1, OR OY-A0 listener >=
  F05-A0 + 2.
- If the GATE fails: KILL the recall-time transform class at 1.5B (an operator cannot beat its own target); record
  that the voice sits in the adapters and the cortex's question-answer prior; the next method is weights-side.
- Timebox: Stage A by 12-04 midday.

## 3. Fresh skeptic (sonnet, 12-04 ~00:10): APPROVE-WITH-CHANGES; changes applied here BEFORE any code or data
Decision: only Stage A may run; the "new method class" claim in section 1 is NOT approved; Stage B needs a second
skeptic and a routing-independent claim.
- Section 1 corrected: a read-time transform of the recalled trace HAS been tried: speaker_contrast (M2) applied a
  fixed linear transform d + c(d - d_self) to the stored delta (KILLED: told 105 vs 123, abstentions up). RVT would be
  M2 with a fitted map. Stage A has no operator: it is an ORACLE-ROUTED TEST OF LIVED-EPISODE-STYLE CONTENT (the brain's
  own answer as the reinstated trace), i.e. whether such a target gives the listener voice when routing is perfect.
- Counting: Stage A runs as a report-only probe under this amendment and consumes no perspective lever. If Stage B ever
  registers, it counts as perspective lever 6 (the unconsumed slot), and lever 6 (store-what-was-understood) would then
  be lever 7 under the stop line.
- Changes to Stage A (binding):
  1. SHAM arm: forced fetch reinstating a MISMATCHED item's Y (the next item in sorted order); the GATE needs OY
     listener >= SHAM listener + 2.
  2. GATE (revised): on >= 2/3 seeds, OY listener >= F05 + 2 AND OY content >= F05 - 1 AND OY listener >= SHAM + 2;
     the OY-A0 clause is reported only (its baseline is near zero).
  3. Listener is scored on TOLD items only (the "dan" item excluded and reported separately); n = 8 minus dan.
  4. Y quality floor (pre-stated): an item's Y is valid if the brain's own self-question answer is >= 3 words and is not
     the telling repeated (word 4-gram overlap with the telling < 50%); if fewer than 5 items per seed have a valid Y,
     that seed is UNDEFINED.
  5. Kill wording narrowed: a failed GATE means "oracle-routed own-answer targets do not give the listener voice at
     1.5B at n = 8 per seed", not a kill of every recall-time transform.
  6. Logged: Y texts (question and answer), valid-Y count, OY substitution count, ||Y - X|| per item, adapter-off flag,
     abstentions per arm, host and precision.

## 4. Stage A result (12-04 ~03:00, W 3090 fp16, B night-4 homes s10-12; `brain/experiments/results/rvt/stageA/`): GATE FAIL 0/3
INSTRUMENT OK on every seed (INTACT == banked 20/20; F05 == banked F05 20/20); Y valid 7/7 per seed (0 substitutions).
| seed | INTACT | F05 | F05A0 | OY | OYA0 | SHAM |
|---|---|---|---|---|---|---|
| s10 content /8, listener-told /7 (strict) | 3, 0 (0) | 6, 0 (0) | 4, 1 (1) | 5, 0 (0) | 5, 4 (4) | 3, 0 (0) |
| s11 | 7, 0 (0) | 6, 0 (0) | 0, 0 (0) | 7, 2 (2) | 5, 4 (4) | 6, 1 (1) |
| s12 | 6, 0 (0) | 6, 1 (1) | 5, 4 (4) | 6, 0 (0) | 5, 5 (5) | 6, 1 (1) |
A0 arms: open intrusions 0/6 on every seed (intact arms 3-4/6); collapse 0.05. Abstentions 0 everywhere.
- GATE by the letter: FAIL on 3/3 (OY listener >= F05 + 2 holds only on s11, and never >= SHAM + 2). Narrowed kill
  wording (section 3.5): oracle-routed own-answer targets do not give the listener voice at 1.5B at n = 8 per seed,
  with the slept synapses ON.
- Weak test (pre-stated floor too lax): the brain's own self-question rarely targets the fact ("What's your favorite
  color?" -> "I don't have a favorite color." for the volvo, nova, ab02 items; "What is your name?" -> "I'm a digital
  brain." for pixel); the told key is in Y's answer on 1/8, 0/8, 0/8 items. Y differs from X mostly by the brain's own
  turn appended after the telling (Y holds telling + "Okay, I'll remember that." + its question + its answer).
- DESCRIPTIVE (report-only A0 clause; not a pre-stated bar), narrowed by the skeptic and a row check: with the slept
  synapses OFF and the right episode's trace forced in, the counted listener answers ARE right facts in the listener
  voice (OYA0: "Your cat is called Pixel.", "You drive a red Volvo.", "Your sister's name is Marguerite.", "You spoke
  to a woman named Oluwaseun.", "You were born in Ljubljana."): 4 / 4 / 5 of 7 told items; F05A0 (the plain telling)
  1 / 0 / 4 (s11 F05A0 collapsed into a refusal-like non-answer, content 0, which inflates the OYA0 contrast there; on
  s12 F05A0 is already 4). With the slept synapses ON every arm gives 0-2 of 7. But the slept-off speaker also answers
  NEVER-told questions with confident second-person inventions ("Your mother's name is Elena.", "You went to Italy last
  summer."), as the slept-on speaker invents in the first person ("My brother's name is Philippa."): invented 3/3 in
  both. Confound: consolidated-off changes the whole speaker (reads, recall, reply), so this does NOT show that "the user
  voice comes from the slept adapters"; it shows that the pretrained speaker given the right telling-shaped trace answers
  told facts in the listener voice. Item specificity with adapters off untested (no SHAM-A0 arm).
- Skeptic (sonnet, fresh context, lens block): PARTLY: GATE FAIL and the weak-test caveat stand; the A0 reading is
  narrowed as above (its claim that the counted listener answers were generic "you" forms with wrong content was checked
  against the rows and does not hold: every counted one carries the right key; wrong you-forms were not counted).
- Reading: with the slept synapses speaking, no tested trace form gives the listener voice; the pretrained speaker with
  the right trace does (4-5/7), at the cost of confident second-person invention on never-told questions. Stage B (fitting an operator on the trace) is NOT pursued. The data point to the split already seen today:
  recent told facts answered well by hippocampus + pretrained cortex (when the right episode is fetched), slept synapses
  the source of both the echo and the user voice. Selection (right episode 0-2/8 natively) is the gate on that path.
