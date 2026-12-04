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
