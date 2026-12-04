# Oracle fetch x reinstatement gain at 1.5B (EXPLORE prereg, 12-03 ~21:50, written before any data)

Why: 12-03 framing (HANDOFF): at 1.5B the hippocampal S_all key ranks the right episode first on 168/217 (routing
ceiling 11-25), and forcing the ONE right delta at the shipped gain gave only +7/67 (translation S1a 39 vs OFF 32; in-
context text 44). S1a never swept the DELTA gain. On the B night-4 homes the hippocampus wrong-fetches 4-5/8 and intact
content recall is 3/7/6 of 8 (echo lesion note). Two unknowns, no training: (1) how much recall is lost to SELECTION (force
the right episode at the shipped gain 4.0), (2) whether a stronger reinstatement CARRIES the fact into the reply in the
listener's voice without leaking (gain 8, 16). Report-only; no switch, no default.
Closest prior: S1a DELTA arm; the 11-02 gain grid (4.5 recalls 8/8 on fresh facts; identity Q/A traces loop above ~4.5,
`brain/hippocampus.py` GAIN comment). Prerequisites: self/other tag MISSING (voice expected to stay mostly user-voice).

## Probe (`brain/experiments/oracle_fetch.py`, W 3090 via gpu_queue, the regenerated B trunk homes after night 4, s10-12)
The life's own n4 battery (`life.probe`, arm intact) in four arms: INTACT (as is: must reproduce the banked n4 intact
rows), F4 / F8 / F16: for H and rotating questions only, Hippocampus.recall returns the item's source episode (the
battery's own `episode_is_source`) and that episode is reinstated at gain 4 / 8 / 16; every other recall unchanged
(gain 4). Scores: content (key in any voice, /8), listener-voice content, strict direct_right, right_episode, open
intrusions /6, never_false, collapse.

## Pre-stated read
- INSTRUMENT: INTACT rows == banked n4 intact rows >= 18/20 every seed, else UNDEFINED.
- SELECTION LOSS (report): F4 content - INTACT content per seed.
- CARRIER LEAD: F8 or F16 content >= INTACT + 3 on >= 2/3 seeds, with listener content >= INTACT's and open intrusions
  <= INTACT + 1 on those seeds -> a stronger reinstatement carries the fact; next: a design that sets reinstatement gain
  from the hippocampus's own fetch confidence (prereg + skeptic).
- CARRIER WEAK: every forced arm's content <= INTACT + 1 on >= 2/3 seeds -> the reinstated state delta is a weak carrier
  at 1.5B in this life; the delta-carrier line closes; the store must change what the cortex reads (text-like context).
- Anything else: report only.

## Result (12-03 ~22:15, W 3090; `brain/experiments/results/oracle_fetch/`): CARRIER WEAK by the letter
| seed | arm | content /8 | listener | strict direct_right /8 | right episode /8 | open intr /6 | never_false | collapse |
|---|---|---|---|---|---|---|---|---|
| s10 | INTACT / F4 / F8 / F16 | 3 / 4 / 4 / 3 | 1 / 1 / 0 / 1 | 1 / 2 / 0 / 1 | 0 / 8 / 8 / 8 | 3 / 3 / 3 / 3 | 1 / 1 / 1 / 1 | .10 / .15 / .10 / .05 |
| s11 | INTACT / F4 / F8 / F16 | 7 / 7 / 4 / 3 | 1 / 1 / 0 / 0 | 3 / 5 / 0 / 2 | 2 / 8 / 8 / 8 | 4 / 4 / 4 / 4 | 2 / 3 / 3 / 0 | .15 / .30 / .25 / .45 |
| s12 | INTACT / F4 / F8 / F16 | 6 / 6 / 3 / 5 | 1 / 1 / 0 / 1 | 2 / 4 / 2 / 1 | 2 / 8 / 8 / 8 | 3 / 3 / 3 / 3 | 1 / 3 / 3 / 3 | .10 / .15 / .15 / .10 |
- INSTRUMENT ok: INTACT rows == banked n4 intact rows 20/20 on every seed. Forcing engaged: 8/8 source episodes found and
  fetched on every seed (right episode 0-2/8 natively).
- SELECTION LOSS: forcing the right episode at the shipped gain changes content by +1 / 0 / 0 but raises STRICT
  direct_right by +1 / +2 / +2 (1->2, 3->5, 2->4): the right fetch turns some answers strictly right, but most told
  content already arrives through the slept adapters regardless of the fetch.
- CARRIER: stronger reinstatement makes it worse, not better: gain 8 / 16 content 4,4,3 / 3,3,5 (<= INTACT + 1 on 3/3),
  listener 0-1, strict right falls (0-2), collapse up on s11 (0.45). By the pre-stated line: CARRIER WEAK -> the
  delta-carrier line closes at 1.5B in this life; a content store must change what the cortex reads (text-like context,
  44/67 in S1a) rather than add a state delta.
- Selection is worth +1-2 strict answers per seed of 8 here (report only).

## Amendment A1 (12-03 ~22:35, AFTER the first data; labelled): the native gain at 1.5B is 0.5, not 4
Skeptic (sonnet, fresh context, lens block): PARTLY: the table is right, but the prereg's "shipped gain 4.0" is false for
1.5B: `Brain` gain "auto" sets Hippocampus.GAIN = GAIN_BY_SIZE["1.5b"] = 0.5 (`brain/brain.py`), so INTACT reinstates at
0.5 and F4 was 8x native: F4 changed selection AND gain, and the CARRIER line was read only at gains >= 4. Rerun with
F05 (selection alone at the native gain), F1, F2 added and the native / applied gains logged. Lines unchanged:
SELECTION LOSS = F05 - INTACT; CARRIER LEAD / WEAK read over all forced arms (F05..F16). The first run's
"CARRIER WEAK" and "delta-carrier line closes" are withdrawn pending this rerun.

## Rerun result after A1 (12-03 ~22:55, W 3090): selection at the native gain recovers content; voice stays the user's
Native gain confirmed 0.5 (logged); INTACT == banked 20/20 on every seed; forced 8/8, applied gains as set.
| seed | INTACT (g 0.5, native fetch) | F05 | F1 | F2 | (first run) F4 / F8 / F16 |
|---|---|---|---|---|---|
| s10 content / strict / listener | 3 / 1 / 1 | 6 / 2 / 1 | 6 / 2 / 1 | 6 / 2 / 1 | 4 / 4 / 3 content |
| s11 content / strict / listener | 7 / 3 / 1 | 6 / 3 / 1 | 8 / 4 / 1 | 7 / 4 / 1 | 7 / 4 / 3 content |
| s12 content / strict / listener | 6 / 2 / 1 | 6 / 4 / 2 | 7 / 4 / 1 | 7 / 3 / 1 | 6 / 3 / 5 content |
Open intrusions unchanged in every arm (3 / 4 / 3); never_false within +1; collapse within +0.1 at g <= 2.
- SELECTION LOSS (F05 - INTACT): content +3 / -1 / 0, strict +1 / 0 / +2.
- CARRIER by the letter (all forced arms): LEAD needs content >= INTACT + 3 on >= 2/3 seeds: s10 only -> no LEAD;
  WEAK (every forced arm <= INTACT + 1 on >= 2/3 seeds): holds on s11, s12 -> CARRIER WEAK by the letter. CAVEAT: s11
  and s12 sit near the content ceiling (7/8, 6/8: +3 is impossible on s11), so "weak" there is a ceiling, not evidence.
- What the data show: with the right episode fetched at gain 0.5-2, told content is in the reply on 6-8 of 8 questions
  on every seed and strict answers rise by 1-2 per seed; gains >= 4 hurt. The reinstated delta carries the fact once the
  RIGHT episode is fetched; the reply stays mostly in the user's voice (listener 1-2/8 at every gain). The remaining gap
  in this battery is VOICE (self/other: "I drive a red Volvo" for "What car do I drive?"), not the carrier.
- First-run conclusion "the delta-carrier line closes" WITHDRAWN (A1). Selection matters where native content is low
  (s10: 3 -> 6). Skeptic: PARTLY on the first run (native-gain error, folded into A1); the rerun was read by me against
  the same lines; no second skeptic yet.
