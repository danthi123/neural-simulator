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
