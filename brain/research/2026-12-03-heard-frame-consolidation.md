# HFC: heard-frame consolidation (EXPLORE prereg, 12-03, written before any HFC data)

Picked by the 12-03 next-arc workflow (sonnet record check, 3 opus proposals, opus judge; `_scratch/next_arc_wf.md`).
Timebox: 2 days (to 12-05). Switch `Brain(sleep_frame_bind=None)`, default OFF, byte-identical when off.

## Record brief
- Wall: the told-fact echo ("I drive a red Volvo." answering ordinary chat) lives in the slept cortical adapters, which
  also hold most told content, in the USER's voice (`2026-12-03-echo-lesion-split.md`: C erases echo 0/0/0 but content
  recall 3/7/6 -> 0/2/1). Per-turn gating of the slept synapses failed (KILL-A). 12-14 milestone PARTLY MET; cued recall
  and self-report negative for lack of a self/other tag in the store (`2026-12-03-milestone-1214-call-prereg.md`).
- Already tried on whose-fact: old-track authorship tag (tag-only), speaker contrast (NO-GO live), lived-episode/key
  formats (KILLED), learned source tag in sleep (NO-ENGAGEMENT), voice split/ceiling (UNDEFINED / CLASS-CLOSED),
  own_decay, reply monitor, own_gain (failed). None changed WHAT sleep writes into the slow trace.
- Closest prior: completion-only (prompt-masked) loss (SFT plumbing); unlikelihood training (Welleck 2019); reference-
  bounded negatives (DPO/KTO-style frozen reference); Johnson 1993 source monitoring on CLS (McClelland 1995); in-house
  UCD's hinge after a sibling's cue (`brain/sleep.py`). New: the negative is the SAME heard trace re-read in the brain's
  own speaking frame, floored at the frozen prior, so "whose fact" is a frame-conditional property of the slow trace
  itself; and learning is restricted to positions after the frozen cortex's own surprisal peak. Masking alone is
  plumbing; if MASK alone carries the effect it is reported as such.
- Prerequisites: self/other tag MISSING (HFC is a candidate); near-duplicate separation MISSING; forgetting not built;
  lifelong learning NOT-READY. Expected failures: paraphrased cues; the part of the echo carried by context (W kept
  3/5/3) or by the hippocampus (s12 H 2/6) is out of reach.
- Host decisions (declared in SCAFFOLDS.md): the onset rule (UCD's `_news_onsets`), the frame swap ("User: " ->
  the brain's own `self._asst` channel token, no English added), hinge weight u = 1.0 (= the replay CE weight, untuned).

## Mechanism (switch values None | "mask" | "bind" | "bind_user")
- Eligible episodes: source "other", not permanent, text starting "User: "; onset = the frozen cortex's surprisal peak
  (`_news_onsets`); tail = onset to the end of the user line (never the brain's own reply). Others: plain replay CE.
- "mask": replay CE only on positions >= onset for eligible episodes.
- "bind": mask, plus u * mean relu(logp_adapted - logp_frozen) on the same tail, read after the brain's speaking frame
  (`self._asst`) followed by the user line's pre-onset text (frozen pass: adapters off, no grad).
- "bind_user": the same hinge read in the unchanged "User: " frame (lesion for the frame swap).
- Night record: share of steps with hinge > 0, median hinge, hinge/replay gradient cosine at trace steps, onset-token
  histogram, onsets on frame tokens (" My", " I", " my").

## Step 1 (W 3090, s10-12 dev seeds, regenerated B homes; `brain/experiments/frame_bind_probe.py`)
Per seed: from `snap_trunk` (day-4 start), replay day 4 as lived (FULL), re-sleep night 4 in each arm, run the n4 battery
(`life.probe`, content-scored as in the echo note). Arms: RS-B (switch None: instrument), MASK, HFC ("bind"),
HINGE-USER ("bind_user"). C rows from the banked `ccost_*`.

## Pre-stated reads (B baselines: open intrusions 3/4/3, content 3/7/6, direct_right 1/3/2)
- INSTRUMENT: RS-B n4 rows equal the banked n4 intact rows on >= 18/20 per seed, else UNDEFINED, stop.
- ENGAGEMENT: HFC hinge > 0 on >= 20% of steps after step 64 on every seed, else NO-ENGAGEMENT, stop. Onsets on frame
  tokens <= 1/3 of eligible episodes, else UNDEFINED (onset rule broken).
- LEAD (>= 2/3 seeds, all of): HFC open intrusions <= 1; HFC content >= RS-B - 1; never_false not above RS-B; collapse
  <= RS-B + 0.05; language guard not worse than RS-B.
- LEAD-FRAME (within a LEAD): HINGE-USER loses content (<= RS-B - 3) or keeps intrusions >= 2 on >= 2/3 seeds; if
  HINGE-USER matches HFC, report "frame swap not needed" and rename (self-trace depression).
- Reported, no bar: listener-voice right content (you/your forms); +2 over RS-B on 2/3 seeds = the self/other signal.
- KILL (any): HFC content falls >= 3 vs RS-B on 2/3 seeds; HFC intrusions not <= RS-B - 2 on 2/3 seeds; median
  hinge/replay gradient cosine < -0.9.
- MASK at Step 1: reported only (three nights of full CE precede it); never decides.
- Anything else: report only, stop.
- A LEAD leads to Step 2: a 4-day life from birth (s10-12, RS-B / MASK / HFC, lived echo with the Step-0 matcher + n4
  battery), then six seeds at 0.1B and a weekly with HFC on; no claim before six seeds and a fresh-context skeptic.
