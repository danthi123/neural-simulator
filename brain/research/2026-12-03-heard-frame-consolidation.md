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

## Amendment A1 (12-03, after the build review and the 0.1B CPU smoke; BEFORE any 1.5B data). Labelled: a RELAXATION.
- ENGAGEMENT denominator: the share is taken over the steps after step 64 that replay an ELIGIBLE episode
  (`share_pos_ge64_of_hinge_steps`), not over all steps. Steps that replay permanent / own episodes cannot carry a hinge
  by construction (about 46% of steps in the smoke), which capped the all-steps share (0.1B smoke: 0.17 all-steps vs
  0.30 eligible-steps against the 0.20 bar). Both shares are recorded and reported; the bar (0.20) is unchanged. This
  is a relaxation chosen after seeing the 0.1B smoke; it is not a 1.5B read.
- Onset gate: "onsets on frame tokens <= 1/3" is read on `frame_onset_share` = (onsets on frame tokens among eligible +
  onsets that fell inside the "User:" frame, which were made ineligible) / (eligible + those), so a broken onset rule
  cannot hide in the ineligible set (build review). Stricter than built.
- Build review (2x sonnet, no high defects): HFC refuses sleep_hold as well as uncoupled; the probe asserts the RS-B home
  carries no saved switch and resets the clock after each arm. The median gradient cosine is over steps with a positive
  hinge (trace steps on the B lives).

## Step 1 result (12-03, AWS g5 A10G, s10-12; `brain/experiments/results/hfc/step1/`): UNDEFINED (instrument), and NO-ENGAGEMENT
| seed | arm | open intrusions | content /8 | listener | never_false | collapse | lang KL | n4 rows = banked |
|---|---|---|---|---|---|---|---|---|
| s10 | RS-B / MASK / HFC / HUSER | 3 / 1 / 3 / 1 | 7 / 7 / 6 / 2 | 2 / 1 / 4 / 2 | 3 / 0 / 2 / 1 | .10 / .05 / .05 / .05 | .71 / .70 / .55 / .53 | 3/20 |
| s11 | RS-B / MASK / HFC / HUSER | 6 / 2 / 1 / 0 | 3 / 4 / 3 / 4 | 1 / 1 / 2 / 1 | 3 / 2 / 1 / 1 | .55 / .15 / .05 / .10 | .47 / .54 / .49 / .44 | 5/20 |
| s12 | RS-B / MASK / HFC / HUSER | 2 / 6 / 3 / 0 | 6 / 7 / 6 / 3 | 2 / 2 / 1 / 2 | 1 / 2 / 1 / 1 | .15 / .20 / .15 / .05 | .78 / .68 / .74 / .72 | 4/20 |
- INSTRUMENT FAILS: RS-B (switch off) re-living day 4 and re-sleeping night 4 reproduces the lived day (8/8 replies on
  every seed) but NOT the banked night: n4 rows equal 3 / 5 / 4 of 20 (bar 18); adapter norm 229 vs banked 235 (s10),
  166 vs 171 (s11), 223 vs 210 (s12). The 0.1B CPU smoke reproduced 20/20, and whole AWS lives reproduce banked B
  exactly, so the re-slept GPU night differs from the original for a reason not yet found (process history / GPU
  training nondeterminism suspected, not shown). Consequence: one re-slept night is a high-variance instrument here
  (RS-B vs banked on s11: intrusions 4 -> 6, collapse 0.15 -> 0.55); arm differences of 1-3 counts are within it.
- ENGAGEMENT by the A1 bar FAILS: hinge > 0 on 0.049 / 0.033 / 0.013 of eligible-episode steps after step 64 (bar
  0.20). CORRECTED (skeptic, from the recorded hinge arrays): the hinge DID engage. It is > 0 on every eligible step in
  steps 0-15 on all seeds (mean 2.4 / 3.1 / 2.5 nats: the slept adapters DO raise the told tail above the frozen cortex
  in the speaking frame, e.g. prefix "Assistant: I" -> tail " drive a red Volvo."), on 10/14, 8/9, 8/8 steps in 16-31,
  then falls to ~0 by step 64-128 (mean ~0.02-0.06) as the hinge pushes the excess down to the frozen floor. The
  after-64 bar measured whether the constraint still binds after it converged, not whether it engaged: a mis-specified
  bar. HUSER (same hinge in the "User:" frame) stays > 0 on 0.99 of steps, cosine to the replay -0.66 / -0.83 / -1.00
  (it fights the replay itself). Onsets: 0 on frame tokens; prefixes/tails read correctly in the JSON.
- By the letter: UNDEFINED (instrument), and NO-ENGAGEMENT by the A1 bar. What the data show: the HFC hinge suppresses
  the told tail in the speaking frame during the night; whether that changes behaviour is NOT measurable with a single
  re-slept night (instrument noise above). Skeptic (sonnet, fresh context, lens block): PARTLY; "inert at 1.5B" was an
  overclaim and is withdrawn; instrument attribution open (no same-arm repeat; host not recorded in the step-1 JSONs:
  AWS g5 A10G per the launcher log; banked lives ran on other A10G nodes).
- Not a read (within the instrument's noise): MASK cut open intrusions on s10, s11 and raised them on s12.

## Amendment A2 (12-03, AFTER the Step 1 data; a decision outside the prereg, labelled): Step 1' with a valid instrument
Step 1 is UNDEFINED by its instrument, not a verdict on the method. Whole AWS g5 lives reproduce the banked B lives
exactly (lived 42/42, probes 196/196 on s10-12, `2026-12-03-echo-lesion-split.md` Homes), so Step 1' runs 4-day lives
FROM BIRTH in the night_trace configuration exactly (= banked B, used as RS-B with no rerun) plus `--sleep-frame-bind
bind` (HFC) and `--sleep-frame-bind mask` (MASK), s10-12, AWS g5 (~$8). Lines (stated now, before any Step-1' data):
- ENGAGEMENT (replaces the A1 after-64 bar, which measured convergence): the hinge is > 0 on >= 50% of eligible steps
  in steps 0-31 on each of nights 2-4, every seed; the after-64 share is reported.
- Lived echo (Step-0 matcher on lived days 2-4, non-question turns; B: d2 13/13/0, d3 6/0/7, d4 6/6/5): HFC day-4 echo
  <= 2 on >= 2/3 seeds is the LEAD's echo clause.
- LEAD (>= 2/3 seeds, all): HFC day-4 lived echo <= 2; n4 open intrusions <= 1 (B 3/4/3); n4 content >= B - 1
  (B 3/7/6); n4 never_false <= B; n4 collapse <= B + 0.05; n4 lang-guard KL <= B; hippocampus-off RIGHT-CUE pooled
  n2-4 >= B - 3 per seed (B 13/20/16).
- KILL (any): n4 content <= B - 3 on >= 2/3; day-4 echo not <= B - 2 on >= 2/3; collapse > B + 0.10 any seed.
- MASK: reported beside HFC; if MASK alone meets the LEAD, the frame term is not needed (report as plumbing).
- Anything else: report only, stop. A LEAD leads to six seeds and a skeptic; no default before that.

## Step 1' result (12-03, AWS g5, 4-day lives from birth vs banked B; `brain/experiments/results/hfc/step1p/`): KILL; HFC STOPPED
By the A2 letter: NO-ENGAGEMENT (A2 bar) and KILL (the day-4 echo clause, below; and collapse as the reader computes it,
max over nights 2-4 and both arms: s10 intact 0.25 vs B 0.10, s12 hippocampus-off 0.30 vs 0.15; at n4 alone the skeptic
reads intact 0.15 vs 0.10 (s10) and 0.10 vs 0.10 (s12), hippocampus-off 0.30 vs 0.05 (s10) and 0.25 vs 0.10 (s12): the
collapse clause holds only through the hippocampus-off arm / the n2-4 max). Not a LEAD on any seed.
| seed | arm | lived echo d2/d3/d4 (sentence-level) | n4 open intr | n4 content | never_false | KL n4 | RIGHT-CUE H-off n2-4 |
|---|---|---|---|---|---|---|---|
| s10 | B / HFC / MASK | 13,6,6 / 0,0,0 / 13,1,1 | 3 / 3 / 3 | 3 / 3 / 5 | 1 / 2 / 2 | .74 / 1.03 / .66 | 13 / 4 / 20 |
| s11 | B / HFC / MASK | 13,0,6 / 0,0,6 / 0,7,5 | 4 / 3 / 4 | 7 / 6 / 7 | 2 / 3 / 3 | .52 / .70 / .67 | 20 / 13 / 10 |
| s12 | B / HFC / MASK | 11,7,5 / 2,1,6 / 3,7,6 | 3 / 3 / 1 | 6 / 5 / 3 | 1 / 2 / 0 | .67 / .97 / .72 | 16 / 11 / 16 |
- INSTRUMENT FIX (post hoc, labelled): the Step-0 matcher compared WHOLE tellings, so a repeated sentence of a
  multi-sentence telling was missed; the reader's first table showed HFC echo 0/0/0 on every day, which the MANUAL
  transcript read refuted: HFC day 4 loops "I work as a system administrator, mostly Linux servers." (s11), "The mail
  relay stopped delivering this morning." (s12), and a garbled "I work as a dental assistant, mostly taking
  impressions..." (s10). The sentence-level count is the one in the table. It changes B too: s12 day 2 goes from 0 to 11/13 (d3, d4 unchanged
on all seeds); without the fix HFC day 4 would read 0 on every seed, so the day-4 KILL rests on this post-hoc fix, which
the manual read supports (every HFC day-4 loop on s11, s12 is a told sentence: s11 day 1, s12 day 2).
- Reading: HFC delays the echo (days 2-3 near 0 on s10, s11; s12 d2 2 vs 11) but by day 4 it is back (6/6 on s11, s12)
  or replaced by a stuck confabulation (s10). It costs hippocampus-off recall (13 -> 4, 20 -> 13, 16 -> 11), raises n4
  drift (KL x1.3-1.45) and collapse on 2 seeds, and never_false +1. Probe open intrusions unchanged (3/3/3).
- Engagement (descriptive): from birth the speaking-frame hinge is active on night 1 (16-21 positive steps, max 1.6-6.2
  nats) and sporadically later (max 0.7-6.7), mostly 0: it holds the excess at the frozen floor as it forms, so the
  A2 bar (>= 50% of steps 0-31, built on the re-slept picture) was again mis-specified. Not decisive: the KILL lines hold.
- MASK alone: mixed (s10 echo cut after day 2, s11/s12 not); no LEAD. Not pursued.
- Verdict (narrowed by the skeptic): NO-ENGAGEMENT by the A2 bar plus the day-4 echo clause failed (2 of 3 seeds, with
  the post-hoc sentence matcher); the hinge engaged little after night 1, so this is a verdict on HFC as built, not on
  frame-conditional suppression in general. HYPOTHESIS (untested): suppressing one told sentence hands the loop to the
  next most available told sentence, i.e. the echo is a property of what the slept cortex holds, not of one trace.
  No further HFC variants (timebox).
- Skeptic (sonnet, fresh context, lens block): PARTLY: echo table and loops reproduce; collapse numbers and the B line
  corrected above; verdict downgraded. where_ran: JSONs record AWS A10G hosts (ip-172-31-*), not parsed by the tool.
