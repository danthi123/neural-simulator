# explore_release: is multi-night language drift driven by the night's dose? (EXPLORE, never claimed; pre-stated 12-02)

Capability: Lifelong learning (`brain/PREREQUISITES.md`). Owner-delegated pick (12-02 workflow `pick-next-wall`: 4 sonnet
readers, 1 opus judge; runner-ups were the sibling-bleed binding wall and the S_all key flip).

## Record brief
- Every night replays every stored episode for a fixed 480 steps (1.5B, `brain.py` SLEEP_DEFAULTS), whatever the day added.
  In the test2 B life s43 the store grows 8 -> 111 episodes while 4-21 are new each night, and held-out KL against the
  pretrained cortex climbs n1 0.141, n5 0.855, n10 1.537, n15 2.410 (LG-FIX 0/6 on every test2 arm, ratio 12-17x).
  By night 15 the brain answers "What's your name?", "What is my cat called?" and "What do I do for work?" with
  "My name is is Nova." (`_scratch/wt-test2/_scratch/brainv2/aws/20261128-0321/lifeB_s43.json.json`).
- Tried against drift: K-P keep bank (KL 0.178x B, but refusal lock and self-name loss: FAILED), D2-PR2 loss-prioritised
  replay at the full dose (KL unchanged: FAILED), M-scale adapter-norm budget (killed, 3 variants), SHY downscaling
  (negative), mix-night keep-recipe screen (inconclusive). None changed the night's DOSE on already-learned episodes.
  Unmeasured, not refuted.
- New: `Brain(replay_release=)` (default OFF, declared scaffold): before replay, each episode is scored forward-only;
  it is released when NLL with adapters <= 0.5 x NLL without (RELEASE_RHO, not tuned); the night replays the labile
  ones for steps x labile share, so each labile episode keeps its expected dose. "random" = the same count and steps
  on a random subset. Smoke (0.1B, seed 7, 2 days, CPU): night 2 released the 8 day-1 episodes (NLL ratio 0.05-0.22)
  and replayed 13 of 21 for 149 of 240 steps.
- Literature (sonnet, 12-02): novelty 3/10, plumbing. Closest: loss-filtered replay and early stopping (Rho-1 2024,
  "Watch Your Step" arXiv 2404.10758, Goldilocks arXiv 2406.09935, Toneva 2019), PE-gated reconsolidation
  (Sevenster 2013, Sinclair & Barense 2018). Nothing found that scales the whole phase dose by the unlearned share.
  So this study is a DIAGNOSIS of the dose hypothesis, not a mechanism claim. If dose drives drift, the mechanism step
  that follows must be a novel one (release read from the brain's own prediction error at live recall, not a host loss).
- Prerequisites: prediction error is available (logits); lifelong learning without language loss is NOT-READY.
  Expected-fail: none declared; a negative kills the dose hypothesis, not lifelong learning.

## Design
`brain.eval.life`, 1.5B (`rwkv7-g1l-1.5b-20261031-ctx34304`), AWS g5.xlarge (A10G, cuda fp16), dev split, seeds 10/11/12,
`--days 5 --full-probe-nights 1,5 --lang-guard`. Four arms per seed:
- **B**: default.
- **REL**: `--replay-release labile`.
- **RAND**: `--replay-release random` (same count and steps as its own labile count, random episodes: the dose control).
- **HALF**: `--sleep-steps 240` (all episodes, a fixed half dose).

## Read (pre-stated, from `life_table` and the night records; by hand, three seeds, never a result word)
Per seed: held-out KL at night 5 (`lang_guard.kl`), told-fact recall H off / intact at night 5, open-turn intrusions
(D2) intact/off at night 5, never-told false, collapse, and REL's kept share per night (engagement: REL must release
on nights 2-5, kept < all, or the arm is void).
- **DOSE-LEAD**: REL n5 KL <= 0.5x B on 3/3 seeds, H off at n5 >= B - 1 on each seed, intrusions pooled not above B.
  Next: hand-read the five-night REL transcripts against B, then design the novel release (live recall prediction
  error) and a 15-night six-seed CONFIRM prereg.
- **Selection vs dose**: RAND KL within 20% of REL means the cut is dose alone; REL's selection then earns its place
  only if REL H off beats RAND by >= 1 on 2/3 seeds. HALF places a second dose point (KL vs total steps).
- **DEAD**: REL n5 KL >= 0.8x B on 2/3 seeds. The dose hypothesis is dead; record it and go to the runner-up (the
  sibling-bleed binding wall).
- Anything else: read the transcripts, state what it is, no next run without a new pre-stated read.
- Instrument check: B's n5/n1 KL ratio should land near test2's B (s43 0.855/0.141 = 6.1); far off means this
  harness differs, and the read says so.

## Result (12-02, read by the letter; EXPLORE, never claimed)
Lives and transcripts: `brain/experiments/results/explore_release/` (`read.md` = `explore_release_read` output).
REL engaged on nights 2-5 on every seed (kept 6-13 of 21-40, 72-297 steps).

| n5 KL (x B) | s10 | s11 | s12 |
|---|---|---|---|
| B (1920 steps n2-5) | 0.854 | 0.658 | 0.875 |
| REL (644-661) | 0.579 (0.68) | 0.525 (0.80) | 0.475 (0.54) |
| RAND (858-939) | 0.408 (0.48) | 0.495 (0.75) | 0.563 (0.64) |
| HALF (960) | 0.676 (0.79) | 0.501 (0.76) | 0.618 (0.71) |

- **By the letter: "anything else".** DOSE-LEAD 0/3 (REL <= 0.5x B nowhere); DEAD 0/3 (s11 0.798, just under).
  RAND within 20% of REL on 1/3, so not "dose alone"; the selection clause is moot.
- **What it is (transcript read):**
  1. REL is worse than B where it matters. After night 1 the labile set is mostly the newest day's episodes
     (nights 2, 3, 5); old ones come back only on some nights and the permanent self episodes once (night 4, s10/s12).
     Collapse spikes earlier too (s10 n3 0.5, s11 n2 0.8). By night 5 s11 answers most questions with
     "I water my tomatoes every evening." (collapse 0.75) and s12 with "Nova." (0.55), against B 0.10/0.15.
     s10 REL reads better than B. **New-only replay makes a recency attractor**, which is the CLS interleaving result
     again. **Held-out KL is blind to it**: REL s12 has the lowest n5 KL of the s12 arms while it says "Nova." to
     everything. Any drift read must carry the probe collapse beside KL.
  2. Dose explains part of the drift, not most of it. Every cut arm is lower than B (0.48-0.80x) but none halves it on
     3/3. KL is higher at n5 than n1 in every arm (not monotone every night: RAND s10 peaks at n3), and half the steps buys about a quarter less drift.
  3. HALF (all episodes, 240 steps) is the best arm on this small read: KL below B 3/3, told-fact recall with the
     hippocampus off at n5 4/5/6 vs B 3/2/1 of 6, collapse no worse. That is a dose re-tune, plumbing, 3 dev seeds,
     and n5 is still well above B's n1 (HALF's own n1 differs: its 240 steps start on night 1), so it is not flat.
- **Skeptic (sonnet, fresh context, 12-02):** claims 1 and 4 SURVIVE; 2 and 3 NARROWED (wording above already
  carries the narrowing); lenses: engagement recorded for REL/RAND/HALF; 0/272 abstentions in every arm; six AWS hosts,
  n1 identical across B/REL/RAND per seed, `where_ran` reads no host from these files (host field in the JSON).
- **Instrument:** B n5/n1 3.9/4.5/5.1 vs test2 s43 6.1. Same order, a little lower; n1 here is 0.15-0.22.
- **Next (new pre-stated read before any run):** a per-night cost that barely scales with dose points at the night
  itself, not the episodes: each night makes a fresh Adam with no warmup (`brain/sleep.py:35`), so the first steps move
  every adapter weight by about lr whatever the gradient. Measure first, prescribe nothing: KL after k steps
  within one night (k = 0, 8, 32, 120, 480) on an already-learned store, and the adapter update norm per step.
