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
