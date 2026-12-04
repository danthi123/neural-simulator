# Fetch diagnostic on the B night-4 homes (12-04, W 3090; `brain/experiments/fetch_diag.py`)
Why does the hippocampus fetch the wrong episode for told-fact questions (native right episode 0-2/8 at n4) while forced
recall of the right one carries the fact (`brain/research/2026-12-03-oracle-fetch-gain.md`)? Read-only, no switch.
Per H / rotating question, any source episode of the item counts (fix after the first run, which used only the last
source); the classification uses the WEIGHTED rank (what recall competes on): HIT (weighted rank 1, fires), GATE
(weighted rank 1, below the bar / margin), WEIGHT (raw rank 1, weighted rank > 1), KEY (raw rank > 1 and weighted > 1).
Told items only (18 = 6 per seed; dan and nova have no telling and are excluded): `classified.txt`.

| | HIT | GATE | WEIGHT | KEY |
|---|---|---|---|---|
| pooled told items (18) | 4 | 1 | 6 | 7 |

- WEIGHT (6/18): the right episode ranks first by raw similarity but loses after strength weighting, to the permanent
  "What's your name? / My name is Nova." (strength 3.5) or to a strong lived/told episode ("My shoes got soaked in a
  puddle this morning." 1.77; "My cousin's name is Philippa." 1.16); told sources sit at 0.45-0.5.
- KEY (7/18): the cue does not match the telling: "What do I do for work?" ranks "I work as a system administrator"
  27-29th on every seed; others 2nd-7th.
- Raw similarity alone would put the right episode first on 11/18 (HIT + GATE + WEIGHT) vs 5/18 weighted (bound on a
  strength lever: +6/18; the KEY share is a paraphrase / near-duplicate problem).
- Same shape as the routing arc (PREREQUISITES memory selection, 11-26: "rank is not the limit ... the right episode's
  strength weight is low"); this is a replication on these homes, not a new finding.
