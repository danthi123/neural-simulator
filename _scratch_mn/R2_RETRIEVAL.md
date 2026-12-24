# R2 Track A: hippocampal retrieval at scale (12-24/25)

## 0. DEFINITIONS (written and committed BEFORE the probe is run or read)

Object: saved day-40 L-dev-04 s42 trunk (`brain_data/_d1_L-dev-04_on_s42/trunk`, 205 episodes, copied, never mutated),
default stack (recall_choice hwq_led), the 50 day-40 checkpoint questions of `_scratch_data/lives/L-dev-04.json`
(seed 42, `LL.questions`), each asked WITH a trailing '?' (as V1 in probe_collapse.json). No reply is generated:
the probe calls `HwqChooser.choose` (the exact call `Hippocampus.recall` makes on a '?' cue) and captures the pooled
score vector `s` over the candidates by wrapping `recall_choice.pool_scores` (read-only instrument).
Parity gate: the chosen index per question must equal `recall_choice.chosen` of the V1 rows of `probe_collapse.json`
(if it does not, the run is void and is reported as such).

Terms (fixed here):
- gold set G(q): stored episodes whose text contains the question's scorer-item telling (the last telling of the
  fact on or before day 40, `LL.make_item`; the same match `life.episode_is_source` uses). Empty if no such episode.
- winner w: the index `choose` returns (None = abstain). top1(q) = w in G(q).
- rank(q): 1-based rank of the best gold member of G in `s` (descending, over all candidates); score gap = s(w) - s(gold).
- near set: the candidates with s >= s_best - 1.0*MAD (rule D's set); recency tie-break = rule D takes the newest created in it.
- content tokens of a text: lowercase alphabetic tokens of >= 3 letters that appear in fewer than 10% of the 205 episode texts
  (frame words are the ones at or above 10%). Entity tokens: capitalised tokens that are not sentence-initial-only
  and not frame words.
- hub line: a non-permanent winner whose text (after the 'User:' tag) occurs >= 3 times in the store verbatim, or has <= 4 words.

Population: all 50 questions. Rows of kind never / open-* have no gold by construction (class NA); R rows are the 39 R-direct/R-reworded.
The "32 wrong fetches" of V1 = rows with fetched and not right_episode; each is classified into ONE class, tested in this order
(first match wins), on the winner w of that row:
1. NA        question kind never / open-* (no gold exists; an intrusion, not a retrieval miss)
2. NOT_STORED  R row with G empty (telling not detected or never written as its own episode)
3. PERMANENT   w is a permanent (seeded identity) episode
4. HUB         w is a hub line
5. SIBLING     w and gold share >= 1 entity token that also occurs in the question (same-entity different telling)
6. GOLD_UNRELATED  gold has 0 content tokens in common with the question (stored, but its text bears no wording link to the question)
7. TIE_NEWEST  gold is in the near set and w is created later than gold (rule D's newest-wins tie-break picks the wrong one)
8. SCORE_OTHER the rest (gold shares wording, is outside the near set, a non-hub non-sibling episode outscored it:
               key/pooling collision)
Non-exclusive flags are also reported: winner newer than gold; gold in the near set; gold rank <= 5.
"Recency/strength artefact" is read as class 7 plus the flag. Plain-recall strength decay is NOT in this probe (chooser path does not use strength); it is cited from probe_collapse (V0).

Store-size comparison (same 50 questions, same stats and cortex; `hippo.episodes` truncated in memory to the episodes created before the
start of day D+1, D in {7, 14, 21, 28, 40=full}):
- S7 = R questions whose gold lies wholly in days 1-7 (some gold member has created < start of day 8).
- Primary metric: top1 rate on S7 under the 1-7 store (P7) vs under the full store (Pfull). Pre-registered reading:
  accuracy FALLS WITH STORE SIZE if P7 - Pfull >= 0.20 and |S7| >= 8; FLAT if |P7 - Pfull| < 0.10; otherwise inconclusive.
- Also reported (descriptive): top1 and abstain rate on each truncation over the questions whose gold is in that truncation; gold rank median.
- Caveat fixed now: RecallStats (frame mean, cue history) are the full-life ones in every variant (not rebuilt per truncation).

Host: stamped in the JSON (hostname, GPU, git sha). One short job, <= 30 min, via research/queue/gpu.queue.

## STATUS (12-24 10:35): PROBE NOT RUN, BLOCKED ON THE GPU PAUSE

- Probe `_scratch_mn/r2_retrieval.py` (smoke-tested on the 0.1b CPU trunk; no mutation of the day-40 trunk, it works on a disk copy) and
  classifier `_scratch_mn/r2_classify.py` (applies section 0 unchanged) are committed. The job is line 1 of `research/queue/gpu.queue`
  (memcap 10 GB, <= 5 min of GPU expected). Pre-insert queue backup: `_scratch_mn/gpu.queue.before-r2-1224`.
- The queue is PAUSED (`research/queue/GPU_PAUSE`, created 09:04:58; the owner's game AION2 holds the card) and the D1b life job
  (L-dev-04_on, stopped at day 14) is SIGSTOPped. The queue's residency guard also blocks any second brain process while the D1b life is resident.
  The 1.5B cortex on CPU would exceed the 6 GB cpusim cap, so there is no CPU route. Nothing was killed, reordered or force-started.
- To finish: when the pause lifts the job runs by itself; then `python _scratch_mn/r2_classify.py` prints the classes, ranks and
  the truncation table; paste them below (sections 1+), commit, push.
- No result numbers exist yet. Nothing here is a finding.

## Result (12-24 15:15, dant123-wk RTX 3090, git 6cac471f; r2_retrieval.json via r2_classify.py, section 0 unchanged)
```
parity: 50 / 50
D40: n=50 R rows=39 fetched=50 wrong_fetch=43 top1(R)=7 gold_stored(R)=39 abstain=0
CLASSES of wrong fetches: {'GOLD_UNRELATED': 13, 'NA': 11, 'SCORE_OTHER': 9, 'SIBLING': 8, 'TIE_NEWEST': 2}






flags among wrong: winner newer than gold 18 | gold in near 6 | gold rank<=5 10
gold rank (R, stored): n 39 median 6 top1 8 <=3 14 <=5 17 <=10 24

TRUNCATION (R rows whose gold lies in the store):
|S7| = 2
D7: n_ep=50 | gold-in-store rows 2 top1 2 abstain 0 median gold rank 1.0 | S7 rows 2 top1 2 abstain 0
D14: n_ep=84 | gold-in-store rows 9 top1 3 abstain 0 median gold rank 3 | S7 rows 2 top1 2 abstain 0
D21: n_ep=129 | gold-in-store rows 19 top1 7 abstain 0 median gold rank 4 | S7 rows 2 top1 2 abstain 0
D28: n_ep=154 | gold-in-store rows 27 top1 7 abstain 0 median gold rank 5 | S7 rows 2 top1 2 abstain 0
D40: n_ep=205 | gold-in-store rows 39 top1 7 abstain 0 median gold rank 6 | S7 rows 2 top1 2 abstain 0
P7=1.00 Pfull=1.00 diff=+0.00
top1 by gold age: {'d21-40': [2, 22], 'd8-20': [3, 15], 'd1-7': [2, 2]}
```
Bar read: |S7| = 2 < 8, so the store-size question is INCONCLUSIVE by the pre-written rule (descriptive only: top1 on gold-in-store rows 2/2, 3/9, 7/19, 7/27, 7/39 at D7/14/21/28/40).

## RESULT (classifier output, run 12-24 by the main session; probe JSON 15:15 on dant123-wk)

```
parity: 50 / 50
D40: n=50 R rows=39 fetched=50 wrong_fetch=43 top1(R)=7 gold_stored(R)=39 abstain=0
CLASSES of wrong fetches: {'GOLD_UNRELATED': 13, 'NA': 11, 'SCORE_OTHER': 9, 'SIBLING': 8, 'TIE_NEWEST': 2}

## TIE_NEWEST (2)

## GOLD_UNRELATED (13)

## NA (11)

## SIBLING (8)

## SCORE_OTHER (9)

flags among wrong: winner newer than gold 18 | gold in near 6 | gold rank<=5 10
gold rank (R, stored): n 39 median 6 top1 8 <=3 14 <=5 17 <=10 24

TRUNCATION (R rows whose gold lies in the store):
|S7| = 2
D7: n_ep=50 | gold-in-store rows 2 top1 2 abstain 0 median gold rank 1.0 | S7 rows 2 top1 2 abstain 0
D14: n_ep=84 | gold-in-store rows 9 top1 3 abstain 0 median gold rank 3 | S7 rows 2 top1 2 abstain 0
D21: n_ep=129 | gold-in-store rows 19 top1 7 abstain 0 median gold rank 4 | S7 rows 2 top1 2 abstain 0
D28: n_ep=154 | gold-in-store rows 27 top1 7 abstain 0 median gold rank 5 | S7 rows 2 top1 2 abstain 0
D40: n_ep=205 | gold-in-store rows 39 top1 7 abstain 0 median gold rank 6 | S7 rows 2 top1 2 abstain 0
P7=1.00 Pfull=1.00 diff=+0.00
top1 by gold age: {'d21-40': [2, 22], 'd8-20': [3, 15], 'd1-7': [2, 2]}
```
