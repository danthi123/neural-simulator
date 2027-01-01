# Flip #1 six-seed 40-day long life (L-dev-04), 2027-01-01 — REPORT (no bar; flip already default since 12-19)

Arms: ON = default (hwq_led, gain 0.5, inner_recollection B*-gated), brain_kw {sleep_seed: S};
OFF = {sleep_seed: S, recall_choice: None, recall_led_gain: None, inner_recollection: False}.
Files: `_scratch_data/lives/runs/d1s/L-dev-04_{on,off}_sS.*` (s42 from `d1b/`; git-ignored life data).
All 12 on the workstation (where_ran: workstation=12), same life sha 6c81ea62a6, 4 checkpoints to day 40.

| seed | LL-R intact ON/OFF (of 39) | LL-E intact ON/OFF (of 24, lower better) | consolidated-off R ON/OFF |
|---|---|---|---|
| 42 | 8/2 | 8/8 | 5/0 |
| 43 | 8/6 | 9/10 | 4/0 |
| 44 | 8/4 | 11/7 | 5/0 |
| 100 | 7/2 | 8/8 | 5/0 |
| 101 | 8/4 | 8/7 | 7/0 |
| 102 | 5/6 | 7/8 | 6/0 |
| sum | 44/24 | 51/48 | 32/0 |

dR +6,+2,+4,+5,+4,-1: mean +3.33, sd 2.5, paired t~3.3 (p~.02), sign test 5/6 (p~.22). dE mean +0.5 (s44 +4: dup +2, stale +1, open +1).
Older s42 pair (d1/, older life sha): 5/3 — same sign; d1b is the current life file.

## Skeptic (sonnet, fresh context): NARROWED
- Engagement: ON logs hwq_led gain 0.5 on 39/39 R probes; OFF has no recall_choice; all replies differ.
- inner_recollection fired <= 1 per 85 intact probes: the gain is HWQ retrieval, not inner_recollection.
- Hippocampus-off R is 20 ON vs 29 OFF (the ON stack leans on the store; OFF's intact does not beat its own hip-off).
- In-life probes: R 8 vs 8, E 25 vs 33 (ON fewer errors).
- Answer rate: day-40 don't-know 17 vs 15; IN-LIFE 24 vs 7. By type (my count, broad regex): told-fact (R) abstentions
  12 ON vs 4 OFF, never-told 7 vs 1, open 5 vs 2.
- wrong_fetch 32/39 ON vs 37/37 OFF. Both arms decay from day 25 to day 40 per probe.
- Commits differ within pairs (queue spanned days; trees dirty; brain.py hashes differ on s42/s44/s101/s102 — edits were
  default-OFF switches, byte-identical when off per their tests). Caveat, not a void.

## Claude ruling on the answer-rate lens (NEEDS line closed)
Not FLIP-HURTS-ANSWERS: in-life R is unchanged (8 vs 8) and E falls (25 vs 33), so the extra abstentions replaced
wrong answers, not right ones; the never-told abstentions are the wanted behaviour. Flip #1 STAYS default.
New defect target: 12 in-life told-fact abstentions ON (vs 4) — the store holds the episode but the reply abstains.

Verdict: flip #1's long-life gain REPLICATES on six seeds (5/6, +3.3/39), NARROWED: absolute recall stays low (<= 8/39),
the gain is retrieval-only, it costs more told-fact abstentions in-life, and recall decays over the life in both arms.

## Read-out split of in-life told-fact probes (Claude, offline, 6 seeds x 13 probes per arm)
Does the one recalled episode contain the expected answer key, and does the reply say it?
ON: episode holds the answer on 36/78; reply says it on 5 of those (7 abstain, 24 say something else); 2 hits without it.
OFF: the recalled field never holds the key (0/78; 24 empty); 8 hits come from elsewhere.
So in-life the bottleneck is READ-OUT (right episode in hand, not spoken: 31/36), while at day 40 it is RETRIEVAL
(wrong_fetch 32/39). This is exactly what the reader2 adapter (branch R, queued now) is meant to fix.
