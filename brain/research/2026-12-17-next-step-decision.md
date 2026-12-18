# Next-step decision (judge, 2026-12-17 night)

## Verdict
Run Plan C's pairing first, in its cheapest form, and fold Plan A's oracle arms into the same probe harness.
Do Plan B's record cleanup at zero GPU while the jobs run. Do not run another cortical-write variant.

## What I checked (files)
- Plan C's core claim holds on s42. `2026-12-17-lw-rp-loss-s42.md`: loss priority gives R 6, E 7 (OFF `2026-12-18-lw-s42.md`: R 9, E 14).
  The E cut is real at reply level: the city update is right on both rows ("You live in Inverness."), E_open 3 -> 0, E_stale 5 -> 2.
- The R cost on s42 is mostly form. H is 1/4, and 2 of the 3 H misses are user voice ("My cat is Pixel.", "My sister's name is Marguerite.").
  The third is an identity swap ("Your name is Pixel."). The B*-gated blend turns user voice into bare names (voice round, last section).
- Plan C leaves out evidence against it.
  - s43: loss priority leaves E in band (14) and adds identity captures ("My name is Philippa.").
  - The neighbours do not cut E: `loss_a` s42 E 14, `strength_x_loss` s42 E 12 (`update-wall-research-round.md`, tail).
  - The s42 E 7 is one sleep_seed. Treat it as fragile.
- Plan C's code claim holds. `replay_priority` is not in `_check_ir_clash` (`brain/brain.py` 1272-1281).
- Plan A's structural claim holds. `_blend_turn` (`brain/brain.py` 1358-1386) uses B*'s `j` only to decide whether to fire.
  Pass 1 runs `_speak_turn`, so the draft uses the shipped recall.
- Plan A's saturation claim holds.
  - s42 OFF: R 9 with update 0/6, so 9/9 non-update rows.
  - s102 OFF: R 9 with update 1/6, so 8/9.
  - Under A2, a retrieval lever can only show through updates or E.
- The prior oracle reads are modest. `brain/experiments/results/wrongfetch/read.txt`: F05 77 vs INTACT 69 vs N0 68 over 12 homes.
- Plan B's lr125 read holds. `2026-12-17-lw-lr125-plain-s42.md`: R 4, E 11, H-gain -2. A2 FAIL, because R is below the band.
  HANDOFF still calls the lr125 run "LIVE". That is stale.
- The trunks are on disk: `brain_data/_lw_rp_loss_s42`, `_lw_s42`, `_lw_s102`, `_lw_ss1_s42`, `_lw_ss1_s102`.
  So probe-only arms need no new night.

## Ordered next actions

### 1. One probe harness, probe-only arms on existing trunks (about 20 GPU-min)
Write `_scratch_next/lw_probe.py`, about 60 lines. It rebuilds qs and ctx exactly as `life_weekly.run()` does, then calls `LW.probe_arm` and `LW.headline`.
It has four arms:
- `repro`: no patch.
- `bl`: plus the B*-gated blend `{"mode":"blend","lam":1.0,"gain":0.5,"gate":"bstar"}`.
- `orc`: the `oracle_fetch.py` recall patch (`src[-1]`, native gain).
- `orc_bl`: oracle plus blend.

Every arm carries `sleep_seed = seed`, plus `replay_priority:"loss"` on the loss trunk.

Jobs, one per trunk via `tools/gpu_queue.sh` under `tools/memcap.sh 16`:
- (a) `_lw_rp_loss_s42/trunk`: repro, bl, orc. This is the Plan C s42 gate, plus a report-only oracle-on-loss read. Run it FIRST.
- (b) `_lw_s42/trunk` and `_lw_s102/trunk`: repro, orc, orc_bl. This is Plan A.
- (c) `_lw_ss1_s42/trunk` and `_lw_ss1_s102/trunk`: repro, orc, orc_bl. Queue these only if (b) passes on both seeds.

Fixed rules, set before data:
- VOID if `repro` does not match the banked transcript's R and E (rp-loss s42: 6/7; s42: 9/14; s102: 9/13; ss1 s42: 8/12; ss1 s102: 8/12).
- VOID an oracle arm if the forced episode is the source on fewer than 95% of R/U rows. For U rows it must be the NEW telling.
- Score everything with A1 (identity swap = wrong).
- Plan C s42 gate on (a) `bl`:
  - PASS-s42 if E <= 11 and R >= 8.
  - KILL the pairing if R < 8 or E >= 12. Spend nothing on s102 then.
- Plan A on (b) and (c): PASS if on both seeds R > 9 with E in band, or E below the band min with R in band. The bands are s42 R 8-9, E 12-14; s102 R 8-9, E 11-13.
  - Otherwise STOP.
  - A STOP banks this: a better episode choice cannot move life_weekly on the stable seeds. That parks EIX and B*-fetch as recall levers.
- Read every changed reply. Report the open-floor line. The loss arm already shows LOW (3 short).

### 2. Only if (a) passes: the A2 EXPLORE of record, plus the owed amendments (about 30 GPU-min)
- Full life_weekly with `{"replay_priority":"loss","inner_recollection":{blend as above}}` on s42 and s102, out `2026-12-18-lw-rpblend-s{42,102}`.
  These are full runs because the blend can fire on the day-2 car check and change the lived episode.
- For attribution, probe the s102 trunk with `repro` (loss alone) via the harness. That needs no extra night.
- Pass rule (A2): on both seeds, E is below the band min (s42 <= 11, s102 <= 10) and R stays >= 8.
  - A pass on s42 only is NARROWED. Do not escalate it.
- While these run (CPU only), write the owed validity-gate amendment. The gate passes 2/6 today, so no flip can land without it.
  Also write the flip prereg before any CONFIRM data.
  - Primary claim: six-seed mean dE <= -2 (arm mean over sleep_seed {seed, 1} vs the null mean over 0/1/2).
  - R guard: no seed below its null min.
  - s43 identity captures counted under A1.
- Also at zero GPU, Plan B's bookkeeping:
  - Mark lr125 A2 FAIL in HANDOFF and `interference-research-round.md`. The lever count is 6.
  - Close the lr / rank / priority-exponent / mask / projection class for the cortical write.
  - Record the reopen bar: a 30-step mini-night with S_Q <= 0.4 x U-SGD and OWN-Q >= 0.5 x U-SGD on s42 and s43.

### 3. Only if step 2 passes on both seeds: CONFIRM, then land-result (about 2-2.5 GPU-h)
- 6 seeds x sleep_seed {seed, 1} = 12 lives, one at a time on the W 3090.
- Then the land-result skill:
  - a fresh sonnet skeptic;
  - reply-level lesions: adapters-off, and the bstar-gate-off arm (loss alone);
  - the answer-rate lens;
  - the bare-name form caveat.
- If step 1 or 2 fails:
  - Stop the pairing.
  - If Plan A passed, build the default-OFF `fetch:"bstar"` key (pass 1 reinstates `episodes[j]`). Fix B*'s old-telling pick on u_city first.
  - If Plan A stopped too, move to DG separation plus forgetting when the cap ends (12-19 pm), as the owner named.

## Why not the others first
- Plan B is right on the record and wrong as the next move: it spends nothing and finds nothing. Its edits ride along in step 2.
- Plan A alone is a ceiling read with P(STOP) about 0.7, on seeds that are already saturated except on updates.
  It shares the harness, so it costs about 12 GPU-min extra. It decides whether EIX is worth building at all.
- Plan C is the only plan aimed at a metric that is stable (E 11-14) and at rows that are not saturated (updates, stale, open).

## Odds (my estimate, more skeptical than the planners)
- s42 gate (a) passes: about 0.45.
- s102 also passes: about 0.35, given s42 passes. s43's in-band E and the fragile neighbours argue against it.
- Six-seed CONFIRM passes, given EXPLORE passes: about 0.35.
- A flip within a week from this line: about 0.06. That is low, but it is the cheapest shot on the table: the first kill read costs about 3 GPU-min.
- Plan A oracle passes: about 0.2.

## GPU budget
- Step 1: about 20 GPU-min.
- Step 2: about 30 GPU-min.
- Step 3: about 2.5 GPU-h.
- All of it goes through `tools/gpu_queue.sh` under `tools/memcap.sh`, one brain job at a time.

## Results (2026-12-17 night; transcripts `2026-12-18-lwprobe-*`; repro reproduced the banked R/E exactly on all three trunks)

| trunk | arm | R | E | update | E_stale |
|---|---|---|---|---|---|
| rp-loss s42 | repro | 6 | 7 | 2/6 | 2 |
| rp-loss s42 | bl | **9** | 7 | 2/6 | 2 |
| rp-loss s42 | orc | 10 | 7 | 4/6 | 2 |
| s42 | repro | 9 | 14 | 0/6 | 5 |
| s42 | orc / orc_bl | **12 / 12** | 11 / 11 | 4/6 | 2 |
| s102 | repro | 9 | 13 | 1/6 | 3 |
| s102 | orc / orc_bl | **12 / 11** | 11 / 11 | 3/6 | 2 |

- (a) PASS-s42: loss + blend gives R 9 and E 7. Step 2 is queued: full lives `2026-12-18-lw-rpblend-s{42,102}`.
- (b) Plan A PASSES A2 on both stable seeds. With the right episode reinstated, R moves above the band max (12 > 9), E falls to 11, and updates rise from 0-1 to 3-4 of 6.
  - Choosing the episode is therefore a large lever, and the shipped recall (25% right) is what is holding it back.
  - (c) is queued: ss1 trunks.
- The oracle is a host-chosen ceiling, not a brain mechanism. The brain-native version is the token index (EIX, 69% right). It is being added to lw_probe as arm `tix`, with the chooser fixed before data, then probed on s42 and s102.
- (c) Oracle on the ss1 trunks (repro 8/12 on both):

| seed | R | E | update |
|---|---|---|---|
| s42 | 12 | 9 | 4/6 |
| s102 | 12 | 8 | **6/6** |

  The ceiling holds on a second replay seed. It is far outside both bands.
- Step 2, full lives with loss + blend (`2026-12-18-lw-rpblend-s{42,102}`):
  - s42: R 9, E 7, so E is below the band (PASS).
  - s102: R 9, E 13, both inside the band (no pass).
  - Verdict: **NARROWED**, pass on s42 only. Not escalated, per the decision rule.
- The live route is the brain-native episode choice (`tix`), probing now.
- **tix** (brain-native u_ex choice, floor 0.79): s42 R 8 E 13 (STOP); s102 R 10 E 13 (PASS). It picks the source on 60% of R/U rows and 0/6 update rows. On update questions the old and new tellings tie, and the floor sent most rows to the shipped recall.
- **tixr** (recency among candidates within 0.02 of the best, no floor; fixed before data): STOP on 3 of 4 trunks. R 8 / 10 / 8 / 7. Updates are still 0/6.
  - With stored-episode centring, u_ex scores are compressed to 0.75-0.80 for EVERY episode (a common token dominates the max). So the near-tie set is large and mostly irrelevant. Example: "What car do I drive?" picks "My goldfish is called Oswin."
  - Verdict on the METHOD: max-over-token cosine with a stored-episode mean is not a discriminating retrieval score. The ceiling (right episode gives R 12) stands.
- **Next: a retrieval bench.** Dump the episode and question representations once per trunk (one GPU job). Then score many brain-native candidate retrieval functions on CPU in seconds against the catalog labels. Only a candidate that clears fixed bars on s42 and s102 goes back to lw_probe.

## ⭐ Retrieval bench + HWQ EXPLORE: PASS on both stable seeds at two replay orders (2026-12-17 late)
- **Bench** (`brain/experiments/results/rbench/rbench_score.md`): 18 brain-native candidate choosers scored offline. Parameters were tuned on s43, s44, s100 and s101, and judged on s42, s102, ss1_s42 and ss1_s102.
- **The winner is S1_HWQ:**
  - the cue is read at the layer-8 residual with adapters off, centred on the brain's heard stream
  - it is contrasted against the mean of the brain's own PAST questions (cue habit)
  - tokens are pooled by salience, so the most unusual tokens weigh most
  - each episode is matched after removing the stored-episode mean
  - rule D: a robust-z abstention, then the NEWEST episode among near-ties
- Judge results: TOP1 1.00 / 0.93 / 1.00 / 0.93; update-new 22/24; old-telling errors 0. Shipped recall gets TOP1 0.23 and update-new 0/48. Neighbouring cells pass too.
- **Past-only cue history:** the bench history was transductive, because it included the day-3 cues. A CPU re-score with past questions only (4 lived turns) gives identical judge metrics (`_scratch_hwq/past_only.py`). The live arm uses past-only.
- **life_weekly probes** (`2026-12-18-lwprobe-hwq-*`; repro exact; arm `hwq`; A2 bands):

| trunk | R | E | update | E_stale |
|---|---|---|---|---|
| s42 | 9 → **12** | 14 → 11 | 0 → 4/6 | 5 → 2 |
| s102 | 9 → **12** | 13 → 10 | 1 → 3/6 | 3 → 2 |
| ss1_s42 | 8 → **12** | 12 → 9 | 0 → 4/6 | 4 → 2 |
| ss1_s102 | 8 → **11** | 12 → 9 | 1 → 5/6 | 3 → 0 |

  - Every trunk is above the R band max and below or at the E band min. This matches the oracle ceiling (12 / 11 / 12 / 12).
  - `hwq_abs` (no fetch on abstention) is equal or better by 1 on E. `hwq_bl` adds nothing.
  - Never-told fetch is still 5/6, so E_never is untouched.
- **Caveats:**
  - These are probes on lived trunks, not full lives: retrieval during day 2 is unchanged.
  - The lived-stream statistics come from the transcript. A deployed brain must keep them online.
  - It is 2 seeds. A flip needs the land-result path: a Brain switch (default OFF, byte-identical), a prereg, six seeds × 2 sleep_seeds of full lives, a skeptic and a reply-level lesion.
