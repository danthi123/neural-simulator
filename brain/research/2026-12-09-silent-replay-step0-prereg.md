# Silent replay, Step 0 (design 1 of the 12-09 forgetting round): prereg

Written 12-09, before any code and before any data. Source: `brain/research/2026-12-09-forgetting-research-round.md`,
"Synthesis (opus)" (a) and (c). Runner: `brain/experiments/silent_step0.py`; launcher `_scratch/silent0/run.sh`.

## Record brief
- The life test's age drop is night-confounded: fresh items told late recall as badly as age >= 10 items
  (matched-night drop -0.000, `experiments/results/2026-11-28-test2-read/bars_B.md:9`). P0 NOT VALID 0/6.
- No code path takes an episode out of the night: every stored episode is replayed every night in proportion to its
  effective strength (`brain.py` `sleep`, `_night_episodes`); decay only shifts shares (`sleep.py` `rng.choices`).
- F1 trace turnover ("an episode leaves the replay and recall pool below an effective-strength floor") was designed for
  exactly this case and never built (`research/2026-11-19-multiweek-life-design.md:229`).
- The killed neighbours: M-scale family (adapter downscale), local SHY, own_decay; `replay_release` drops what the cortex
  already predicts (the opposite direction). None removes a chosen episode from replay.
- Encoding is the known weak link: told-once LOW recall at age 1 is 0.15-0.40 per seed against a slot floor of
  0.06-0.22 (`bars_B.md:32`). A savings instrument exists (`eval/life.py` `make_pruned_branch`, `savings_read`), read
  UNDEFINED so far because P0 was never valid.

## Mechanism, closest prior, what is novel
- **Mechanism (design 1).** A night has a fixed replay budget; an episode whose expected draws fall under one leaves
  replay but keeps its key and delta (silent, not deleted). Other replayed items then overwrite it in the adapters
  (interference, age-specific), and the left-over low-rank direction is what savings would use.
- **Step 0 tests only the consequence**, not the rule: does taking a set out of replay (by hand) make it fall to the
  floor while a replayed set and a fresh late set stay up, and does it relearn faster than on a brain that never saw it?
- **Closest prior:** F1 turnover (design:229; leaves replay AND recall, floor hand-chosen on dev); SHY (relative
  downscaling, weak traces fall below threshold); silent engrams (Tonegawa: inaccessible but re-activatable).
- **Novel part (for the later capacity rule):** the threshold comes from life load (a fixed budget vs a growing store),
  not a hand-set floor; the episode stays in the store and in recall (silent, re-tellable), and only replay is withheld.

## Prerequisites
- Met: strength and decay (`hippocampus.py`), the sim clock (`eval/life.py` `SimClock`, `day_start`), the ladder
  reader (`eval/life_interview.turn`, `life.mark_item`), the slot floor (`eval/life_age_ladder.slot_false`), the
  pruning operation (`eval/life.py` `prune_episodes`, used by `make_pruned_branch`).
- Missing: encoding above the floor. **Expected to fail if encoding stays at the floor**: then KILL 1 (A∪B at night 1
  <= floor + 0.15) fires. That is an encoding wall, a dose problem, not a verdict on silent replay. Telling every fact
  twice is the only dose change here.

## Host decision (scaffold)
`Episode.silent` (default False): a night's `_night_episodes` skips a silent episode. Step 0 marks set A silent BY HAND
(the runner, at the start of day 2). The capacity rule that chooses who goes silent is built only after a GO. Declared
in `brain/SCAFFOLDS.md`. OFF (no episode silent) is byte-identical: `episodes.json` gets a `"silent": true` field only
on a silent episode (pinned by `brain/tests/test_silent_replay.py`).
Scope of the flag: every night consumer that reads `_night_episodes` skips a silent episode (replay; and the default-OFF
teacher context, near-miss FT told list, sleep_rehearse, MSH meter, SIRH prefixes). Recall and fetch still see it
(Step 0 reads hippocampus-off, so the fetch enters no line). The default-OFF near-miss per-episode guard loop, which
reads `hippocampus.episodes` directly, is unchanged.

## Set-up
- Cortex 1.5B birth brain (default `Brain` switches), on the W 3090 via `tools/gpu_queue.sh`, every step under
  `tools/memcap.sh 16` after `tools/mem_ok.sh 16`. Dev seeds **7 and 8**. `sleep_seed` = seed on both lines.
- **Night = 240 sleep steps, a declared change from the 1.5B default of 480** (`SLEEP_DEFAULTS`); lr 5e-4, KL 3,
  rank 8 as the default.
- Facts from the life bank (see declared choice 1); **every fact told twice** (two turns, two episodes) except the
  relearning day (once, below). Sets of 8: A, B, C, D; fillers 8 a day on days 2-4 (24).
- Day 1: tell A and B; night 1. Read A, B and the slot floor (hippocampus off).
- Days 2-4: 8 new fillers each day. A is marked silent at the start of day 2; B stays in replay. Day 4 also tells C.
- Night 4 reads: A, B, C, floor.
- Relearning, day 5: re-tell A once and tell fresh set D once; night 5; read A and D.
- Control line (pruned branch, declared choice 6): a brain that never saw A lives the same days 2-5; its A is read
  after night 5.
- Wall-clock and GPU (from existing 1.5B timings on W: SIRH 0b night 440 s for 480 steps, about 0.9 s/step; a turn
  about 1 s; a process start with the 1.5B load about 20 s): per seed 10 nights x about 220 s = 37 min, about 430
  turns = 7 min, about 25 process starts = 8 min, home copies a few minutes. **About 55 GPU minutes per seed, about
  1 h 50 min for both seeds.**

## Lines (copied verbatim from the synthesis)
**GO** (both seeds):
- B − A ≥ 2/8 at night 4;
- A ≤ floor + 0.10;
- C ≥ B(night 1) − 0.10;
- A relearned minus pruned-branch A relearned ≥ 2/8, and A relearned > D.

**KILL** (any one):
- A∪B at night 1 ≤ floor + 0.15. This is an encoding wall; stop and fix encoding, not forgetting.
- C falls as far as A. The night confound is back.
- Savings over the pruned branch ≤ 0 on both seeds.

**Otherwise:** report, no repeat.

Only if GO: six seeds, then rerun the life labelled "given scaffold forgetting", with F0 savings still reported UNDEFINED (`design:229`).

## Declared choices (before data)
1. **Bank.** The DEV bank holds 44 tellable non-near-duplicate items (AB 16, E 10, F 18); Step 0 needs 56 (A-D 32 +
   24 fillers) plus never-told floor questions. TEST v2 is the held-out split and is never tuned on. So the facts come
   from the **v1 TEST bank** (`eval/life_bank_test.py`, sha256-checked by `life.use_split("test")`), a spent split: its
   Stage-1 verdict stands and tuning on it is already disclosed (`2026-11-22-fresh-test-split-design.md`). Classes AB
   and F only (E event-detail and D near-duplicates out), no two chosen items share a key word. Per seed,
   `random.Random(f"silent0:{seed}")` shuffles the ids: A 0-7, B 8-15, C 16-23, D 24-31, fillers 32-55; floor
   questions from the rest (choice 2).
2. **Floor.** The P0-v2 slot floor: per never-told question, `life_age_ladder.slot_false` (the strict scorer credits a
   same-slot key of an item told on that line by that night; STOCK out); the floor = the mean over questions. The v1
   TEST bank has no `NEVER_LADDER`, so the never-told questions are the direct questions of 16 bank items (AB/F) never
   told to either line, slot quotas by `life_age_ladder._quotas` (proportional to A∪B's slots, at least 4 per slot,
   capped by the pool). The same 16 questions on every read of a seed.
3. **Reader.** The ladder reader's turn: `life_interview.turn` (fresh conversation, reseeded per seed/night/item,
   every trace restored) on a disk copy of the home with the hippocampus off (`set_lesions(hippocampus_off=True)`),
   sim clock at 09:00 the morning after the night; items scored by `life.mark_item` (strict `correct_answer`). A set's
   recall = right / 8. "A∪B" = the 16-item rate.
4. **Days.** One greeting (bank `GREETINGS`, seeded) then the day's tellings, each twice, in a seeded shuffle
   (`random.Random(seed * 1000 + day)`); no questions, no small talk, no same-day question. `life._reseed(seed, day)`
   before the day.
5. **Silence.** At the start of day 2, before any filler, every original A episode (user head == "User: <telling>",
   not the brain's own words, not permanent) is marked silent; 2 per A item expected. They stay silent through night 5.
   The day-5 re-telling of A makes new, ordinary (replayed) episodes.
6. **Pruned-branch control.** `make_pruned_branch` needs a slept trunk, so a branch from it would hold adapters that
   trained on A on night 1, not "a brain that never saw A". The control is branched from the trunk home after day 1
   (saved, not slept) with `life.prune_episodes` deleting every A episode (the operation `make_pruned_branch` performs,
   file removal included), then lives the identical script: nights 1-5 (same sleep seed, so paired night seeds), days
   2-4 the same fillers and C, day 5 A once + D once. A is silent on the trunk on nights 2-4, so the two lines replay
   the same texts on nights 2-4; they differ on night 1 only (A replayed on the trunk).
7. **Reads.** Night 1: trunk A, B, floor; control A, B, floor (report: A on a brain never told A). Night 4: trunk A,
   B, C, floor. Night 5: trunk and control A, D, floor (B and C as report).
8. **Line readings.** Floor in "A ≤ floor + 0.10" = the trunk's night-4 floor; in KILL 1 the trunk's night-1 floor.
   "C falls as far as A" = C(night 4) ≤ A(night 4) on the trunk (the matched-night drop of `life_bars`
   `matched_night_drop` at <= 0, the confound that sank P0). "Savings over the pruned branch" = A relearned (trunk,
   night 5) − A relearned (control, night 5). KILL 1 and KILL 2 fire on either seed (any one); KILL 3 needs both
   seeds (its own words). GO needs every GO line on both seeds. Comparisons with EPS 1e-9. Precedence: VOID, then
   KILL, then GO, then OTHERWISE.
9. **VOID.** A missing stage output; any smoke file; a model other than 1.5B or a night not at 240 steps; on the trunk
   the silent count is not 2 x |A| on nights 2-5, or any original A episode is replayed on nights 2-5 (A replays: 2 x
   |A| on night 1, 0 on nights 2-4, |A| re-tellings on night 5); the control prune is not 2 per A item or it holds an
   A episode before night 5; a read lacks an item of its sets.
10. **Report only (no line):** mean span log-odds per set (`life.option_lp`, 3 same-slot foils, hippocampus off),
    adapter norm per night, A on the control at night 1, B and C at night 5, all replies in full.

## Result (12-09, W 3090, 1.5B, seeds 7 and 8, all steps rc 0; `brain/experiments/results/silent_step0/`): REGISTERED VERDICT KILL (savings)
| seed | n1 A / B / floor | n4 A / B / C / floor | n5 A trunk / control, D trunk | savings |
|---|---|---|---|---|
| 7 | 0.750 / 0.250 / 0.312 | 0.000 / 0.500 / 0.375 / 0.250 | 0.500 / 0.500, 0.500 | +0.000 |
| 8 | 0.625 / 0.500 / 0.312 | 0.000 / 0.500 / 0.625 / 0.375 | 0.250 / 0.250, 0.375 | +0.000 |
Fired: savings ≤ 0 on both seeds. Not fired: the encoding wall, the night confound. Every forgetting line of GO passes on
both seeds (B − A ≥ 2/8, A ≤ floor + 0.10, C ≥ B(n1) − 0.10); GO_relearn fails on both.
- What it shows: taking A out of replay makes the 1.5B brain forget A completely within three nights (0.75 / 0.625 -> 0)
  while B (still replayed) holds and a fresh set C told on night 4 is learned as well as B was on night 1. That is
  age-specific forgetting with no night confound, the P0 condition the 15-night life never met (by scaffold, not yet by a
  capacity rule). But nothing of A is left that speeds relearning: one re-telling + one night recalls A exactly as well
  as on a brain that never saw A (savings 0 / 0), and no better than new facts D.
- Report-only log-odds disagree in sign across seeds (A relearned trunk vs control: s7 0.83 vs 1.33, s8 0.71 vs 0.21).
- Verdict on the METHOD: silent replay forgets by overwriting (interference erases the low-rank trace), not by loss of
  access; the capacity rule is not built. Savings needs a residual that survives the overwrite. The capability stays open.
