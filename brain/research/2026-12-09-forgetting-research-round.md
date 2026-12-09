# Research round: forgetting with savings (12-09)

Owner 12-09: "go with the milestone abilities". Fired by the 12-14 milestone call (P0 forgetting NOT VALID, savings UNDEFINED). Workflow: sonnet record/code brief, sonnet biology+ML brief (from memory, UNVERIFIED pointers), opus synthesis with spot checks. No GPU.

## Synthesis (opus)

**Verdict: the life test is not showing "no forgetting". Recall falls with age, but it falls just as much for items told fresh on the same late night. What it measures is a whole-life loss of the ability to learn new things, not the forgetting of old ones.**

All numbers below are from the hippocampus-off arm.

**(a) Why P0 fails**

1. **Recall does drop with age.** Low-use recall goes 0.267 → 0.236 → 0.167 → 0.111 from age 1 to age 10, pooled perm p=0.003 (`experiments/results/2026-11-28-test2-read/bars_B.md:9,165-180`).
2. **The drop is entirely night-confounded.** Items told on the late night and read the same night recall as badly as the age≥10 items. Mean `matched_night_drop` is −0.000 (`bars_B.md:9`; definition `eval/life_bars.py:284-299`). Over the life:
   - adapter norm rises 365 → 636 (`table_B.md:16,24`);
   - KL/night-1 rises 7.4 → 12.4 (`table_B.md:16,24`);
   - LG-KL passes 0/6 (`bars_B.md:21`).
3. **The graded trace does not decay.** Log-odds at age≥10 are not lower than at age 1 on seeds 42, 43 and 100 (`bars_B.md:32`).
4. **P0 cannot pass at this encoding strength.** P0 needs a drop of at least 0.15 plus a residual of at least floor+0.10. With the slot floor at 0.06-0.22, that means age-1 recall of roughly 0.40 or more. Only seed 42 reaches 0.40; the mean is 0.267 (`bars_B.md:32`). False memory is high too: FM-v2 is 0.508 (`bars_B.md:10`).
5. **Nothing makes forgetting age-specific.**
   - Replay draws are normalised by `rng.choices(weights=...)` (`sleep.py:384,506`), so decay only shifts each item's share.
   - At 1.5B a night is 480 steps (`brain.py:77`) and the store reaches 111 items, so every item is still retrained every night.
   - No code path removes an episode (record brief; `brain.py:1152-1169`).
   - The use boost on wrong fetches is real (`hippocampus.py:199-204`). It cannot explain P0, which is read with the hippocampus off.

**(d) What the record already says to do**

The design names F1 turnover as the step to take "only if P0 fails on dev" (`research/2026-11-19-multiweek-life-design.md:229`). P0 failed, and F1 was never built.
- No existing switch gives age-specific forgetting.
- `replay_release` drops the items the cortex already predicts, the opposite of what is needed (`brain.py:99`).
- M-use acts only on the fetch path (`hippocampus.py:42`).
- The M-scale family is killed (`2026-11-20-life-mscale-e-dev-1.5b.md:1,49`).

The cheapest test is F1 itself, as the Step 0 below.

**(b) Ranked designs**

1. **Capacity-limited replay with silent keys.**
   - **Novel part:** the night has a fixed replay budget. Episodes compete by effective strength, and any episode whose expected draws fall under one leaves replay. Its key and delta stay stored, so it is silent, not deleted. The forgetting threshold therefore comes from life load, not a hand-set floor. Other replayed items then overwrite it in the adapter, which is interference-driven and age-specific. The leftover low-rank direction is what savings would use.
   - **Closest prior:** F1 (`design:229`), SHY, and silent engrams.
   - **Prerequisites met:** decay and strength (`hippocampus.py:33,104-108`), the sim clock, and the pruned-branch savings instrument (`eval/life.py:685,735`).
   - **Prerequisite missing:** encoding above the floor. **Expected failure if it stays missing:** the P0 floor clause fails again, which is a dose problem, not a verdict on the mechanism.
2. **Reachable strength (`replay_strengthen` plus `strength_setpoint`).** The code is built, default OFF, and gated on the memory ceiling (`SCAFFOLDS.md:52`).
   - **Novel part:** a homeostatic strength budget. Items that are not used sink relative to the rest, so it would set design 1's ranking.
   - **Expected failure:** on its own it never removes anything from replay, so the night confound stays. Use it with design 1, not instead of it.
3. **Retrieval-induced suppression of hippocampal fetch.** Forgetting would come from rivals being used, with the cortex left untouched.
   - **Missing:** a content-specific store. The fetch is wrong on 7 of 8 questions (`table_B.md`, wf column), and cued recall is a measured negative (`research/2026-12-03-milestone-1214-call-prereg.md:15`).
   - **Expected failure:** it suppresses noise, and it is invisible to a P0 read with the hippocampus off.

The bio brief's per-episode SHY downscaling is dropped because its family is dead (M-scale killed, local SHY negative).

**(c) Step 0 for design 1**

This needs one small scaffold first: an `Episode.silent` flag that `_night_episodes` skips (default OFF), to be declared in SCAFFOLDS.

- **Setup.**
  - 1.5B birth brain on the W 3090 via `gpu_queue`, dev seeds 7 and 8.
  - Use 240 steps a night to keep it to minutes, and state that change before running.
  - Facts come from the life bank. Every fact is told twice, at the same dose in every set.
- **Night 1.** Tell sets A (8 facts) and B (8 facts) and sleep. Read A, B and the slot floor with the ladder reader, hippocampus off.
- **Nights 2-4.** Tell 8 new filler facts each day. Mark A as silent, keep B in replay.
- **Night 4 reads.** A, B, and a fresh set C told that day (the matched-night control).
- **Relearning.** Re-tell A once and run one night. Compare it with fresh set D, told once and slept one night.
- **Dose / trivial-decay controls.**
  - Run the same relearning on `make_pruned_branch` (`eval/life.py:685`), a brain that never saw A. This rules out "A items are just easy".
  - Require C at night 4 to recall within 0.10 of B at night 1. This rules out late-life encoding collapse, which is the confound that sank P0.

**GO** (both seeds):
- B − A ≥ 2/8 at night 4;
- A ≤ floor + 0.10;
- C ≥ B(night 1) − 0.10;
- A relearned minus pruned-branch A relearned ≥ 2/8, and A relearned > D.

**KILL** (any one):
- A∪B at night 1 ≤ floor + 0.15. This is an encoding wall; stop and fix encoding, not forgetting.
- C falls as far as A. The night confound is back.
- Savings over the pruned branch ≤ 0 on both seeds.

Only if GO: six seeds, then rerun the life labelled "given scaffold forgetting", with F0 savings still reported UNDEFINED (`design:229`).

## Record brief (sonnet)

Cites are to the worktree `/home/dant123/Projects/sim/_scratch/wt-mixday`. Everything under "Biology" and "ML analogues" is from memory and unverified: pointers only, not checked against papers.

**Biology: forgetting that keeps savings (unverified pointers)**
- **Ebbinghaus savings:** a recalled-to-zero item relearns faster than a new one, so the trace is partly kept.
- **Interference vs decay:** most human forgetting looks like interference (McGeoch, Anderson). Pure decay is rarer.
- **Retrieval-induced forgetting (Anderson):** retrieving some items inhibits competing ones, which are later unretrievable but still relearnable.
- **Active forgetting:** Rac1 and dopamine pathways in fly mushroom bodies (Davis, Zhong). Forgetting is an active, regulated process.
- **Silent engrams (Tonegawa):** a memory is inaccessible but the engram persists, and optogenetic reactivation retrieves it. Natural forgetting may be a retrieval failure.
- **SHY (Tononi/Cirelli):** sleep downscales synapses roughly proportionally. Strong traces stay above threshold and weak ones fall under it. Downscaling is relative, so it is not erasure.
- **Reconsolidation (Nader):** retrieval makes a trace labile and it is re-stored stronger. Mismatch or prediction error gates updating.

**ML analogues (unverified)**
- **Weight decay to a prior:** decay toward the pretrained weights, not toward zero.
- **L2 and EWC pull-back:** a quadratic anchor that is stiffer on important weights.
- **Adapter magnitude decay:** shrink the LoRA scale toward zero.
- **Fast relearning after catastrophic forgetting:** a residual subspace or low-rank structure persists. Relearning is quicker after interference than after full reinitialisation (savings in the continual-learning literature).

**Record**
- The hippocampus decays strength as `strength * (1 + age/TAU)^-DECAY`, with TAU=1 day and DECAY=0.5. Permanent episodes are floored at 3.0 (`brain/hippocampus.py:104-109`, constants at `:33`).
- Those constants are hand-set. Re-telling appends a new episode, and savings measurement is missing (`brain/PREREQUISITES.md:34-35`).
- The record names forgetting that keeps language intact as missing, and a weeks-long test as NOT-READY (`brain/PREREQUISITES.md:180-181`).
- P0 is NOT VALID in 0/6 runs, so savings is UNDEFINED. The F1 scaffold forgetting was never built (`brain/research/2026-12-03-milestone-1214-call-prereg.md:12-13`).
- Related levers already exist, default OFF:
  - Reachable-strength night rule: replay boost plus a set-point scaling factor (`brain/SCAFFOLDS.md:52`).
  - M-use reconsolidation gate (`brain/SCAFFOLDS.md:43`).
  - Decaying own-write (`brain/SCAFFOLDS.md:33`).
- The `UseHippocampus` same-episode re-telling option was NO-GO on 11-03 (`brain/PREREQUISITES.md:38`).
- I did not find any adapter-side decay code. A grep of `brain/sleep.py` and `brain/plastic_cortex.py` for decay, shrink or prior only hit a keep-bank KL path (`brain/sleep.py:337`).

**Candidate mechanisms**

**1. Competitive gating loss with a kept key (silent engram).**
- Mechanism: the episode's recall gate (strength-weighted competition, `_compete`) falls below the recall bar as effective strength decays. The delta and key stay stored. Re-telling matches the stale key, so it reinstates the same episode with a boosted strength and no new append.
- Novel part: the retention floor is a per-episode "silent" state, with accessibility set by the brain's own match confidence. It is not a hand-set cosine (the `RETELL_SIM` approach) and not a delete.
- Closest prior: `UseHippocampus` and `USE_GATE`.
- Needs: strength decay that actually crosses the recall bar over weeks, with high-use facts exempt. This is the P0 failure to fix. Retelling must also hit the same episode. The 11-03 NO-GO is a warning.
- Step 0 (CPU, 0.1B, minutes): store N facts, advance the sim clock 15 days, and read recall at the bar. Then re-tell and count the tellings needed to reach recall, against first-learning from a fresh key. Pass means unanswerable at day 15 and fewer tellings on re-tell.

**2. Sleep downscaling of per-episode adapter contribution (SHY-like, selective).**
- Mechanism: the adapter is trained on strength-weighted replay (`brain/sleep.py`). Each night, scale the low-rank factors for low-strength episodes by a factor g<1 toward the zero/prior point. Do this by dropping those episodes from replay and applying a KL pull-back to the pretrained cortex. The singular directions are kept, so relearning reuses them.
- Novel part: the downscaling target is per-episode and read from the hippocampal strength, and the decay is in the replay dose. It is not a global weight decay.
- Closest prior: weight decay or EWC, plus the night rule at `brain/SCAFFOLDS.md:52`.
- Needs: facts that actually live in the adapter after sleep. I could not find a six-seed record of that in the files I read. The cortex ceiling at 0.1B also limits what any item can be (`brain/PREREQUISITES.md:38`).
- Step 0 (short 1.5B GPU run or 0.1B CPU): train an adapter on K facts, then run M nights of replay with those facts excluded plus a pull-back. Measure hippocampus-off recall each night, then steps-to-criterion on re-telling against fresh facts. Pass means recall falls and savings is above 1.

**3. Interference-driven accessibility loss (retrieval-induced forgetting).**
- Mechanism: when a competitor episode is retrieved on a similar cue, the losers' recall gate is suppressed. Their keys are kept and their effective strength is untouched. The suppression is cue-specific and is lifted by a matching re-telling.
- Novel part: forgetting is a function of rival use, not elapsed time. High-use facts are the winners and are never suppressed. Language stays intact because the cortex is untouched.
- Closest prior: Anderson's RIF and the `_compete` margin, which is already a winner-take-all.
- Needs: overlapping or competing facts in the life bank, and a suppression scalar per episode. Neither is in the record I read.
- Step 0 (CPU, 0.1B): store paired near-duplicate facts, retrieve fact A 20 times, then test recall of B and re-tell B. Pass means B becomes unanswerable with A intact, and B relearns faster than a fresh fact.

**Order:** do 3 and 1 first, because they live outside the LM and are cheap (the strength logic is scale-insensitive, `brain/PREREQUISITES.md:37`). Do 2 only after a recall-from-adapter fact set exists.

## Biology / ML brief (sonnet; unverified pointers)

**Brief: why told items are not forgotten in the 15-night life, and what forgetting machinery exists** (read-only; all paths under `brain/`)

**1. Why told items are not forgotten**

The 12-14 milestone call's table says P0 (the forgetting precondition) is NOT VALID 0/6 on v1 and v2 (`research/2026-12-03-milestone-1214-call-prereg.md:11-12`). The measured picture is murkier than "the brain does not forget".

**Which path answers a told-once fact: neither, reliably.**

- **Slept adapters (hippocampus-off arm).**
  - P0-v2 is read hippocampus-off, so it measures the adapters only (`bars_B.md:28`). LOW-item ladder recall is 0.267 at age 1, 0.236 at age 4, 0.167 at age 7 and 0.111 at age 10 (`experiments/results/2026-11-28-test2-read/bars_B.md:167-179`). The pooled drop of 0.156 is above the 0.15 bar.
  - P0 still fails on 0/6 seeds (`bars_B.md:9,32`). Per-seed, the "above never-told floor +0.10" clause fails on 4 or 5 of 6 seeds (floor margins -0.17 to +0.12), and the log-odds-lower clause fails on 3 of 6.
  - The cause is a floor effect. Age-1 recall is already only 0.15-0.40 per seed, and the never-told slot floor is 0.06-0.22, so the slept trace is barely above chance from the start.
  - Fits: power law rate 0.329 with R2 0.765, exponential rate 0.086 with R2 0.909 (`bars_B.md:182`).
  - The v1 read agrees. Hippocampus-off H falls from 28/36 on night 1 to 10-13/36 from night 10, and wrong fetches stay at 23/36 to 42/49 (`2026-11-21-stage1-registered-test-1.5b.md:74-75`).
- **Hippocampal fetch.**
  - It does not help. Intact H is 0-1 of 6 by night 15 on s42, and the cost of the intact arm versus off is about 0, mostly within ±1 of 8 (`table_B.md`, trunk rows).
  - The fetch fires almost every question (6-8 fetched of 6-8) but is wrong on 7 of 8 questions at night 15 (`table_B.md`, wf column). So the fetch itself is not what keeps a fact answerable. Intact versus off, v2: fm_v2 0.458 vs 0.508 (`bars_B.md:41`).
- **Both**: no arm shows a fact surviving two weeks by either route. Both-off is 0.000.

**Why the store never lets an item fade** (the code):

- Nothing deletes episodes. Production code has no removal path; the only `del`/`pop` calls are probe rollbacks (`brain.py:1064,1069`) and a full reset (`brain.py:1979`). A store of 111 items at night 15 (`table_B.md`) is replayed in full every night.
- `Brain.sleep` replays every stored episode in proportion to `effective_strength` (`brain.py:1152-1169`; `sleep.py:6`). Decay only lowers the replay weight. It never excludes an item.
- Decay is `strength * (1+age/TAU)^-0.5`, TAU 1 day (`hippocampus.py:32,104-108`). It runs on `last_used`, and the sim clock does age episodes (`life.py:96-100`).
- Every fetch, right or wrong, adds USE_BOOST 0.5 and resets `last_used` (`hippocampus.py:199-217`). The raw_win gate (M-use) that would stop wrong fetches rewarding the loser is OFF by default (`hippocampus.py:42`).
- Recall only needs `sims*tanh(eff)` above 0.12 (`hippocampus.py:171-181`, `FAMILIARITY` at line 34). A fetch still fires when a trace is old, because `tanh` is saturating and wrong fetches keep re-boosting.
- Adapters have no downscaling by default. Norm grows 65 to 636 over 15 nights (`table_B.md`), and the capacity-interference caveat is in the design (`2026-11-19-multiweek-life-design.md:284`).
- Not measured: I found no intact-arm age ladder, only hippocampus-off ladder rows. I could not separate "stored but unreachable" from "forgotten" for the fetch path.

**2. Forgetting-related mechanisms built or tried, with verdicts**

| Mechanism | Verdict | Source |
|---|---|---|
| Hippocampal decay + use boost (F0) | live, default; too weak to produce P0 | `hippocampus.py:32` |
| M-use `USE_GATE` | dev switch, default OFF | `hippocampus.py:42`, `SCAFFOLDS.md:43` |
| M-scale `sleep_downscale` (B cut before replay) | KILLED (SAB variant also) | `results/2026-11-20-life-mscale-{dev,sab}-1.5b.md` |
| M-scale-E `downscale_when="end"` | KILLED, transcript fail 4/4; "ends the M-scale family" | `2026-11-20-life-mscale-e-dev-1.5b.md:1,49` |
| Local sleep + SHY downscale, 0.4B | NEGATIVE: recall 1.17 vs bar 2; the local rule diverged on 2/12 nights | `2026-11-27-local-sleep-shy-read.md` |
| `own_decay` (older own replies fade) | KILLED at beta 0.5 and 0.25; targets cascade, not forgetting | commit `5c5a4b6af` |
| `keep_bank` K-P, `replay_priority` D2-PR | both FAILED; they target language drift, not forgetting | `2026-11-28-test2-read/VERDICT.md:11-12` |
| `replay_release` | built, default OFF; no verdict found | `brain.py:99` |
| `replay_strengthen` / `strength_setpoint` (reachable strength) | registered, gated on the memory ceiling; not run | `research/2026-11-27-reachable-strength-prereg-DRAFT.md:1-8` |
| F1 trace turnover (floor below which an episode leaves replay and recall) | designed, NOT built | `multiweek-life-design.md:229` |
| Old track: fi sleep-forgetting-interference, `BRAIN_SLEEP_LOAD_RENORM` | NO-GO 3/6 (seeds 43 and 101 were an encoding miss); renorm switch OFF | commits `5e56fab4a`, `df12ec1cc` |
| Old track: sleep-replay-capture r2 downscaling | NO-GO 0/6 | commit `dd9362a98` |

`PREREQUISITES.md:35-36,180-181` lists as missing: re-telling strengthening the same episode, gist versus detail, savings measurement, and forgetting that keeps language intact.

**3. Is there a savings / relearning instrument?** Yes, but it is gated.

- **L-prunedA** (`brain/eval/life.py:630-803`, `--pruned-a`). It branches a copy of the trunk with every A episode deleted (`make_pruned_branch`, line 685). `savings_read` (735) and `savings_table` (780) compute G, the mean log-odds of A minus B after night 1, hippocampus-off. The null-subtracted version subtracts the both-off arm.
- **Registered bars**: G>0 on 5/6 seeds, pooled p<0.05, valid only if P0 is valid (`bars_B.md:48`).
- **v2 test result**: UNDEFINED. The numbers it would give are G_null_sub mean 0.007 with 3/6 seeds positive (`bars_B.md:49-54`).
- **Supporting pieces**: `brain/eval/life_age_ladder.py` and `life_ladder.py` (P0 age ladder), `life_bars.py`, `life_bars_null.py` (null and decoy rates), and `life_compare.py`. Savings was only ever read on the tiny-demo `fi` family in the old track.
- **Gap**: there is no savings measure for a brain that has been made to forget (F1 or SHY). `PREREQUISITES.md:181` marks Lifelong learning NOT-READY.

**Bottom line**: three things combine to hide forgetting. The slept signal for a told-once fact sits near the never-told floor from night 1, which is a floor effect, not retention. Every fetch (wrong ones included) re-boosts strength and resets the decay clock. No store turnover exists. The lowest-cost untried levers are F1 turnover (designed, unbuilt), M-use `USE_GATE` (built, OFF), and `replay_strengthen` (built, gated). Of these, only F1 was designed specifically to make P0 valid.
