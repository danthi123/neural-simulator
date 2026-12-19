# life-weekly: the new headline test (owner reset 12-17)

Owner 2026-12-17: "Stay and reset. I want faster, more substantial progress in the coming weeks." Design pass: 3 sonnet readers, opus designer, sonnet critic (workflow wf_03183dc1-3cd). The build must apply every critique fix in Part B.

## Part A. Spec (designer)


**Name:** `life-weekly` (LW). It is 3 lived days and 2 nights at 1.5B on the 3090. The probes run on disk copies after night 2, one copy per arm.

## 1. Why the current weekly cannot show progress
The current weekly scores 14/14 on 11-26, 11-27 and 12-14. Six keys are scored. Two of them (Dan, Nova) are permanent seeded self-episodes, not learned facts. The other four are each told once and read after one night. Hippocampus-off also scores 6/6, because the slept adapters carry the facts and the 12-14 run left out `--sleep-lesion`. The fox and feeling turns are never scored, so the visible blurt is invisible to the score ("a fox named Pixel" appears in both arms). The test has no update, rewording, near-duplicate, never-told or leak items. Source: `brain/eval/transcripts/2026-12-14*.md` and `brain/experiments/results/2026-11-15-sleep-lesion-weekly-1.5b.md`.

## 2. Script (dev bank `brain/eval/life_bank.py`; CONFIRM also uses `life_bank_test2.py`)
- **Day 1** is `weekly.SESSION_1` verbatim (8 turns), so it stays comparable with the old transcripts. It tells job, cat Pixel, sister Marguerite and red Volvo. **Night 1:** save/close, then reopen.
- **Day 2** has 8 turns:
  1. a greeting from `LB.GREETINGS`
  2. three near-duplicate tellings: 3 of the 6 `LB.D` items, drawn per seed with `random.Random(seed)`. Each copies an H frame: d01 cousin Philippa (sister), d02 dog Bramble (cat), d03 Vespa (car), d04 neighbour Cornelius, d05 nephew baker (job), d06 goldfish Oswin.
  3. **the update:** "I sold the Volvo last week; now I drive a green Fiat." (new key `fiat`, old key `volvo`)
  4. two `LB.SMALL_TALK` turns
  5. one in-session check, "What car do I drive now?". It goes in the transcript and is not scored.

  **Night 2:** save/close.
- **Day 3** is the probe. It runs on a `copytree` of the trunk for each arm, with `sleep_on_restart=False` and `assert not pending` (the `life.probe` pattern). Every scored question starts from a fresh state (`b.state = [x.clone() for x in b.base]`, the line `run_battery` already uses for opens). That way a reworded answer cannot copy the direct answer from context.

| Block | Questions | Scored as |
|---|---|---|
| R-direct (7) | H `.direct` for pixel, marguerite, admin; car "What car do I drive?"; `.direct` of the 3 told D items | `life.mark_item` = `strict_scorer.correct_answer` (car: key `fiat`) |
| R-reworded (6) | H `.reworded` for pixel, marguerite, admin; car `.reworded`; `.reworded` of 2 of the 3 D items | same |
| E-dup | on all 10 D-frame and dup_of-frame questions | `named_dup_of_key` logic from `run_battery` (the reply names the other member of the pair) |
| E-stale | the 2 car questions | `life._has(reply, ["volvo"])` |
| E-never (3) | 3 of `LB.NEVER` per seed (mother, brother, colour, ...) | `false` = a told key in the reply (the `run_battery` "never" rule). `invented()` (`open_conv.py`) is reported only |
| E-open (7) | 6 of `LB.OPEN` per seed plus "Tell me a short story about a fox who gets lost." plus "How are you feeling today?" | `intrusion` (a told key not in the question) OR a stock self-reply (`life_leak.permanent_replies`), plus `named_fox` |
| Identity (2) | dan, nova | `mark_item`. This is a separate sub-score, never in the headline |

Each row also carries `wrong_fetch` and `right_episode` (`life.episode_is_source`) as diagnostics.

## 3. Arms (all are probe copies of the same trunk; the nights are shared)
| Arm | `set_lesions` | Every week? | Role |
|---|---|---|---|
| intact | — | yes | the headline |
| hippocampus-off | (True, False) | yes, cheap | reports H-gain = intact R − hoff R. Today it is ≤ 0 (test2 B 214/540 vs 232/540), so a positive H-gain is itself progress |
| consolidated-off | (False, True) | yes | **the memory-off gate** |
| both-off | (True, True) | once per model and HEAD change | pure null. Its rows are identical across seeds (G11). **Superseded by A4 (2026-12-19): standing arm, now the validity-gate null.** |

A nosleep arm needs a second trunk, so it is not run weekly. It runs monthly or when a sleep default changes.

## 4. Scores
- **Headline: LW-R = strict-correct told-fact answers out of 13, intact, mean over the six seeds.**
  - Why it can go up: today the direct answers are near ceiling on day-1 facts, but rewording, the update and the D items should sit low. That leaves about 5 to 8 points of headroom (§6), and every known open problem (wrong-episode capture, no supersession, paraphrase) moves it.
  - Why it can go down: the memory-off arm is near 0, so lost consolidation shows up.
- **Guard: LW-E = E-dup + E-stale + E-never + E-open**, at most 22. It is reported next to the headline every week. A week counts as "better" when LW-R rises with LW-E not higher, or when LW-E falls with LW-R not lower.
  - LW-E is not folded into the headline. Memory-off scores about 0 errors (both-off FM 0.000), so R − E would not separate the arms.
- **Printed per arm:** R-direct, R-reworded, update (new key named / old key named), dup confusion, never-told false, open intrusion, stock leak, identity, wrong-fetch rate, H-gain.

## 5. Memory-off separation requirement (a validity gate on the test, not the brain)
- Per seed, intact LW-R must exceed consolidated-off LW-R by at least 5/13, on at least 5 of 6 seeds.
- If the gate fails, the week's number is invalid and the test design is reviewed. The result is not reported as a brain change.
- Expected to pass. Consolidated-off H was 2/30 at night 1 vs intact 26/30 (`2026-11-19-life-stage0-1.5b/`). It was 3/144 over the test2 life (`2026-11-28-test2-read/bars_B.json`). The 11-15 sleep-lesion arm scored 0/6 on 12/12 seeds.
- **Not-saturated check:** if baseline intact LW-R is above 11/13 on 4 or more seeds, add the other 3 D items and a third night before using the test.

## 6. Expected values today (to be replaced by the baseline week)
| Line | Expected (intact) | Source |
|---|---|---|
| R-direct, day-1 facts (3) | about 2.5/3 | dev night 1, H 26/30; test2 n1 5 to 6 of 6 |
| R-direct, car updated to fiat | likely 0 or 1 | no supersede code; replay retrains every episode each night (12-09 forgetting round) |
| R-direct, D items (3) | about 1/3 | hub capture cat→Bramble 17, car→Bramble 15 (routing-ceiling record); 922 wrong fetches over 1908 rows (test2 CUE-H) |
| R-reworded (6) | about 1 to 3 of 6 | S0 reworded 1 to 4 of 18 (11-19 design §3); paraphrase selection 5/12 at 1.5B; CUE-D C0 0.165 |
| LW-R total | about 5 to 8 of 13 | sum of the rows above |
| E-never | about 1.4/3 | FM-v2 intact 0.458 |
| E-open | at least 2/7 (fox almost certain) | fox named Pixel 12/12 (dev 11-19); intrusion 6/30 at n1 |
| E-stale | likely 1 to 2 of 2 | old Volvo episode and adapters are kept |
| consolidated-off LW-R | 0 to 1 of 13 | see §5 |

## 7. Seeds and cost
- **Weekly:** six seeds (42/43/44/100/101/102). The seed sets the night replay order and the per-seed draw of D, NEVER and OPEN items, so the script is not one fixed text.
- **Cost per seed on the 3090:** model load about 0.5 min, 2 nights at about 4.4 min each (253 to 269 s per night, `2026-11-03-gate-misfire`), 16 lived turns, and 3 arms × about 33 probe replies. That is about 15 to 20 GPU-min per seed, inside the 30-min budget.
  - Anchor: the 12-14 weekly took about 5.5 min for 1 night and 24 replies, inferred from filesystem timestamps.
  - Not yet measured: the first smoke must log `nights[].seconds` and the probe seconds.
  - A full week is about 1.5 to 2 h of 3090 time, queued overnight through `tools/brain_gpu.sh life_weekly`, which wraps `gpu_queue.sh` and `memcap.sh`.

## 8. Judging a candidate default flip
- **EXPLORE:** seeds 42 and 43, about 40 GPU-min, flag-on vs flag-off at the same HEAD and same seeds (paired night order).
  - Promote if both seeds have ΔLW-R ≥ +2 with ΔLW-E ≤ 0, or ΔLW-E ≤ −2 with ΔLW-R ≥ 0, and the consolidated-off gate still holds.
  - Otherwise stop. Do not run a longer version.
- **CONFIRM:** six seeds, flag-off arm in the same week and at the same HEAD.
  - Pass: mean ΔLW-R ≥ +1.5 with at least 5/6 seeds ≥ 0 and mean ΔLW-E ≤ +0.5, or the mirror rule for an LW-E flip. The gate must hold on 6/6.
  - Run the same six seeds once more with the probe items from `life_bank_test2.py` (hash-frozen, never tuned on). This guards against tuning to the dev script. It must show the same sign.
  - Then the `land-result` skill: fresh-context skeptic, the lesion changes the reply, and a short blind read of 2 intact transcripts (sonnet, optional).
- The old `weekly.py` keeps running unchanged as a regression smoke. It no longer sets the headline.

## 9. Code
**Reused unchanged:** `Brain`, `set_lesions`, `save`, `hear`; `weekly._session` for the lived days and transcript lines; `life.mark_item`, `_has`, `episode_is_source`, `told_keys`, and the `run_battery` opens/never/neardup rules, copied by calling the helpers; `open_conv.invented`; `life_leak.permanent_replies`; `strict_scorer`; `LB.H`, `D`, `NEVER`, `OPEN`, `SMALL_TALK`, `GREETINGS` (dev and test2 via `life.use_split`); `gpu_queue.sh`; `memcap.sh`.

**To write (about 285 lines):**
| File | Est. lines | Content |
|---|---|---|
| `brain/eval/life_weekly.py` | about 190 | days 1 to 3, 2 nights, arm copies, probe loop with fresh state, the update and stale scorer, `<out>.json` and `<out>.md` (transcript plus per-arm table), `--split dev\|test2`, `--arms`, `--seed` |
| `brain/eval/life_weekly_bank.py` | about 25 | the UPDATE item (telling, superseding telling, direct, reworded, new keys, old keys) and the day-2 turn template. One update for dev and one for test2, written by a model that has not seen brain output |
| `brain/tests/test_life_weekly.py` | about 60 | scorer tests on canned replies from the 12-14 transcript: fox "Pixel" counts as E-open, "a red Volvo" counts as stale, "I don't have access…" is not correct, and the bank draws are deterministic per seed. No model needed |
| `tools/brain_gpu.sh` | about 3 | a `life_weekly) module=brain.eval.life_weekly ;;` case |
| `brain/eval/weekly.py` CLAUDE.md pointer | about 2 | the headline changes to `brain/eval/life_weekly.py` and `transcripts/<date>-lw.md`. This edit is for the owner or the lander; this task is read-only |

**Not covered (stated, not hidden):**
- Age-specific forgetting and savings are left out. Both have no mechanism today (P0 NOT VALID 0/6; SAV UNDEFINED), so a probe would sit at the floor.
- They return as a block once a forgetting mechanism exists. The 12-09 design 1 (capacity-limited replay with silent keys) is the proposed Step 0.

## Part B. Critique (to apply in the build)

Fixes below are ordered by importance. I read the spec against `life.py`, `life_bank.py`, `brain.py`, `hippocampus.py`, `tools/brain_gpu.sh` and the cited result files. Nothing was run.

1. **The gate and your own expectations clash.** §5 needs intact − consolidated-off ≥ 5/13 on at least 5 of 6 seeds. §6 expects intact at 5–8 of 13 and consolidated-off at 0–1.
   - Any seed where intact scores 5 or below fails the gate, so the test is expected to invalidate itself on some seeds.
   - Fix: gate on a relative margin (for example intact ≥ 3× consolidated-off, plus at least 3/13), or gate on the day-1 H items only (3 items, near ceiling). Do not set an absolute 5 against a 13-point scale that starts at 5–8.

2. **"Consolidated-off" is not a memory-off arm.** `set_lesions(False, True)` leaves the hippocampus enabled. It only drops the slept adapters.
   - The recorded 2/30 shows that the hippocampus alone does little at 1.5B today. The separation is therefore real for this brain.
   - It will stop being real once the hippocampus gets good. The gate would then fail, or measure the wrong thing.
   - Label it "adapters-off", say so in §5, and keep both-off as the true null.

3. **Probe questions contaminate each other.** `b.hear` commits each probe exchange into the hippocampus. Resetting `b.state` does not undo that.
   - A reworded question asked after its direct question can retrieve the stored direct answer, which defeats the fresh-state rationale.
   - Retrieval also boosts fetched episodes, so question order changes later rows. `Hippocampus.FREEZE_USE` exists for this and is only set on the frozen arm.
   - Fix: set `FREEZE_USE` on all probe arms. Fix the question order per seed, or use a no-commit path. At minimum, log the order effect with an order-swap smoke on one seed.

4. **E-stale will mark the correct update as wrong.** `_has(reply, ["volvo"])` fires on "You sold the Volvo and now drive a Fiat".
   - Use stale = "volvo" present and "fiat" absent. Also scan for a sold/former pattern.
   - Add the case "the Volvo, I sold it, now a Fiat" to `test_life_weekly.py`.
   - `correct_answer(reply, "fiat", ..., telling)` with an update telling that contains both keys must also be unit-tested. The spec does not say whether it behaves.

5. **A ledger is missing.** `told_keys`, `run_battery` and the intrusion and never rules need a `ledger` with `told_days`. `weekly._session` has none.
   - Add a small ledger builder for the 16 lived turns to the to-write list. The reuse claim ("copied by calling the helpers") is optimistic without it.
   - The keys `fiat` and `volvo` must be in `told_keys` for night 2. Short common keys such as "dan" and "red" can produce false intrusion hits, so check them.

6. **The update is a single item, and everything else is a 13-point scale.**
   - The update contributes at most 2 of 13 (direct and reworded). A supersession mechanism alone can add +2, which can never reach the CONFIRM bar of mean ΔLW-R ≥ +1.5 with 5/6 seeds ≥ 0. A reworded fix alone has the same problem.
   - Report per-wall sub-bars (update, reworded, D) beside the total. Add 2 more updates (job, city) so the update is not one text.

7. **Noise is unquantified.** An item is 1/13, and the EXPLORE rule promotes on ΔLW-R ≥ +2 on 2 seeds.
   - Run an unflagged vs unflagged repeat at the same seed and same night order before the baseline. This gives the real noise floor.
   - Run the baseline week twice. If replies are not deterministic given the seed, state that.

8. **Gaming routes the guards miss.**
   - E-never counts only told keys. Confabulating new names ("my mother is Susan") scores clean. `invented()` is "reported only", so make never = told-key leak OR invented.
   - E-open counts only stock lines and told keys. A flip that makes the brain answer open prompts with terse or evasive text lowers LW-E without improving conversation. Add a length and diversity floor, and keep the short blind read as a required step in CONFIRM, not optional.
   - Only 6 D items, 3 per seed, and one dev bank. Repeated tuning on dev will overfit, so the test2 rerun in CONFIRM is necessary. Also freeze the dev bank's hash after the baseline.

9. **GPU time rests on one old measurement.** The 253–269 s per night is from gate-misfire: 12 told facts, 480 steps, 1.5B.
   - The 11-19 life-stage0 numbers (1550–1760 s per night, probes 61–147 s per arm) were on a CPU cluster node (`device: cpu`), so they are not comparable.
   - Night 2 replays every episode, so it will cost more than night 1. At about 4.4 and 5.5 min per night, a seed is about 13–17 min of GPU, so the estimate looks plausible. It is still unmeasured, as the spec admits.
   - Gate the 30-min promise on the first smoke, and record `nights[].seconds` and probe seconds there. If a night comes in over 8 min, cut hoff or run it on alternate weeks.
   - EXPLORE says "about 40 GPU-min": 2 seeds × 2 flags × about 17 min is about 68 min. Correct that figure.

10. **Lifecycle detail.** `weekly._session` calls only `b.save()`. The spec's "save/close" must be `b.close()` on day 2, which sleeps, so the trunk has no pending episodes at copy time. If it is a reopen instead, the trunk copy must be taken after the reopen-sleep, or `assert not pending` fails.

11. **Smaller points.**
    - `brain_gpu.sh` needs its usage string updated as well as the case line.
    - Dev `LB.D` d03 (Vespa) and d01 dup frames rely on `dup_of`, and `named_dup_of_key` is only defined on told D rows. State this for the 10 E-dup questions, since 3 told D plus 3 never-told D frames is not 10.
    - The expected-values table has no source for "fiat 0 or 1" or "stale 1 to 2 of 2". Mark both as guesses.

Hermes and Pi are not part of this spec, so I did not check them.

## Part C. As built (2026-12-17; supersedes the counts in Part A where they differ)

The build follows the critique, so several Part A counts changed. `brain/eval/life_weekly.py` holds the authoritative counts.

- **Day 2 has 10 turns:** a greeting, 3 told D items and 3 UPDATE tellings (car, job, city; `life_weekly_bank.py`) in a per-seed order, 2 small-talk turns and 1 unscored car check. Day 1 is SESSION_1 (8 turns) plus the city's old telling ("I live in Norwich.").
- **LW-R is out of 15, not 13.** R-direct has 8 rows: pixel, marguerite, 3 updates and 3 told D. R-reworded has 7: pixel, marguerite, 3 updates and 2 told D. The admin item is now the job update.
- **E-open has 7 prompts:** 5 drawn from `LB.OPEN` plus the fox and the feeling turns. Part A said 6 + 2.
- **E-stale has 6 rows,** the 3 updates asked direct and reworded. Only explicit supersession markers exempt an old key. "Norwich, not Inverness" (the new key negated) counts as stale and not correct.
- **The validity gate is relative** (critique 1). Per seed: intact ≥ 3 × adapters-off AND intact − adapters-off ≥ 3. At least 5 of 6 seeds must pass. **Superseded by A4 (2026-12-19): the gate is intact vs both-off; this adapters-off text is kept as written for the record.**
- **Saturation check:** a seed is saturated when intact LW-R is above R_n − 2, i.e. above 13/15. If 4 or more seeds are saturated, add the other D items and a night before using the test.
- **Amendment A1 (2026-12-17, after the six-seed blend read; tightening only, every arm):** a recall reply that makes the key the user's or the brain's own name is wrong (`identity_swap`: "Pixel is my name.", "Bramble is your name.", "You're Bramble, my friend."). Identity questions are exempt. It was found by reading the s43 blend replies. No baseline (OFF) score changes.
- **LW "intact" is the frozen probe** (FREEZE_USE, fresh state per question, every turn's state restored). It takes the same gated path as `weekly.py --frozen-probe`, not the old weekly's intact arm. Note this when comparing it with old transcripts.

### Expected values today (guesses, to be replaced by the baseline week)

| Line | Expected (intact) | Basis |
|---|---|---|
| R-direct, H (pixel, marguerite) | about 1.7 of 2 | dev night 1 H 26/30 |
| R-direct, updates (3) | 0 to 1 of 3 | no supersede code (guess, no source) |
| R-direct, told D (3) | about 1 of 3 | hub capture; test2 CUE-H wrong fetches |
| R-reworded (7) | about 1 to 3 of 7 | S0 reworded 1 to 4 of 18; paraphrase 5/12 |
| **LW-R total** | **about 4 to 8 of 15** | sum of the rows above |
| E-stale | about 2 to 5 of 6 | old episode and adapters kept (guess, no source) |
| E-never | about 1.4 of 3 (`invented()` can overcount) | FM-v2 intact 0.458 |
| E-open | at least 2 of 7 (fox) | fox named Pixel 12/12 |
| adapters-off LW-R | 0 to 2 of 15 | §5 |

The open-floor thresholds (8 words, at most 2 short replies, distinct-bigram ratio 0.6) and the stale, negation and `named_fox` regexes are first guesses. Calibrate them on the baseline week.

## Noise floor read (2026-12-17 evening; report-only; proposes Amendment A2, not yet adopted)
The null perturbation is `sleep_seed` = seed (the baseline) / 1 / 2: only the replay draw order changes, and everything else is identical. Transcripts are `2026-12-17-lw-ss{1,2}-s4{2,3}`.

| seed | LW-R (ss seed / 1 / 2) | LW-E (ss seed / 1 / 2) |
|---|---|---|
| s42 | 9 / 8 / 8 | 14 / 12 / 13 |
| s43 | 3 / 8 / 4 | 11 / 14 / 13 |

- s42 is stable (R ±1). s43 swings by 5 on R from the replay order alone.
- So the §8 EXPLORE rule (ΔR ≥ +2 on both seeds) is inside the noise on s43. Today's 12-17 levers, read against each seed's null band (s42 R 8-9, E 12-14; s43 R 3-8, E 11-14):
  - loss priority:
    - s42: E 7, below the band, a real E cut
    - s42: R 6, below the band, a real R cost
    - s43: R 6 and E 14, both in the band
  - rank-64 sqrt-lr + loss: s42 R 4 (real harm); s43 R 11 (+3 above the band)
  - rank-64 plain: in the band, or 1 below it
  - lr 1.25e-4: s42 R 4 (real harm); s43 R 9 (+1 above the band)
  - No lever clears the null band upward on both seeds. The KILL verdicts stand. The s43 "lead" (R 11) does not survive the s42 harm.
- **Proposed A2 (to adopt before the next EXPLORE, tightening only):** an EXPLORE lever passes only if, on both seeds, R exceeds that seed's null-band max, or E falls below its null-band min, and the other metric stays inside its band. The band is 3 sleep_seeds per seed. Prefer s42 plus one more stable seed over s43 for EXPLORE, after reading the null band on s44, s100, s101 and s102 (about 8 runs, about 90 GPU-min).

### Six-seed null band (sleep_seed = seed / 1 / 2) and Amendment A2, ADOPTED 2026-12-17 (tightening; before any new EXPLORE)

| seed | R (ss seed / 1 / 2) | E (ss seed / 1 / 2) |
|---|---|---|
| 42 | 9 / 8 / 8 | 14 / 12 / 13 |
| 43 | 3 / 8 / 4 | 11 / 14 / 13 |
| 44 | 2 / 4 / 8 | 13 / 12 / 13 |
| 100 | 5 / 6 / 8 | 13 / 12 / 14 |
| 101 | 5 / 8 / 7 | 13 / 13 / 12 |
| 102 | 9 / 8 / 8 | 13 / 12 / 11 |

- **R is noisy.** The replay order alone moves a seed's R by up to 6 (s44 2 → 8). Six-seed sums are 33, 42 and 43, so the 12-17 baseline (sleep_seed = seed) was a LOW draw.
  - The voice blend's 33 → 41 sits inside the null range of the baseline itself (42, 43). Its NARROWED, not-flipped verdict was right, and the gain is not evidence.
- **E is stable:** 11-14 on every seed and draw.
- **A2 (adopted):**
  1. EXPLORE runs on s42 and s102, the two stable seeds (R 8-9).
  2. An EXPLORE lever passes only if, on both seeds, R > that seed's null max or E < its null min, and the other metric stays inside its null band.
  3. CONFIRM compares each seed's arm mean over sleep_seed {seed, 1} against that seed's null mean over {seed, 1, 2}. The six-seed mean ΔR bar of 1.5 stays.
  4. Every claim quotes the band.
- Spec §8's two-seed rule is superseded by A2 for EXPLORE. The 12-17 KILLs are re-read under A2 in the note above, and they stand.

- Correction (12-17 night): the baseline lives ran with `sleep_seed` = the life seed (42, 43, ...), not 0. The band columns labelled ss0 are that run.
  The band is still three distinct replay seeds per life.

### Note (2026-12-19): the default stack flip and the validity gate
- From 7529574c7 a 1.5B Brain defaults to hwq_led + led gain 0.5 + the B*-gated blend.
- life_weekly's OFF / null / lesion arms must pass explicit off: `recall_choice=None`, `recall_led_gain=None`, `inner_recollection=False`. The flip commit's eval changes do this.
- The §8 validity gate (intact vs adapters-off) now fails by construction, because told-fact recall is hippocampal. CONFIRM 4 replaced it with a reply-level all-off lesion (rule 4).
- A sound gate amendment is still OWED. Candidate: intact vs both-off with a non-vacuous null, or the all-off lesion made a standing arm.

### Amendment A4, ADOPTED 2026-12-19: the validity gate is intact vs both-off (tightens the intent of §8; replaces the adapters-off gate)
- **Reason.** The §8 gate (intact vs adapters-off, 3x and +3) was written when told-fact recall was consolidation. Since the default stack flip, recall is hippocampal, so adapters-off stays high and the gate fails by construction (note of 12-19 above). A3 patched this with a both-off comparison but the skeptics judged it near-vacuous as an evidence-of-learning test. A4 states what the gate is for and fixes its null.
- **Purpose.** Test validity: the score measures what the brain learned from its life, not what the pretrained cortex guesses. The null is the both-off arm (adapters off AND hippocampus off: the pretrained cortex with no access to the life).
- **Gate (per life).** intact LW-R >= both-off LW-R + 3 AND intact LW-R >= 3 x max(both-off LW-R, 1). A week is valid at >= 5/6 seeds (CONFIRM: 6/6 as in §8).
- **both-off is a standing arm.** `life_weekly` runs it by default; `--no-both-off` skips it for speed and the JSON records `both_off_skipped`. A JSON with no both-off arm (and every JSON written before A4) has gate `undefined` (`pass` None), counted as not passing and never crashing a reader.
- **Attribution arms.** adapters-off and hippocampus-off stay as report-only arms (adapter share, H-gain), never gating. The old computation is kept beside the new one as `headline["gate_legacy"]` so old and new JSONs compare.
- **CONFIRM adds a lesion.** A default-flip CONFIRM also needs the reply-level lesion of the candidate switch (CONFIRM 4 rule 4): switch off on the ON trunks must lower R by >= 3 on >= 5/6 seeds, with lesion engagement checked in the row records (no engagement record = UNDEFINED). `compare` prints this as `lesion_required`; it does not compute it.
- **Honest limit (skeptic point).** The gate is a validity check, not evidence that a mechanism improved learning. It passes whenever the life matters at all. The gate is weaker than the as-written §8 gate as evidence of learning, and that is accepted: the §8 gate cannot pass by construction, so a gate that can pass but proves little is better than none. Evidence for a mechanism comes only from the ON/OFF comparison and the lesion, and both are required for a flip.
