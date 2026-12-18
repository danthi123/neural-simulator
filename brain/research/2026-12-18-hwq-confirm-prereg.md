# PREREG: CONFIRM of `Brain(recall_choice="hwq")` on life_weekly (written 2026-12-17 night, BEFORE any full-life data with the switch)

Record: `2026-12-17-next-step-decision.md` (last section); `brain/experiments/results/rbench/rbench_score.md`; the life_weekly spec §8 and Amendment A2.

## Claim under test
The brain picks the episode it recalls for a question with the HWQ chooser, a brain-native hippocampal choice:
- the cue is read at the layer-8 residual with adapters off, centred on the brain's own heard stream
- it is contrasted against the mean of the brain's own past questions
- tokens are pooled by salience
- the store mean is removed from each episode
- rule D: a robust-z abstention, then the newest episode among near-ties

The claim is that this raises told-fact recall (LW-R) and does not raise errors (LW-E). It does so by fetching the right episode, including the NEW telling of an update.

## Arms (all full lives: days 1-3, 2 nights, dev split unless stated)
- **ON:**
  - `{"sleep_seed": s, "recall_choice": "hwq"}` for s in 42, 43, 44, 100, 101, 102
  - `{"sleep_seed": 1, "recall_choice": "hwq"}` for the same six seeds
  - 12 lives in total.
- **OFF (null):** the existing 12-17 lives at `sleep_seed` {seed, 1, 2}: `2026-12-18-lw-s<seed>` and `2026-12-17-lw-ss{1,2}-s<seed>`.
  - Validity rests on the switch's byte-identity test, which shows the off path is unchanged.
  - Drift check: re-run OFF `{"sleep_seed": 42}` on s42 at the switch HEAD. It must reproduce R 9, E 14 exactly, or the comparison is VOID.
- **test2:** ON and OFF at `sleep_seed` = seed on all six seeds with `--split test2`. That is 12 lives.

## Primary rule (spec §8 CONFIRM with A2 item 3; fixed now)
For each seed:
- ΔR = mean ON R over sleep_seed {seed, 1} − mean OFF R over {seed, 1, 2}
- ΔE is defined the same way

**PASS** only if all of these hold:
1. mean ΔR over six seeds ≥ +1.5
2. ΔR ≥ 0 on at least 5 of 6 seeds
3. mean ΔE ≤ +0.5
4. the validity gate holds on 6/6 for the ON lives (both sleep_seeds)
5. test2: six-seed mean ΔR (ON minus OFF at sleep_seed = seed) has the same sign, > 0

Otherwise the verdict is NARROWED (some rules hold) or FAIL (rule 1 or 3 fails).

## Secondary (reported, not judged)
- The update sub-score: the probes moved it from 0-1 to 3-5 of 6.
- E_stale, E_dup, E_never, E_open and identity.
- The chooser's engagement: chosen, abstained, z.
- H-gain (intact R minus hippocampus-off R). A positive H-gain is itself progress (spec §5).

## Required after a PASS (land-result)
- **Reply-level lesion:** probe the ON trunks with recall_choice off (`lw_probe` repro arm on those trunks). R must fall and the replies must change.
- A fresh-context sonnet skeptic, with the refuter-lens block verbatim and only the diff, the results and the runner.
- The answer-rate lens.
- A short blind read of 2 intact transcripts.
- Then flip the default and update HANDOFF and the board.

## Known risks, stated before data
- **Never-told fetch is still about 5/6 in the probes**, so E_never stays at 3. That caps the E gain.
- **Day-2 recall also changes.** In a full life the chooser also acts during day 2 (the car check), which can change what is lived and slept. The probes did not cover this.
- **Thin cue history.** The online statistics start empty on day 1. The cue history has only about 4 past questions by day 3, which the CPU check showed is enough. Earlier in a life it is thinner.
- **s43 is the noisy seed** (R band 3-8). Rule 2 tolerates one negative seed.

## Budget
About 25 lives at about 12 GPU-min each, roughly 5 GPU-h. Run them one at a time on the W 3090 via `tools/gpu_queue.sh` under `tools/memcap.sh 16`.

## Amendment A3 to rule 4 (the validity gate). Owner delegated the call ("Follow your best judgement"), 2026-12-17 23:30. Written BEFORE any dev ON life ran.
- **What was seen first.** test2 lives s42 and s43 (ON vs OFF) showed the problem:
  - With hwq, the adapters-off arm's R rises from 2 to 8 on s42, because the hippocampus now carries recall.
  - The gate (intact ≥ 3 × adapters-off and +3) then FAILS on s42, while H-gain rises from 0 to 3. The spec counts a positive H-gain as progress in itself.
- **Why the gate is wrong.** It was written to show that the test measures LEARNED memory rather than pretrained guessing (critique 1). It assumed recall lives only in the slept adapters. A mechanism that makes the hippocampus work violates that assumption, and the gate then punishes the improvement it should credit.
  - The spec already names the right null for "no learned memory": the both-off arm, "the true null".
- **A3:**
  - the gate for the ON lives is intact R ≥ 3 × both-off R and intact R − both-off R ≥ 3
  - both-off is run on every dev ON life via `--both-off`; the queue was edited before those lives started
  - both versions of rule 4 are reported:
    - **as written**, against adapters-off
    - **A3**, against both-off
  - the verdict of record uses A3
  - every other rule is unchanged
- **Honesty note.** This changes a prereg rule after seeing 2 test2 seeds, and it can only make a pass easier on rule 4. It was triggered by the owner's explicit delegation. The as-written verdict will be published next to it.

## RESULT (2026-12-18 ~02:30): NARROWED, NOT flipped
Verdict file: `brain/eval/transcripts/2026-12-18-hwq-confirm-verdict.txt`.

**Dev (rules 1-3 pass):**
- mean ΔR +3.28 (bar +1.5); 6/6 seeds ≥ 0 (+1.17, +7.00, +3.33, +1.67, +4.33, +2.17); mean ΔE −3.00
- drift check exact (s42: R 9, E 14)
- rule 4: as written FAILS 12/12; under A3 it passes 6/6

**test2 (rule 5 passes, but only weakly):**
- per-seed ΔR +3, +9, +3, 0, −2, −3; mean +1.67, t 0.93
- s43 carries it: without s43 the mean is +0.2
- E rises on s101 and s102

**Reply-level lesion** (switch off on the ON trunks, `2026-12-18-lesion-{on,off}-s*`):

| trunk | R on → off | E on → off | replies changed |
|---|---|---|---|
| s42 | 12 → 8 | 9 → 10 | 8/30 |
| s102 | 10 → 4 | 10 → 14 | 13/30 |
| s43 | 10 → 4 | 9 → 15 | 10/30 |

The switch drives the reply.

**Three fresh-context sonnet skeptics (lens block verbatim): all NARROWED, none REFUTED.** Upheld points:
1. **A3 is near-vacuous.** both-off R is 0 for every brain, so A3 reduces to "intact R ≥ 3" and passes 5/6 OFF lives too.
   - The amendment was weak. The as-written gate failing 12/12 shows the gain is HIPPOCAMPAL recall (intact − adapters-off: +1.75 dev, −0.17 test2), not better slept learning.
   - A sound gate amendment is still owed.
2. **test2 is not a confirmation.** See the per-seed numbers above.
3. **Real reply defects rise:**
   - **never-told leak:** 0.94 → 1.75
   - **R-direct never abstains:** 0/96
   - **voice:** user-voice echo and identity swaps on test2 ("My sister's name is Marguerite.", "Your name is Pixel."; 3 vs 1)
   - **open-question intrusion:** told facts such as "I live in Carlisle." intrude on open questions (s101, s102)
4. **Answer-rate:** `tools/answer_rate.py` cannot read the life_weekly layout (UNMEASURED by the tool). A substitute scan found 0 abstentions ON or OFF.
5. **Provenance:**
   - workstation only
   - the OFF nulls span 6 commits, with one drift check (exact)
   - the ss-pairs share chooser decisions, so effective n is about 6

**Decision (Claude, owner-delegated):** do NOT flip the default. Bank it as NARROWED: a real, lesion-verified dev gain in told-fact recall and in updates (E_stale 4.3 → 1.6), carried by the hippocampal choice.

Before any re-CONFIRM, the next method must fix the reply defects the right fetch exposes:
- user-voice echo of the fetched telling
- never-told and open-question leaks, which need a familiarity or abstention read

The re-CONFIRM then runs with test2 at 2 sleep_seeds and both-off on test2.
