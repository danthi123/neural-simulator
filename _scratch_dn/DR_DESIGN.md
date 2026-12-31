# DR design: mixed dream night (rebuilt adapters = deduped dream distillation + the store's own episode replay)

Written 2026-12-31, BEFORE any data of this mode. Design only, nothing built or run. Bars: `DR_BARS.md` (same commit).
Inputs: `DR_DIAG.md` (835d2aa27), `DR_RECORD.md` (37048400e), `RESULTS.md` (DD PARTIAL; V5 headline defined, 22756808d),
`DEDUP_BARS.md`, `_scratch_br/{ANALYSIS,RANK}.md`, `brain/dream_nights.py`, `brain/sleep.py`, `brain/brain.py` `sleep` / `_frame_bind_episodes`.
EXPLORE, seed 42, one 3090. Not a generalization claim.

## 1. The one method
**MX = `Brain(dream_nights='rebuild_mix')`.** Each night is the `rebuild_dedup` night unchanged: the same night context, dreams,
frozen-teacher targets, dedup, bank and rebuild from A re-drawn / B = 0. One change: every one of the 480 training steps adds ONE
episode-replay cross-entropy term. The term is D's default sleep loss, exactly as `brain/sleep.py` computes it for a plain night.
- Replay list: exactly D's list, `[(f"{e.text}\n\n", hippocampus.effective_strength(e, now)) for e in b._night_episodes()]`. That is
  every non-silent stored episode, the permanent self episodes included, weighted by strength.
- Per step: one episode drawn by weight from its OWN RNG fork, `Random(sleep_seed + night + REPLAY_OFFSET)` with REPLAY_OFFSET =
  270000023 (prime, asserted distinct). The dream-item and keep draws are therefore the same as `rebuild_dedup`'s.
- The term is `F.cross_entropy(logits[:-1], ids[1:])` with the adapters on, from the birth state, at weight MIX_REPLAY_WEIGHT = 1.0
  (declared, never tuned).
- Step loss = dream item KL + replay CE + kl_weight x ORDINARY keep KL. The optimizer, lr, steps and 1.5 x night-1 norm cap are unchanged.
- No new buffer. The exemplar store is the hippocampus itself: the bank file holds dream items only and is byte-identical to `rebuild_dedup`'s.

**Conditional second arm, MX-m = `Brain(dream_nights='rebuild_mix_mask')`.** MX, but for a heard telling the replay CE covers only
positions >= its news onset. Eligibility and onset come from D's existing HFC rule (`Brain._frame_bind_episodes` in "mask" mode:
`_news_onsets`, the frozen cortex's surprisal argmax, declared host rule). Ineligible episodes (self episodes, no onset) keep the full CE.
MX-m is queued ONLY on the trigger in `DR_BARS.md` (MX recovers recall but loses the broken cut), so the round stays one arm, about 4.5 h.

Per-night dose: one D night of replay (480 CE draws) plus one DD night of dream distillation, rebuilt every night. No replay/distill
ratio is swept. That sweep is industry-exhausted (`DR_RECORD.md` s3), and the 1:1 ratio is declared here.

## 2. Why this is the cause the diagnosis names (DR_DIAG.md)
- The whole LL-R gap is on wrong-winner items. With a right or value-holding winner, DD passes 7/10 and D 7/10. With a wrong winner,
  DD passes 0/14 and D 4/14 (Conclusion 1-2).
- D's 4 wrong-winner passes are carried by its episode-replay adapters: consolidated-off fails all 4 (Conclusion 3). D's adapters add
  recall to the hippocampus (intact 11 vs consolidated-off 4). DD's do not (7 vs 8).
- The dream bank cannot carry those facts. A probed value is in some teacher reply for 9/24 probes, and only 28 of 2461 DD replies
  (1.1%) hold one. The student reads `User: <dream>` with no context, and almost no dream asks the probe's question (Conclusion 6-7).
  Better target selection (DV-contrast, in flight) draws from this same nearly fact-free pool.
- So the night needs a training target that holds the told value in a position where the input does not already show it. The only
  carrier with evidence is the telling's own tokens under replay CE (D). MX puts exactly that carrier back.
- MX keeps the two things DD changed that the breakage diagnosis names as drivers (`_scratch_br/RANK.md` s2):
  - Accumulation: adapters are rebuilt nightly under the norm cap, so a night carries one night's dose, against D's 11-13 nights
    stacked by cp14.
  - Identical targets: dedup stays, so the hippocampus-off identical-reply share should stay at DD's level.
- Weekly "Emma" (Conclusion 8): the winner was right, and the gain-0.5 silent draft said Emma. D, with episode-replay adapters at the
  same gain and winner, drafted "Marguerite." and B* changed nothing. MX restores that adapter content, so the draft should be right.
  This is a prediction, not a fix of B*.

## 3. Candidates weighed and not picked
| candidate | why not this round |
|---|---|
| Lived-winner gain chosen by adapter family | It acts only where a winner is fetched. Right-winner items already pass equally (DD 7/10 = D 7/10), and dream adapters override only 1/10 at 0.5. A gain cannot add facts the dream adapters do not hold, and the 14 wrong-winner items have no winner to reweight. Cue-licensed and per-turn gain families are KILLED (erm_r, HIL) |
| Teacher targets that must hold the told value when the situation cues it | Needs dreams that ask about the telling. Only 2 question-shaped dreams per arm carry a value, and neither asks the probe's question. Producing question dreams needs a host-English frame (templating) or a new unproven sampler. Choosing among targets is the DV-contrast line, in flight. This stays open as the store-free route for uncued use (record #5) |
| Recall-specific bank slice | There is almost nothing to slice (28/2461 items) |
| Mixed bank with tellings as dream items toward the facts-in-context teacher | The student would read the telling in its prompt. With KL on the reply positions only, the value sits in the input, so nothing is stored. With KL on the telling positions, the in-context teacher copies them, so the target is about one-hot. That is replay CE with extra machinery and the same user-voice positions. MX uses the plain CE, which already has evidence |
| Two adapter sets routed by fetch (#2) | Fetched turns keep D's .361 broken, so it cannot reach DD's cut. It is also two nights of compute |
| F1-nightly control (#3) | It does not recover recall by itself (F1: one night carried R 2 of 4). It is needed only to attribute a CANDIDATE to the dreams, so it is deferred to the six-seed step |

Record check: none of the killed levers (`DR_RECORD.md` s2) is reused.
- Episode replay is D's shipped carrier, not a lever.
- The HFC mask (MX-m only) was KILLED against the day-4 echo, a different defect. It was never scored on LL-R or broken, so that kill
  does not bear on this use, where the mask controls breakage.
- "Exemplars + distillation" is industry plumbing (iCaRL/DER). The claim aimed at is behavioural and unshown here: at night 14, cued
  recall carried by weights (including when the hippocampus misses) together with DD-level unbroken, non-repeating speech.
- Biology: complementary learning systems. Hippocampal replay of the experienced episode, beside recombined dream content, is the
  standard sleep picture. Nothing here is a missing prerequisite at 1.5B. The one stated limit is below.

## 4. Prerequisite and stated limit
D's recall was built by adapters ACCUMULATED over 11-13 nights. MX gives each episode one night's replay dose, rebuilt every night.
An episode told on day 3 still gets about 11 nights of draws (it is replayed every night it is live), but each night's adapters start
from zero. F1 (one fresh night over a 205-episode day-40 store) carried hippocampus-off R 2 against D's 4. At cp14 the store is smaller,
so each episode gets more draws a night, but the dose may still fall short. If it does, that is the verdict falsifier F1 below: a verdict
on one-night rebuilt replay, not on the capability. The 14/24 wrong winners shared by every arm, and the 2 tellings never stored, are a
selection ceiling that MX does not touch.

## 5. Falsifiers (literal, read from the bars' numbers)
- **F1, dose:** M engaged and LL-R intact <= 8 with wrong-winner passes <= 1/14. One-night rebuilt replay does not carry weight-recall.
  Next: an accumulated replay adapter kept beside the rebuilt dream adapter (a #2 shape), not MX-m.
- **F2, user-voice breakage:** L passes and B fails (or G2 fails). The replay positions bring D's breakage back even at one night's
  dose. This triggers MX-m. If MX-m also fails B with L holding, recall and unbroken speech conflict in one rebuilt adapter set at 1.5B
  under replay CE.
- **F3, mechanism:** L passes but M3 fails (intact - consolidated-off < +2, or wrong-winner passes < 2). The gain did not come from the
  adapters. It is noise or a selection change, and it is not credited to MX.
- **F4, weekly draft:** the weekly sister item fails again with the right winner and a wrong B* draft. Then B* blend and selection need
  their own fix (DR_DIAG Conclusion 8), whatever LL-R does.

## 6. Expected numbers (point, range; seed 42, cp14, the same 3 dev lives + weekly)
| measure | DD | D | MX expected | MX-m expected (if run) |
|---|---|---|---|---|
| LL-R intact sum | 7 | 11 | 10 (8-12) | 9 (7-11) |
| LL-R consolidated-off | 8 | 4 | 7-8 | 7-8 |
| LL-R hippocampus-off | 2 | 4 | 3-4 | 2-4 |
| wrong-winner passes (of 14) | 0 | 4 | 3 (2-4) | 2 (1-3) |
| right/value-winner passes (of 10) | 7 | 7 | 7 (6-8) | 7 |
| weekly identity / recall / cross / first-person / invented | 3/4, 5/8, 2, 0, 1 | 4/4, 8/8, 0, 0, 0 | 4/4, 8/8 (7-8), 0, 0, 0 | same |
| broken intact (judged) | .056 | .451 | .22 (.12-.32) | .17 |
| broken hippocampus-off (judged) | .070 | .775 | .35 (.20-.50) | .28 |
| hippocampus-off identical share, max per life | .033 | .100 | <= .05 | <= .05 |
| adapter norm, cp14 night | ~99 | (accumulated) | 120-140 | 110-130 |
| night seconds | ~285 | ~120 | ~380 | ~380 |
Priors (judgment): MX CANDIDATE about .25, PARTIAL about .40 (most likely L pass with B fail, i.e. F2), NULL about .35 (F1).

## 7. Build list (under ~2 h; nothing below is built yet)
1. `brain/dream_nights.py`:
   - Add `MODES += ("rebuild_mix", "rebuild_mix_mask")`, put both in `DEDUP_MODES`, and add `MIX_MODES` and `MASK_MODES`.
   - Add `REPLAY_OFFSET = 270000023` to `OFFSETS` and `MIX_REPLAY_WEIGHT = 1.0`.
   - `run_night` builds the replay list (D's exact list). For the mask mode it takes onsets via a mode argument added to
     `Brain._frame_bind_episodes` (default `self._frame_bind`, so HFC stays byte-identical).
   - `rebuild_and_train(..., replay=None)`: the per-step replay term on the own RNG fork. `None` gives the current code path
     unchanged.
   - Record `rec["mix"] = {mode, n_episodes, steps_with_replay, replay_ce_first, replay_ce_last, eligible, masked_share, top_drawn}`.
2. Add both modes to `brain/eval/life_long.py` `DREAM_MODES` and the `brain/eval/weekly.py` `--dream-nights` choices.
3. Add a `brain/SCAFFOLDS.md` row: the replay list, the weight 1.0 and REPLAY_OFFSET are declared, the mask reuses the HFC onset row,
   cap EXPLORE.
4. Tests in `brain/tests/test_dream_mix.py`:
   - None, "rebuild" and "rebuild_dedup" are byte-identical to the pinned commit.
   - On a 0.1B two-night smoke, `rebuild_mix` writes the same bank and the same item and keep draw sequence as `rebuild_dedup`, while
     its adapters differ.
   - Every step has a replay term.
   - The masked CE has positions >= onset only.
   - Offsets are distinct.
   - The bank is never read awake.
5. Smoke: 0.1B CPU mechanics (3 nights), then a 1.5B one-night smoke on the queue before the lives (ops).
6. Queue lines: `queue_lines_dd.sh`, with only the mode changed to `rebuild_mix`. Homes `brain_data/_mx_*`, out `_scratch_dn/res_mx/`,
   weekly `brain_data/_mx_MXW_s42`. Same reader, `--uu auto`, the four arms, `--keep-cp-copies`, `--night-log`.
GPU: 3 lives x about 1.35 h + weekly about 0.5 h = **about 4.5 h**. This is above the ~3.5 h asked. The excess is the replay term
(about +95 s a night). S0 runs only when the 3090 is idle and is report-only. MX-m adds the same again, and only on its trigger.
