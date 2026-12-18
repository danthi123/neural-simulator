# PREREG 2: CONFIRM of hwq + the B*-gated blend (written 2026-12-18 ~03:15, BEFORE any full-life data of this arm)

Record: `2026-12-18-hwq-confirm-prereg.md` (RESULT: NARROWED), and the probe `2026-12-18-lwprobe-hwqbl-s*`.
- The probe runs hwq vs hwq + blend on the six hwq ON trunks. Intact R goes 12→12, 10→11, 10→10, 7→11, 10→12, 5→10, with E unchanged.
- The blend turns the user-voice echo of the right episode into the brain's own voice (H 1-3/4 → 3-4/4).
- The probe does not cover day 2. In a full life the blend also acts on day-2 turns.

## Arm
`{"sleep_seed": ss, "recall_choice": "hwq", "inner_recollection": {"mode": "blend", "lam": 1.0, "gain": 0.5, "gate": "bstar"}}`
- Both switches stay default OFF.
- The combination is the candidate default.

## Lives (full lives, run one at a time on the W 3090)
- **dev ON:** six seeds × ss {seed, 1}, with `--both-off`. That is 12 lives.
- **dev OFF null:** the existing lives at ss {seed, 1, 2}. The 12-18 drift check reproduced exactly.
- **test2 ON:** six seeds × ss {seed, 1}, with `--both-off`. That is 12 lives.
- **test2 OFF:** the existing ss = seed lives, plus six new ones at ss = 1. That is 6 lives.

## Rules (fixed now)
1. dev: the six-seed mean ΔR is at least +1.5. Each seed's ON mean over 2 ss is compared with its OFF mean over 3 ss.
2. dev: ΔR ≥ 0 on at least 5 of 6 seeds.
3. dev: mean ΔE ≤ +0.5.
4. **Memory-carries-recall** replaces the spec §8 gate. The as-written gate is still reported, not judged.
   - On each dev ON trunk at ss = seed, the switch-off probe (both switches off, `lw_probe` repro) must lower R by 3 or more.
   - This must hold on at least 5 of 6 seeds.
   - Reason: the spec gate measures whether recall depends on the slept adapters. Once the hippocampus carries recall, that gate fails by construction (12/12 in CONFIRM 1). A both-off null is 0 for every brain, so it is vacuous. The reply-level lesion of the switch is the direct check that the mechanism carries the gain.
5. test2: the mean ΔR over 2 ss each side is greater than 0, and at least 4 of 6 seeds have ΔR ≥ 0.
6. **Defect guards** (CONFIRM 1 skeptic points), on dev and test2 pooled, ON vs OFF:
   - identity swaps (A1) do not rise by more than 0.5 per life on average
   - E_never does not rise
   - `never_told_leak` does not rise by more than 0.5 per life on average

**PASS** = rules 1-6 all hold. **NARROWED** = rules 1 and 3 hold but some other rule fails. **FAIL** = rule 1 or rule 3 fails.

## After a PASS
- A fresh-context skeptic, with the lens block verbatim.
- A blind read of 2 transcripts.
- Then flip both defaults together, update HANDOFF and board #292, and note the gate change in the spec.

## Known limits, stated before data
- `never_told_leak` and E_never are not addressed by this arm. Rule 6 only guards against them getting worse.
- Effective n is about 6: the ss pairs share chooser decisions.
- Everything runs on the workstation only.

## RESULT (2026-12-18 ~08:30): NARROWED by rule 6 only
Transcripts are in `brain/eval/transcripts/c2/`; the verdict is in `c2/VERDICT.txt`.

| Rule | Result |
|---|---|
| R1 | dev mean ΔR **+4.53** (+3.17, +8.00, +5.83, +3.17, +4.33, +2.67) |
| R2 | 6/6 seeds |
| R3 | mean ΔE **−3.00** |
| R4 | the switch-off lesion drops R by 3 or more on 5/6 seeds (12→8, 12→5, 10→5, 11→8, 10→9, 11→6) |
| R5 | test2 mean ΔR **+5.25**, 6/6 seeds positive (+3.5, +6.5, +8.0, +7.0, +4.5, +2.0) |
| R6 | **FAILS** on never_told_leak: 1.79 vs 1.17 per life (+0.62 > +0.5). Identity swaps FALL (0.17 vs 0.53). E_never is flat at 3. |

- The as-written spec gate fails 12/12, as predicted (the hippocampus now carries recall). It is not judged.
- Verdict by the fixed rule: **NARROWED, not flipped.**
- The single remaining blocker: told facts leak into answers to never-told questions more often. The right-episode fetch fires on never-told questions too; rbench NEVER-FETCH was about 0.83.
- Next: a never-told refusal for the chooser (familiarity or abstention), screened offline on the rbench dumps first. Then rule 6 is re-checked on the same lives with the refusal added.

### Never-told refusal screens (offline on the rbench dumps, rules fixed before each run; `_scratch_hwq/{refusal,support}_sweep.py`)
1. **Robust-z abstention (rule D z0 2 → 7): STOP.** To get dev never-fetch to 1/3 or below, z0 must be 4.5, and then judge TOP1 falls to 0.53-0.73 with update-new 1-2/6.
   - Never-told questions score as distinctively as told ones on the whole-cue score.
2. **Salient-token support** (the best match of the cue's most salient token: a CA1-mismatch-like read): narrow FAIL.
   - Chosen on dev: k 1, theta 0.55.
   - Judge: TOP1 0.87 / 0.80 / 0.87 / 0.80; update-new 4 / 3 / 4 / 3; never-fetch 0.5 / 0.33. The bars were 0.85, 4 and 0.5.
   - It is the better trade, but it misses.
- **Leak anatomy** (CONFIRM 2 ON lives, never-told rows): the leak rate is 29/44 when the chooser fetched and 14/28 when it abstained. About half of the leak comes from the slept adapters, not from the fetch. So a fetch refusal alone cannot bring the leak to the OFF level.
- Lever count on the never-told leak: 2. Research comes before a third. This is board #291's wall ("says it does not know").
