# PREREG 3: CONFIRM of hwq_led (hippocampus-led speech) + the B*-gated blend (written 2026-12-18 ~11:30, BEFORE any full-life data of this arm)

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

## Changes from prereg 2 (fixed now)
- **Arm:** `{"sleep_seed": ss, "recall_choice": "hwq_led", "inner_recollection": {blend as above}}`. That is prereg 2's arm with `hwq` replaced by `hwq_led`.
  - Basis: the Method 1 Step 0 GO (`2026-12-18-leak-research-round.md`, last section).
- **Lives:** dev ON is six seeds × ss {seed, 1}; test2 ON is six seeds × ss {seed, 1}. Both use `--both-off`.
- **Nulls:** OFF is unchanged. dev uses ss {seed, 1, 2}. test2 uses the existing `2026-12-18-lw-t2-off-s*` (ss = seed) and `c2/_lw2_t2off_ss1_s*`.
- **Rule 4 lesion:** both switches off on the ON trunks at ss = seed must lower R by 3 or more on at least 5/6 seeds.
- **Rules 1-6 are verbatim from prereg 2**, including rule 6's never_told_leak guard (ON − OFF ≤ +0.5 per life).
- **Also reported:** never_not_false and E_never, side by side. This arm is not expected to fix fabrication (board #291).
