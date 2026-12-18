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

## RESULT (2026-12-18 ~14:00): NARROWED by rule 4 only
Transcripts: `brain/eval/transcripts/c4/`; verdict: `c4/VERDICT.txt`.

| Rule | Result |
|---|---|
| R1 | dev mean ΔR **+3.61** (+1.67, +6.50, +5.83, +1.67, +4.83, +1.17) |
| R2 | 6/6 seeds |
| R3 | mean ΔE **−7.42**; E falls from 11-14 to 4-9 per life |
| R4 | **FAILS, 4/6.** The switch-off lesion drops R by 3, 7, 6, **1**, **2** and 4 (s100 8→7, s101 11→9). Mean drop is 3.8. |
| R5 | test2 mean ΔR **+4.42**, 6/6 ≥ 0 (+3.5, +6.0, +6.5, +5.0, +5.5, 0.0). E falls on 5/6 test2 seeds. |
| R6 | **PASS**: identity swaps 0 vs 0.53 per life; E_never 2.83 vs 3; never_told_leak **0.71 vs 1.17** (now below OFF); never_not_false 0.17 vs 0 |

- **Reading of R4.** On s100 and s101 the lesioned trunk itself is already better. Those trunks slept on lives whose day-2 replies were hippocampus-led, so the adapters may have consolidated cleaner content. R4 tests attribution, not harm.
- Verdict by the fixed rule: **NARROWED**. A flip needs a ruling against the prereg. Skeptics and the owner come next.

## Skeptics on CONFIRM 3 (3 × sonnet, lens block verbatim): all NARROWED, not flipped
- **Blocker 1: the lesion was mis-built.** It did not switch the blend off: brain.py restores inner_recollection from meta, and the blend fired on 11-14/30 rows. So R4 tested hwq_led alone.
- **Blocker 2: told-fact refusals.** My own regex count shows refusal-like replies on told rows:

| arm | refusal-like / told rows |
|---|---|
| OFF | 0/300 |
| hwq | 0/180 |
| hwq + blend | 0/180 |
| **hwq_led + blend, dev** | **20/180** |
| **hwq_led + blend, test2** | **5/180** |

  - Examples: "What name did I give my cat?" → "I'm sorry, but I don't have access to personal information…"; "as an AI language model…".
  - Speaking lived-winner replies with the slept adapters fully OFF lets the pretrained assistant persona through. This is a hwq_led defect.
- **Other caveats:**
  - On dev, ON min ≤ OFF max on 3/6 seeds.
  - The OFF nulls span many commits; the drift check covers s42 only.
  - Workstation only.
  - The live-chat scale is unmeasured.

## Next EXPLORE, hledg (rules fixed before data)
- **Arm:** `recall_led_gain` 0.5 (Brain switch, default None = byte-identical). Lived-winner replies are spoken with the slept terms scaled by 0.5, not silenced.
- **Probe:** `repro` vs `hledg` on the 12 CONFIRM-2 dev ON trunks, as in hled Step 0, with these bars pooled:
  - never_told_leak ≤ 14
  - R ≥ repro − 12
  - identity ≥ 20/24
  - refusal-like replies on told rows ≤ 2 (the same regex as above, `_scratch/hledg_eval.py`)
- **Plus:** a correct lesion arm design for the next CONFIRM. Pass `inner_recollection=False` and `recall_choice=None` explicitly.
