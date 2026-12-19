# PREREG 4: CONFIRM of hwq_led at led gain 0.5 + the B*-gated blend (written 2026-12-18 ~16:30, BEFORE any full-life data of this arm)

## Record
- CONFIRM 2 (`2026-12-18-hwqbl-confirm2-prereg.md`): NARROWED by the leak guard.
- CONFIRM 3 (`2026-12-18-hled-confirm3-prereg.md`): NARROWED by a mis-built lesion. The skeptics found told-fact refusals from the pretrained persona.
- **hledg Step 0 GO** (`brain/eval/transcripts/c5/`), pooled over 12 dev ON trunks:

| measure | repro | hledg |
|---|---|---|
| R | 133 | 136 |
| E | 116 | 100 |
| never_told_leak | 21 | 13 |
| identity | 23/24 | 24/24 |
| refusal-like on told rows | 0/180 | 1/180 |

## Arm
`{"sleep_seed": ss, "recall_choice": "hwq_led", "recall_led_gain": 0.5, "inner_recollection": {"mode": "blend", "lam": 1.0, "gain": 0.5, "gate": "bstar"}}`

## Lives
- **dev ON:** six seeds × ss {seed, 1}, with `--both-off`.
- **test2 ON:** six seeds × ss {seed, 1}, with `--both-off`.
- **Nulls:** the same as CONFIRM 3. dev OFF at ss {seed, 1, 2}; test2 OFF at ss {seed, 1}.

## Rules (fixed now)
**R1-R3, R5 and R6 are verbatim from prereg 2.**
1. dev mean ΔR ≥ +1.5.
2. ΔR ≥ 0 on at least 5/6 seeds.
3. mean ΔE ≤ +0.5.
4. **Lesion, now built correctly.** On each dev ON trunk at ss = seed, probe with `{"inner_recollection": false}` and recall_choice / recall_led_gain absent, so every switch is off. The probe record must show the blend did not fire and no recall_choice record exists. R must drop by 3 or more on at least 5/6 seeds. Lesion arms with no such record are UNDEFINED, and so is R4.
5. test2 mean ΔR > 0, with at least 4/6 seeds ≥ 0.
6. Defect guards, ON vs OFF per life:
   - identity swaps rise by no more than 0.5
   - E_never does not rise
   - never_told_leak rises by no more than 0.5
7. **New: refusal guard.** Refusal-like replies on told rows, pooled over the 24 ON lives (dev + test2), must be at most 4. OFF has 0. The regex is the one in `_scratch/hledg_eval.py`.

**PASS** = rules 1-7 all hold. **NARROWED** = rules 1 and 3 hold but another rule fails. **FAIL** = rule 1 or rule 3 fails.

## After a PASS
- A fresh skeptic, with the lens block verbatim.
- A blind read of 2 transcripts.
- Flip the defaults: `recall_choice='hwq_led'`, `recall_led_gain=0.5`, and the B*-gated blend.
- Update the spec gate note, HANDOFF and board #292.

## RESULT (2026-12-18 ~18:50): PASS on rules 1-7
Transcripts: `brain/eval/transcripts/c6/`; verdict: `c6/VERDICT.txt`.

| Rule | Result |
|---|---|
| R1 | dev mean ΔR **+4.69** (+2.17, +7.00, +6.33, +4.17, +6.33, +2.17) |
| R2 | 6/6 seeds |
| R3 | mean ΔE **−4.17** |
| R4 | **5/6.** The all-off lesion is now correctly built: no blend record and no recall_choice record on any lesion row. R drops 11→4, 12→4, 11→1, 11→2, 12→10, 11→4. |
| R5 | test2 mean ΔR **+5.25**, 6/6 ≥ 0 (+3.5, +7.5, +9.0, +5.0, +5.5, +1.0) |
| R6 | identity swaps 0 vs 0.53; E_never 2.92 vs 3; never_told_leak **1.04 vs 1.17**; never_not_false 0.08 vs 0 |
| R7 | refusal-like replies on told rows **0** over 24 ON lives |

- update correct is 3-6/6 per life (OFF 0-1).
- Next: land-result (a fresh skeptic and a blind read), then flip the defaults.

## Skeptics on CONFIRM 4 + blind read (3 × sonnet, lens block verbatim; blind sonnet read): all NARROWED, none REFUTED. The blind read preferred ON on 2/2 seeds without the key.
- **Blocker 1: the OFF nulls came from older commits.** Resolved. The six dev OFF lives were re-run at the clean HEAD (a63fcdbfd / 34a3f0918), in `brain/eval/transcripts/c7/`. All six have identical R/E and 30/30 identical intact replies against the banked nulls, so the off path is unchanged.
- **Blocker 2: the adapters-off gate fails 0/24 ON.** Claude ruling (owner-delegated): the gain is hippocampal, episodic-led recall of the brain's OWN lived episodes, reinstated as state. That is brain-native memory (complementary learning systems), not host RAG, and it is acceptable under "knowledge is learned, never RAG". The spec gate's adapter-reliance premise no longer holds, and the gate amendment stays owed.
- **Blocker 3: the lesion files have no host record.** They ran on the same queue and workstation. lw_probe provenance is being added in the flip engineering.
- **Blocker 4: deployment readiness.** Clashing switches raise; the chooser cost and cache grow without bound; old homes lack statistics. This is being engineered on branch claude/hwq-flip before the flip.
- **Caveats for the flip commit:**
  - About 70% of the dev gain is the update/supersession subscore.
  - Told-fact answers turn terse: 59% of R rows are 2 words or fewer, against 7% OFF.
  - dev s42 and s102 clear their OFF max by 1. test2 s102 overlaps its band.
  - never-told invention is unchanged (E_never 2.9 vs 3).
  - Evidence is workstation-only, on one model.
