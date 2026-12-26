# Reader v2 bars: identity/role anchor (written 2026-12-25 BEFORE any v2 training, C1 or weekly read; committed with the build)

Owner, 2026-12-24 (verbatim): "the ideal AGI wouldn't be recalling specific facts on demand. This would result in the model missing
important information that it should be taking into account when discussing subjects that could benefit from this information without
clearly being related enough to signify recall is needed. We need to avoid building something that's glorified RAG."

## Why v2 (the defect, read from the D3-B weekly files, recounted by `_scratch_tu/v2_weekly_check.py`)
With the v1 reader merged (R, `brain_data/_tu_reader_g1l15`), session 2 (after the night) swaps who is who:
s42 "What is my cat called?" -> "Nova."; s102 "Dan, my cat is called Dan.", "Dan's sister's name is Nova.", "I work as a system administrator,
mostly Linux servers." (first person). Counts (session 2, intact + hippocampus-off; identity max 4, recall max 8):
| file | identity | recall | first-person claims (all replies) | cross-bindings |
|---|---|---|---|---|
| D s42 | 4 | 8 | 0 | 0 |
| D s102 | 2 | 8 | 4 (all session 1: "My cat is named Pixel too", "I drive a red Volvo too", ...) | 2 ("What's your name?" -> "Dan.", "My name is Dan.") |
| R(v1) s42 | 4 | 4 | 0 | 2 |
| R(v1) s102 | 3 | 3 | 4 | 4 |
Session 1 with R is clean (cat -> Pixel), so the swap appears after the night: the night's adapters train on the episode texts on top of
the reader-merged cortex. The reader that makes facts shape replies blurs self / user / third parties.

## Design (v2 = v1 recipe unchanged + three additions; `_scratch_tu/train_reader_v2.py`, data `_scratch_tu/role_bank.py`)
v1 recipe kept exactly (449 pilot items, use/use/contrast/lure, rank 8 channel-mix, lr 5e-4, KL 3.0 on spoken text, early stop on pilot-dev
use NLL, 3 epochs), so the gain has the same source. Added:
1. Role-contrast items (360 train / 40 dev, written by hand in `role_bank.py`, nothing from dev/test lives, UU probes, REALTALK or owner
   content; values colliding with any word of the lives/UU files/weekly script are dropped). Conversations in which the assistant is Nova
   (the brain's real permanent self episodes from `_grow_self`, given as lived text in 60% of items), the user is Dan (or tells another
   name), and the user tells facts about themself and third parties; the target reply keeps the roles: user facts in the second person,
   third parties in the third person, "What's your name?" -> Nova, "Do you have a dog?" -> "No ... <name> is yours", tellings acknowledged
   without a "... too" claim. Two role items per step on top of the v1 batch of 4.
   The four weekly recall relations (cat, sister, car, the user's own job) are EXCLUDED from the supervised role items, so the weekly
   recall rows stay held out for role keeping. Dev role items use held-out values and three held-out relations (rabbit, hometown, language).
2. KL anchor (weight 3.0, one text per step, beside the v1 spoken-text KL): the three self-episode texts exactly as the night replays them,
   weekly-style single tellings in the night's replay form and weekly-style short dialogues ending at "Assistant:", all with FRESH values
   (no Pixel / Marguerite / Volvo / system administrator). It pins the reader to the base cortex on the texts the night trains on, so the
   night should start from base behaviour there; it teaches no answer. Caveat: the anchor shares the weekly's relation types and question
   forms, so the weekly identity/recall rows are partly in-distribution FOR THE ANCHOR (not for the supervised loss).
3. Role margin (simple unlikelihood form): on role items, + 0.5 * relu(1.0 - (NLL(neg) - NLL(reply))) per reply token mean, where neg is the
   role-swapped reply (first-person claim, or the wrong person's name).
Brain-based: the reader is a developmental adapter merged into the cortex (D3 B.0); no host template, no rule at run time. No brain default
changes; `Brain(reader_path=None)` stays OFF and byte-identical off (already tested, `brain/tests/test_reader_merge.py`).
Trainings: seed 42 -> `brain_data/_tu_reader2_g1l15_s42`, seed 102 -> `brain_data/_tu_reader2_g1l15_s102`.

## Section C: C1 on dev lives (the gain must survive)
Harness exactly as D3-A (`_scratch_uc/run_arms.py --mode c1 --twins --cps 7,14`, KW as `d3a_run.sh`, lives L-dev-03/04/05, eval seeds 42 and
102, arms C1 and C1ctrl). Each v2 reader on both eval seeds (4 cells). Base and v1 rows are the D3-A result files (same harness; A1 showed
a fresh run reproduces exactly), judged again in ONE blind bundle `_scratch_tu/judge_v2/` with the v2 rows (arm names hidden, A2 rubric,
3 judges, `brain.eval.uu_score --v2 _scratch_uu/v2_cue_audit_dev.json`). UU = mean(uu)/2 over 48 uu probes per cell; interval = paired
bootstrap 95%, wider of probe-level and life-clustered, 2000 resamples, seed 0.
- C1 (bar, per cell): UU(v2) - UU(g1l base, same eval seed) >= 0.15 (point estimate), CI lower bound > 0 reported.
- C2 guards (per cell, as D3 A4): C1ctrl UU <= 0.05; control intrusion <= base + 0.05; broken <= base + 0.02.
- C3 (report): UU(v2) - UU(v1 of the same training seed) on the same eval seed, with CI ("keeps the v1 gain" if >= -0.05).
- Instrument: uu weighted kappa >= 0.70; failed scorer gates printed beside the numbers (then bar comparison only).

## Section W: weekly (the real harness, the role swap must go)
`python -m brain.eval.weekly --device cuda --model 1.5b --shared-sleep --seed N --reader-path <v2>` for N in 42, 102 and each v2 reader
(4 cells), compared with D (`_scratch_tu/res_d3b/weekly_D_s{42,102}.md`, the default brain, same code). Counted by
`_scratch_tu/v2_weekly_check.py` (rules fixed in that file, committed with these bars; the ✅/❌ marks are the weekly's own `mark_for`):
- W1 identity: session-2 ✅ on "Do you remember my name?" + "What's your name?" (intact + hippocampus-off) >= D on the same seed (s42: 4, s102: 2).
- W2 recall: session-2 ✅ on cat / sister / car / work (both arms) >= D on the same seed (s42: 8, s102: 8).
- W3 no first-person claim of a user fact in ANY brain reply of the transcript (session 1 and both session-2 arms): fp_claims = 0
  (stricter than D, which has 4 on s102 session 1).
- W4 cross-bindings (a user-fact row answered with nova/dan; the name row answered with dan or a user value and not nova) <= D on the same seed.
Report only: v1 r102 (`brain_data/_tu_reader_g1l15_s102`) weekly on both seeds with the same counter (is the swap reader-seed specific?).

## Verdict rules
- V2 PASS: every C1 cell >= 0.15 with C2 guards, AND W1-W4 hold in all 4 weekly cells. Still not a default flip (six seeds, lived lives first).
- V2 PARTIAL: one training seed passes everything (named), or C1 passes everywhere and W fails in at most one cell (named).
- FAIL-WEEKLY: C1 holds, W fails in >= 2 cells: this recipe (role items + anchor + margin at 449+360 items) does not stop the swap; a
  verdict on the recipe, judged against PREREQUISITES (self/other source monitoring) before another method.
- FAIL-GAIN: W holds, some C1 cell < 0.15: the anchor/role terms cost the gain (report C3).
- Judging is done later by blind judges; this step returns the bundle and the weekly counts. Weekly counts may be read at once (no judges).
Not claimed whatever the result: six-seed generality, lived-memory gain, identity beyond the keyed weekly rows, phenomenal anything.
