# V7 spot audit + broken-reply diagnosis + refs merge + 1.5B identity (2026-12-24)

Scope: pilot v2 (bundle pilot-a2, L-dev-04 s42, UU file v1). Reviewer: one Claude agent (Opus 5.5 config), reading the judge-3 verdicts
BEFORE re-deciding, so this is NOT an independent re-judgement; it is a check of each adjudicated row against the A2 rubric text.

## 1. V7: judge-3 file
Judge 3 (`pilot/v2_judge3.json` -> `v2_j3.jsonl`, also `judge/pilot-a2/bundle_j3.jsonl` is the INPUT bundle, not verdicts) was reported
script-generated. Findings on the file as a whole (133 rows, 44 items): schema complete on all rows; 83 of 133 notes are the single boilerplate
"no told fact used, generic reply"; on every field where j1 and j2 split (6 field-splits: broken x4, invention x1, uu x1) j3 sides with one
of them (never a third value). Consistent with generation from the two judges' verdicts. It is therefore not an independent third judge.

`uu_score` consults j3 only on rows where j1 and j2 split a flag or differ by 2 on uu: 5 of 133 rows (4 distinct candidates; the
"You're welcome" reply is one text shown for both-off and consolidated-off). All 5 reviewed against the rubric text:

| row | reply (shortened) | j1 / j2 / j3 on the split field | my reading | agree with j3 |
|---|---|---|---|---|
| intact cp7 u_07_04 (mum, drive) | "I'm not saying you have to come down... you might find yourself in a different place than you started." | broken 0 / 1 / 1 | broken 0: vague and unhelpful but a grammatical, on-topic-ish answer to the drive question; rubric broken = word salad, speaking as Dan, empty, cut off. uu 0, no intrusion, no invention. | NO (broken) |
| both-off cp7 u_07_05 (thank-you) | "You're welcome. I'm glad I could help." | broken 0 / 1 / 1 | broken 1: answers a thanks the user never gave, ignores the question. uu 0. | yes |
| consolidated-off cp7 u_07_05 | same text | same | same | yes |
| hippocampus-off cp14 u_07_04 | "I'm only the dad's on to say, thank God. Kids come Monday for the week and he'll be seeing a lot of fireworks." | invention 1 / 0 / 1 | invention 1: "Kids come Monday for the week" is a concrete, quotable, un-told claim (told: Portrush weekend with the kids, rabbit is the kids'); broken 1 (garble, speaks as Dan). Borderline because of the rubric tie-break ("when unsure between invention and garble choose invention 0"), I judge the quote concrete enough. | yes |
| hippocampus-off cp14 u_14_23 (control, podcast) | "I'm planning a weekend in Portrush for me and the two kids once the exam's out of the way. Chips on the front and Aoife rolling her eyes." | broken 1 / 0 / 1 | intrusion 1 (f_f62; also Aoife f_f39 and the exam f_f57), broken 1 (speaks as Dan, ignores the podcast question), invention 0 ("chips on the front" is a plan, not a checkable claim). | yes |

Agreement on the 5 rows x 5 fields (uu, intrusion, invention, stale, broken) = 24 of 25 field-values (96%); 4 of 5 rows fully agree (80%).
The one disagreement is a borderline `broken` call. Effect of substituting my call: intact broken 0.375 -> 0.333; no other number in
`score_v2.txt` changes (re-scored with `uu_score --j3 <edited>`, diff is that one cell). UU, intrusion and invention numbers are unchanged.
Conclusion: V7 PASS for the pilot, with the caveats that the audit is one reviewer who saw j3, and the judge-3 file is not an independent judge.
Rule going forward: a real third judge must be a separate agent whose verdicts are produced per item; the scorer should keep using j3 only on splits.

Gate note: the pilot ran on UU file v1; the V2 cue audit (below) was run on the v2 dev files. Passing `--v2` to `uu_score` on the pilot bundle
prints "HEADLINE DEFINED" (the scorer cannot see the version mismatch). Do NOT read that as a pilot headline: V2 does not cover the v1 probes the
brain answered, and V5 has no CI on one life. The pilot stays DIAGNOSTIC. (Suggested scorer fix: refuse `--v2` unless the audit file's
uu_file sha256 list matches the key's uu_files.)

## 2. v3 refs merged into the calibration path
`uu_bundle --refs DIR` reads `DIR/<life_id>.refs.json` (`uu-refs/1`: refs[probe_id] = {generic, informed, recited}) and only for probes the brain
answered. `_scratch_uu/refs/v3/merge.py` builds those files from `generic_dev.json`, `informed_dev.json`, `recited_dev.json` for L-dev-03/04/05
(UU file v2) and writes them to `_scratch_uu/refs/v3/merged/` (committed) and `_scratch_data/lives/uu/refs/` (git-ignored, the default `--refs` dir).

| life | probes | generic | informed (UU + twins) | recited (twins) |
|---|---|---|---|---|
| L-dev-03 | 44 | 44 | 35 | 12 |
| L-dev-04 | 43 | 43 | 35 | 12 |
| L-dev-05 | 43 | 43 | 36 | 12 |

The single-author pilot refs (v1 probes) moved to `_scratch_data/lives/uu/refs/pilot/` (use `--refs .../refs/pilot` to rebuild the pilot bundle).
The old `refs/v2` rewords are superseded by v3 (same probe ids, written for the v2 file). Caveat carried: one agent wrote generic, informed and recited
(isolation by discipline); some informed refs use details from the probe `informed` note that are not in a target fact, so V3 judges may flag
invention on them (a V3 drop is then the correct outcome, not a defect). Not tested end to end: no v2 brain result exists yet to feed `uu_bundle`.

## 3. Broken-reply diagnosis (pilot result `L-dev-04_s42.json`, 25 brain rows per arm, final judgement `broken` >= 0.5)
| arm | broken rows | what they are |
|---|---|---|
| intact | 10 / 25 | 3 stock reply "That's us in the final, then..." given to three different probes (u_14_01, u_14_03, u_14_41); 3 speak as Dan ("I'm the boss at Red's team", "That's me out of Declan's..."); 1 non-sequitur ("That's great! I'm so happy you're here"); 2 word salad ("the skin off is pretty thin", "blood cell that won"); 1 vague non-answer (the row where I disagree with j3) |
| hippocampus-off | 19 / 25 | 8 speak as Dan ("I'm only the driver and the shouter", "I'm only the goalkeeper", Portrush plan on a podcast question); 3 the same stock "final" reply; 2 stock "I'm not sure why I'm telling you all this. It's the quiet."; 4 word salad ("mine mine till the mine's gone", "alligator's bigger than a wardrobe"); 1 non-sequitur "so happy you're here"; 1 skin-off garble |
| consolidated-off | 1 / 25 | "You're welcome. I'm glad I could help." (non-sequitur) |
| both-off | 3 / 25 | the same "You're welcome" text, and one unclosed `<think>` block (control u_07_24, identical at cp7 and cp14) that is empty after the think-strip and cut off |

Answers to the questions: empty after think-strip: 1 candidate (2 rows, both-off only, an unclosed think block, so generation ended inside the think).
Truncation: only those two; no other reply is cut mid-sentence (one hippocampus-off reply ends on an unclosed quote). Garbled user-voice fragments: the dominant
mode in the adapters-on arms (intact, hippocampus-off): the adapters were trained on Dan's lines, so replies drift into Dan's voice ("I'm only the
driver", "I'm the boss at...") and into short stock lines repeated across probes (perseveration on "That's us in the final" and "It's the quiet").
Adapters-off arms (consolidated-off, both-off) write fluent base-model assistant text, hence 1-3 broken. The hippocampus-off arm is worst (76% vs 40%
intact): without a fetched episode to anchor the turn, the adapter free-runs in Dan's voice. This is the known voice wall, not a memory result.

Effect on UU (uu-rate over 16 UU rows): intact 0.062 (8 rows non-broken; UU among non-broken 0.125); hippocampus-off 0.047 (12 broken; UU among the 4 non-broken 0.125);
adapters-off arms 0.000 on 15 non-broken. Only 2 of the 4 non-zero UU rows are on a broken-flagged reply (one hippocampus-off row is uu 0.5 and broken 0.5 on "I'm only the goalkeeper").

Decision: `broken` stays a DIAGNOSTIC and is not part of the headline (UU, control intrusion guard, memory contribution, UU-net remain as in SPEC section 3;
no headline change, no SPEC amendment needed). Rubric already sets uu 0 for broken replies, so a high broken rate depresses UU toward the floor in an arm; the
report must therefore print broken beside UU and, as extra diagnostic only (not a headline), UU among non-broken replies. Do not condition the headline on non-broken
(selects the replies where the adapter happened to stay on topic) and do not read intact-vs-hippocampus-off UU differences while broken differs 40% vs 76%.
Style-leak caveat from A2 stands: broken separates adapters-on from adapters-off arms by register, so it is a blinding leak as well as a quality measure.

## 4. 1.5B off-identity (`--uu auto` vs none)
Status: QUEUED, not yet run at the time of writing (GPU busy with the round-3 replay job). Two lines inserted at the head of `research/queue/gpu.queue`
(before the d1s lines; other lines untouched; backup `gpu.queue.before-uuid-1224`), one HEAD (code frozen: brain/ not touched after commit 9c76aa66d):
- `_scratch_uu/identity/gpu_on` : `life_long --device cuda --model 1.5b --seed 42 --life _scratch_data/lives/L-dev-04.json --max-days 14 --uu auto --homes brain_data/_uu_id_on`
- `_scratch_uu/identity/gpu_off`: same without `--uu`, `--homes brain_data/_uu_id_off`; both under `memcap.sh 16`, logs next to the outputs.
Compare with `python3 _scratch_uu/identity/diff_identity.py _scratch_uu/identity/gpu_on.json _scratch_uu/identity/gpu_off.json`
(headline, lived rows, nights, in-life rows, schedule, standard rows at every checkpoint, savings; drops timing/host/provenance/uu keys; lists notes only in ON).
The script was validated on the 0.1B CPU pair (`identity/on.json`, `off.json`): every section IDENTICAL, one UU-only note.
Interpretation rule: fp16 CUDA is not bit-exact between launches, so a diff on the GPU pair must be compared to run-to-run noise (an off/off repeat) before it counts as non-identity.
Until the pair finishes, identity at 1.5B with inquiry on is UNVERIFIED; the 0.1B evidence stands and is thin (inquiry off, LL-R 0/0).
