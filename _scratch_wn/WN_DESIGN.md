# WN design: reactivation-gated recency (RGR) for the HWQ winner (2026-12-31)

Design only. No data was read for this file beyond `WN_DIAG.md` / `WN_RECORD.md` (committed `ae10a9c74`, `10c6187e1`) and the
code. Bars: `WN_BARS.md`, written before any data. EXPLORE, dev lives L-dev-03/04/05, seed 42. Not a generalization claim.

## 1. Which class, and why this fix
- Dominant wrong-winner class (WN_DIAG): (b) newer near-tie taken by rule D, 104 of 240 wrong rows (43%), 22 unique probes.
  In 60 of those 104 the right telling is rank 1 and rule D's "newest within 1 MAD of the best" replaces it with a later
  mention of the same person or thing ("dad came in from the shed going on about mabli" over the ferrets-in-the-shed telling).
- Rule D's newest-wins exists for UPDATES (the rbench near-ties are restated updates: U-NEW 45/48). On long lives it fires
  on any near tie, and most near ties there are not updates. Removing it outright (argmax) gives 166 -> 201 good rows
  (+60 / -25) but superseded picks 8 -> 13. Narrowing the tie (kap 0.25) is a tie-width sweep, industry-exhausted and not
  a finding.
- What is missing is EVIDENCE that the newer trace updates the older one. In the brain, an update rewrites an old memory
  when the new experience reactivates the old trace (reconsolidation needs retrieval of the old trace at the new event).
  The hippocampus here already computes that relation: the store's own trace-to-trace completion table
  (`brain/assembly_tie.py`: each lived trace sal-pooled against every other trace; an ASSEMBLY = a mutual-nearest-neighbour
  lived pair with pair robust z >= Z0). It is built at the end of each night (lazy rebuild if the store changed since).
  It is an existing organ: nothing new is built for the evidence, and no new constant is added.

## 2. Mechanism (one rule, only on a FIRED choice)
On a question turn where rule D fires (z(best) >= Z0 = 2.0; abstentions are untouched):
1. b = the pooled-score argmax; G = rule D's near set (s >= s_b - KAP MAD, KAP = 1.0), as now.
2. T = the store's assembly table (`AssemblyTie.table`: the night table when its store key matches, else the lazy build,
   exactly the `recall_assembly_tie` source rules). p = b's assembly partner (the other member of the assembly containing b;
   none if b is permanent or in no assembly; mutual NN makes assemblies disjoint, so p is unique).
3. Winner = p if p is in G and (created_p, s_p) > (created_b, s_b); otherwise b.
So the newest takes the tie only when it is the trace that the argmax and it each complete to first (the newer trace
reactivated the older one). An unlinked newer mention of the same entity no longer takes the tie.

Identities (tested): switch off -> `HwqChooser.choose` untouched (byte-identical). Empty table -> argmax. Rule D's newest
in G is b or p -> the same winner as now. Only rows where rule D's newest is a third trace, or is newer than b without
being p, move, and they move to b or p.

## 3. Switch names (all default OFF, byte-identical when off)
- `Brain(recall_linked_recency: bool = False)`. Needs `recall_choice` 'hwq' / 'hwq_led' (resolved; the default stack is
  'hwq_led'). Otherwise the switch is OFF with a recorded reason (no raise), as `recall_assembly_tie`. Saved in meta.json
  only when given.
- life runs: `--brain-kw '{"recall_linked_recency": true}'`. weekly: new flag `--recall-linked-recency` (mirrors
  `--recall-assembly-tie`, sets SEED["recall_linked_recency"]).
- Record (only with the switch on): `info["recall_choice"]["link"] = {argmax, rule_d, partner, pair_z, in_G, winner,
  moved, table}`. `score` = the winner's pooled score. The night record gains the table build only when the switch is on.
- Composes with `recall_assembly_tie` (that acts on abstentions, this on fires). They share one table holder when both are
  on. Not a scaffold: brain-side hippocampal choice, no host text, no templating. SCAFFOLDS.md untouched.

## 4. Offline test FIRST (CPU only; the diagnosis shows it is possible)
WN_DIAG's replay rebuilds the choice on CPU (1.5B cut to blocks 0..8, adapters off). It reproduces the record's statistics
and candidates on 406/406 rows and the winner on 400/406. The pair table is a pure function of the stored rows
(`assembly_tie.trace_matrix` + `pair_table`), so RGR is computable on the same replay with no GPU.
- `_scratch_wn/wn_offline.py` (new, about 150 lines). It imports the replay pieces of `classify.py` (moved into functions,
  unchanged), `recall_choice.decide/rule_D/pool_scores` and `assembly_tie.trace_matrix/pair_table`. The RGR rule is
  one function, `linked_winner(s, G, b, created, perm, tab, asm)`. After an offline GO it moves verbatim into
  `brain/recall_choice.py`, and the script then imports it from there.
  - `--part llr`: the 406 primary rows (same RUNS, same good/kind definitions). Per (run, cp) store it builds the table
    from that cp's store, which is the lazy build: the probe sees the store as it stands. Columns: prod, RGR, argmax,
    kap0.25 (the last two for reference only). Per row it also records b, p, the rule-D newest, link z and the moved flag.
  - `--part rbench`: the 8 dumps in `brain/experiments/results/rbench/`. Cell S1_HWQ|off|res|l8|hf|none|sal. The table
    comes from `trace_matrix(raw episode rows, mu_H)` over all episodes, with permanent flags. Metrics come from
    `rbench.metrics/pooled`.
- `_scratch_wn/wn_bars.py` (new, about 80 lines). It prints O0-O6 of `WN_BARS.md` and the offline label.
- Commands (worktree root; no GPU):
  ```
  cd /home/dant123/Projects/sim/_scratch/wt-mixday && mkdir -p _scratch_wn/off
  bash tools/cpusim.sh 6 -- /home/dant123/Projects/sim/.venv/bin/python -u _scratch_wn/wn_offline.py --part llr    --out _scratch_wn/off/llr.json    > _scratch_wn/off/llr.log 2>&1
  bash tools/cpusim.sh 6 -- /home/dant123/Projects/sim/.venv/bin/python -u _scratch_wn/wn_offline.py --part rbench --out _scratch_wn/off/rbench.json > _scratch_wn/off/rbench.log 2>&1
  /home/dant123/Projects/sim/.venv/bin/python -I _scratch_wn/wn_bars.py offline _scratch_wn/off/llr.json _scratch_wn/off/rbench.json
  ```
  Estimated cost: llr about 30 CPU-min (the row cache `_scratch_wn/cache/rows` is warm; trace matrices add about 2 s
  per store). rbench about 10 CPU-min (dumps mmap, about 450 MB each, one at a time).
- Parity first (O0): the script's `prod` column must equal `rows.json` variants.prod on 406/406 rows, and the rbench `prod`
  must reproduce `rbench_score.md`'s S1* pooled line (TOP1 .96, U-NEW 45/48, SIB-ERR .03, OLD-ERR 0). Otherwise VOID.

## 5. Build (only after an offline GO)
- `brain/recall_choice.py`: `linked_winner` plus a hook in `choose()` right after `decide` (scores via
  `assembly_tie.full_scores`, so `decide` is untouched) and the `link` record in `recall()`. About +40 lines.
- `brain/brain.py`: the kwarg, its validation/record, the meta save, attaching a table holder
  (`AssemblyTie("asm", use_night=True, keep=1)`, shared with `recall_assembly_tie` when both are on), and the night build
  when either switch is on. About +35 lines. `brain/eval/weekly.py` gets the flag (+5 lines).
- Tests (`tests/test_recall_linked_recency.py`, about 120 lines):
  1. Off: choose/recall records, recall_stats.pt and meta.json are byte-identical to today on a fixture store.
  2. The rule's unit cases (unlinked -> b; linked newer p in G -> p; p outside G -> b; permanent b -> b; empty table ->
     argmax; G = {b, p} -> rule D).
  3. Night table vs lazy table give the same winner.
  4. The offline script's output is unchanged after the function moves.
- Total about half a day. GPU: none for the build.

## 6. Life EXPLORE (seed 42, on the current default; after the MX lives free the 3090)
- Arm RGR: exactly the D command (`_scratch_tu/res_d3b/D_L-dev-0x_s42.log` line 1) plus
  `--brain-kw '{"recall_linked_recency": true}'`. L-dev-03/04/05, `--max-days 14 --uu auto`, arms
  intact/hippocampus-off/consolidated-off/both-off, homes `brain_data/_wn_RGR_<life>_s42`, out `_scratch_wn/res/RGR_<life>_s42`.
  Weekly: `brain.eval.weekly --device cuda --model 1.5b --shared-sleep --seed 42 --recall-linked-recency`.
- Control D: the D lives were run on an older commit. A smoke of L-dev-03, `--max-days 2`, switch OFF on today's code,
  must reproduce D's day-1/2 lived replies exactly. If it does, D (`_scratch_tu/res_d3b/`) is the control. If not, fresh
  D lives and a fresh weekly join the same queue block, and they become the control.
- GPU: smoke about 8 min plus about 1.75 h (3 lives at about 30 min, weekly about 15 min). Another 1.75 h if a fresh D is
  needed. All via `tools/gpu_queue.sh` under `tools/memcap.sh 16` once `tools/mem_ok.sh 16` allows. Not queued by this
  design.
- Measures: `_scratch_dn/dr_diag.py` winner split (D's 24 cp14 items), the LL-R intact sum per life (as the DR L bar),
  `_scratch_tu/v2_weekly_check.py` (weekly identity / recall / cross-bindings / first-person claims), and invented values
  listed one by one. The identical share uses the `dn2_table.py` definition from the run JSONs. Broken replies come from a
  blind judge bundle (`dd_judge_wf.js` + `_scratch_uu/SPEC.md`, RGR and D intact re-judged together), run only if the
  mechanical bars pass.

## 7. Composition with MX (`Brain(dream_nights='rebuild_mix')`, running now)
- They are orthogonal by construction. The choice reads layer 8 of the BIRTH base with adapters off, so MX's night weights
  cannot change which trace wins, given the same store. MX changes what the reply says and carries told values in
  weights (D's replay adapters passed 4 of the 14 wrong-winner items). RGR changes which trace is reinstated.
- Expected: additive on LL-R. LL-R(MX+RGR) - LL-R(MX) is about LL-R(RGR) - LL-R(D), within 2. The weight-carried passes
  MX earns (its M3) are counted on D's fixed 14-item wrong-winner list, so the two are not double-counted.
- Order: RGR-on-D first (this design). Then, only if MX is CANDIDATE, or PARTIAL with its L bar passing: MX+RGR = the DR
  MX lines (`_scratch_dn/queue_lines_dr.sh print`) with `"recall_linked_recency": true` added to their `--brain-kw`
  (reader_path kept), weekly with `--dream-nights rebuild_mix --recall-linked-recency`, compared against MX's own
  `_scratch_dn/res_dr/`. Bars C in `WN_BARS.md`. If MX is NULL, RGR stacks on D only.
- Choice-independence check (falsifier F6): the cp14 winner-good set of MX+RGR must match RGR-on-D's within 2 rows. A
  larger gap means the store or the statistics couple to the night (for example through in-life replies) and is reported
  as a finding.

## 8. Why given the diagnosis, and what it cannot fix
- It targets (b) only, and inside (b) only the rows where the newer winner is NOT the argmax's assembly partner. The 44
  (b) rows whose right telling is not rank 1 go to the argmax, which can still be wrong. (c) 53, (d) 68, (e) 8 and (a) 7
  are untouched. (a) is the separate `_REQUEST` prefix bug: one fix per design.
- Known prerequisite gap (PREREQUISITES D.12, DG separation missing): sibling traces pass the assembly test. A newer
  sibling linked to the argmax still takes the tie. That is today's behaviour, not a new loss.
- Uncued use: none. This is a per-turn cued-recall repair and cannot make told facts shape replies uncued. It is not
  progress on that milestone, and novelty by behaviour is none. Its value is removing a wrong-winner source so that the
  weight-carried routes (MX) are read on a cleaner choice.

## 9. Falsifiers (each written before data)
- F1 (links are entity links, not update links): of the 60 (b) rows with the right telling at rank 1, rule D's newest is
  b's assembly partner on >= 50%. RGR then cannot fix them -> NULL.
- F2 (bench updates are not linked): rbench U-NEW drops by >= 2, or TOP1 drops by > 2 points -> NULL.
- F3 (link evidence inert): RGR keeps fewer than 10 of the 25 rows that argmax breaks (it then behaves like argmax) -> NULL
  for the mechanism, even if good rows rise.
- F4 (one life carries it): the offline net gain comes from one life script, with the other two <= 0 -> NULL.
- F5 (life feedback undoes it): moved rows exist in the life but cp14 winner-good is not above D + 1 -> NULL.
- F6 (composition): see section 7.
- F7 (identity cost): the weekly identity score drops below 4/4 (a permanent argmax now beats a lived newest on name rows,
  or the reverse) -> PARTIAL. Identity rows are reported one by one.

## 10. Expected numbers (predictions, not bars)
| measure | today | RGR predicted | reference |
|---|---|---|---|
| LL-R offline good rows (406) | 166 (40.9%) | 190 (180-200) | argmax 201, kap0.25 192 |
| fixes / breaks vs production | - | +38 / -14 | argmax +60 / -25 |
| of argmax's 25 breaks, kept by RGR | - | 12 | - |
| (b) rows with the right telling at rank 1 (60): rule D's newest is b's partner | - | <= 30% | - |
| superseded picks | 8 | 8-9 | argmax 13 |
| update probes picking the last telling (of 82) | 7 | 9-11 | argmax 11 |
| DR set (D s42 cp14, 24 rows) good | 10 (9 R + 1 V) | 12-13 | argmax net +3 (WN_RECORD) |
| rbench pooled TOP1 / U-NEW / SIB-ERR / OLD-ERR | .96 / 45 / .03 / 0 | .95-.97 / 44-45 / .03 / 0 | - |
| life cp14 winner-good (24) | D 10 | 12-13 | - |
| life LL-R intact sum cp14 | D 11 | 12 (10-14) | good winners pass ~52% (WN_DIAG 8) |
| weekly identity / recall / xbind / fp / invented | D 4/4, 8/8, 0, 0, 0 | unchanged | - |
| uncued use | ~0 | ~0 | - |
