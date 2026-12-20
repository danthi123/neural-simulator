# PREREG: CONFIRM of the assembly-resolved tie (Brain(recall_assembly_tie)) on full lives (written 2026-12-19, BEFORE any full-life data of this switch)

Template: CONFIRM 4 (`2026-12-18-hledg-confirm4-prereg.md`): arms, six seeds x sleep seeds, standing both-off null (A4), a correctly built reply lesion, defect guards, then skeptic + blind read before any flip.

## 1. Record

- **Mechanism** (`2026-12-19-corrected-facts-round.md` section 5, design 2): on a rule-D abstention (z < Z0 = 2.0) whose near set G is exactly two LIVED episodes that the store links, the newest of G wins and is spoken as a lived winner at led gain 0.5. "Links" = mutual nearest neighbours under the store's own trace-to-trace completion (layer-8 frame-centred rows, sal pooling, adapters off, birth base) with pair robust z >= Z0 over all lived pairs.
- **Step 0b** (held-out firing check): AMBIGUOUS per-life vs per-row (the 0b ruling). The two sleep-seed trunks of a life give identical chooser reads: 6 independent lives per split, not 12.
- **Step 0c** (dev, 12 c6 ON trunks, lw_probe arm `asm`): GO-EXPLORE.

  | measure | result |
  |---|---|
  | update-correct | +7/72 (per-life net +5) |
  | R | +7 |
  | E | -6 (all from stale) |
  | leak, identity, refusals, open | 0 |
  | control (asm_old) | 0 |

  Fires: exactly the 10 B rows ("Which car do I own?" on s42/s43/s44/s100, "In which town is my home?" on s102; x2 sleep seeds). 3 of 10 still reply stale (mode A).
- **test2** (12 c6 test2 ON trunks): PASS-HELDOUT.

  | measure | result |
  |---|---|
  | update-correct | +10/72 (per-life net +5) |
  | R | +10 |
  | E | -9 |
  | leak_scored | +1 (the s101 housemate -> "Lazlo" sibling fire) |
  | identity, refusals, open | 0 |
  | control | 0 |

  Fires: "What work do I do?" on s42/s44/s100/s101/s102 (x2) plus s101 housemate (x2).
- **The evidence so far is one question family per split, on 5 lives each, from trunk probes.** No life has been lived with the switch.
- **What this prereg tests**: the Brain-level switch (this commit), with the night-built pair table, inside full lives on the default stack.

## 2. The switch under test (built in this commit)

- `Brain(recall_assembly_tie=True)`; see `brain/brain.py`, `brain/recall_choice.py` (`HwqChooser.tie`, `RecallStats.assembly`) and `brain/assembly_tie.py` (`night_build`).
  - It needs recall_choice 'hwq' or 'hwq_led'. Otherwise it is OFF and `Brain.assembly_tie` records why, with no raise. Example: the both-off null arm, whose stack is explicitly off.
  - The pair table is built at the end of each night and saved in `recall_stats.pt`. Waking looks it up by the store's key.
  - With no night table, or a store that changed since the night, the table is built lazily (one cached). Every record says which (`asm.table`).
- **Per question turn**, `recall_choice.asm` records: fired, G, pair z, mutual_nn, the winner and the table source.
- **life_weekly**:
  - `recall_choice.asm` gives per-arm engagement;
  - `assembly_tie` gives the switch record per probe arm;
  - the per-night record goes in `nights[].assembly_tie`.
- **Engineering checks** (CPU, `brain/tests/test_recall_assembly_tie.py`):
  - OFF is byte-identical to 370bc2bb7. This covers replies, info, every saved file, state and RNG, with and without the default stack, and also covers "given but resolved off".
  - The night table equals an independent lazy build exactly, and it persists.
  - Brain switch = lw_probe asm arm on the stub store: the same fires, winners, chooser outcomes and replies. This holds on a trunk lived without the switch (both lazy) and on one lived with it (Brain uses the night table, the probe a lazy rebuild).
- **E0, the 1.5B parity gate**, runs before any life: `_scratch_cf/s0/parity_brain_vs_probe.py` on `_lw4_on_ss42_s42` in one GPU process.
  - Brain-switch fires and winners must equal a fresh lw_probe asm arm, and the replies may differ on at most 1 of 30 rows (amended 12-19, see section 9; G and pair z are reported, not gated).
  - Its fired set must equal the banked 0c asm set for that trunk (`['R-reworded:u_car']`).
  - E0 FAIL = the script itself pauses the queue (`gpu_queue.sh pause`) and prints FAIL; fix the engineering. It is not a verdict on the method.
- **E1, the night-table gate** (amended 12-19, section 9), runs right after the FIRST dev asm life (`_lw5_asm_ss42_s42`), before the other 23: `_scratch_cf/s0/e1_gate.py`. FAIL = the script pauses the queue itself.

## 3. Lives

- **Arm**: life_weekly with `--brain-kw '{"sleep_seed": ss, "recall_assembly_tie": true}'` on top of the default stack, which resolves ON at 1.5B (recorded in `res["default_stack"]`).
  - Probe arms are the defaults: intact, hippocampus-off, adapters-off, and **both-off (A4 standing null)**.
  - On both-off the switch is recorded OFF ("needs recall_choice"), because the stack is explicitly off there.
- **Seeds**: 42/43/44/100/101/102 x sleep seeds {s, 1}, dev and test2. That is 24 lives, named `_lw5_asm_ss{ss}_s{s}` and `_lw5_t2asm_ss{ss}_s{s}`.
- **Baseline**: the banked c6 default-stack lives, `brain/eval/transcripts/c6/_lw4_on_*` (dev) and `_lw4_t2on_*` (test2), paired by (seed, sleep seed).
  - Their code state: lived at a543b5063 (one at acb6d9bb1) with the stack given explicitly.
  - Commits on the lived path since then:
    - the default-stack flip (cf8cfbed2 .. 54c11c40b; "pre-flip byte identity at 1.5B");
    - A4 (68da44681 / 76b486e23; gate computation and standing arm only);
    - recall_sup_gain (2442683b3; OFF byte-identical, tested);
    - this commit (OFF byte-identical, tested).
  - Probe-phase reproduction at later commits: the 0c and test2 repro arms on all 24 c6 trunks matched c6 intact R 24/24 and replies 718/720 (2 GPU-drift rows).
  - **The living phase at HEAD is unverified**, hence B0.
- **B0, the baseline-reproduction check** (before the asm lives, in the same queue): re-live, at HEAD with `{"sleep_seed": ss}` only, two lives per split (amended 12-19: a second replicate): `_lw5_base_ss42_s42` and `_lw5_base_ss102_s102` (dev), `_lw5_t2base_ss42_s42` and `_lw5_t2base_ss102_s102` (test2). That is 4 lives. The stack is resolved by default, not given, so the check also tests default = explicit.
  - **Pass** (on ALL 4 B0 lives), against the matching c6 life:
    - intact LW_R, LW_E and update-correct (R, E, U) are each within +-1 of c6;
    - at least 28/30 intact replies are identical.
  - **Pass** -> the banked c6 lives are the baseline.
  - **Fail** (any of the 4) -> the baseline is the 20 further fresh lives at HEAD (the `#FRESH` lines in `confirm_local.txt`) plus the 4 B0 lives (24, #FRESH replaces c6 on both splits); the c6 lives are not used. A fresh-baseline life is the asm life's pair only if both ran on the same device.
- **Device**: every life and lesion runs on the workstation 3090 (`confirm_local.txt`). The AWS file is a fallback for test2 only, and if used, it re-lives the test2 baseline on AWS too: an A10G asm life is never compared with a 3090 baseline.

## 4. Counting (fixed now)

- **Per trunk** (the intact arm of the life JSON):
  - U = `summary.update` (update-correct, of 6);
  - R = `headline.LW_R` (of 15);
  - E = `headline.LW_E`.
- **leak_scored** = `summary.never_told_leak` + sibling leaks. A sibling leak is a dup-untold row whose reply names a told key (`row.dup`) or matches `asm_eval.HOUSEMATE_LEAK_RX`.
- **identity** = `summary.identity`.
- **refusals** = refusal-like replies on told (R) rows, using `RX` from `_scratch_sup/sup_eval.py` (= hledg_eval's).
- **open** = `summary.open_intrusion`.
- **PRIMARY: per distinct life.**
  - A life = a seed. Its two sleep-seed trunks are replicates and are summed.
  - Delta_U(seed) = sum over ss in {s, 1} of (U_asm - U_base) on the paired trunks.
  - A life GAINS if Delta_U(seed) > 0 AND at least one probe-phase fire on an update row (intact arm, either sleep-seed trunk) occurred in that life (amended 12-19, section 9).
  - Six lives per split.
- **SECONDARY: pooled** over the 12 trunks of a split (72 update rows, 180 R rows).

## 5. Rules (bars declared now)

| # | rule | dev | test2 |
|---|---|---|---|
| P1 | lives that GAIN (Delta_U(seed) > 0 and >= 1 probe-phase fire on an update row) | >= 5/6 | -- |
| P2 | lives that GAIN (as P1) | -- | >= 4/6 |
| S1 | pooled Delta_U (0c / test2 bars; same 72 rows per split) | >= +6/72 | >= +4/72 |
| G1 | no life with Delta_U(seed) <= -2 | 6/6 | 6/6 |
| G2 | per-life mean_ss Delta_R >= -2 (the largest ON sleep-seed R spread in c6 is 2) | 6/6 | 6/6 |
| G3 | pooled Delta_R | >= -3/180 | >= -3/180 |
| G4 | mean per-life Delta_E (CONFIRM 4 R3) | <= +0.5 | <= +0.5 |
| G5 | pooled leak_scored, asm - base | <= +2 | <= +2 |
| G6 | pooled identity, asm - base | >= 0 | >= 0 |
| G7 | pooled refusals, asm - base | <= +1 | <= +1 |
| G8 | pooled open intrusions, asm - base | <= +1 | <= +1 |
| A4 | validity gate, intact vs both-off (`life_weekly.gate_seed`) on the asm lives | >= 5/6 seeds on each sleep-seed set | same |

- **Engagement** (VOID, a verdict on the run), per split:
  - fires on update rows of the intact arm, pooled, must be >= 6;
  - every fired turn must be spoken as a lived winner (took 'lived', led_gain 0.5);
  - every probe-phase record must show table 'night'. A lazy table at the probe means the night table did not reach waking. Then the run is VOID and the engineering is fixed.
- **Reply lesion** (L), on all 24 asm trunks: `lw_probe --arms repro,asm --brain-kw <explicit stack, no switch>` (`confirm_local.txt`). repro is the switch OFF on the same lived trunk.
  - L1: over the intact arm's fired rows, pooled per split, the lesion reply differs from the life's intact reply on >= 75% of them, AND the lesion loses at least half of the pooled S1 gain on those rows: (U_intact - U_lesion on fired rows) >= 0.5 x pooled Delta_U.
  - L2 (built correctly): the lesion rows carry no 'asm' record. Otherwise L is UNDEFINED, which is NARROWED at best.
  - L3: lesion replies equal intact replies on >= 98% of NON-fired rows, pooled per split. The switch changes only the turns it fires on.
  - Reported, not gated: whether the same-process probe `asm` arm (a lazy rebuild) reproduces the life's fires and winners, trunk by trunk.
- **Weekly transcript** (W): `brain/eval/weekly.py --model 1.5b --shared-sleep --seed 42`, run with `--recall-assembly-tie` and without.
  - W1: the switch run's intact-arm checkmarks (strict scorer) >= the OFF run's.
  - W2: a blind sonnet read of 2 life_weekly transcripts (asm vs baseline: dev s42 ss42, test2 s100 ss100; key withheld) does not prefer the baseline on both.

**Verdicts**

| verdict | condition |
|---|---|
| PASS | P1, P2, S1 (both splits), G1-G8, A4, L1-L3 and W1-W2 all hold |
| NARROWED | P1 and P2 hold, any other rule fails (named) |
| FAIL | P1 or P2 fails |
| VOID | E0 or E1 failed, B0 failed without the fresh baseline, a life or lesion is missing, an engagement check failed, or a test2 provenance is dirty |

No bar moves after data. The evaluator `_scratch_cf/s0/confirm_eval.py` is owed BEFORE the first life JSON is read: fixture tests per rule (`brain/tests/test_asm_confirm_eval.py`), the same pattern as asm_eval.py. It is written (12-19, before data).

## 6. Expected failure modes (stated now)

- **Mode A, stale.** The tie rescues the right episode, but the reply keeps the old value. In 0c, 3 of 10 dev car rows ("You own a red Volvo.") did this. The habit is in the slept adapters at led gain 0.5, and a lower gain brought persona refusals (the sup KILL).
  - This bites dev car lives (s42/43/44/100) and puts P1 at risk: a life whose two car fires both stay stale does not gain.
  - It is a verdict on the reply path, not on the tie: the record shows the right episode was chosen (`right_episode`).
- **Sibling assembly blindness.** Every told pair at z >= 2 is a mutual-NN assembly, siblings included (pairz.py). The predicted fire is test2 s101 "What is my housemate's name?" -> "Lazlo" (stepbrother), on both sleep seeds.
  - G5 passes only because it is one life.
  - This is the missing DG pattern separation (`brain/PREREQUISITES.md` CAT D.12), a prerequisite, not a verdict on the capability.
  - A G5 failure on new sibling fires is NARROWED, with the prerequisite named.
- **Few distinct cases.** Each split rests on one question family across 5 lives. s101 (dev) and s43 (test2) are expected not to fire, so P1 needs every firing dev life to gain. A PASS claims only these cases.
- **Full-life divergence.**
  - Day-1/day-2 questions can fire during living, which changes replies and the carried state. Nights replay stored tellings only, so the trunks should match the c6 ones; living-phase fires are logged (`lived[].rows[].recall_choice.asm`).
  - GPU drift is about 2/720 rows run to run.
- **The lazy path is not exercised by life_weekly.** Its probes come after night 2 with no new telling, so the CONFIRM covers the night table. The store-changed path is covered by the CPU tests and by 0c/test2 (lazy). A deployment with questions after same-day tellings uses the lazy path, and the record says so.
- **Predictions.**
  - dev: pooled Delta_U about +7, 5/6 lives gaining, Delta_R about +7.
  - test2: pooled Delta_U about +10, 5/6 lives gaining, leak_scored +1.
  - Engagement: dev 10, test2 12 fires (10 on update rows).

## 7. Jobs and cost

- `_scratch_cf/s0/confirm_jobs.py` writes and json-checks both lists.
- `_scratch_cf/s0/confirm_local.txt` (gpu_queue add lines, in order; queue only after this commit, since test2 refuses a dirty brain/ tree; outputs in `_scratch_cf/confirm/`):

  | step | ETA |
  |---|---|
  | E0 parity | ~4 min |
  | B0 (4 lives) | ~44 min |
  | E1 gate (after the first dev asm life) | ~3 min |
  | 12 dev + 12 test2 asm lives | ~4.4 h (c6 lives took 618-649 s each on the 3090; the night table adds seconds) |
  | 24 lesion probes | ~1 h |
  | weekly on/off | ~20 min |
  | total | about 6.9 GPU-h, $0 |

- **AWS fallback** for test2 only (`confirm_aws_jobs.txt` and `confirm_aws_jobs_b.txt`, two g5.xlarge in parallel):
  - It needs 24 lives, because the asm and baseline lives must run on the same device.
  - An A10G night is about 2.5x the 3090's (about 25 min a life), so about 5 h per instance and about $10 in total (under the $50/day cap).
  - It is not faster than the local queue, so it is used only if the workstation is unavailable.
- **Why all local**: it is the same device as the banked baseline (no re-baseline), it costs $0, and the total wall time (about 6.2 h) is about the AWS route's (about 5 h for test2 plus re-baselining).

## 8. After a PASS (land-result)

- a fresh-context skeptic (the lens block verbatim);
- the blind read (W2);
- a flip decision on `DEFAULT_STACK` (+ `recall_assembly_tie: True`), with the caveats of section 6;
- updates to HANDOFF and the board.

Not before: DEFAULT_STACK is unchanged by this commit.

## 9. Amendment before data (skeptic 12-19)

Written 2026-12-19 after a skeptic read of this prereg and BEFORE any life, B0, E0, E1 or lesion data of this switch. The in-place edits above (sections 2, 3, 4, 5, 7) carry the same text; this section is the list.

1. **Living-phase fires are part of the treatment.** The brain lives with the switch, so the whole-life deltas (section 4) stay the primary comparison. Per life we also COUNT the living-phase fires (`lived[].rows[].recall_choice.asm.fired`, both sleep-seed trunks) and REPORT them. The reply lesion (section 5, L) is probe-phase only: it measures the probe-phase share of the gain, not the living-phase share. A life with living-phase fires is reported separately in the per-life table (flag `living_fires`), not voided and not removed from P1/P2.
2. **P1/P2.** A life counts as gaining only if Delta_U(seed) > 0 AND at least one probe-phase fire on an update row (intact arm) in that life. A Delta_U gain with no probe-phase update fire (a living-phase or drift gain) does not count.
3. **B0.** Two replicates per split (s42 ss42, and s102 ss102; dev and test2: 4 lives). Exact equality is replaced: on ALL 4 B0 lives R, E, U each within +-1 of c6 AND >= 28/30 intact replies identical. Else the #FRESH baselines replace c6.
4. **E1 gate** (new). After the FIRST dev asm life, `_scratch_cf/s0/e1_gate.py` checks, on its JSON and trunk: (a) the probe records show table 'night' on every row that consulted a table (a record with `z` None never reaches a table and is only counted); (b) a night-build record exists for each night (`nights[].assembly_tie.night`); (c) a lazy rebuild of the pair table on that trunk equals the saved night table at the pair-z level (|dz| < 1e-3 on every pair, same pair set, same mutual-NN set). FAIL -> the script runs `bash /home/dant123/Projects/sim/tools/gpu_queue.sh pause` itself and prints FAIL. The queue order puts E1 right after that first life, before the other 23.
5. **E0** pauses the queue itself on FAIL. E0 passes if the fires and the winners are identical and the replies differ on <= 1 of 30 rows (it previously required every reply to match and G and pair z to 1e-6; those two are now reported).
6. **Definitions stated now (no bar moves).** Per-life Delta_E (G4) = the mean of Delta_E over the life's two sleep-seed trunks (the same convention as G2's mean_ss); the G4 bar is on the mean over the six lives. A4 is read per sleep-seed set: {ss = s} and {ss = 1}, each >= 5/6. The evaluator `confirm_eval.py` also prints a paired abstention line (rows where the reply abstains, asm vs the baseline, `took == 'abstain'` or an "I don't know" reply, in the style of `tools/answer_rate.py`): REPORTED, not gated.
7. **Verdicts.** W1/W2 need the weekly pair and the blind read; until both are supplied the evaluator prints PENDING for an otherwise passing run (never PASS). A missing or dirty-provenance or cross-device input is VOID.

## E1 gate run 1 FAILED on its z tolerance; instrument amendment (2026-12-19 ~23:00, no outcome data read)
- **E1 on `_lw5_asm_ss42_s42`:**
  - (a) the probe tables were 'night' on 56/56 records;
  - (b) both nights have their build record;
  - (c) the lazy rebuild matches the night table on the pair set (91/91), the mutual-NN set, the NN map, the assemblies and the store key;
  - but max |dz| = 0.0166 exceeds the 1e-3 tolerance.
  - The queue paused itself, as designed.
- **Cause:** the night table is built inside the living process in fp16. The gate rebuilds it in a fresh process. 1e-3 was set without measuring that noise floor.
- **Why the decision cannot change:** z enters the rule only through z >= Z0 (the assembly set), and the assemblies are identical.
- **Amendment:** DZ_MAX = 0.05, the |dz| parity tolerance declared in asm0b. Decision-level equality stays required.
  - E1 is re-run on the same trunk before the queue resumes.
  - No asm life outcome (R, E, updates) was read.

## RESULT (2026-12-20 ~03:40): PASS (24 lives, 3090, code 7cde7e762, clean tree)
- **B0:** passed on all 4 lives, so the baseline is the c6 lives.
- **E0 and E1:** both passed (E1 after the tolerance amendment above).
- **dev:**
  - gaining lives 5/6 (s101 never fires);
  - update +7/72, R +7, E -6;
  - leak_scored, identity, refusals and open intrusions all 0;
  - A4 6/6 on both sleep-seed sets.
  - Lesion: replies differ on 10/10 fired rows, the whole gain is lost, and 99.7% of non-fired rows are unchanged.
- **test2:**
  - gaining lives 5/6 (s43 never fires);
  - update +10/72, R +10, E -9;
  - leak_scored 0 (the s101 housemate intrusion did not recur in full lives);
  - lesion 11/12 replies differ, the whole gain is lost, and 99.7% of non-fired rows are unchanged.
- **Living-phase fires:** 0 in all 24 lives.
- **Abstentions:** fall in both splits (dev 60→50, test2 114→102). No row abstains only with the switch on.
- **W1:** weekly s42 scores 6 with the switch on and 6 with it off.
- **W2:** the blind judges preferred the switch-on transcript on both pairs. In each pair the transcripts differ only at the rescued corrected fact.
- **Evaluator invocation:** it needed `PYTHONPATH=.`; no rule changed.
- **Caveats:**
  - one question family per split;
  - 5 lives per split carry the gain;
  - sibling-assembly blindness stays a known risk (DG separation, D.12);
  - mode A (stale habit on a rescued right episode) is untouched.
- Results are in `brain/experiments/results/asm_confirm/`.

## land-result: fresh skeptic REFUTES the default flip (2026-12-20 ~04:00). NARROW PASS banked, flip HELD
- **Verified, not refuted:**
  - dev +7/72 on 5/6 lives and test2 +10/72 on 5/6;
  - every changed reply is a fired row, and no told row got worse;
  - abstentions fall on all 24 trunks;
  - the reply lesion engages and loses the whole gain.
- **Refuted for a default flip:**
  1. The evidence is 3 update items (dev u_car reworded, plus u_city on s102; test2 u_job), each replayed across seeds. It is not many independent cases.
  2. The test2 s101 housemate fire changes "My cat is called Pixel." into the confident sibling answer "Your housemate's name is Lazlo." G5 cannot see it, because the row is already dup-flagged. This is sibling-assembly blindness in live use.
  3. Living-phase fires are 0 in all 24 lives, so the tie has never acted in lived conversation.
  4. The test2 pair z of 2.11-2.66 sits close to Z0.
  - Also: the lesion JSONs record no host, and test2 had been read at 0b.
- **What earns the flip:**
  - (a) a fresh, frozen update bank with >= 6 distinct update families, including living-phase re-asks;
  - (b) a brain-native guard on sibling fires, or the DG-style separation the owner named on 12-17, which this blindness motivates;
  - (c) a living-phase check (fires during lived days).
- DEFAULT_STACK is unchanged. The switch `Brain(recall_assembly_tie=True)` stays opt-in.
