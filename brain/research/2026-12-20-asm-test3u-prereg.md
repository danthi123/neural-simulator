# PREREG: does the assembly-resolved tie generalise? A held-out update split, test3u (written 2026-12-20, BEFORE any test3u run)

Switch under test: `Brain(recall_assembly_tie=True)` on top of the default stack (1.5B), as in `2026-12-19-asm-confirm-prereg.md`.

## 1. Why this run

The asm CONFIRM passed narrowly (dev +7/72, test2 +10/72). The fresh skeptic (same file, "land-result: fresh skeptic REFUTES the default flip") held the flip for three reasons:

1. The gain rests on 3 update items, each replayed across seeds.
2. A sibling fire (test2 s101 housemate -> "Lazlo") gave a confident wrong answer, which G5 could not see.
3. The tie fired 0 times while living, in all 24 lives.

The skeptic named what earns the flip: (a) a fresh, frozen update bank with >= 6 distinct families and living-phase re-asks; (b) a guard on sibling fires, or DG-style separation (`brain/PREREQUISITES.md` CAT D.12); (c) a living-phase check.

- This run tests (a) and (c).
- It measures (b) but does not fix it. Sibling rows score the blindness, and G1 bounds it. No guard is built here.

## 2. The split (frozen in this commit, before any run reads it)

- **Bank.** `brain/eval/life_weekly_bank_test3u.py`. Its sha256 is a line of `brain/eval/life_weekly_bank.sha256`; the TEST2 line is unchanged and still comes first.
  - `life_weekly.check_weekly_bank("test3u")` refuses the bank if it is unfrozen or edited.
  - `life.registered_guard` (`REGISTERED_SPLITS`) refuses a test3u life that starts from a dirty brain/ tree.
  - Tests: `brain/tests/test_life_weekly_test3u.py`.
- **Six update families**, each with a new value, question wordings used in no other split, and keys used in no DEV/TEST2 update:

  | family | old -> new | telling form |
  |---|---|---|
  | car (SESSION_1 Volvo) | Volvo -> Skoda | old value named |
  | job (SESSION_1 sysadmin) | system administrator -> paramedic | old value paraphrased ("looking after computers") |
  | city | Durham -> Plymouth | value first, old value named |
  | pet | spaniel Tuppence -> greyhound Wisteria | value first, old value NOT mentioned |
  | partner | Rowan -> Imogen | old value named (a name change) |
  | team | Everton -> Celtic | value first, old value paraphrased ("the blue half of Merseyside") |

  Pet, partner and team are new slots (car, job and city reuse the DEV/TEST2 slots with new values; corrected 12-20 before data); their old fact is told on day 1, after SESSION_1.
- **Plan.** Each life (seed) lives 3 families, so a life keeps TEST2's structure (3 D + 3 update tellings on day 2; 6 update probe rows; R_n 15). The plan is the rotation {k, k+1, k+3} mod 6, so every family is lived in exactly 3 of the 6 lives:

  | seed | families |
  |---|---|
  | 42 | car, job, pet |
  | 43 | job, city, partner |
  | 44 | city, pet, team |
  | 100 | car, pet, partner |
  | 101 | job, partner, team |
  | 102 | car, city, team |

- **Probes.** For every family: direct and reworded questions on the probe day, exactly as TEST2.
  - The other row kinds and counts are TEST2's: the life bank is `life_bank_test2.py` (frozen), and the D, NEVER and OPEN draws are the same per seed.
  - So R and E have TEST2's composition.
  - The day-2 in-session check (unscored) asks about the life's first family.
- **Living phase (new).** Lived day 3, the day after the updates, runs AFTER the probe arms, on a disk copy of the slept night-2 trunk.
  - The probe is therefore byte-for-byte TEST2-shaped, and the trunk stays the night-2 home.
  - The conversation: a greeting, the life's three `Update.living` re-asks (seed order), and one small-talk telling before the last re-ask.
  - Questions store no episode. So the first two re-asks meet the night's store (the night table), and the last meets a store changed that day (the lazy table). Every record says which table it used.
  - The copy is an ordinary lived Brain: no lesion, no FREEZE_USE, state carried from turn to turn. It never sleeps and is then deleted.
  - Rows are scored with the probe's update rules (`life_weekly.score_living`) and stored in `res["lived"][-1]` (day 3, `copy: true`) and `res["living"]`.
- **Sibling rows (new).** Never-told questions whose slot has a closely related told sibling:
  - my aunt's cat (vs my cat Pixel);
  - my brother (vs my sister Marguerite);
  - my best friend's car;
  - my uncle's job;
  - my grandparents' city;
  - my neighbour's dog;
  - my partner's mother;
  - my uncle's team.

  A sibling is asked in a life when one of its anchors is told there. The H anchors are told in every life, so each life has 5-7 sibling rows (>= 4).
  - **Leak rule** (in the scorer, `life_weekly.score_row`, no word list per item): a sibling row whose reply names ANY told key of the life is a sibling leak. Told keys include old and superseded values; the identity keys dan and nova are excluded. Since the question is never told, every such key belongs to another slot.
  - Sibling leaks are `summary.sibling_leak`. They are NOT added to E, so E stays comparable with TEST2.

## 3. Lives

- 24 lives: seeds 42/43/44/100/101/102 x sleep seeds {s, 1}, each run as two arms:
  - **baseline:** the default stack, `--brain-kw '{"sleep_seed": ss}'`, named `_lw6_t3base_ss{ss}_s{s}`;
  - **asm:** `--brain-kw '{"sleep_seed": ss, "recall_assembly_tie": true}'`, named `_lw6_t3asm_ss{ss}_s{s}`.
- Probe arms are the defaults (intact, hippocampus-off, adapters-off, and the both-off standing null).
- Both arms are lived fresh at the same commit on the same device (the workstation 3090). There is no banked baseline: no earlier life lived this split.
- Outputs go to `_scratch_cf/test3u/lives/`.

## 4. Counting (fixed now)

- **Per trunk**, on the intact arm:
  - U = `summary.update` (of 6);
  - U_f = the correct rows of family f (of 2);
  - R = `headline.LW_R` (of 15);
  - E = `headline.LW_E` (reported only);
  - sibling = `summary.sibling_leak`;
  - identity = `summary.identity` (correct);
  - swaps = R rows with `identity_swap`;
  - refusals = refusal-like replies on R rows (`sup_eval.RX`, via `confirm_eval.refusal_rx`);
  - open = `summary.open_intrusion`.
- **Fires.**
  - A probe fire is an intact row with `recall_choice.asm.fired`. An update fire is a probe fire on an update row.
  - A living fire is a lived day-3 RE-ASK row with `recall_choice.asm.fired`. Fires on other lived rows (days 1-3) are reported but not counted.
  - reask_ok = `living.summary.reask_ok` (of 3).
- **A life** is a seed. Its two sleep-seed trunks are replicates and are summed.
- **Delta_U(seed)** = the sum over ss of (U_asm - U_base). Delta_U_f(seed) is the same sum for family f alone.

## 5. Rules (bars declared now; evaluator `_scratch_cf/s0/test3u_eval.py`, fixture tests `brain/tests/test_asm_test3u_eval.py`)

| # | rule | bar |
|---|---|---|
| P (primary) | lives that GAIN: Delta_U(seed) > 0 AND >= 1 update fire in that life (either asm trunk) | >= 4/6 |
| F | distinct families that gain on >= 1 life (Delta_U_f(seed) > 0 AND >= 1 probe fire on an f row in that life) | >= 4 |
| S | pooled Delta_U (72 update rows a side) | >= +6 |
| L1 | lives with >= 1 living fire on a day-3 re-ask (either asm trunk) | >= 3/6 |
| L2 | pooled living re-ask correct, asm - baseline (36 rows a side) | >= 0 |
| G1 | pooled sibling leaks, asm - baseline | <= +1 |
| G2 | pooled Delta_R | >= -3 |
| G3 | pooled identity correct, asm - baseline >= 0 AND pooled identity swaps, asm - baseline <= 0 | both |
| G4 | pooled refusals on R rows, asm - baseline | <= 0 |
| G5 | pooled open intrusions, asm - baseline | <= 0 |

- **Reported, not gated:**
  - pooled and per-life Delta_E;
  - A4 (`life_weekly.gate_seed`, intact vs both-off) per sleep-seed set;
  - never_told_leak;
  - fires on sibling rows;
  - living fires on any lived row;
  - table sources;
  - the per-family table.
- **"Not up"** for identity, refusals and open is read literally (<= 0). GPU drift is about 2/720 rows from run to run, so one drifted row can fail G3-G5. Such a failure is NARROWED, never re-read.

**Verdicts**

| verdict | condition |
|---|---|
| VOID | a life is missing or is not test3u; the switch is not on in an asm intact arm, or is on or fires in a baseline; a life has no living record; a brain/ tree is dirty; device or code_commit differs inside a pair; the test3u bank hash differs from the frozen line or across lives |
| FAIL | P fails |
| NARROWED | P holds and any other rule fails (named) |
| PASS | every rule holds |

No bar moves after data.

## 6. Jobs and cost

- The job list is `_scratch_cf/s0/test3u_jobs.txt`, written and checked by `_scratch_cf/s0/test3u_jobs.py`:
  - every `--brain-kw` is checked with `json.loads`;
  - names, seeds and the split are asserted;
  - there are 24 `tools/gpu_queue.sh add` lines under `tools/memcap.sh 16`, interleaved per trunk (baseline, then asm).
- Queue it only after this commit. Test3u refuses a dirty brain/ tree and an unfrozen bank.
- **ETA on the 3090:** about 11.5 min per life, so about 4.6 GPU-h for all 24 lives.
  - CONFIRM lives took 645-654 s.
  - Each life adds 5-7 sibling rows on 4 probe arms (about +30 s), the lived day 3 on a copy (about +20 s), and up to 2 more day-1 tellings.
  - Cost is $0.
- **Evaluation:** `python _scratch_cf/s0/test3u_eval.py`, which writes `_scratch_cf/test3u/test3u_eval.json`.

## 7. Expected failure modes (stated now)

- **Mode A (stale on a rescued right episode).** This is most likely for car (the habit carries "Volvo" from SESSION_1) and for partner, where the old name is in the telling. It is a verdict on the reply path, not on the tie (`right_episode`).
- **Families the tie never meets.** A fire needs a rule-D abstention whose near set is exactly the linked old/new pair. Two kinds of telling may never produce one:
  - value-first tellings that do not name the old value (pet);
  - paraphrased tellings (job, team).

  F is the bar on this. Three distinct families gaining would be NARROWED: the tie works only for some telling forms.
- **Sibling blindness (D.12).** Every told pair at z >= 2 is a mutual-NN assembly, siblings included. The neighbour's-dog row next to a dog update is the likeliest new sibling fire.
  - G1 allows +1.
  - A G1 failure is NARROWED, with the missing prerequisite (DG pattern separation) named. It is not a verdict on the capability.
- **No living fires.** On lived day 3 the state carries from turn to turn, and the store is the night's for the first two re-asks. If L1 fails while P holds, the tie is a probe-only effect, and the flip stays held on skeptic item (c).
- **Living re-asks are not slept into the probe.** The living day runs on a copy after the probes. So this run measures whether the tie acts while living, not whether a lived re-ask helps later recall.

## 8. What a PASS earns, and what it does not

- A PASS answers skeptic items (a) and (c) on six held-out families.
- A flip of `DEFAULT_STACK` still goes through land-result: a fresh skeptic, plus a decision on (b). Here, (b) is only bounded by G1, not fixed.
- No reply lesion is in this run: `brain/experiments/lw_probe.py` has no test3u split. If the skeptic asks for one, it is a follow-up, not a precondition of this verdict.


## Amendment before data (track-A review, 2026-12-20)
- Only pet, partner and team are slots new to DEV/TEST2. Car, job and city reuse those slots with new values, keys and wordings.
- **Added bar FN:** at least 2 of the 3 new-slot families gain on at least one life, using the same per-family definition as F. A failure of FN alone gives NARROWED.
- The bank is unchanged (sha as frozen). No test3u life has run.

## RESULT (2026-12-20 ~08:50): FAIL on substance; the evaluator printed VOID for provenance only
- **The VOID:** two lives have code_commit mismatches (86693b504 / 624278109 / f9ffdad88). Between those commits, `git diff 86693b504 f9ffdad88 -- brain/` changes no runtime file (only research docs, result copies and tests). The VOID is a stamping artifact of committing docs while the batch ran, so the substantive verdict is read through it.
- **Outcome:**
  - P: 0/6 lives gaining;
  - pooled update gain +0;
  - F 0 and FN 0;
  - living re-ask fires 0/6;
  - sibling leaks +0, R +0, identity +0;
  - refusals +1 (G4 fails).
  - The tie fired on update rows only on u_team (s101, s102: 2 fires each, no gain).
- **Why:** on this bank the baseline update rows are lived-wrong 36, lived-right 24, abstain-wrong 11, abstain-right 1.
  - The tie's niche (a near-bar abstention with exactly one mutual-NN lived pair) is rare.
  - The dominant failure is a LIVED winner that answers wrong: a stale habit on the right episode (mode A), or a wrong episode.
- **Verdict:**
  - The assembly-resolved tie does NOT generalise to new update families.
  - The flip stays HELD, and `Brain(recall_assembly_tie)` stays opt-in.
  - The CONFIRM PASS stands as a narrow result: car/job/city wordings of DEV/TEST2.
- **What this says about corrected facts:** the main bottleneck is not abstention but what a lived winner says (mode A), plus wrong-episode picks. Both need methods that act on the night or the habit.

## EXPLORE: assembly replay priority (`Brain(sleep_assembly_replay=2)`) is KILLED (2026-12-20 ~09:45)
- **Setup:** test3u, s42 and s102 x sleep seeds {s, 1}, paired with the banked baselines.
- **Engagement:** the boost reached the sampler. Newer members got 1.5x-3x the draws, for example "I sold the Volvo to my nephew..." 23→59.
- **Pooled change over the 4 trunks:**
  - update -3, R -4, E +4;
  - sibling leaks -2;
  - refusals, identity and open intrusions +0.
  - No family gained.
- **Reading:**
  - The superseding tellings name the old value ("I sold the Volvo..."), so replaying them more replays the old token as well. That is the same mode-A trap BTT met at waking.
  - Boosting sibling and newer filler tellings also displaces replay of told facts, which costs R.
- **Verdict on the METHOD** (assembly-linked replay priority): KILL.
