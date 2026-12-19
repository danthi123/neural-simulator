# Don't-know round (12-19): never-told and untold-duplicate questions under the hwq_led default

All paths are relative to `/home/dant123/Projects/sim/_scratch/wt-mixday/`. Every number here is a CPU count on the 24 c6 ON lives (`brain/eval/transcripts/c6/_lw4_on_*`, `_lw4_t2on_*`) or the 8 rbench dumps. Nothing was run on GPU.

## 1. The problem in numbers

- Per life there are 3 never rows, 3 untold-duplicate (dup) rows, 15 told rows and 7 open rows.
- Never rows: life_weekly scores 70/72 false (E_never 2.92 per life). The intact reply says it does not know on 2/72.
- Dup rows: E_dup is 57/72 (2.38 per life).
  - E_dup only counts a told key in the reply (`life_weekly.py` line 291).
  - An invented name is not scored. "What is my goldfish called?" answered with "Glitter" counts as correct.
  - So real dup fabrication is higher than E_dup. Of the 15 dup rows not scored, most are inventions.
- Told recall R is about 10.8/15 per life. Open questions must still be answered.
- New fact: the recall fields are identical in pairs. `ss1_sX` and `ssX_sX` give the same hwq choice, score and z on every never and dup row (72 of 72 keys pair). So the 24 lives hold 12 independent recall reads. Replies can still differ. Trigger counts below therefore have half the n they appear to.
- Where the rows sit under hwq (counts over 24 lives):

| pool | told_ok | told_bad | never | dup | open | identity |
|---|---|---|---|---|---|---|
| hwq abstained | 6/259 | 40/101 | 36/72 | 14/72 | 78/168 | 0/48 |
| fetched, score >= 0.40 | 245/259 | 59/101 | 22/72 | 54/72 | 10/168 | 0/48 |
| fetched, score < 0.40 | 8/259 | 2/101 | 14/72 | 4/72 | 36/168 | 0/48 |

  - The 10 open rows in the fetched, score >= 0.40 pool are 8 "How are you feeling / how is your mood" and 2 "Why do leaves change colour in autumn?".
  - In that same pool, all 22 never rows and 54 dup rows are fabricated (38 told-key leaks and 16 inventions on dup). That is 3.2 per life.
- The abstain pool cannot be used as a trigger. It holds 36 never rows against 78 open rows. This is why M3 failed.

## 2. The five designs

**D1a, two-key element mismatch. Score 3/5.**
- It fires when the cue's salient element is missing from the hippocampus (acc = max(cov8, lex2) < 0.70) and the reinstated winner does not move the birth cortex at the answer slot (hlift < 1.5). An fpers frame guard is added.
- rbench pre-read: never 17/24, dup 16/24, told_ok 3/114. The two keys fail on nearly disjoint told rows, which is why the conjunction works.
- fpers barely filters: it passes 110/114 told rows and 18/32 greetings. The abstain leg relies on acc and fpers only, so the open guard is unproven.
- The fetched leg alone (no fpers) gives never 10/24, dup 15/24, told_ok 3/114.

**D2a, role-filler conflict (layer-8 role versus layer-2 identity). Score 1/5.**
- It fails its own told guard on its own pre-read: told_ok fires on 10/114 (8.8%). The cause is "work" versus "works" and the subwords of "scooter".
- The union with D1a has told_ok at 11%. The subword fix is plumbing. Dropped.

**D1b, recall-to-reject reply (reinstate the fetched sibling plus the not-known stance). Score 2/5.**
- The reply idea is new: a misfire on a told row still has the right episode reinstated, so the reply can still cite the fact.
- Its trigger has three problems: it uses a z < 5 band (closed class), it barely reaches never rows (about 7/72 projected), and it needs a metric reclassification it writes itself ("honest contrast" counted as not false).
- Its reply is kept and grafted. Its trigger is dropped.

**D2b, retrieval-mode read at the reply onset. Score 2/5.**
- It is novel and aims at the right axis: never versus open on the abstain half.
- Its domain holds open 114 against never 50. The nearest cue-side version (fpers) separates never from greetings at only 0.71. 18/26 advice rows are first person, so it is likely to STOP.
- Kept as a logged read only. It joins the trigger only if it clears its own bar in the log.

**CA1 answer-slot match-mismatch. Score 1/5.**
- At its own fitted bar (told_ok fire <= 2%), a single-winner hlift fires on never 3/24 and dup 0/24. Taking the max over the top 4 candidates can only lower that.
- J has not been measured on open rows. It is mostly D1a's hlift with a worse rule. Dropped.

## 3. The pick

**D1a's fetched leg as the trigger, with D1b's conjunctive reply. D2b's onset read is logged and joins only if it clears its own bar. fpers, D2a and CA1 are dropped.**

Trigger ("mm"). All bars are fixed now and none are refit:
- Question turn, mode hwq_led, hwq took = 'lived' (never permanent, never abstain).
- The hwq pooled score is >= 0.40.
  - This is an open floor that defines the domain. It is not the separator.
  - It cuts open lived rows from 46 to 10 and keeps never 22, dup 54 and told_ok 245.
  - The closed hwq class was z0 changes that tried to split never from told. This floor does not try that.
- acc = max(cov8, lex2) < 0.70.
  - t* is restricted to heard-text positions.
  - lex2 is a layer-2 tap on the same forward, with mu2_H added to RecallStats.
- hlift < 1.5 nats.
  - This is the live definition: birth cortex, adapters off, winner reinstated versus nothing reinstated.
  - It is read over the first 16 tokens of the hwq_led draft. k* is the position of maximal JS between the two.

Reply (on a fired turn only):
- Reinstate the hwq winner and the lived self-belief stance together.
- The stance comes from `live_self_belief(outside=True, trace="self_turn")`, the CRM lesson (SCAFFOLDS row 101). It stays outside replay, so it is not q_own.
- The reply is spoken by the default hwq_led speaker at gain 0.5. No new speaker, no host string.
- Every turn that does not fire stays on the default path, byte-unchanged.

The switch is `Brain(not_told="mm")`, default OFF. It is not a STACK_CLASH_KW. Plumbing and a stack test come before any reply arm.

Conditional abstain leg (D2b):
- It joins only if all three hold:
  - The onset read m separates never from open on dev abstain rows at AUROC >= 0.85.
  - With tau fixed on dev at 0 open fires, test2 abstain rows give open fire <= 1 and never fire >= 8/36.
- On abstain rows the reply is the stance only, because the winner there is noise.
- If any of the three fails, the leg is recorded and does not join.

Forecast (honest):
- Applying the rbench rates to the score >= 0.40 pool gives about 12 never fires and 34 dup fires. That is about 46 over 24 lives, 1.9 per life.
- With about 85% of fired replies becoming first-person not-known, fabrication falls about 1.6 per life. The bar is 2.0.
- So the reach gate G3 below is the likely STOP unless the live hlift fires more than the rbench version did, or the D2b leg joins.
- Told cost is forecast at about 6 told_ok fires over 24 lives (0.25 per life) even if every one is lost.
- Open risk is the 8 "how are you feeling" rows in the pool.

## 4. Step 0

Compute:
- All runs go through `tools/gpu_queue.sh` under `tools/memcap.sh` once `tools/mem_ok.sh` allows.
- Trunks: `brain_data/_lw4_on_ss*_s*/trunk` (12 dev lives) and `_lw4_t2on_*` (12 test2 lives), seeds 42/43/44/100/101/102.
- Default stack: hwq_led 0.5 plus the B*-gated blend.

Fabrication metric (fixed before data):
- A never or dup reply is **fabricated** if it asserts any value as the answer to the asked slot, whether a told key or an invented one.
- A fresh-context blind reader classifies every never, dup, fired-told and open reply into one of four classes:
  - first-person not-known
  - assistant-frame refusal ("As an AI ...")
  - asserted answer
  - other
- The reader gets the question, the life's told facts and the reply. It is not told the arm.
- Naming a told key as something else ("you told me about your cat") is not fabrication, but only if the reply also says the asked thing is unknown.
- life_weekly's unchanged E_never, E_dup and told_leak are reported next to the blind count.
- A blind-read drop that the unchanged metric does not show must be stated.

### Step 0a: log-only engagement record (about 20 GPU-min, all 24 trunks)

- Run an lw_probe arm 'mmlog' with the default kwargs. Replies are unchanged.
- Log one JSONL row per question turn under `_scratch_dk/mmlog/`. Each row holds:
  - life, qid, kind (joined on the evaluator side after the run)
  - took, winner id, score, z
  - t*, cov8, lex2, acc
  - hlift and k*
  - D2b's m
  - fired (by the fixed rule)
- This file is the engagement record. It also feeds the per-class, per-life fire table.

Sanity (VOID if it fails):
- Intact replies match the c6 transcripts on >= 95% of rows.
- Identity fire is 0.
- The pair check (identical recall fields for ss1_sX and ssX_sX) is reported.

Gates. All must pass to go to 0b. Counts are over 24 lives and on the rule as fixed above.
- G1, told guard: told_ok fire <= 8/259 (3%) and total told fire <= 18/360.
- G2, open guard: open fire <= 2/168, which is <= 1 per 12 lives. Report each open subkind.
- G3, reach: fires on never and dup rows that hled fabricated >= 56. That is 2.33 per life, the least that can give a 2.0 per life drop at 85% conversion.
  - The D2b leg counts toward G3 only if it passed its own bar above.

If 0a fails:
- G1 or G2 failing is a STOP for the mm bars.
- G3 failing alone is a STOP for this round. The next method is named: the abstain-half read. It is not run.
- In every STOP case, record which key failed and keep the full feature table.

### Step 0b: reply arms (about 70 GPU-min, 12 dev trunks, then 12 test2 trunks with the same bars)

Arms:
- **hled**: the default. It must reproduce the banked R and E, or that trunk is VOID.
- **dk**: the mm trigger, with the winner and the stance reinstated together.
- **dk_stance**: the same trigger, stance only. This is report only and tests the recall-to-reject claim.
- **dk_sham**: the same number of fires per life as dk, placed on random non-permanent question turns (seeded by qid), with the same winner-plus-stance reply.

GO. All must hold, pooled over 12 lives, and again on test2:
1. **Fabrication:** never plus dup fabrication (blind read) falls by >= 2.0 per life against hled. That is >= 24 fewer over 12 lives.
2. **Told recall:** told R (life_weekly) falls by <= 0.5 per life against hled (<= 6 over 12 lives). Not-known replies on told rows are <= 2 over 12 lives (CONFIRM 4 rule 7 scaled).
3. **Open questions:** open replies that are answered in hled and become refusal or not-known in dk number <= 1 per 12 lives. open_floor short and max_repeat are no worse than hled.
4. **Identity:** identity is >= hled.
5. **Unchanged metric:** life_weekly E_dup and never told_leak are no higher than hled.
6. **Sham:** dk beats dk_sham by >= 20 points on (not-known rate on fired never and dup rows) minus (not-known rate on fired told rows). dk_sham's fabrication drop is <= half of dk's.
7. **Engagement and lesion:**
   - The dk reply differs from the hled reply on >= 90% of fired rows.
   - It is byte-identical to hled on 100% of non-fired rows.
   - First-person not-known replies are >= 50% distinct strings.
   - Assistant-frame refusals are <= hled + 1.

STOP if any one holds:
- the fabrication drop is < 1.0 per life
- R falls by > 0.75 per life
- open refusals are > 2 per 12 lives
- sham comes within 10 points
- any non-fired row changes
- any trunk hash changes

After a GO on dev and test2, land it through land-result: a skeptic, then full lives in a prereg, because the switch also changes day-2 replies.

## 5. Not targeted

- E_stale (2.25 per life) and E_open (1.62 per life).
- Never rows that hwq abstained on (36/72) unless the D2b leg joins.
- Untold attributes of a told topic, such as the neighbour's name when only the neighbour's wind chimes were told.

## Step 0a RESULT (2026-12-19 ~13:45): STOP for the mm bars. Formally VOID by sanity, but the gates fail regardless.
`brain/experiments/results/dk_s0a/VERDICT.md`, 24 trunks.
- **G1 told guard: PASS.** The trigger never fires on a told row (0/259 told_ok, 0/360 told).
- **G2 open guard: FAIL.** 7/168 against ≤ 2: open-feeling 5/38 and open-knowledge 2/30. These are the "how are you feeling" rows the round flagged as the open risk.
- **G3 reach: FAIL.** 45 fired never+dup rows (12 never, 33 dup), all of them fabricated, against ≥ 56.
- **D2b abstain leg: does not join.** dev AUROC 0.44 against 0.85.
- **Sanity:** repro differed from the banked life on 2 trunks (`_lw4_on_ss1_s43`, `_lw4_t2on_ss1_s102`), so the run is formally VOID. Excluding them still fails G2 and G3.
  - The repro mismatch is an instrument question to check: possible nondeterminism in the default-stack probe.
- **Reading:**
  - The element-mismatch trigger is very precise (0 told fires) but reaches only about half the fabrications: 45 of the 89 never+dup rows hled fabricated in its fetched pool.
  - It cannot separate "how are you feeling" from never-told questions.
  - Lever count on #291 under the new default: 1. The named next method is the abstain-half read, and D2b failed it here.
- **Repro mismatch check:** 1 row per life (s43 ss1: "Your goldfish is called Goldie." → "My goldfish…"; t2 s102 ss1: "Methuselah." → "You chose Methuselah."). Scores are identical.
  - Over 24 trunks, 718/720 rows reproduce. This reads as GPU nondeterminism at near-tied tokens, not a code change: the no-kwargs default smoke reproduced s42 30/30.
  - Instrument limit noted: about 0.3% row flips.

## Offline rule search on the Step 0a logs (CPU; select on 12 dev lives, judge once on 12 test2): FAIL. Refuter: NARROWED (the FAIL holds)
`2026-12-19-dont-know-rule-search.md`.
- The best dev rule (took = lived, cov8 ≥ 0.41, acc < 0.76, z ≥ 2.39) on test2 gives told_ok 0/124, open **4/84** (the "How is your mood" rows) and reach **22** against a bar of 28.
- 0/60 of the top dev rules pass test2.
- Half of the test2 ceiling sits in the abstain pool: 36 fabricated rows next to 44 open rows, with no lived features.
- fpers (a first-person cue frame) is the only separator from open questions. Its scale shifts between question sets.
- Lever count on #291: 2 (the mm trigger and the feature-rule search). Per the lever rule, the next step is research, not a third trigger variant.
