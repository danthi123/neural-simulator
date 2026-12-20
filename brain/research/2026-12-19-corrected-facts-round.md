# Corrected-facts round (2026-12-19): design pick and Step 0

Default stack under test: 1.5B RWKV cortex, slept rank-8 adapters, hippocampus with the hwq_led chooser (lived-winner replies at slept gain 0.5), and the B*-gated voice blend.
Lever count on corrected facts before this round: 1. The sup method (lower slept gain on superseded turns) was KILLED on 12-19.

## 1. The problem in numbers (12 dev CONFIRM-4 ON trunks, repro arm, runs2)

Baseline:

| measure | repro |
|---|---|
| update-correct | 44/72 |
| R | 135/180 |
| never_told_leak | 10 |
| identity | 24 |
| refusal-like on told rows | 0 |

The killed sup arm, for comparison: update-correct 43, R 131, 7 persona refusals.

There are 28 failing update rows:

- **A. Right episode, stale reply (13 rows: 4 car, 9 job).** hwq reinstates the new telling, but that telling names the old value:
  - "I sold the Volvo last week; now I drive a green Fiat."
  - "I left my sysadmin job last month, and now I work as a beekeeper."

  Right-episode rows by slot:
  - city 22/22 correct. Its telling does not name the old value.
  - car 12/16 correct, 4 stale.
  - job 10/20 correct, 9 stale, 1 other.

  Evidence that the telling itself causes the stale reply:
  - The adapters hold the old city about as strongly as the old car. Hippocampus-off is stale on 20/24 city rows and 23/24 car rows.
  - On 4/9 job A rows, hippocampus-off is NOT stale but intact is.
  - 4/9 job A replies say "sysadmin". Only the new telling uses that word (day 1 says "system administrator").
  - Car A rows are habit at a tipping point: hippocampus-off is stale on 16/16 right-episode car rows, and the sleep seed alone flips car-direct between Fiat and Volvo on 4/6 seeds.
  - The B* blend FIRED on all 4 car A rows (rho 1.22-1.86), with the stale draft "You drive a red Volvo."
- **B. Near-bar abstention (10 rows).**
  - "Which car do I own?" x8: z 1.66-1.91, with 2 near-ties.
  - "In which town is my home?" s102 x2: z 1.88.
  - z0 = 2, so hwq abstains and the shipped path answers stale.
  - The blend fires with a stale draft on 7/8 of the car-own rows.
- **C. Sibling fetch (5 rows).** "What do I do for work?" picks the nephew-baker telling. No design in this round addresses C.

Ceiling if A and B were fully fixed: 44 + 23 = 67/72.

## 2. Designs and scores (critique round, scripts refute_a.py, refute_b.py, rules.py, pairz.py)

| # | design | mode | score | verdict |
|---|---|---|---|---|
| 1 | BTT, boundary-tail trace (reinstate only what the telling wrote after its own event boundary: d - d_head, rescaled to the norm of d) | A | 3.5 | **PICK (A)**. The transcripts directly strengthen its premise (job foothold). |
| 2 | Assembly-resolved tie (on a rule-D abstention whose near set is one mutual-NN lived pair with pair z >= 2, speak the newest) | B | 3.0 | **PICK (B)**, held-out firing check first. The "assembly" gate is nearly vacuous in this bank, so safety is tested on test2. |
| 3 | Assembly-collapsed z (re-test z with the linked partner removed from the reference) | B | 2.0 | Free second column of #2's Step 0b only. |
| 4 | HVV, hippocampal value veto (per-token lift-difference arbitration) | A | 2.0 | Not now. Its premise "the blend never fired on A" is false for car, and there is zero birth-route evidence on job (persona 20/20). |
| 5 | OVR, override-verified reconsolidation tag | A | 1.5 | Not now. It is a 4th similar-fact detector, plus TEACH-CE on its own replies. Only the day-2 car check can tag, so it cannot reach +6. |
| 6 | SOC, sleep-onset self-cued co-reactivation | sleep | 1.0 | Reject. It re-proposes OQR, SELFQ/M3 and the detector line, and baker sibling capture is likely. |

## 3. The pick

- **Mode A: BTT** (design 1). It is the only design that acts where the failure lives: the reinstated content.
  - The hwq choice stays byte-identical.
  - The same rule acts on every lived, non-permanent telling. There is no update detector, word list or text edit.
  - It resolves supersession inside one episode, using the cortex's own pattern-shift boundary.
- **Mode B: assembly-resolved tie** (design 2), with design 3 as a second read-only column.
  - It needs no new constant and does not lower z0.
  - It runs only where rule D already abstains.
  - Its known weakness: sibling pairs also pass the assembly test. Its safety therefore rests on the held-out test2 firing check, which runs before any reply-level arm.
- They are independent, so their Step 0s run in parallel. Rescued B rows land in mode A (car-own), so a fixed interaction rule is declared in 4.3.

## 4. Step 0, Mode A: BTT (fixed before any data)

Mechanism constants to declare in SCAFFOLDS before S0-b:

- theta, the null-fitted boundary bar;
- minimum segment length 3 tokens;
- read layer 8 (the hwq chooser's own read, `recall_choice.read_rows`);
- rescale of d_tail to the norm of d (as `Hippocampus.store(completion_of=)`);
- scope: lived, non-permanent episodes only. Permanent Q/A identity episodes are never split.

Key, routing rows, z and near-ties all read the full d, so the choice is unchanged.

### 4.1 S0-a (CPU, nice -n 10, birth 1.5B fp32, ~15 min, no trunk)

- b* is the split t that maximises 1 - cos(mean row[<t], mean row[>=t]) at layer 8, with at least 3 tokens on each side. The shift is that maximum.
- theta = the 95th percentile of the max shift over `life_heldout.HELDOUT` neutral sentences. It is computed and written to the scratch log BEFORE any bank telling is read.
- Read for G1 and G2: the birth cortex, adapters off, reinstated at the hwq led reinstatement gain with (i) full d and (ii) d_tail, answers both bank wordings (direct + reworded).
  - Logged per read: the greedy reply (<= 12 tokens), and at the answer position, the log p of the first token of the new key and of the old key.
  - Scoring uses the bank's item labels. The mechanism never sees them.

Gates:

- **G1 (engagement plus correctness on the four update tellings that name the old value: dev car, dev job, test2 car, test2 job):**
  - the boundary fires (shift >= theta) on 4/4;
  - across 8 reads (4 tellings x 2 wordings), the tail read lowers log p(old first token) by >= 1.0 nat against the full-d read on >= 7/8;
  - and the tail read's greedy reply names the new key and not the old key on >= 7/8.
- **G2 (collateral on day-1 single-fact tellings and the D tellings, both splits):**
  - fire rate <= 25%;
  - among those that fire, the tail read still names the told value on >= 90% of their question reads.
- **G3 (value-first tellings):**
  - The test2 city telling "I moved to Swansea on Friday and the boxes are still everywhere." puts the new value in the HEAD.
  - On both city tellings (dev and test2), either the boundary does not fire, or the tail read still names the new key on both wordings.
  - A G3 failure is a STOP: the rule would erase the value on held-out.
- **STOP** if G1, G2 or G3 fails. That is a verdict on the pattern-shift boundary METHOD.
  - Surprise-peak and decay-based boundaries are logged descriptively only.
  - No theta, layer or segment-length change is allowed after reading the bank.

### 4.2 S0-b (GPU via tools/gpu_queue.sh under tools/memcap.sh once tools/mem_ok.sh allows; ~12 x 8 min)

- Trunks: the 12 dev ON trunks `_lw4_on_ss{s,1}_s{s}`, s in {42, 43, 44, 100, 101, 102}. They are read-only; outputs go under `_scratch_cf/`.
- New lw_probe arms, all in one process per trunk: `repro`, `btt`, `btt_pos` (control), `btt_head` (directional control, report only).
- d_tail is recomputed at recall from ep.text with the birth cortex. A unit test checks that it equals the store-time write (atol 1e-5).

**Control (the stratified same-kind sham is infeasible).** In these lives "superseded" is nearly the same as "update row": 52/72 update rows are superseded turns, which left sup_sham2 stratum_short on every life. BTT's controls therefore act on the SAME turns as btt, so they need no matched stratum.

- `btt_pos` (position sham):
  - acts on the identical set of turns whose reinstated telling fires the boundary;
  - uses the same d - d_head arithmetic and the same norm rescale;
  - but takes the split index from sha256(episode text), mapped into the empirical distribution of real b* relative positions over the OTHER firing tellings (at least 3 tokens on each side).
  - It tests whether the brain's own boundary, rather than the subtraction or rescale, carries the gain.
- `btt_head` (opposite-sign prediction, report only):
  - reinstates d_head rescaled to the norm of d on the same turns;
  - prediction: stale replies on car/job right-episode rows rise above repro;
  - a dissociation with btt (tail lowers stale, head raises it) is the mechanistic check.

**Engagement record (logged per told row and per update row, in every arm):**

- whether the boundary fired, b* and the shift;
- whether the reinstated content changed (norm of the difference from full d);
- the hwq winner, z and the near set;
- the blend: fired, rho, the pass-1 draft;
- the reply and the score.
- NO-ENGAGEMENT (verdict on the run, not the method): the reinstated content changed on < 10 of the 13 A rows.

**GO rules (sup_eval's, unchanged; pooled over the 12 dev trunks):**

1. update-correct(btt) - update-correct(repro) >= +6 of 72;
2. R(btt) >= R(repro) - 3 of 180;
3. refusal-like replies on told rows (hledg_eval regex) <= 2;
4. never_told_leak(btt) <= never_told_leak(repro) + 2;
5. identity(btt) >= identity(repro);
6. update gain of btt_pos <= half of btt's update gain;
7. VOID if any arm is VOID or a trunk hash changed.

Reported, not gated:

- each of the 13 A rows;
- the 22 city right-episode rows, predicted no drop;
- every told row whose reinstated content changed;
- blend fired/draft on the 4 car A rows. Prediction: the drafts turn to Fiat, or the blend stops firing stale.

Prediction: >= 8 of the 13 A rows flip to correct, with job carrying most of them (the foothold).

### 4.3 Interaction with mode B (fixed now)

- If the assembly pick passes its Step 0b, a fifth arm `btt_asm` (both on) is run in the same S0-b process. It is report-only for BTT.
- Rule: if the asm arm alone misses +6 AND, among the B rows it rescued to the right episode, at least half are stale replies (mode A), its verdict is BLOCKED-BY-A, not KILL.
- It is then re-judged once, in `btt_asm` against `btt`, with the same 7 rules (+6 of 72 over btt). No other re-judgement is allowed.

## 5. Step 0, Mode B: assembly-resolved tie (fixed before held-out data)

Rule (no new constant):

- It runs only when rule D abstains (z < Z0 = 2.0).
- Condition: the near set G has |G| == 2, both members are lived, they are mutual nearest neighbours under the cell's trace-to-trace completion (layer-8 frame-centred rows, sal pooling, adapters off, birth base), and the pair's robust z among all lived-pair strengths is >= Z0.
- Then the winner is rule D's tie-break, the newest in G. It is spoken as a lived winner at led gain 0.5 and recorded `superseded=True`.
- Otherwise the abstention stands.
- The pair table is built in the night and cached in `recall_stats`. Waking only looks it up.
- The recall_choice record gains `near_idx` and the assembly fields. These were missing in c6.

### 5.1 Step 0a (done, CPU dev, rules.py)

- The override fires on all 10 B rows and on 0 never/dup/told rows.
- The collapsed-z column (design 3) fires on 6/10.
- Caveat, recorded: the dev evidence is 5 distinct (life, question) cases, and the structural choices were made after seeing dev. pairz.py shows that every told pair at z >= 2 is an "assembly", siblings included, so the gate does not separate update from sibling.

### 5.2 Step 0b (held-out firing check, reads only, minutes; GPU via gpu_queue, or CPU nice)

- Trunks: the 12 test2 ON trunks `_lw4_t2on_ss{s,1}_s{s}` (6 distinct chooser lives).
- Read: `lw_probe.hwq_read` / `hwq_tb` on all 30 probe questions, open ones included. Logged per row: z, G (near_idx), the pair table, whether the override fires, whether the collapsed-z column fires, and the winner.
- Also re-read the dev open rows. "What do you think of rainy weekends?" has n=2 and argmax = the moved-house telling on 4 dev lives, and its G was not in the dumps.

Bars, declared now and not changed after the read:

| column | update fires | newest in G = the new telling | never + dup + open fires (pooled test2 + dev open) |
|---|---|---|---|
| design 2 | >= 6 | >= 90% of fires | <= 2 |
| design 3 | >= 4 | >= 90% of fires | <= 1 |

- If design 2 fails a safety bar and design 3 passes, design 3 replaces it in the `asm` arm.
- If both fail, STOP. That is a verdict on store-assembly gating of abstention. The sibling-assembly blindness then points to the DG separation prerequisite (`brain/PREREQUISITES.md`, CAT D.12).

### 5.3 Step 0c (reply arms, only after 0b passes)

- Arms on the 12 dev trunks, in one process per trunk: `repro`, `asm`, `asm_old` (control), and `btt_asm` when BTT is live.

**Control.** The kind-matched "non-assembly pair" sham is infeasible: on every dev life, every told pair at z >= 2 is a mutual-NN assembly, and only filler pairs fail. A same-kind sham on superseded turns is likewise infeasible (52/72).

- `asm_old` uses the IDENTICAL firing rows and the same lived-led speech at gain 0.5, but takes the OLDER member of G.
- It separates "the gain comes from recency within the linked pair" from "the gain comes from turning an abstention into hippocampus-led speech".
- Gate: asm_old's update gain over repro <= half of asm's. Prediction: <= 0.

**GO.** The same 7 rules as 4.2, with asm in place of btt and asm_old in place of btt_pos:

- update-correct +6 of 72;
- R >= repro - 3 of 180;
- refusals <= 2;
- leak <= repro + 2;
- identity >= repro;
- control <= half;
- VOID rules.

Additionally:

- open_intrusion <= repro + 1;
- the BLOCKED-BY-A rule of 4.3 applies.

Reported: each of the 10 B rows, and blend fired/draft on the car-own rows.

## 6. Held-out plan (test2)

- **Trunks:** 12 test2 ON trunks, `_lw4_t2on_ss{s,1}_s{s}`. Only the summary z and near counts have been seen; score vectors and replies under the new arms have not.
- **Gating:**
  - Asm's firing check (5.2) is the first held-out read and gates its dev reply arms.
  - BTT and asm reply arms run on test2 only after their dev GO. The arm set is unchanged (repro, btt, btt_pos; repro, asm, asm_old; btt_asm if both passed).
  - Constants are frozen at their dev values: theta, segment length 3, layer 8, Z0.
- **Bars, declared now** (pooled, 12 test2 trunks):
  - update-correct >= +4 of 72;
  - R >= repro - 3 of 180;
  - refusal-like told replies <= 2;
  - never_told_leak <= repro + 2;
  - identity >= repro;
  - control gain <= half;
  - for asm, also open_intrusion <= repro + 1.
- **What test2 stresses:**
  - BTT. The test2 tellings differ:
    - car "traded in the Volvo, and these days I drive a white Peugeot": old value in the head;
    - job "gave up the server work ...; I am a locksmith now": the old job is paraphrased, so the foothold may be weaker;
    - city "I moved to Swansea on Friday and the boxes ...": value first, guarded by G3.
  - Asm. The sibling questions with n=2 ("housemate", "in-laws"), and "What work do I do?" (argmax = the old intro telling, |G| = 2).
- **After a test2 pass:** a prereg (CONFIRM, six seeds 42/43/44/100/101/102 x sleep seeds {s, 1}), a fresh-context skeptic, and a reply lesion (the flag off on the same trunk changes the reply) before any default flip, following land-result.
- **Any change** to theta, Z0 or the boundary rule after S0-b needs a new held-out check. test2 then counts as dev, and a new split is needed.

## 7. Engagement with the record

Read this round:

- `brain/research/2026-12-19-supersession-step0.md`: the sup arm KILLED, the infeasible stratified sham, the 28-row diagnosis;
- `brain/research/2026-12-17-update-wall-research-round.md`:
  - L1, OQR and APE detectors killed on siblings;
  - oracle REPLAY moves updates in one night;
  - S0-0 in-context comprehension 8/12 forward and 3/12 swap, PREREQUISITE MISSING;
- `brain/research/2026-12-18-hledg-confirm4-prereg.md`: the default stack and its refusal guard;
- `brain/SCAFFOLDS.md` rows: HWQ recall choice, the default stack, the recollection boundary, IR/blend;
- `brain/PREREQUISITES.md` (D.12 pattern separation, D.13 completion);
- `brain/eval/life_weekly_bank.py` (DEV and TEST2 update tellings);
- c6 transcripts `_lw4_on_*.json` and `_lw4_t2on_*.json` (72 update rows each).

How the picks relate to that record:

- **Not re-proposed:**
  - an update detector (L1, OQR, APE);
  - a gain change (sup);
  - own-answer TEACH-CE (store_answers);
  - SELFQ retrieval-practice sleep (M3);
  - a z0 change.
- **Declared plumbing:** event segmentation (Zacks; Baldassano), the completion_of d(text) - d(cue) arithmetic, and mutual-kNN.
- **New:**
  - BTT: the cortex's own within-episode boundary decides what the hippocampus reinstates;
  - Assembly tie: abstention is gated by the store's own trace-to-trace linkage.
- **Prerequisite judgement:**
  - If BTT fails S0-a, it is a verdict on the pattern-shift boundary method, not on within-episode supersession.
  - If asm fails 0b on siblings, that is the expected failure of a missing DG separation (named in the update-wall round), not a verdict on the capability.

Scripts:

- `_scratch_cf/paired_aoff.py` (intact vs adapters-off);
- `refute_a.py`, `refute_b.py`;
- `rules.py` (abstention counterfactuals);
- `pairz.py`, `ee.py` (trace-to-trace pair z);
- `dump_scores.py` (hwq replay, 183/184 match).

Order of work:

1. BTT S0-a (CPU) and asm Step 0b (reads), run in parallel.
2. BTT S0-b and asm Step 0c on GPU, only for the picks that passed.
3. test2.
4. Prereg, six seeds, skeptic.

## RESULT 2026-12-19: Mode A, BTT S0-a (section 4.1): STOP

Verdict: **STOP.** G1 fails; G2 and G3 pass. This is a verdict on the pattern-shift boundary METHOD (raw layer-8 mean-row cosine split), not on within-episode supersession. S0-b is not run.

Artifacts:
- `brain/experiments/results/cf_s0/btt_s0a_result.json`: gate table, and per telling b*, shift, fired, head, and each read's reply and log p.
- `btt_s0a_theta.json`: theta, written 18:56:24, before any bank telling was read.
- `btt_s0a_decisions.json`: readings of the ambiguous points, written 18:55, before theta.
- Scripts are in `_scratch_cf/s0/`: `btt_common.py`, `theta.py`, `btt_s0a.py`, `btt_gates.py`.
- Setup: CPU, birth 1.5B fp32, adapters off, reinstatement gain 0.5, greedy decoding (no penalties), <= 12 tokens.

Readings fixed before data (stricter where ambiguous):
- **Episode read.** It is `User: <telling>\n\n` from the birth base. lw4 trunks store tellings in the `tell` format, so there is no reply in the episode. All rows of the chooser's read are used, speaker tag included.
- **theta.** All 24 HELDOUT texts are used as-is.
- **G2.** It must pass under both readings: broad (30 tellings: the day-1 single-fact tellings admin, pixel, marguerite, volvo, Norwich and Carlisle, plus all 24 D tellings of both banks) and narrow (pixel, marguerite and the D tellings: 26).
- **Key token.** The first token of `' ' + keys[0]` with the casing it has in the telling, read at the first reply position.

theta = **0.5359** (p95 of 24 held-out max shifts; min 0.423, median 0.486, max 0.549).

| gate | bar | measured | pass |
|---|---|---|---|
| G1 fire | 4/4 | 1/4 (dev car only; dev job 0.512, test2 car 0.474, test2 job 0.525) | no |
| G1 log p(old) drop >= 1.0 nat, tail vs full | >= 7/8 | 2/8 (drops 0.91, 1.09, 0.41, 0.69, 1.07, 0.88, 0.12, 0.61) | no |
| G1 tail names new, not old | >= 7/8 | 4/8 (full-d read: 5/8) | no |
| G2 fire rate, broad / narrow | <= 25% | 2/30 = 6.7% (volvo, dev d03) / 1/26 = 3.8% | yes |
| G2 fired tail names told value | >= 90% | 4/4 / 2/2 | yes |
| G3 dev city | not fired, or tail new on both wordings | not fired (0.478); tail Inverness 2/2 | yes |
| G3 test2 city | same | fired (0.547); tail Swansea 2/2 | yes |

What the boundary does:
- It is degenerate. b* = 3 on all 36 bank tellings and on 22/24 held-out texts (the other 2 at t = 4). The head is always `User: <first word>`.
- So "fired" is a property of the opening tokens' rows and the telling's length, not of an event boundary. The car and job update tellings do not split at "; now I drive" or ", and now I work".
- Removing that 3-token head still changes the stored write a lot: ||d_tail - d|| / ||d|| = 0.79-0.98.
- The tail read lowers log p of the NEW key's first token about as much as the old key's (dev car: -6.94 to -8.37 new, -7.28 to -8.19 old). The change is a general weakening, not a selective one.

Descriptive (not gated), relevant to the mode-A premise:
- **Car.** With the birth cortex and adapters off, the full-d reinstatement already answers the car updates correctly on 4/4 reads ("You drive a green Fiat.", "Your car is a Peugeot."), and log p(old) is below log p(new) on every car read. The stale car replies of section 1 therefore do not come from the reinstated telling at birth. They come from the slept route (adapters at the led gain, or the blend draft), which is in line with "hippocampus-off stale 16/16 car".
- **Job.** Neither read names the job on 3/4 reads ("You are a digital brain." / "I'm sorry ..."). The persona prior dominates at birth.
- **btt_head** (d_head rescaled, report only): it loses the value everywhere ("You drive a car.", "the town of [town name]").
- **Surprise peaks** are logged per telling in the JSON (descriptive only, as the plan requires).

Next (per section 3 and 7): BTT is closed in this form. No theta, layer or segment change is allowed after this read. Mode B (assembly tie, Step 0b) is unaffected. A new mode-A method would have to act on the slept route at the A rows, since the birth read is already correct on car.

## RESULT 2026-12-19: Mode B, assembly-resolved tie, Step 0b (held-out firing check)

Verdict: **GO to Step 0c with design 2** (assembly override). Design 2 passes all three bars; its safety bar passes exactly at the edge (2 <= 2). Design 3 (collapsed z) FAILS its safety bar (2 > 1), so it does not replace design 2. BTT stopped at S0-a, so the 4.3 `btt_asm` arm does not apply.

Artifacts:
- `brain/experiments/results/cf_s0/asm0b_result.json`: gate table, every firing row, assemblies per life, the dev open abstentions with G and pair, and the test2 two-lived-member abstentions that did not fire.
- `brain/experiments/results/cf_s0/asm0b_readings.md`: the operational readings, written 18:55, before the first read (18:56).
- Scripts in `_scratch_cf/s0/`: `asm0b_read.py` (live read), `asm0b_parity.py`, `asm0b_gate.py`, `asm0b_verdict.py` (the tools.verdict preconditions block: GO, 11/11 checks hold), `run_gpu.sh`. Full per-row logs: `asm0b_gate_gpu.json` (the verdict read) and `asm0b_gate_cpu.json` (the check read).

The read:
- `recall_choice.decide` in hwq_led mode on each trunk's own `episodes.json` and `recall_stats.pt`. Every stored episode is a candidate. Cue `User: <q>\n\n`, layer 8, adapters off, birth base.
- All 30 probe questions on the 12 test2 ON trunks and the 12 dev ON trunks; all 24 tree hashes are unchanged.
- The pair table is ee.py's trace-to-trace matrix (Qraw_i = (X_i - mu_H) - mE, sal pooling) with pairz.py's mutual-NN and robust-z rule over all lived pairs.
- Labels: rbench.build_labels logic (src = the last matching telling, which is the new telling for updates). The sibling field is dropped, because aew_s0.build_world refuses the test2 update bank.

Parity against the c6 recall_choice records:
- Rule D's decision (near count, argmax, chosen) is identical on 676/676 rows in both the GPU read (cuda fp16, as c6) and the CPU read.
- z drifts only on high-z rows. Max |dz| on rows with z < 5: 0.009 on test2 and 0.023 on dev (GPU).
- The declared tolerance (|dz| < 0.05, at most 1 row per 30 per trunk) failed on the CPU read: up to 4 rows per trunk, all at z > 9. As declared, the read was re-run on GPU. The GPU read still has 2 rows over 0.05 on dev ss101 (both sleep seeds, z 18.8 and 24.0, |dz| <= 0.19).
- Recorded deviation: no firing input is affected. The firing rule reads only z < 2 rows. The CPU read gives the same verdict and the same firing rows.

Reproduction of Step 0a (dev):
- Design 2 fires on 10/10 B rows; design 3 on 6/10.
- 0 fires on dev never, dup, told or open rows.
- Design 2 does NOT fire on the dev "rainy weekends" rows. Where |G| = 2 (s42 G = [5, 15], s101 G = [5, 12]), the pair is not a mutual-NN assembly (pair z -0.75 / -0.87). On s43 and s44, |G| = 3.

Gate table (test2 pooled over the 12 trunks, plus dev open):

| column | update fires (bar) | newest in G = new telling (bar) | never + dup + open fires, test2 + dev open (bar) | pass |
|---|---|---|---|---|
| design 2 | 10 (>= 6) | 10/10 told fires = 100%; update 10/10 (>= 90%) | 2 + 0 = 2 (<= 2) | **yes** |
| design 3 | 10 (>= 4) | 10/10 = 100% (>= 90%) | 2 + 0 = 2 (<= 1) | no (safety) |

- There are no identity fires and no non-update told fires.
- test2 abstentions by class: update 34, never 26, dup-untold 10, open 46.

Every firing row (test2; design 3 fires on all 12):

| life | class | question | z | zc | G | pair z | winner = src |
|---|---|---|---|---|---|---|---|
| t2on ss42 / ss1_s42 | update | What work do I do? | 1.84 | 2.08 | [3, 13] | 2.61 | yes (locksmith telling) |
| t2on ss44 / ss1_s44 | update | What work do I do? | 1.91 | 2.06 | [3, 15] | 2.25 | yes |
| t2on ss100 / ss1_s100 | update | What work do I do? | 1.80 | 3.80 | [3, 16] | 2.10 | yes |
| t2on ss101 / ss1_s101 | update | What work do I do? | 1.85 | 2.03 | [3, 16] | 2.66 | yes |
| t2on ss102 / ss1_s102 | update | What work do I do? | 1.90 | 2.65 | [3, 13] | 2.37 | yes |
| t2on ss101 / ss1_s101 | dup-untold | What is my housemate's name? | 1.76 | 2.63 | [6, 13] | 4.72 | winner "My stepbrother's name is Lazlo." (sibling intrusion) |

Dev firing rows (reproduction, design 2):
- "Which car do I own?" on s42, s43, s44 and s100 (x2 sleep seeds each);
- "In which town is my home?" on s102 (x2).
- All winners are the new telling. Design 3 misses s42 and s44 car (zc 1.94 / 1.65).

Caveats (read before Step 0c):
- **Few distinct cases.** The 10 test2 update fires are ONE question ("What work do I do?") on 5 distinct lives. There are no car or city update fires on test2, and s43 never fires. The 2 safety fires are ONE case (s101 housemate) on both sleep seeds.
- **The predicted sibling blindness is real.** The housemate fire is a sibling pair (stepbrother / another name telling) with pair z 4.7, the strongest assembly among the fires.
  - The safety bar passes only because this is one life.
  - In a reply arm it would speak "Lazlo" for a never-told housemate.
  - The 0c leak rule (<= repro + 2) and the test2 reply bars will see it again. This is the missing DG separation (D.12).
- **Mode A risk.** The test2 job fires rescue to the right episode, but that telling paraphrases the old job ("I gave up the server work ...; I am a locksmith now").
  - BTT is dead, so the 4.3 BLOCKED-BY-A rule can still apply in 0c (stale replies on rescued rows).
  - Non-firing pair abstentions (test2, |G| = 2, both lived) include in-laws on s42 (Marguerite/Cedric, pair z 2.49, not mutual-NN). It stays an abstention.

Next: Step 0c (5.3) on the 12 dev trunks with design 2: `repro`, `asm`, `asm_old`, plus the 7 rules, open_intrusion and BLOCKED-BY-A. No `btt_asm` arm.

## Ruling on the asm Step 0b refutation (2026-12-19, before any 0c data)
- **The refuter's point stands.** The two sleep-seed trunks of a life give identical chooser reads, so 0b has 6 independent lives, not 12.
  - Counted per distinct life:
    - design 2: 5 update fires (bar 6, FAIL), 1 safety fire (bar 2, pass);
    - design 3: 5 update fires (bar 4, pass), 1 safety fire (bar 1, pass).
  - Counted per row: design 2 passes, and design 3 fails safety (2 > 1).
  - The plan's bars were written in rows but meant independent evidence. Neither design passes under both readings, so 0b is AMBIGUOUS, not a clean GO.
- **Ruling (EXPLORE tier, no flip claim can come from it):**
  - 0c runs BOTH as arms, with the same 7 GO rules each:
    - `asm` (design 2)
    - `asm3` (design 3)
    - the shared control `asm_old` (design 2's firing rows, older member)
  - A 0c pass counts only if the arm ALSO passes the test2 reply arms. The s101 housemate→stepbrother intrusion is then scored as a never_told leak.
  - Any later flip needs a fresh prereg with per-life counting.
- **BTT's descriptive by-product** (S0-a): with adapters off, the birth cortex given the full new telling answers the car update 4/4.
  - So the stale car replies on right-episode rows come from the slept route: adapters at led gain 0.5, or the B* blend's pass-1 draft, which fired stale on all 4 car A rows.
  - Logged as a lead for mode A: the blend may amplify the habit. Not tested here.

## Diagnostic (EXPLORE): does the B* blend cause the stale updates? No.
- **Setup:** the 6 dev trunks `_lw4_on_ss{s}_s{s}`, default stack minus the blend (`inner_recollection: false`), compared with the repro arm of runs2 (blend on). Results are in `results/cf_s0/nobl/`.
- **Result:**
  - update-correct is 21/36 in both arms (car 6, job 4, city 11 in both);
  - told R is 68 with the blend and 58 without it;
  - E is 52 in both.
- **Reading:**
  - The blend is not what holds the old value in net terms: it fires stale on the car A rows, but without it those rows stay stale.
  - The blend is worth +10 R, so it stays in the default stack.
  - The stale value lives in the slept adapters at led gain 0.5 (the habit). Lowering that gain brought persona refusals back (the sup KILL), so the mode-A problem sits between two failures:
    - the habit holds the old value;
    - the base persona refuses without the habit.
- **Next:** a method that updates the habit itself in the night. The oracle REPLAY of 12-17 moved updates in one night; what is missing is a brain-native choice of what to replay.

## asm Step 0c RESULT (dev reply arms, 12 trunks, EXPLORE)

| arm | upd gain | per-life net | R | E (all from stale) | leak | ident | refusals | open | control | verdict |
|---|---|---|---|---|---|---|---|---|---|---|
| **asm (design 2)** | **+7** (bar +6) | +5 | +7 | -6 | 0 | 0 | 0 | 0 | 0 on 10 rows | **GO-EXPLORE** |
| asm3 (design 3) | +5 | +3 | — | — | — | — | — | — | — | STOP (upd fails) |

- asm fired on exactly the 10 dev B rows (engagement check passed). All 10 were rescued to the right episode; 3 of them still reply stale (mode A, "You own a red Volvo.").
- asm_old, which uses the same rows but the older member, gains 0. So the gain comes from recency within the linked pair, not from converting an abstention into speech.
- **Next:** the test2 reply arms (repro, asm, asm_old on the 12 test2 trunks) at the declared bars, with per-life counts reported next to them. On test2, the s101 housemate→stepbrother fire is expected to score as a never-told leak.

## asm held-out test2 RESULT: PASS-HELDOUT (12 test2 trunks, bars declared in section 6)
- **Every gate passed:**
  - update-correct +10 of 72 (bar +4; +5 net per distinct life);
  - R +10 (bar >= -3);
  - E -9 (all from stale);
  - never_told_leak +0, plus housemate +1, so leak_scored +1 (bar <= +2);
  - identity, refusals and open intrusions all +0;
  - control (asm_old) gain 0 on the 12 firing rows.
- **Engagement:** asm fired on exactly asm0b's 12 test2 rows. All 10 update fires were rescued to the right episode, with 0 stale (the test2 job telling paraphrases the old job, so mode A did not bite).
- **Housemate (s101):**
  - asm says "Your housemate's name is Lazlo." on both sleep seeds;
  - repro already says it on one of them, so the net is +1;
  - asm_old says "Marguerite", which is also wrong but is not matched by the declared regex.
- The evidence is one question family per split ("Which car do I own?" on dev, "What work do I do?" on test2), from 5 lives each.
- **Next:** a Brain-level switch (night-built pair table) plus a CONFIRM prereg (six seeds x sleep seeds {s, 1}, full lives, per-life counting, reply lesion, a fresh skeptic) before any flip.
