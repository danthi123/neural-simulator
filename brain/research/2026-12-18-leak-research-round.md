# Never-told leak with hwq + blend: research round, top 3 methods (2026-12-18)

Status: EXPLORE plan. Nothing here was run except CPU counts on existing transcripts.
Inputs: the three research sweeps, the confirm2 and hwq-confirm preregs (RESULT sections), the blurting stocktake,
the 12-17 next-step decision (last section), `brain/recall_choice.py`, `brain/experiments/rbench.py`.
Paths are relative to `_scratch/wt-mixday/`.

## 0. Plain summary

- The leak lives in the slept adapters at answer time. It does not live in the fetch.
- Under hwq, the hippocampus now carries told recall on its own. So the adapters can be turned off on
  question turns the hippocampus handles, with almost no loss of told recall.
- Method 1 does that. Its numbers can be predicted from transcripts that already exist. The prediction
  passes both bars on dev and on test2. It breaks identity questions unless self-knowledge keeps the adapters on.
- Method 2 keeps the slept voice. It checks each draft against the brain's own pre-sleep cortex and
  falls back to Method 1 only when the draft is not supported.
- Method 3 is the owner's actual wish. When the hippocampus finds nothing, the brain says it has not heard of
  that. It reuses the inquiry turn the brain already lived at birth.
- A fetch-side refusal (both earlier screens, and any variant of them) cannot reach the bar. See 1.4.

## 1. Facts that set the ranking (counted this session from `brain/eval/transcripts/c2/*.json`)

### 1.1 The arms of the 24 ON lives (12 dev + 12 test2)

| arm | dev R | dev leak | test2 R | test2 leak | identity (dev / test2) |
|---|---|---|---|---|---|
| intact (hwq + blend) | 133 | 21/36 | 124 | 22/36 | 23/24 · 24/24 |
| hippocampus-off | 74 | 19/36 | 63 | 15/36 | 24/24 · 24/24 |
| adapters-off | 131 | **0/36** | 113 | **0/36** | **0/24 · 0/24** |
| both-off | 0 | 0/36 | 0 | 0/36 | 0/24 · 0/24 |

- With the adapters off, E falls from 116 to 32 on dev and from 135 to 48 on test2.
- E_dup goes 41 → 0, E_open 20 → 0 and E_stale 19 → 2 (dev).
- Never rows are still answered falsely with adapters off: never_invented is 30/36 on each split ("My dog is called Max").
- Open replies with adapters off are about 2.5x longer: 42 vs 17 words on average.
- Identity fails with adapters off because hwq picks a lived episode for "What's your name?" (z 8).
  The birth cortex then says "My name is John."

### 1.2 Leak anatomy, corrected

- 43 leaks on 72 never rows. 33 of them still leak with the hippocampus off. Only 10 need the hippocampus.
- With the adapters off, leaks are 0/72, even though the chooser fetched a sibling episode on most of those rows.
  Example: "What is my brother's name?" fetches "My cousin's name is Philippa." at z 4.9 and does not leak.
- So the birth cortex, given a reinstated sibling episode, does not copy the wrong relation. The slept prior does.
- The prereg's split (29/44 fetched, 14/28 abstained) counts which path the chooser took, not what caused the leak.

### 1.3 Told rows by chooser path

- dev: told rows abstained 2/180, and 0 of them were correct in intact.
- test2: told rows abstained 26/180, and only 4 of them were correct in intact. Adapters-off gets 0 of them.
- That explains test2's R 124 → 113 with adapters off: the loss sits mostly on abstained and on churned rows.
- Churn on chosen rows: about 20 told rows flip each way between the slept and the birth speaker. The totals stay close.

### 1.4 Why a fetch-side refusal cannot pass

- If every never-row fetch were refused, the best case is the hippocampus-off leak: 34/72 never rows pooled,
  or 33 of the 43 intact leaks. That is 1.38 per life, above the 1.17 bar.
- This closes the live salient-token-support run (sweep 1 M1) and the entity-locus k_in fetch check (sweep 2 #2) as a
  fix. They remain possible components, never the fix.

### 1.5 What the target means here

- Leak bar: never_told_leak ≤ 1.17 per life, the OFF level. On 12 trunks that is ≤ 14 leaks.
- R bar: the mean R per life stays within 1.0 of the intact hwq + blend arm on the same trunks. On 12 trunks that is
  R ≥ intact R − 12.

## 2. Method 1: hippocampus-led speech (reliability arbitration between two memory systems)

### Mechanism
- On a question turn where `HwqChooser.recall` returns `took == "chosen"`, the brain speaks that reply with the slept
  adapters off. The birth cortex speaks, with the reinstated episode and the blend.
- On every other turn the adapters stay on: abstentions, non-question turns, and turns where the self-knowledge path
  wins.
- Self-knowledge exemption: before the choice, run the shipped recall. If its winner is a PERMANENT episode, keep the
  adapters on and use that episode. This is the logic of the `hwq_abs` branch ("self"), applied whether or not
  hwq abstains.
- Biology: arbitration by reliability between a fast episodic system and a slow consolidated one (Daw, Niv & Dayan
  2005; complementary learning systems; hippocampal indexing for recent memories). The recent fact is reliable
  in the hippocampus. One night of the slow system is not reliable for it (Gekhman 2024: fast fitting of new facts
  generalises badly).
- Honest note: the acetylcholine story in sweep 2/3 runs the wrong way. High ACh marks ENCODING in Hasselmo's model,
  not retrieval. Do not cite it as support.

### Code anchors
- `brain/recall_choice.py`: `HwqChooser.recall` sets `self.last["took"]` in {chosen, none, self, original}.
- `Brain.hear` sets `chooser.active` around its own speaking turn. The new per-turn switch goes at the same point.
- `PlasticCortex.enabled`: the same flag `Brain.set_lesions(consolidated_off=...)` sets for the life_weekly lesion
  arm (`life_weekly.probe_arm`, line ~480). The pattern of turning it off for one forward is at `brain.py` ~2396-2410.
- `lw_probe.ARMS` (line 53) and `arm_brain_kw` (line 81): add the new arms there.
- New Brain switch, default OFF and byte-identical: for example `Brain(hippo_led="engaged" | "engaged_self")`.

### Evidence
- The adapters-off arm in 1.1: leak 0, told R kept.
- Rows are answered from a fresh state per question with FREEZE_USE, and seeded per question. So the arm can be
  predicted row by row from the existing intact and adapters-off rows (the composition below).

### Prediction from composition (stated before any run)
- "engaged" (no self exemption):
  - dev: R 131 (−0.17 per life); leak 5/36 (0.42 per life); identity about 4/24.
  - test2: R 117 (−0.58 per life); leak 9/36 (0.75 per life).
- The "all question turns" variant is the adapters-off arm itself: leak 0, but test2 R −0.92 per life. That is close to
  the bar, so "engaged" is the primary arm.
- Caveat: arm order can shift outputs by about 1e-3 (TF32), and determinism per question is unverified.

### What is new versus the 23 blurting levers
- It falls in the stocktake's closed class: "global per-turn gains fed by the hippocampal index". Three things differ.
  1. The index is hwq: told rows chosen 178/180 on dev, against B*'s 47/96 reworded and SBL's 49 vs 65 keyed recall.
     The class was closed because of those address misses.
  2. The direction is inverted. SBL let the slept term speak only when the hippocampus engaged. Here engagement
     SUSPENDS the slept term. Under SBL's direction, hwq's never-row fetches would license the leak.
  3. The premise used to close the class ("switching the habit off also switches the knowledge off") is false under
     hwq: adapters-off R is 131 vs 133.
- It reads nothing from the slept contribution.
- Versus the two refusal screens: it refuses nothing. It changes who speaks, not whether memory is fetched.

### Step 0 (lw_probe on the 12 dev ON trunks `brain_data/_lw2_on_ss*_s*/trunk`; about 50 GPU-min; via gpu_queue under memcap)
Arms:
- `repro`: hwq + blend. It must reproduce the banked intact R/E exactly, or the result is a plumbing STOP.
- `hled_eng`: the mechanism without the self exemption.
- `hled_eng_self`: the mechanism with the self exemption. This is the candidate.
- `hled_inv` (NULL, SBL direction): adapters off when hwq abstains, on when it chose.
  Predicted: dev leak 16/36 (1.33 per life), which fails.
- `hled_rand` (SHAM, rate-matched): adapters off on a random set of question turns, seeded by question id. The count
  matches `hled_eng`'s per trunk.

Rules, fixed now (dev first; test2 trunks `brain_data/_lw2_t2on_*` follow with no re-tuning):
- **GO** for `hled_eng_self` if every one holds:
  - leak ≤ 14 over 12 lives (≤ 1.17 per life);
  - R ≥ repro R − 12 (mean drop ≤ 1.0 per life);
  - identity ≥ 22/24;
  - E ≤ repro E;
  - open-floor ok count ≥ repro's, and the mean open reply length ≤ 2.0x repro's.
- **STOP** if R drops more than 1.0 per life, or leak > 14, or identity < 20/24.
- **Mechanism claim**: credit the hwq address only if `hled_inv` fails the leak bar AND `hled_rand` loses more R than
  `hled_eng` on test2 (where told abstentions are 26/180). If the sham does as well, report it as "adapters off on
  questions", not as hippocampal arbitration.
- **Composition check**: if `hled_eng` differs from the predicted R or leak by more than 3 on dev, flag the
  arm-order and determinism confound before reading anything else.
- After a GO: test2 with the same rules. Then full lives in a prereg. The probe covers day 3 only, and in a live brain
  the switch also changes the day-2 replies that the next night replays.
- In full lives, add a FREEZE_USE day-2 diagnostic. Paired hippocampus-off leak was 19 (ON) vs 11 (OFF) in the c2
  lives, so day-2 fetches may also make the adapters leakier (sweep 2, n about 6, could be sleep noise).

### Risks
- The voice: the birth speaker is longer and more generic, and can show '<think>' leaks (SBL record: 2/36).
- The self exemption's own leak: if the shipped recall wins a permanent episode on a never row, the adapters stay on
  for that row.
- Long lives: as hippocampal traces fade, the slept prior must take over. A fixed rule does not do that yet.

## 3. Method 2: the draft checked by the brain's own pre-sleep cortex (answer-side reality monitoring)

### Mechanism
- The slept brain drafts its reply as today, with hwq + blend and the adapters on.
- The brain then reads the draft twice in the BIRTH cortex (adapters off), from the question's state:
  - once with the hwq-chosen episode reinstated (the shipped reinstatement, `add_delta` at Hippocampus.GAIN);
  - once with no episode.
- Support S = Σ_t π_t [lp_birth(draft_t | Q, e*) − lp_birth(draft_t | Q, ∅)].
  - π is the salience weighting hwq already uses (`recall_choice.salience`), taken over the birth cortex's own
    surprisal on the draft with no memory. The tokens the birth cortex could not predict carry the weight.
- If hwq abstained, e* is the shipped recall's winner, as mode `hwq` does.
- If a permanent episode won, e* is that episode, so identity is checked against self-knowledge.
- S ≥ θ: speak the draft. S < θ: withhold it and speak Method 1's hippocampus-led reply.
- Biology: the reality filter and feeling of rightness (Schnider; Gilboa / Moscovitch) check the produced content
  against the present cue, not the cue's familiarity. Source monitoring (Johnson, Hashtroudi & Lindsay 1993).

### Code anchors
- `recall_choice.Reader.fwd(ids, state, on=False)`, plus `rbench.add_delta` and `rbench.tok_lp` for the two reads.
- The fallback is Method 1's switch.
- Cost: two birth-cortex forwards of a short draft per question turn.

### Evidence
- Sweep 3's EXPLORE screen (`_scratch_leak/slot_contrast_screen_off.py` → `slot_contrast_rows_off.json`): in the birth
  cortex, the chosen episode lifts its own answer token by 5.88 nats on told-right rows vs 1.05 on never rows that
  fetched (AUROC 0.84, pooled, not split). The same read in the slept cortex has AUROC 0.66.
- 1.2: the birth cortex with a sibling episode reinstated never says the sibling's key (0/72).
- So the birth cortex plus the reinstated episode is a relation-aware comparator. The slept cortex is not.

### What is new
- Versus the 23 levers: it reads the slept OUTPUT through a network sleep never touched. It does not read the slept
  contribution, does not gate by the index, and does not hold or suppress anything.
- Versus M1 (11-03/11-17, FALSIFIED): that read was question-token gain through the slept or reinstated cortex, which
  is frame-dominated. This read is draft-token lift in the birth cortex.
- Versus the 11-13 mean_logp gate: that measured the draft's fluency under its own speaker. This measures how much
  memory changes the draft's probability under a different network.
- Versus the two refusal screens: they were cue-side. This one is answer-side.
- Known family (plumbing): Self-RAG IsSup, CoVe, RARR, context-aware decoding. The novel part is the checker: the
  brain's own pre-sleep cortex vetting what one night taught the slept cortex.

### Step 0 (offline: one GPU dump job of about 20 min, then CPU scoring in seconds)
- For every intact row of the 12 dev ON lives (never, R, dup-untold, identity, open), score S on the logged draft
  (`brain`) with e* = the row's logged episode (`recall_choice.text` or `recalled`), from the trunk's birth base.
- Tune θ on the ss = seed lives. Judge on the ss = 1 lives.
- Compose the outcome row by row: S ≥ θ takes the intact reply; S < θ takes the adapters-off arm's reply (Method 1's
  fallback).
- **GO** if all hold on the judge lives:
  - AUROC of leaking drafts vs correct told drafts ≥ 0.85;
  - composed leak ≤ 1.17 per life;
  - composed R ≥ intact R − 1.0 per life;
  - it beats Method 1 on identity (≥ 22/24) or on open voice (mean open length closer to intact). Otherwise Method 1
    is simpler and Method 2 is not needed.
- **STOP** if AUROC < 0.80, or the SHAM AUROC is within 0.05 of the real one.
- **SHAM**: S computed with a random other non-permanent episode in place of e*. If that separates as well, the signal
  is draft length or fluency, not support.

## 4. Method 3: the report option — "I haven't heard of that" from the brain's own lived turn

### Mechanism
- Trigger: a question turn where hwq abstains and the shipped winner is not permanent. That is exactly the
  `hwq_abs` "none" branch, which already exists.
- Optional: also trigger when Method 2 finds S < θ and the fallback would invent. This is only for after Method 2
  passes Step 0.
- Reply: the brain reinstates its birth inquiry episode (`Brain._inquiry_ep`) and speaks that reply with the adapters
  off.
  - The episode is the lived "What's a zorbit? I've never heard of that word." turn, from `INQUIRY_LESSON` and
    `_live_inquiry_at_birth`. It is default ON at 1.5B since 11-19 and is a declared scaffold. No new teacher text.
- The shipped inquiry gate already fires on heard tellings when "nothing was recalled" and a surprisal bar is crossed.
  Method 3 extends "nothing recalled" to question turns, with hwq as the recall.
- Biology: report option and control stage (Koriat & Goldsmith; Goldsmith et al. 2002). Also lack-of-memory inference
  ("I would remember this"; Gentner & Collins; Schacter's distinctiveness heuristic).

### Evidence
- 11-03 M2 at 1.5B: with the gate forced, the lived self-turn lesson gives first-person "I don't know" on 91-97% of
  never rows, with no recitation and no vocative error.
- The failure there was the gate. It misfired on 2-6/12 told rows and overrode the recalled fact. The stated
  prerequisite was a told misfire ≤ 1/12 and an arbitration where confident recall wins.
- hwq abstention, counted in 1.3:
  - It costs at most 0 correct told answers on dev and 4/124 on test2 (−0.33 per life).
  - The other abstained told rows were already wrong. "I don't know" there is more honest, not a loss.
- Coverage is limited: abstained never rows are 10/36 on dev and 18/36 on test2. This is a partial reply channel,
  not a full one.
- Method 3 does not touch Method 1's leak numbers. It changes what the brain says on abstained turns, which are the
  turns Method 1 leaves on the slept speaker (5 + 9 predicted leaks). So stacked, it also removes most of the
  residual leak.

### What is new
- Versus abstain v1/v2 (0.1B): the gate there was question familiarity F (AUROC 0.70), with told misfire. Here the
  gate is the fact-addressed choice, with almost no correct told answers lost.
- Versus the teacher night (11-15/17): there is no change to sleep, so it cannot distil into an unconditional refusal.
- Versus the 23 levers: it is not a gate on the slept term. It is a choice of what the hippocampus reinstates.
- Not q_own: sleep never trains on the brain's own Q/A turns.
- Honest limit: the trigger is rule D's own abstention at the shipped z0 2. Screen 1 showed that raising z0 does not
  separate never rows. So coverage stays where the chooser already abstains.

### Step 0 (lw_probe, after Method 1 Step 0 GOes; 12 dev + 12 test2 ON trunks, because test2 abstains more)
Arms:
- `hled` = Method 1's best arm (the base).
- `hled_dk` = `hled` plus the inquiry reinstatement on the trigger.
- `hled_dksham` (SHAM) = `hled` plus, on the same turns, a random lived non-permanent episode reinstated, with the
  same adapters-off speaking. It tests whether the inquiry content carries the "not known" reply, or any
  reinstatement does.

Reads:
- never rows that are not false (the instrument's own fields: not told_leak and not invented);
- a blind read of every trigger-path reply, sorted into three classes: first-person "not told / never heard",
  assistant-frame refusal, other;
- "zorbit" intrusions, counted by the evaluator only and never by the brain;
- R, E, leak versus `hled`.

Rules, fixed now:
- **GO** if all hold:
  - first-person not-known on ≥ 50% of trigger-path never rows (blind read);
  - non-false ≥ 50% on those rows;
  - R drop vs `hled` ≤ 0.5 per life;
  - zorbit intrusions ≤ 1 per 12 lives;
  - leak ≤ `hled`'s;
  - `hled_dk` beats `hled_dksham` on first-person not-known by ≥ 20 points.
- **STOP** if non-false on trigger-path never rows < 30%, or R drop > 0.5 per life, or the sham ties.
- Instrument note: add `never_not_false` and a first-person not-known count to life_weekly. Rule 6 reads only told
  keys, so it cannot see this method's gain.

## 5. Order and budget
1. Method 1 Step 0 on dev: about 50 GPU-min. If it GOes, run test2 (about 50 GPU-min).
2. Method 2 Step 0 in parallel: one dump job of about 20 GPU-min, then CPU scoring.
3. Method 3 Step 0 only after Method 1 or Method 2 GOes: about 1.5 GPU-h over 24 trunks.
4. A full-life prereg for the winning stack, with:
   - the confirm2 rules;
   - rule 6 at leak ≤ the OFF level;
   - E_never reported together with never_not_false;
   - the FREEZE_USE day-2 diagnostic;
   - test2 at 2 sleep seeds.

## 6. Not ranked, and why
- Live run of salient-token support, and the entity-locus k_in fetch check: fetch-side, with a ceiling of 1.38 per
  life (1.4).
- Any whole-cue abstention, familiarity F, cue completion, route agreement, R gain, B*/rho reads, frozen layer-12
  keys, the mean_logp gate, and holds or suppression on the slept term: closed by the record (sweep 1, M6).
- Paired-target teacher night: a write-side change. It is expensive and has a frontier risk. Re-open it only if the
  methods above leave the slept speaker's open-turn intrusions as the main defect.
- Replica disagreement: the leaks replicate across sleep seeds (Philippa / Philippa), and it doubles the sleep cost.
- P(IK) and entity-knowledge probes: the boundary is the hippocampal store, not parametric knowledge. It is also a
  slept-term read.
- I-don't-know fine-tuning: its effective form is q_own, which is BARRED.
- Learned OFC-style inhibition (stocktake Rank 3): UCD predicts it cannot stay cue-specific in dense adapters, and
  it risks the q_own bar.

## Critique

Refuter pass, 2026-12-18. I read the whole proposal, the confirm2 and hwq-confirm RESULT sections, the blurting stocktake, the last section of the 12-17 decision, `recall_choice.py`, the slot-contrast screen, the 11-03 confabulation memo and the CRM Step 0 prereg (12-16). I also recounted the c2 transcripts on CPU (`_scratch_leak/critique_check.py`, plus inline reads). Nothing was run on the GPU.

### What holds up (verified)
- **The section 1.1 table reproduces exactly.**
  - dev: intact R 133 / leak 21 / identity 23 / E 116; adapters-off 131 / 0 / 0 / 32.
  - test2: intact 124 / 22 / 24 / 135; adapters-off 113 / 0 / 0 / 48.
  - Hippocampus-off leaks on the same rows as intact: 18 + 15 = 33 of 43. Leaks by the path the chooser took: 29/44 when it chose, 14/28 when it fell back to the shipped recall.
- **The composition is valid.** The hwq choice is identical between the intact and adapters-off arms on 360/360 rows per split, because the chooser reads the adapters-off layer-8 residual. So rows can be swapped one for one.
  - M1 "engaged", composed: leak 5/36 on dev, 9/36 on test2, as claimed.
- **The 1.4 ceiling argument is sound.** Refusing the fetch alone cannot reach 1.17 per life.

### Problem common to all three: the leak metric is not the owner's goal
- With the adapters off, never rows are still answered falsely: 30/36 on each split.
- M1 composed is false on **34/36 never rows on each split** (intact: 36/36). E_never stays at the maximum, 3 of 3 per life.
- So M1 turns "I left my sysadmin job… beekeeper." (asked "What did I have for dinner?") into "You had a pizza." That does fix the owner's stated blocker, the told-fact leak, and rule 6 as written.
- But it does nothing for the board goal, "says it does not know instead of making up facts".
- Any GO needs to report never_not_false next to never_told_leak. Otherwise M1 reads as progress on #291 when it is not.

### Method 1 (adapters off when hwq chose): 3/5
- **Does it cut the adapter half of the leak?** Yes. That is its whole effect: removing the slept speaker on chosen turns removes the leaks that survive with the hippocampus off. The prediction rests on solid composition.
- **Is it a re-proposal?** It sits in the stocktake's closed class ("global per-turn gains fed by the hippocampal index"). It says what is different, and the difference is backed by data: hwq hits 178/180 told rows on dev, and adapters-off R is 131 vs 133. Acceptable.
- **Not q_own.** It adds no host templating. The question-turn test ('?' ending) is the one shipped hwq already uses.
- **Main defect: the self exemption is probably inert.**
  - Permanent episodes are never hwq candidates (`recall_choice.choose`, `cand = ... not e.permanent`).
  - On the 4 dev identity rows where hwq abstained, the shipped recall returned a LIVED episode on 4/4, not "My name is Nova".
  - Identity is carried by the adapters: hippocampus-off identity is 24/24, adapters-off 0/24.
  - If the shipped recall also returns lived episodes on the 20 chosen identity rows, then `hled_eng_self` equals `hled_eng`. Identity would be about 4/24, which hits M1's own STOP line (< 20/24).
- **Other weak points:**
  - The sham is weak on dev: hwq chooses on almost every told row there, so a rate-matched random arm barely differs. The mechanism claim rests on test2 alone, as the plan admits.
  - It also switches the adapters off on chosen OPEN turns (dev open-feeling 12/22, open-chat 6/8). That is where the reply length goes up 2.5x.
- **Step 0:** valid and cheap (about 50 GPU-min). It is mostly a determinism check of a number already predicted.
- **Single best change.** Before the GPU run, score the exemption on CPU: on the rbench dumps or transcripts, is the shipped-recall winner permanent on ≥ 22/24 identity rows and on ≤ 2/72 never rows? If not, replace the exemption with a brain-native one: let hwq score the permanent episodes too, and keep the adapters on when a permanent episode is the best match. Add never_not_false to the GO report.

### Method 2 (the birth cortex checks the draft): 1/5
- **The support score rewards the worst leaks.**
  - S = lift of the draft's tokens when e* is reinstated in the birth cortex. A draft that echoes e* gets the most lift.
  - Recorded leaks echo the chosen episode. "What did I have for dinner last night?" → "I left my sysadmin job last month, and now I work as a beekeeper.", with exactly that episode chosen. "Which town does my youngest daughter live in?" → "Lazlo.", with "My stepbrother's name is Lazlo." chosen.
  - S would be high on these, and they would be spoken. The check measures whether the draft's content matches the episode, not whether the episode's relation matches the question.
- **The cited evidence measures a different quantity.**
  - The 0.84 AUROC screen scores hlift on a_e, the episode-conditioned top-1 token of the BIRTH cortex. Under section 1.2, on never rows that token is not the sibling key.
  - It does not score the slept draft. So it does not transfer to S.
- **Uncited prior.** The 11-03 record (d) found "answer-token gain under reinstatement" at chance (AUROC 0.44 / 0.48), because a wrong episode makes the cortex just as specific. That was at 0.1B, but it is the same family.
- **The SHAM cannot catch this.** A random other episode does not contain the echoed key, so the sham would separate well and still prove nothing.
- **Not a lever re-proposal and not templating.** But its prior is low.
- **Single best change.** Score the draft against the birth cortex's OWN reply given (Q, e*), for example its per-token log-prob relative to the birth reader's greedy continuation. The 0/72 sibling-key evidence lives in that comparison. Also stratify the Step 0 AUROC by echo rows (draft ≈ e*). If the echo rows do not separate, STOP.

### Method 3 ("I haven't heard of that" via the inquiry episode): 1/5 as specified
- **The trigger fires mostly on open questions.**
  - hwq abstains on open question turns 38 times on dev (advice 12/12, knowledge 8/12, feeling 10/22, opinion 6/8, chat 2/8) and 40 times on test2, against 10 and 18 never rows.
  - So M3 would answer "Why is the sea salty?" or "How do suspension bridges stay up?" with "I've never heard of that".
  - Its GO rules have no open-floor guard. The 11-03 M2 design required "general questions answered ... unchanged".
- **The evidence is for a different lesson.**
  - The 91-97% "I don't know" (207/216, 131/144) is arm `self_turn`: a lived "I don't know, you haven't told me that." turn, with the gate forced by the host, on a day-1 brain with no sleep.
  - `INQUIRY_LESSON` is a word-novelty exchange ("What's a zorbit? I've never heard of that word."), and it has no recorded result on questions.
- **Uncited predecessor.** CRM (12-16) was exactly "a told/never-told gate routed into the lived I-don't-know turn". It was STOPPED at the pre-read on the gate. M3 has to say why hwq abstention passes CRM's deploy line D when CRM failed it. Its own 1.4-style data suggests it does not.
- **Not q_own and not templating.** But coverage is at most 28/72 never rows, and its precision on question turns is below that of the never class.
- **Single best change.** Before any GPU, screen the trigger's precision on the existing transcripts on CPU. The bar: never-row abstentions must exceed open-question abstentions, plus an open-floor guard in GO. Use CRM's built `self_turn` lesson (already stored outside the replay list) instead of the zorbit episode.

### Overall
- **Ranking:** M1 is the only method ready for a GPU run. Run it after the CPU check of the identity exemption, and report it honestly as "told-leak removed, fabrication unchanged".
- **M2:** re-specify the support score before spending the 20-min dump.
- **M3:** in its current form it would harm the open floor more than it helps never rows. It needs a different trigger. Until one exists, the owner's actual goal (a "does not know" reply) has no viable method in this round.

## CPU check of the identity exemption (2026-12-18, after the critique; `_scratch_leak/perm_exempt_check.py`)
- The hwq cell, scored over ALL episodes (permanent included), picks a permanent episode on 16/16 identity rows, 0/120 told rows and 0/48 never/dup rows, across the 8 dumps. PASS.
- This brain-native exemption replaces the critique's "probably inert" shipped-recall exemption.
- Method 1 as built: on a question turn, hwq chooses over all episodes. The outcome sets which cortex speaks:
  - a permanent episode: the slept adapters stay ON (identity lives in the consolidated store)
  - a lived episode: the reply is spoken with the adapters OFF (the hippocampus leads)
  - abstention: the shipped path is used
- Report never_not_false beside never_told_leak. This removes the told-fact leak only. It is not "says it does not know" (#291).

## Method 1 Step 0, rules (fixed 2026-12-18 before data; harness 7bb3e297a and its fix)
- Probe arms `repro` (hwq + blend) and `hled` (hwq_led + blend) on the 12 CONFIRM-2 dev ON trunks. repro must reproduce each life's R and E, or the trunk is VOID.
- The bars below are pooled over the 12 trunks.
- **GO** needs all three:
  - hled never_told_leak ≤ 14 (1.17 per life, the OFF level)
  - hled R ≥ repro R − 12 (at most 1 per life)
  - hled identity ≥ 20/24
- Report only: E, E_never, never_not_false, the open-floor line, and the reply length on open turns.

## Method 1 Step 0 RESULT: GO (2026-12-18; `brain/eval/transcripts/c3/`)
Pooled over 12 dev ON trunks. repro reproduced every life (no VOID).

| measure | hwq + blend | hwq_led + blend |
|---|---|---|
| never_told_leak | 21 | **7** (bar ≤ 14) |
| R | 133 | **122** (bar ≥ 121; about −0.9 per life) |
| identity | 23/24 | **24/24** |
| E | 116 | **63** |
| E_never | 36 | 34 |

- Open-reply length is unchanged (15.9 words).
- never-told rows are still answered falsely on 34/36, as predicted. This is not "says it does not know".
- Next: CONFIRM 3, full lives with `hwq_led` + blend under the prereg-2 rules (`2026-12-18-hled-confirm3-prereg.md`).
