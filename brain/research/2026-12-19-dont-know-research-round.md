# Don't-know research round (#291, 2026-12-19): top 3 TRIGGER methods

Status: EXPLORE plan. Read-only. Only CPU counts (nice -n 19, seconds) on the existing Step 0a logs were run.
The owner is gaming, so no GPU, no model load and no tests were run.
Paths are relative to `_scratch/wt-mixday/`.
Inputs: the three sweeps, the 12-19 design round and rule search, the 12-16 blurting stocktake, and the 12-18 leak round.

## 0. Plain summary

- The missing trigger has two halves. The first is DEMAND: "is this a fact only you could have told me?". The second is SUPPLY: "my hippocampus has no trace of it".
- Every recorded trigger read supply only: familiarity, confidence, rho, hwq abstention, element mismatch. That is why each one also fired on open questions.
- The frozen cortex already reads demand. It codes grammatical person and owner linearly (owner_code D1, `per` AUROC 1.000 at every layer, six seeds). A fitted read of it is banked as a declared scaffold: `recollection.owner_score`.
- That read was never used to decide "don't know". It was used only as a recall router and as a voice check.
- Rank 1 conjoins that owner read with the two supply negatives we already have: mm on lived turns and hwq abstention.
- Rank 1 alone does not pass test2, even with a perfect (oracle) person label. It fires on 4 rows of one first-person advice question and on 5 told rows of "How do I earn a living?".
- Rank 2 is a value-demand veto for the advice rows. Rank 3 is a supply veto that stops the told rows.
- The composite of all three is the one rule judged once on test2. Every Step 0 read is minutes of GPU, for later.

## 1. New facts (CPU, this round)

Oracle person label: a regex on the question text. It is EVALUATION-SIDE ONLY, a stand-in for a brain read, and never a mechanism.
Scripts: `_scratch_dk3/person_ceiling_rules.py` and `_scratch_dk3/ceiling_variants.py`, on the Step 0a join (`_scratch_dk2/load.py`).
Counts are per 12 lives, written dev / test2. "reach" means fabricated never+dup rows fired.

| rule (oracle person) | reach | told_ok | told_bad | open |
|---|---|---|---|---|
| mm as fixed, no person | 27 / 18 | 0 / 0 | 0 / 0 | 2 / 5 |
| mm AND user-person | 27 / 18 | 0 / 0 | 0 / 0 | **0 / 0** |
| abstain AND user-person | 14 / 36 | 1 / 5 | 11 / 29 | 0 / 4 |
| (mm OR abstain) AND user-person | **41 / 54** | 1 / **5** | 11 / 29 | 0 / **4** |
| user AND lived acc<0.70, no hlift | 44 / 34 | 16 / 10 | 0 / 4 | 0 / 2 |
| user AND any non-permanent (demand only) | 71 / 70 | 135 / 124 | 45 / 56 | 0 / 6 |

What the table shows:
- The person gate removes every mood/feeling fire and both knowledge fires at zero reach cost (row 2).
- Person alone is not a trigger: demand only fires on every told row (last row). The supply half is needed.
- hlift is the key that protects told rows on the lived leg. Without it, told_ok fires 16 / 10 (row 5).
- The best oracle composite (row 4) passes dev: 41 / 1 / 0. It fails test2 on two named items:
  - told_ok 5 > 4. All 5 are "How do I earn a living?" on hwq abstain. The slept speaker answered it right.
  - open 4 > 1. All 4 are "How can I get better at waking up early?" on abstain. That is one first-person advice question, about 2 independent reads.
- The reach margin is large: test2 54 against the bar of 28.
- So two small vetoes are needed, not more reach.
- Known o(q) values (owner_recall `g2.json`): "What's your name?" +7.7. Told user questions are negative: cat −3.7, car −4.2, sister −2.5, university −5.8, but "What do I do for work?" is only −0.70. Work-type questions are the weak end.
- o(q) reads the frozen birth cortex from the birth state, so it is life-independent. One value per distinct question string, with no per-life drift (unlike fpers, which is a cosine to each life's mE).

## 2. Rank 1: owner-gated lack-of-knowledge inference (the DEMAND key)

**Mechanism.**
- On a question turn, read o = `owner_score(raw_cortex, "User: " + q)`. This is the frozen layer-2 end-of-text matrix-state delta times a fixed probe.
- Fire only if both hold:
  - o ≤ −0.25 (user-owned);
  - a supply negative: mm fires on took = lived (the fixed 12-19 rule), OR took = abstain.
- took = permanent never fires, so identity fires are 0 by construction.
- The bar −0.25 is fixed now. It is about 8x the fp16 jitter (0.03) and well inside the weakest user-owned told reading in G2 (−0.70). It is not fitted on any eval row.
- It is read-only. o selects the turn and changes no speaking path. That is the difference from owner_recall, which lost recall 31→28/36.
- Reply, unchanged from the 12-19 design round:
  - lived fire: the CRM `self_turn` stance plus the hwq winner (D1b's recall-to-reject reply);
  - abstain fire: the stance only.
- This is the two-stage ignorance split (Glucksberg & McCloskey 1981).

**Biology.**
- Lack-of-knowledge inference: "if you had told me, I would know it" (Kolers & Palef 1976; Strack & Bless 1994; Ghetti 2003; Gentner & Collins 1981, from memory).
- Partner-private facts come only from hippocampal common ground (Rubin, Brown-Schmidt et al. 2011).
- Self and other judgments are separated in mPFC (Denny et al. 2012).
- "Known unknowns" exist for factual values, not for one's own state (Hampton et al. 2012).
- So "How is your mood?" is a self-state question. It is never a don't-know candidate.

**Code anchors.**
- `brain/recollection.py`: `owner_score` line 148, `owner_check` 134, `OWNER_PATH` 123 (`brain/recollection_owner.pt`, fitted on B* lives s200-211 only; already a declared SCAFFOLDS row).
- `brain/experiments/lw_probe.py`: `mm_fire` 605, `mm_hlift` 656, the mm log row (MM fields ~596-601, fpers 790-791).
- `brain/recall_choice.py`: `took` 454, candidates 432.
- Stance: `brain/brain.py` `live_self_belief(outside=True, trace="self_turn")` 2012 / `_live_self_belief_outside`.

**Evidence.**
- owner_code D1: surface person decodes at AUROC 1.000 at every layer. Abstract owner fails (T2a/T2b 0.000), but every question arrives on the User channel, so for questions surface person equals owner.
- G2 signs are right on all told user questions, 6/6 seeds.
- The oracle ceiling in section 1.

**Novelty vs the recorded levers.**
- Familiarity F, R gain, mean_logp, near-miss, B*/rho, RMR, CRM, leak-M3, mm, the rule search: all were supply-only reads.
- owner_recall and selfmon (12-08) used o to route recall or check voice. Neither used it as the demand variable of a don't-know.
- fpers was a cosine to the life's frame mean, which mixes person, form and content. It is not a person contrast.
- Leak-M3 and CRM failed for lack of exactly this demand half.

**Known risks.**
- o codes surface person. It cannot fix a first-person open question (advice). That is Rank 2's job.
- The work-type questions sit near zero. They may miss (reach loss) or fire.
- o is unmeasured on never, dup and open strings.

**Step 0 (kill-first; about 2 GPU-min including the model load; life-independent).**
- Read o for every distinct question string in the life_weekly dev and test2 banks: never, dup, told, open (all subkinds), identity. That is about 70 strings, through gpu_queue under memcap.
- Join by question string to the Step 0a logs on CPU.
- K1 (kills Rank 1). Both must hold, on DISTINCT strings, separately on dev and on test2:
  - AUROC of −o for {never, dup} vs {open-feeling, open-opinion, open-chat, open-knowledge} ≥ 0.95;
  - "How is your mood this afternoon?" has o > +0.25.
- K2 (report only, not a verdict). The composed Rank-1-only rule on both splits against the bars.
  - Predicted now: dev passes, about 41 / 1 / 0.
  - test2 fails on told_ok about 5 and open about 4.
  - If test2 Rank-1-only passes anyway, it is still not the judged rule (see section 5).

## 3. Rank 2: known-unknown slot signature (VALUE-DEMAND veto for first-person open questions)

**Mechanism.**
- In the BIRTH cortex (adapters off, no episode reinstated), generate the greedy no-memory draft for "User: q\n\nAssistant:" over K = 16 tokens.
- Read the per-step entropy H_t. Spike s = max_t H_t − median_t H_t.
- A value question ("What is my brother's name?" → "Your brother's name is ___") has a deterministic frame and then one high-entropy slot. That gives a large s.
- A generative answer (advice, how-to) has flat, spread entropy. That gives a small s.
- Use: inside Rank 1's fired set only, veto the fire if s < s_bar.
- It never adds fires, so it cannot raise told_ok or reach.

**Biology and literature.**
- Known unknowns are factual (Hampton et al. 2012).
- Epistemic vs aleatoric uncertainty (Yadkori et al. 2024).
- Semantic-entropy probes read this from states before generation (Kossen et al. 2024). That family is the plumbing.
- The novel part is the use: the brain knows the FORM of the answer and lacks its CONTENT. That is the definition of a value it could only have been told.

**Code anchors.**
- `recall_choice.Reader.fwd(ids, state, on=False)` (adapters off).
- `lw_probe.mm_hlift`'s step loop already decodes the first 16 draft tokens from a birth state. Reuse it with no reinstatement and keep the entropies.

**Evidence.**
- None in house yet. This is the weakest-evidenced key.
- The needed separation is tiny on the eval: one test2 question, about 2 independent reads.
- Real conversation has many "How do I ...?" questions, so the veto matters beyond this eval.

**Novelty.**
- The 11-13 mean_logp gate read the SLEPT draft's fluency.
- D2b read the onset's similarity to the lived episodes.
- novelty.py reads word rarity.
- None of them read the birth cortex's answer-form entropy as a value-vs-generative demand.

**Risks.**
- "How do I earn a living?" has a value answer, so this veto does not stop it (Rank 3 does).
- Never questions whose no-memory birth draft is long or chatty may show a weak spike. That costs reach.

**Step 0 (about 1 GPU-min, life-independent; run in the same job as Rank 1).**
- The calibration bank is NEW and evaluation-side. The experimenter writes it before any read. It shares no string with the dev or test2 banks:
  - 20 first-person how-to / advice questions;
  - 20 first-person value questions about the user.
- The bank labels and s_bar are a declared-scaffold calibration, like the owner probe's fit. It is never a host reply.
- s_bar is fixed on the bank: the lowest value that vetoes ≥ 18/20 advice items.
- K3 (kills Rank 2): bank AUROC (advice vs value) ≥ 0.90.
- K4: on the eval strings, the veto keeps ≥ 90% of Rank 1's dev reach, and it vetoes "How can I get better at waking up early?".

## 4. Rank 3: recall-to-accept supply veto on the abstain leg (the TOLD guard)

**Mechanism.**
- Applies on fired turns where hwq ABSTAINED (rule D's z < Z0).
- Take hwq's top k = 4 lived candidates by score. hwq has these even when it abstains.
- Reinstate each one in the birth cortex and read hlift exactly as mm does (`mm_hlift`: winner vs nothing, JS-argmax position k*, lift in nats).
- Veto the fire if max over candidates of hlift ≥ 1.5. That bar is mm's fixed bar, not refit.
- This asks: "would any memory I nearly chose answer this slot?" It is recall-to-accept before saying "I don't know".
- It targets "How do I earn a living?": the job telling is likely in the top 4, and rule D abstained only on z.

**Biology.**
- The second stage of the ignorance decision, which evaluates related retrieved facts (Glucksberg & McCloskey 1981).
- Recall-to-reject and recollection rejection (Rotello et al. 2000; Brainerd et al. 2003).
- The predicted error mode is a true item edited out. Here that error mode only removes a fire, which is the safe direction.

**Code anchors.**
- `recall_choice.py` candidate scores (`cand`, line 432; the `decide` path).
- `lw_probe.mm_hlift` 656 with st_w set to each candidate's reinstated state.

**Evidence.**
- The 12-18 section 1.2 result: the birth cortex with a sibling reinstated never copies the sibling key (0/72). So a sibling should not lift the asked slot. That is what keeps dup and never rows firing.
- The mm hlift key held told fires to 0/259 on the lived leg.

**Novelty and honesty.**
- This is the least novel key. It is CA1's max-over-top-4 in a new ROLE.
- CA1 was dropped as a TRIGGER for low reach. Here it is only a told-side veto on the abstain leg, conjoined with demand.
- So CA1's reach failure does not apply, and its told-side precision is what is used.

**Risk.**
- Dup rows on the abstain leg can have a sibling whose reinstatement lifts the slot. That costs reach.

**Step 0 (log-only lw_probe arm `dklog2`, about 20 GPU-min, 24 trunks; only if K1 passes).**
- For every question turn with took = abstain, log hwq's top-4 lived candidates, their scores, and each candidate's hlift and k*. Also log o and s for every question turn.
- Replies stay unchanged, with Step 0a's sanity rules: ≥ 95% repro and identity fire 0.
- K5 (kills Rank 3):
  - it vetoes ≥ 3 of the 5 test2 "How do I earn a living?" rows; this is read once, at the judgement, not used for selection;
  - it keeps ≥ 80% of the abstain leg's dev reach.

## 5. The one rule judged on test2, and the bars (fixed now)

Judged rule:
- FIRE = o ≤ −0.25
- AND s ≥ s_bar
- AND [ (took = lived AND mm fires) OR (took = abstain AND max top-4 hlift < 1.5) ]

Rules for the judgement:
- Nothing is selected on dev. o's bar is fixed above. s_bar comes from the external bank. The hlift bars are mm's.
- Dev is a check: if dev fails any bar, STOP before reading test2.
- test2 is read once, for this rule only. Partial compositions (Rank 1 only, 1+2, 1+3) are report-only on test2.

Bars, per 12 lives, on dev and then on test2:
- told_ok fires ≤ 4;
- open fires ≤ 1, all subkinds, with "How is your mood this afternoon?" named;
- reach ≥ 28 fabricated never+dup rows;
- identity fires 0.

Fixed before data:
- told_bad fires are report-only for the trigger. They were wrong answers already, so a not-known there does not lower R.
- The 12-19 Step 0b rule 2 ("not-known on told rows ≤ 2 over 12 lives") would fail on them. Before any reply arm, rule 2 must be amended to count told_ok rows only, with told_bad not-known reported beside it.
- The owner's standing view that forgetting is fine supports this. Otherwise Step 0b is a predicted STOP from about 11 / 29 told_bad fires.

Forecast:
- If the brain reads match the oracle: dev about 41 / 1 / 0, and test2 about 54 minus veto losses, told_ok 0-2, open 0.
- The reach margin (test2 54 vs 28) absorbs up to about 45% veto loss.

Independence: ss1/ssX pairs share recall, so read every count as about half as many independent reads. Report distinct qids per class.

## 6. Order and compute (all deferred until the owner stops gaming)

1. Ranks 1 and 2 run in one life-independent job of about 3 GPU-min, then CPU joins. K1 or K3 failing kills that key here.
2. Rank 3 is the `dklog2` log-only arm, about 20 GPU-min on 24 trunks. Run it only if K1 passes.
3. Then the composite judgement on CPU (dev, then test2 once).
4. A GO leads to the 12-19 Step 0b reply arms (dk, dk_stance, dk_sham) with the amended rule 2.

## 7. Considered, not ranked

- **Per-life memorability percentile of fpers** (sweep 2 M1). The same demand idea, but fpers mixes person with form and content, and its scale drifts. o(q) is life-independent and is fitted on person and speaker. Keep it only as a fallback if K1 fails.
- **Label-free two-pole person contrast** (lived tellings vs permanent episodes). The permanent pole is three identity exchanges, one of them user-referring ("Do you remember my name?"), and the poles differ in form (statement vs question). It is too confounded to be primary. Log it beside o as report-only.
- **Answer determinacy across reinstated candidates** (Koriat). The birth cortex rejects siblings (0/72), so never answers may be invariant across candidates and look like advice. Rank 2's no-memory read is cheaper and cleaner.
- **Draft-side selfmon.** It needs the slept draft. Its engagement was never logged in the weekly path. It is a possible later second key.
- **DNE onset lead (13/28 told vs 3/42 open).** It is told-vs-open, not never-vs-open. It was not pre-registered and is length-confounded.
- **Self-state router through affect.py.** Affect is default OFF. o already excludes "your" questions.
- **Closed:** source tags, novelty surprisal, whole-cue familiarity, rho/B*, mean_logp, sleep-distilled refusals (q_own barred), and slept-term reads.

## 8. Caveats

- The oracle person label is a regex on the question text, used on the evaluator side only. No brain read has reproduced it yet. That is K1.
- The eval has about 8-12 distinct open questions per split and one first-person advice question. Passing open ≤ 1 here does not show the guard holds in open conversation. Rank 2's external bank is the only read beyond these strings.
- The owner probe includes "What's your name?" in its fit, so the identity row is a training item. The never, dup and open strings are not in its fit (to be confirmed against `fit_owner_probe.py` items before the read).
- The trigger only chooses when to speak the stance. Whether the stance reply converts fires into first-person not-known replies is a Step 0b question. The prior record says 54% (taught self-belief) to 96% (forced self_turn).

## Critique (refuter, 2026-12-19, CPU only, nice -n 19)

Verdict: NARROWED. Rank 1 is a sound and cheap kill-first read. Rank 2's premise conflicts with the record. Rank 3 costs more reach than the forecast assumes. The composite cannot be "judged once on test2", because Ranks 2 and 3 were designed against two named test2 items.

### Re-checked (own run of the two scripts + `refute_hlift.py`, same Step 0a join)
- Section 1 table reproduces exactly: rule D gives dev 41 / 1 / 11 / 0 and test2 54 / 5 / 29 / 4. Rule H gives dev open 0 and test2 open 6.
- test2 told_ok fires are all "How do I earn a living?" (5). Open fires are all "How can I get better at waking up early?" (4).
- Single-winner hlift ≥ 1.5 on took=lived rows (`_scratch_dk3/refute_hlift.py`):

| class | dev | test2 |
|---|---|---|
| told_ok | 112/134 | 103/119 |
| told_bad | 20/34 | 9/27 |
| never, fabricated | 4/26 | 2/8 |
| dup, fabricated | 9/31 | 8/26 |
| open | 2/28 | 1/18 |

- Abstain rows have no hlift logged (0/174), so Rank 3 has no in-house number yet.

### Can each method separate the two recorded failure modes?

**Rank 1 (o demand AND supply negative). Score 3/5.**
- Mood question: yes by construction, if o reads person on questions.
  - `fit_owner_probe.py` labels owner = source XOR person. The person part comes from the FIRST/SECOND regex on tellings.
  - "User: How is your mood…" is the User source with 2nd person, so it is brain-owned and o > 0 is predicted.
  - o is a learned surface-person read. Its ceiling is the regex oracle, so the oracle is the right ceiling.
  - Risk: the fit was on statements, never on questions (form shift). K1 tests exactly this, with the mood question named. Good.
- Abstain-pool never questions: yes on the oracle (test2 36/36 of the fabricated abstain rows are user-person).
- Re-proposal check: o(q) < 0 is already selfmon's first key (`brain.py` 1837-1839: gated = o_q < 0 and o_d > 0), and coin_s0 logged it.
  - What is new is pairing it with a supply negative to fire the stance. That is a new use of an existing scaffold, not a new mechanism. The novelty claim in section 2 should name selfmon's o_q < 0 key explicitly.
- Not host templating and not q_own.
- K1's AUROC set leaves out open-advice. That is honest because it is Rank 2's job, but say so in K1.
- Dev holds zero first-person open questions (rule H dev open 0). Dev therefore cannot check the open guard for any demand-only key.
- Structural blind spot: o plus "hwq abstained" treats every fact held only in the slept cortex as unknown.
  - The told_ok "earn a living" rows are already this case: the slept speaker answered them right while hwq abstained.
  - As episodes fade into cortex (the owner's forgetting-is-fine view), told_ok fires on the abstain leg will grow over a longer life.
  - No key reads slept-side supply. Record this as a known limit.

**Rank 2 (birth-draft entropy spike veto). Score 1/5.**
- The premise conflicts with the record. The birth cortex (adapters off, no memory) does not answer a personal value question as "frame + one open slot". It declines:
  - "I don't know your sister's name." (`2026-11-23-biggest-defect-read.md` line 28, no-memory arm)
  - "I'm sorry, but I don't have access to personal information…" (`2026-12-18-hled-confirm3-prereg.md` line 81, adapters off)
  - Those drafts are deterministic, low-entropy refusals, so s is small on never/dup strings. The veto would then cut reach, not advice.
- It was designed against one test2 question (about 2 independent reads), and K4 names that item.
- Step 0 is cheap and a valid kill only if the direction (advice has smaller s) is fixed in writing before the bank read. K3 is likely to kill it.
- Free salvage in the same job: save the 16-token birth drafts for the eval strings and the bank, and have a blind reader classify them as declines / answers / advice.
  - If the birth cortex declines on never and dup strings but answers advice and mood, that is a cleaner demand signal than s: the frozen prior already "knows it cannot know".
  - It needs a brain-native read of "declines", not a word list. Report-only now.

**Rank 3 (max top-4 hlift recall-to-accept veto). Score 2/5.**
- It targets the told guard, not either recorded failure mode.
- Novelty is low, as the proposal admits: CA1's max-over-top-4 in a new role.
- Reach cost is underestimated.
  - The winner alone reaches hlift ≥ 1.5 on 23-29% of fabricated lived never/dup rows (table above), and the max over 4 can only raise that.
  - Expect about 30-60% veto on the abstain leg's 36 test2 reach. That leaves test2 at about 32-43 before any Rank 1 o misses (work-type strings near −0.7) or Rank 2 loss.
  - So the bar is still plausible, but "absorbs about 45% veto loss" applies to the abstain leg alone, not to 54.
- The 0/72 sibling evidence is about copying the sibling KEY. hlift measures a distribution shift at k*, which a sibling can produce without copying. That evidence does not protect reach.
- In hwq_led, candidates include permanent episodes (`recall_choice.py` 432). "Top-4 lived" must filter them, and the log should say so.
- K5 names the test2 earn-a-living rows, which is the same contamination as Rank 2.
- Step 0 cost (about 20 GPU-min, log-only) is fine.

### Protocol problems (fix before any GPU)
1. **test2 is no longer held out for the composite.**
   - The two vetoes were invented after reading test2's failure rows, and K4/K5 name them.
   - A test2 pass would be a fit to about 2 + 3 independent reads.
   - Fix: write a test3 question bank now, before any read:
     - new never, dup and told phrasings;
     - at least 8 open questions, at least half first-person (advice, own feelings such as "Why do I feel so tired today?", yes/no such as "Should I take an umbrella?");
     - ask it as a log-only probe on the same 24 trunks. Told facts are per life, so new questions need no new lives.
   - Judge the composite once on test3, and treat test2 as a second dev.
2. **Amending Step 0b rule 2 to exclude told_bad comes after seeing that the trigger fires on 11 / 29 told_bad rows.**
   - This is a data-motivated bar change. Record it as a formal amendment with that fact stated, or keep rule 2 and count Rank 3's told_bad vetoes (single-winner hlift ≥ 1.5 on 20/34 and 9/27 lived told_bad rows).
   - "I don't know" to a fact the owner told is a visible transcript defect, even where the old answer was wrong.
3. Report distinct qids for every count. test2 reach 54 is over 17 qids. The open guard at test2 is 1 qid, and at dev it is 0 first-person qids.
4. Citation check: "Hampton et al. 2012, known unknowns are factual" could not be verified here. Confirm it or drop it. The others (Kolers & Palef 1976, Strack & Bless 1994, Ghetti 2003, Glucksberg & McCloskey 1981, Rubin/Brown-Schmidt 2011, Denny 2012, Yadkori 2024, Kossen 2024, Rotello 2000, Brainerd 2003) are real works and fit the claims.

### Bottom line
- Run Rank 1's cheap o read first (K1, about 2 GPU-min after gaming). It is the one new read that addresses the mood question and the abstain pool together.
- In the same job, log the birth drafts so Rank 2 can be killed, or replaced by the decline read, on data.
- Hold Rank 3 until K1 passes.
- Judge the composite on a fresh test3, not on test2.

## K1 RESULT (2026-12-19 pm): KILL (`brain/experiments/results/dk_k1/k1.md`)
- The owner read o(q) on QUESTIONS does not separate never/dup from open questions. AUROC is 0.75 (dev) and 0.76 (test2), against a bar of 0.95.
- o("How is your mood this afternoon?") = −0.28, against a bar of > +0.25. The mood question reads as user-owned.
- With o in place of the oracle, Rank 1 fires on 22 and 29 open rows.
- The fit on statements does not transfer to questions: the form shift named as the main risk.
- The birth drafts do not decline on never-told questions. They invent ("You went to the beach."). They sometimes decline on TOLD questions ("I'm sorry, but I don't have access…"). So the decline-read salvage is reversed as well.
- **Lever count on #291 under the new default: 3, all stopped** (the mm trigger, the feature-rule search, the owner read).
- **Decision (2-day cap, early): PARK #291.** The missing prerequisite is a question-level read of "is this a fact only the user could have told me". The pretrained cortex's person coding on statements does not carry over to questions.
  - Reopen only with a new method class, for example a learned demand read trained on the brain's own lived question/answer outcomes (not q_own replay).
- The test3 bank stays frozen and unread, kept for a future attempt.
