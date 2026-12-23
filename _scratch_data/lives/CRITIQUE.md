# Critic pass on pilot lives L-dev-01 and L-dev-02 (2026-12-23)

Rubric: `LIFE_SPEC.md` §10. Scores run from 1 to 5 and are the mean over the items of each dimension. **Before** means the files as the writers delivered them (sha256 `d4027142…` and `e01c7650…`, kept in `lives/_orig/`). **After** means this pass, done in place.

The edits are scripted, so they can be replayed and reviewed:
- `lives/_critic_p1.py` makes 82 edits to pilot 1.
- `lives/_critic_p2.py` makes 87 edits to pilot 2.
- Both scripts use the helpers in `lives/_lifepatch.py`.

Validators after the pass:
- `validate_life.py` gives pilot 1 0 errors and 1 warning (4 facts are told more than 4 times; they are high-use facts, which is intended). Pilot 2 gets 0 errors and 0 warnings.
- `check_pilot1_life.py` reports 0 defects on both lives.

Accept rule (§10): every dimension's mean is at least 4, no consistency or leakage item is below 4, and no other item is below 3.

| Dimension | P1 before | P1 after | P2 before | P2 after |
|---|---|---|---|---|
| naturalness (S) | 3.3 | 4.0 | 3.2 | 3.9 |
| consistency with the ledger (F, P) | 3.5 (min 2) | 4.5 (min 4) | 3.1 (min 2) | 4.4 (min 4) |
| diversity, no repeated frames (S, L) | 2.4 | 3.6 | 2.3 | 3.6 |
| difficulty spread (P, L) | 3.0 | 4.0 | 2.8 | 4.0 |
| leakage (P) | 3.1 (min 1) | 4.3 (min 4) | 2.2 (min 1) | 4.2 (min 4) |
| no assistant tone (S) | 4.6 | 4.7 | 4.2 | 4.5 |
| **verdict** | reject | **dev-usable; still fails accept on diversity** | reject | **dev-usable; still fails accept on diversity** (naturalness is borderline) |

Neither life is good enough to be a **test** life yet. What remains is mostly structural and comes from the plan step (§R below), so it cannot be fixed by editing turns.

---

## 1. Problems common to both lives (the most important findings)

1. **In-life asks have Dan forgetting things nobody forgets.** This was the largest naturalness defect.
   - Pilot 1, original asks:
     - "what's my manager's name again?", asked the day after that manager texted him.
     - "what's my mum's surname, I always blank on it".
     - "what's the name of that woman from the wall", asked about the woman he is dating.
     - "where is it we're going on holiday again, Mara's asking for the dates", when Mara booked it.
   - Pilot 2, original asks:
     - "how old is Hester again?", after he hosted her 71st birthday dinner.
     - "what was the name of the school I taught at?", after 31 years there.
     - "what was that museum called, the one I used to work at?", three weeks after he left.
     - "where is it I work these days?"
   - A person never asks these. A person talking to a learning AI does *test* it, though. **Fix:** I rewrote the asks into three honest forms:
     - a test ("quick check you've kept up with the job stuff: who's my manager now", "pop quiz, since you know the whole family now: …");
     - genuine forgetting of low-salience detail (the vet's name, a friend's wife's name), which I kept;
     - "what did I tell you …" questions about his own earlier words.
2. **Never probes gave away their answer through their wording.** "Did I ever say", "I can't remember if I said" and "did I miss it" appeared almost only on never probes:
   - pilot 2: 50% of never probes carried such a cue, against 0% of R probes;
   - pilot 1: 29% against 6%.
   - Several never probes went further and **stated the answer**:
     - P1 `p_n_cat_age`: "the shelter never said".
     - P2 `p_nev_adeyemi_first`: "I never found out".
     - P2 `p_nev_neighbours`: "I've never got their names".
     - P2 `p_nev_wilf_wife`: "I'm sure I haven't".
   - So a mechanism could abstain from the wording alone. **Fix:** I removed the answer-stating clauses and balanced the cue phrases. Cue share, never against R, is now 0.21 against 0.12 in P1 and 0.08 against 0.04 in P2. The validator now errors on answer-stating never probes and warns when the cues are unbalanced.
3. **The in-life asks followed one template: a question plus a pretext.** Examples are "… I need it for a sick form", "… they want it on a reference form", "… I'm signing a thank you card", "… the restaurant wants it on the booking", "… Hester wants it on the calendar" and "… I was trying to explain him/her to X" (twice in P2). There were about 12 of these in P1 and 8 in P2. **Fix:** I varied the routes and cut the pretexts to a few plausible ones.
4. **The spec's illustrative examples were copied, which §4 forbids.**
   - P1 copied:
     - "do you ever get bored of me going on about work" (verbatim);
     - "what's your name again";
     - the correction frame "I said X the other day … I always do that";
     - the "how mad is it" gate frame;
     - "this woman at the wall";
     - **Dr Okafor**, the spec's own vet name;
     - the glove-stealing dog;
     - "not my cousin Kate", which mirrors the spec's "not cousin Emma";
     - all three of the spec's recurring threads (leaking boiler, niece's school play, half-marathon).
   - P2 copied "do you ever get bored of me going on about work", "how mad is it that …" and the correction frame twice.
   - **Fix:** I reworded all of them except the recurring threads, which are the skeleton of P1's plot. The validator now warns on a list of spec phrases.
5. **The two lives collided with each other.**
   - Shared names and keys: **Wilf** (P1's dog, P2's brother), **Mr Pruett** (P1's landlord, P2's manager), **Derby** (a sibling's town in both, and in both it is the corrected value of a slip, with the same "I always do that" line), **marmalade** (a cat in both), **sock** (a dog in each steals socks), **seagull**, **potter**, and pension and "has opinions".
   - Shared frames: "the car's making a noise like X", "she's N and takes it very seriously", "it's gone clean out of my head", and "card signed by the whole …".
   - `registry.json` held only L-dev-02.
   - **Fix:**
     - P2: Wilf became Lenny, Mr Pruett became Mr Gedge, and Derby became Daventry.
     - P1: Okafor became Varga, the mittens became a beanie, the sock became a frisbee, the seagull noise became a hairdryer full of coins, pottery became salsa, and the marmalade cat became a tuxedo cat.
     - I rewrote the shared frames and rebuilt the registry with both lives.
     - The two lives now share no non-common key and no name except Dan. The validator now warns on a key shared with another registered life, and errors when one of the two lives is a test life.
6. **Structural sameness that I could not fix in place.**
   - Both lives start on a Monday and run 35 days with checkpoints at 7, 14, 28 and 35.
   - Both have 25 sessions and 10 skipped days, with the 5-day gap starting on day 22 or 23.
   - Both have the same event shapes:
     - a dinner moved by one day;
     - a relative's visit cancelled because a knee or a back went;
     - a holiday switched for cost or health reasons;
     - a young relative's school play with one memorable line;
     - an emigrating colleague;
     - savings pair 4 built as "Dan's car make, then the partner's vehicle".
   - A pipeline that produces this skeleton every time is gameable at the life level. This is the main reason diversity stays below 4.
7. **Name mentions do not count as use.** The validator excludes names from the stray-mention scan. As a result, a fact like "sister is Hana" was told once (d2) while Hana is named in 12 turns. `p_d_hana` was bucketed `low` with a gap of 26 days; it is really `high` with a gap of 6. In P2, `f_dan_hester` is told once and Hester is named in about 50 turns.
   - **Fix:** I added told records where a turn restates the relation, for example "my sister has hidden depths". The remaining name facts are only miscounted, not wrong, and no probe depends on them.

## 2. Pilot 1 (L-dev-01): items

**Ledger inconsistencies (all fixed):**
- d9.t1 names Piotr as the would-be manager, and d11.t0 says "Piotr just rang", but `f_mgr_new` was first told on d22. I added both turns as told records.
- d9.t3 names "Alder Court, ground floor" but was untagged for `f_home_new`. Added.
- `f_tansy_gloves` had the value "gloves" while the turn and key said "mittens". Fixed, and then re-themed to beanie.
- The outline said the slip was "Durham", but the life uses Doncaster. Fixed.
- **The savings pair sv2 was contaminated.** On d20.t1, "Gareth took a corner like he was on a roof" re-cues the A fact (roofer) before its relearn day. Reworded.
- d16.t3 has Tansy at Dan's flat with no owner present. Sunil now brings her.
- d33.t7 says "gone three weeks", but day 14 to day 33 is 19 days. Now "nearly three weeks".
- `p_d_pruett` asked about "the old place" at checkpoint 14, before the move on day 20. It now names Hartley Road.
- Stray tags added: `f_abel_*` on d19.t4 and `f_climb` on d6.t8.

**Ambiguous, unfair or unanswerable probes (fixed):**
- `p_r_garden`, "what's out the back of this flat": the same session told a bird table out the back (d30.t1).
- `p_r_tablets`, "what did the vet send us home with": "a lot of leaflets" was also told.
- `p_r_overhang`, "the thing *she* always aced …": it comes right after a Tilly question, so "she" points to the wrong person.
- `p_sv4_*`, "what car do I drive": after day 22 he also drives a pool car.
- `p_dup_which_died`, "which dog has died, Sunil's or mine": it forbade `tansy`, so the correct contrastive answer "Wilf, not Tansy" counted as a confusion.
- Unfair keys, where a right answer missed every key:
  - "midwife" for `deliver` (2 probes): key `midwi` added;
  - "ten years" for `decade`: key `ten year` added;
  - "her knee" for `cancel`: key `knee` added;
  - "handed in her notice" for `resign`: key `handed in` added.

**Leaky probes (fixed):**
- `p_n_cat_age` stated its own answer.
- `p_n_tansy_age`, `p_n_mara_age` and `p_n_hana_job` carried the "did I ever say" cue.
- The five never probes on surnames (Gillian, mum, Piotr, Mara, Odette) used one frame with the slot swapped. Two remain; the other three now ask Gillian's years on the ward, mum's maiden name, and Odette's Sheffield studio. The last one is a never probe placed next to a told distractor, Alfreton Road.

**Template frames:**
- Fixed: all those in §1. The "what's X called again" frame dropped from 5 to 2.
- Left: "night" closes about 14 of 25 sessions. Real people do this, but it is a frame.
- Left: day 2 is a 13-turn fact dump, with 12 facts lined up neatly. This scores 3 on naturalness, and a writer rewrite is needed.

**Assistant tone:** none of the chatbot phrases appears. Two turns are slightly over-articulate: d33.t3 ("says every design is a story, a line she's used since 2014") and the simile in d22.t0. Both are left as is.

**Residual issues:**
- A one-week notice period for a ward nurse is unrealistic.
- 43% of probes sit at difficulty 3, so the levels are clustered.
- The life keeps the spec's three recurring threads.

## 3. Pilot 2 (L-dev-02): items

**Ledger inconsistencies (all fixed):**
- Hester's age contradicts itself: d5.t1 says "she's seventy-one", but d8.t2 says "seventy-one on Friday". d5.t1 now says "seventy-one next week".
- Museum days are Tuesday and Thursday (d1.t5), yet "Friday's my last day" (d10, d12). The last day is now Thursday, reported on Friday.
- On d2 Alistair leaves for Perth "in a fortnight", but he flies out on d8. Now "next week".
- d29 says "second week at Ashgrove", but it is the third week. That turn also named Ashgrove **in the same session as the `p_up_job` ask**, which breaks §5's same-session rule. The validator missed it because the turn was untagged.
- d30 (Tuesday evening) says "Hester's at bridge on Tuesdays", while Hester was at home hosting Pat and Tamsin. Now "off to bridge in a minute".
- d13.t7, "Admiral on my pillow", gave a second correct answer to `p_dup_adm_habit` (airing cupboard). Changed.
- d9.t3 tells that Admiral is off his food, but was untagged for `f_adm_status1`.
- In the cast, `first_day` was wrong for Hester (5, should be 1) and for the Crooked Mast (29, should be 3).
- d21: Dan talks with no broadband. He now says "typing this on my phone".
- d33.t2, "looking for where the old wall used to be" at a new house, was nonsense.
- The record-player logic in d27.t15 did not hold together.

**Ambiguous or unfair probes (fixed):**
- **All 4 savings pairs asked A with different wording at checkpoint 14 and at the final checkpoint.**
  - sv2: at checkpoint 14, "the old corridor friend …" does not name Cecil; at the final checkpoint the question names him.
  - sv4 final: "which of my motors has just been fixed?" asks about the relearn event itself.
  - With different wording, savings cannot be measured. The A questions are now identical, and the validator errors when they differ.
- `p_dup_kit`, "Kit or Bernice?", was a forced choice, a 50% guess, about a pair that is not in `distinct_from`. It is now a Pat-postie dup.
- `p_dup_old_home`: "steep stairs" was also correct; key `stairs` added.
- Unfair keys: "his back went" now matches `his back`, and "new hip" or "hip op" now match. The hyphen-only key `sixty-eight` now also has `sixty eight`, and `seven years` also has `7 years`.
- Wrong person in the question:
  - `p_rw_pub` said "drag *you*"; it should say "drag me".
  - `p_dup_cyril_pub` said "where do *you two*"; it now says "where do he and I go".
- `p_dup_patp_hymn` and `p_dup_new_home` began with "and …", so they depended on a previous question. Checkpoint questions are shuffled, so that does not work.

**Leaky probes (fixed):**
- Four never probes stated or cued their answer (§1.2).
- `p_rw_sun`, "the sunny extra room", is a near-paraphrase of *sunroom* (rubric score 1).
- `p_rw_orkney`, "which northern isles", narrows the category.
- `p_up_job`, "my head's full of fractions", hints at maths tutoring.
- `p_up_hipdate`, "did it get a new date?", and `p_up_part`, "ended up", both cue the update.
- `p_rw_potter` came straight after "a bowl she'd made, glazed blue". The two turns are now swapped.

**Template frames:**
- Fixed: the "did I ever say/tell you X's surname / first name" frame (4 times), "I was trying to explain him/her to …" (twice), and the spec and cross-life frames in §1.
- **Ask clusters:** d27 had 4 asks in 5 turns, d29 had 5 asks in 8, and d33 had 4 in 5. I re-ordered turns, keeping the told records and placements with them, so no 5-turn window has more than 3 asks. d29 is now an explicit "right, let's see what's stuck" quiz, which is a natural shape. The validator now warns on clusters.

**Assistant tone:** there are no chatbot phrases. The voice is witty and columnist-like, a writer rather than a texter:
- d17.t3, "he said it like a man putting a hand flat on a table": rewritten;
- d1.t4 and d6.t2: left as they are.

Typos run at about 1 in 25 turns, which is fine.

**Residual issues:**
- The 4-ask block on d27 is now spread over 6 turns, but it is still dense.
- 67% of probes sit at difficulty 2 or 3.
- `_src_pilot2.py`, the writer's builder, now regenerates the **old** life. The edited JSON is the source of truth, so do not re-run the builder.

## R. What the writing pipeline must change (these block test lives)

1. **Plan step:** draw the calendar shape at random within the spec ranges: length 28 to 42 days, any start weekday, the long gap anywhere in weeks 2 to 5, and 20 to 32 sessions. Draw the event set from a menu larger than the spec's examples. Give writers **none** of the spec's illustrative sentences or names.
2. **Writer prompt:** in-life asks must be one of three kinds: a test of the companion, genuine forgetting of a low-salience detail, or a "what did I tell you" question. They may never be a self-fact that Dan obviously knows. Never probes use the same frames as R probes.
3. **Validator (added in this pass):**
   - error on a never probe that states its answer;
   - error when a savings pair's A questions differ;
   - warn on unbalanced cue phrases;
   - warn on spec phrases;
   - warn on more than 3 asks in any 5 turns;
   - warn or error on keys shared through the registry.

   Still to add:
   - an untagged-mention scan that includes names, which is needed to get use buckets right;
   - a check that an R probe's key does not appear anywhere in the same session before the ask, not only in the 3 preceding turns.
4. **Audit step (§8.4)** was never run. Every consistency defect in §2 and §3 is the kind a sessions-only re-derivation would catch. Run it before the critic.

## Cost estimate (Claude tokens, subscription, no paid API)

Measured sizes: a life is about 115 to 128 KB of JSON, which is about 30k tokens. The P2 builder alone was 54 KB, about 14k tokens.

| Step | Output tokens per life | Fresh input tokens per life | Wall time |
|---|---|---|---|
| plan + write (sonnet; builder or JSON, plus validator loops) | 40k to 60k | 100k to 200k (spec, schema, own file re-read, bank checks; plus cached replay) | about 20 to 25 min (both pilots took about 21 min each, in parallel) |
| audit (sonnet, sessions only) | 5k to 8k | about 40k | about 5 min |
| critic + fix (this pass: both lives in about 20 min) | 12k to 15k | about 45k fresh (about 1M+ cached replay over about 40 tool calls) | about 10 min per life |
| **total per accepted life** | **about 60k to 80k** | **about 200k to 300k fresh** | **about 35 to 40 min of agent time** |

**Lives per hour:**
- With about 6 parallel writers and 3 or 4 critic agents, a workflow can produce about **8 to 12 lives per hour** at steady state.
- The limit is the subscription's 5-hour window, not wall time.
- The 9-life set (3 dev and 6 test) is about 1 to 1.5 hours of wall time, or about 2 hours if test lives need the second critic round.
- These figures match the spec's 40k to 70k guide, with critic rounds added on top.
