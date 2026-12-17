# Update wall research round (12-17, after 2 failed levers: L1, OQR; workflow wf_eef9929a-229)

Order decided: S0-0 in-context comprehension probe FIRST (prerequisite check), then the oracle-night ablation, then APE S0-1 with null floors only if the ablation shows a one-night lever moves.

## Synthesis

(Read-only synthesis. Update texts come from `brain/eval/life_weekly_bank.py`. Nothing below has been run.)

**The in-context question first.** Can the frozen 1.5B cortex resolve the update when both tellings are in context? **This was never measured, and the record leans no.**
- Against: in OQR, the job pair with both tellings in context answered "What do you do?" with "I work as a system administrator, mostly Linux servers." That is the old job, on a question that is close to on-slot.
- Weak for: in the pool pair, "I used to swim at the leisure centre" is the only temporal trace in the record.
- Confounded: on the day-2 check turn, Volvo was named 6/6, but the Volvo episode had been injected after the Fiat telling.
- Literature: PI-LLM reports proactive interference in all 39 LLMs tested, so the old value tends to win.
- **S0-0 (run first, about 2 GPU-min, no build).** Frozen base cortex, no adapters, no injection.
  - Context: day-1 telling, two filler tellings, day-2 telling, then each bank's two day-3 questions.
  - Pairs: both bank variants, 6 old/new pairs (Volvo/Fiat, Volvo/Peugeot, sysadmin/beekeeper x2, Norwich/Inverness, Carlisle/Swansea), giving 12 probes.
  - Order-swap control: the new telling first, then the old one, should flip the answer. This shows the cortex reads the update and is not just picking the newest word.
  - Greedy decoding, 24 tokens. A probe scores only if the new value is named and the old one is not.
  - **GO:** at least 9/12 and the swap flips at least 8/12. **Otherwise PREREQUISITE MISSING**, then rerun the same probe on RWKV-7 2.9B, which fits the 3090 reference (5 GPU-min).
- What a fail means. It would be a missing prerequisite: understanding that "sold X; now Y" means the current value is Y. It would not be a verdict on any update method.
  - Under the scale rule, if 2.9B passes, record it in `brain/PREREQUISITES.md` as scale-gated at 1.5B. Method 2 below then waits.
  - Method 1 does not need comprehension, because its target is the told tokens themselves. So it still proceeds.
  - If 2.9B also fails, the update test is asking more than the language substrate can give at the reference scale. The LW update score should then be read as a comprehension ceiling until a larger cortex is tried.

---

**METHOD 1 (rank 1): Adapter Prediction Error (APE): learned-versus-innate surprise at the told token, then a labile rewrite in sleep**
- **Mechanism, at telling time (cortex).** The told sentence is read twice from the same pre-telling state: once by the slept cortex (adapters on, no fetch) and once by the birth cortex (adapters off).
  - For each token t: APE(t) = log p_birth(t) − log p_slept(t), counted only where the slept argmax differs from the told token.
  - APE is high only where the brain's own learning actively predicts something else. For example, after "now I drive a", the slept argmax is "red" but the told token is "green". After "so I live in", it is "Norwich" but the told token is "Inverness".
  - The peak token position locates the slot with no parsing. The slept argmax there is the old value, which is the brain's own read-out.
- **Action, in sleep that night (the labile window).**
  1. A token-local unlikelihood term on the slept argmax, at the peak positions, inside the told sentence's own context.
  2. Replay weight of the new episode boosted.
  3. The fetched episode that carries the old value is demoted (strength multiplied by (1 − k·APE)).
  4. A fetch made after an APE event adds no strength. This removes the day-2 check-turn reinforcement.
- **Why it separates an update from a near-duplicate.** L1 compared state geometry and OQR compared answers to off-slot questions. APE asks what my learned weights predict at this exact token.
  - Generic surprise at a new name ("Philippa") cancels in the slept-minus-birth difference, because both cortices find it equally new.
  - Shared sentence frames, which fooled UGE-CR/RGR/RFG, get boosted (familiarity), not suppressed. APE ignores boosted tokens.
  - Known risk: the adapters may leak the sister's name after "My cousin's name is" (cross-entity confabulation), so APE fires on cousin vs sister. The token-local unlikelihood is then harmless or useful, since it suppresses a confabulated leak in that context. Only the episode demotion is dangerous there, so demotion should wait for method 3's slot-key match.
- **Closest prior:**
  - Conflict-Aware Internalization (surprise under the model's prior).
  - PE-gated reconsolidation (Sevenster/Kindt; Fernandez 2016).
  - PE-induced synaptic degradation (Santiago & Tort 2020).
  - The slept-versus-birth log-ratio is contrastive-decoding plumbing (expert versus amateur).
- **What is new.** The prediction error is between the brain's learned prediction and its innate one, so it isolates what I learned about me from language surprise. It also yields the slot position for free.
- **Host decisions to declare (new SCAFFOLDS row):** APE bar (fit on s42, then frozen), the argmax ≠ told rule, k, the unlikelihood weight. No text is written by the host. The unlikelihood target is the cortex's own argmax.
- **Before building:** run `before_you_build.sh`. Check that no recognition-gate record (UGE-CR/RGR, B* rho) already computed a slept-minus-birth token ratio.
- **S0-1 (about 6 GPU-min).**
  - Run day 1 and night 1 of life_weekly for s42 and s43 (about 20 lines of plumbing to stop and save after night 1), or reuse saved adapters if any exist.
  - Score every day-2 telling, live state as lived: 3 updates plus every non-update day-2 telling (Philippa, the nephew who is a baker, the near-duplicate pairs from supersede_step0).
  - **GO:** at least 5/6 update tellings (3 per seed) have max APE above the largest non-update APE on the same seed, AND the slept argmax at the peak is the old value (red, Volvo, system, Norwich) in at least 4/6.
  - **STOP** otherwise. That would be a verdict on token-level PE through the adapters. Next to try is a variant where the fetch is on during the read.
- **Expected effect within one night.**
  - Adapters only: the hippocampus-off arm could name Fiat on car questions in about 2-3 of 6 seeds. This is plausible because new day-2 facts already move from teacher-forced replay to question answering in one night once nothing competes.
  - Intact arm: about 0-1/6. The fetch still injects the Volvo episode on car questions (Volvo fetched on all 12 car questions; the new episode was never fetched, 0/72 in every arm), so method 3 is needed alongside.
  - Job and city: harder, because the told prefixes ("I left my sysadmin job") differ more from the old frame.

**METHOD 2 (rank 2, conditional on S0-0 GO): Own-Answer Contrast night (OAC), with the question from the NEW telling**
- **Mechanism.**
  - At telling time, the cortex writes its own question about the new telling with the near_miss OWN frame (already declared). This question is on-slot by construction, e.g. "What car do you drive?".
  - Two answers are recorded:
    - **a_pre:** the slept brain's answer from the pre-telling state, fetch on. Expected: "red Volvo".
    - **a_ctx:** the frozen cortex's answer with the told day context in state, no injection.
  - Conflict = log p(a_pre | q, no telling) − log p(a_pre | telling, q), all under the frozen cortex. If the cortex's own in-context reading drops its prior answer, a teacher-night triple is queued.
  - The night trains it DPO-style: chosen = a_ctx, rejected = a_pre, under q.
  - The episode fetched for a_pre gets the method-1 demotion.
- **Why it differs from OQR.** OQR measured K on the old episode's own question, which was off-slot (S1 gap −11.07 nat). OAC asks the question the new telling answers. Its contrast is between free-running answers, which is the EtCon lesson that teacher-forced replay does not carry into generation.
  - Near-duplicates: the cousin telling's a_pre is junk or the sister's name. Its conflict is counted as a false positive in S0-2.
- **Closest prior:** CoRSA (DPO from old versus new), EtCon, Hupbach 2007 reminder-based updating.
- **What is new.** Chosen and rejected answers are both the brain's own (in-context reading versus pre-telling recall), and the gate is that reading's drop. No host labels.
- **Host decisions to declare:** OWN frame (existing row), conflict bar, DPO β, triples per night.
- **S0-2 (about 4 GPU-min, frozen plus s42 night-1 adapters from S0-1).**
  - **GO:** the OWN questions are on-slot for at least 5/6 update tellings (a_ctx names the new value), AND conflict fires on at least 5/6 updates, AND false conflicts on non-update day-2 tellings are fewer than the updates detected.
  - **STOP** otherwise. If S0-0 failed, OAC is not run; it waits for the scale result.
- **Expected effect within one night.** If S0-0 passes, this is the most direct route to question-level behaviour: car about 2-4/6 seeds, job and city about 1-2/6.
  - It shares method 1's limit: the fetched Volvo episode must also lose the fetch. Combined with method 3, intact update could reach at least 1/6 in about half the seeds.
  - If S0-0 fails, the expected effect is 0, because there is no correct target to train.

**METHOD 3 (rank 3, required companion for the fetch store): Slot-keyed competitive fetch with recency and RIF**
- **Mechanism (hippocampus).**
  - Each episode also stores a slot key: the all-layer state at the token before the APE peak (or before the birth-cortex surprisal peak if APE did not fire), i.e. the slot-open state.
  - When a new episode's slot key collides with an old one (cosine ≥ bar) and APE fired on the old one's value, they form a competition set.
  - A fetch on a shared cue returns the more recent one (the day index from the brain's own clock is world time).
  - Each co-retrieval lowers the loser's fetch strength (retrieval-induced forgetting) instead of raising it.
  - The old episode is kept, so it stays available for "what did I drive before", as in extinction-style new learning, not erasure.
  - This fixes the adapters-off arm (Volvo on 2/2 car questions per seed) and the right_episode 0/72 result.
- **Why it might separate an update from a near-duplicate.** "now I drive a" and "I drive a" share subject and attribute. "My cousin's name is" and "My sister's name is" differ in the subject token just before the slot.
  - Honest risk: RWKV states at those two prefixes may still be very close, which is the L1 failure moved earlier in the sentence. That is why the APE co-condition is required and the read is pre-fixed.
- **Closest prior:** GRACE codebook keys, Hulbert & Norman 2015 (RIF/differentiation), Howard & Kahana temporal context model (recency), Teyler & DiScenna indexing.
- **What is new.** The key position comes from the brain's own prediction error, not from host parsing. Competition is gated by APE, and a fetch after a prediction error weakens the old episode instead of strengthening it.
- **Host decisions to declare:** collision bar, the recency rule, RIF decrement size.
- **S0-3 (about 2 GPU-min, shares the S0-1 forward passes).**
  - Compute slot-key cosine on the supersede_step0 pairs (s42, s43).
  - **GO:** min(update) > max(near-duplicate) on both seeds, i.e. gap > 0, against L1's whole-sentence gap of about −0.44. Also, with the recency rule, the day-3 car questions must fetch the new episode in at least 3/4 cases.
  - **STOP:** gap ≤ 0 on either seed. That is a verdict on state-geometry keys; fall back to an APE-only competition set (old episode = the fetch that carried the argmax value).
- **Expected effect within one night.** Alone about 0/6, because the adapters still say Volvo (hippocampus-off stale 3-6/6 per seed). With method 1 or 2 it is the piece that lets the intact arm show an update.

---

**Order and budget**
- Run S0-0 and S0-1 now; together they are under 10 GPU-min. S0-3 reuses the S0-1 passes. S0-2 runs only if S0-0 is GO.
- If S0-1 and S0-3 are GO, wire methods 1 and 3 as flags that are off by default, then run the six-seed life-weekly.
- **Honest overall prior** for any non-zero intact update score within one night: about 30-40% for methods 1+3; about 50% for methods 1+2+3 if S0-0 passes. Car is likeliest to move first; job last.

## Skeptic

**Skeptic verdict on Method 1 (APE): S0-1 will probably pass, and the pass won't predict an update score. Run an oracle-night ablation before S0-1.**

I did not open the repo. This critique rests on the synthesis text only.

**1. Is it a variant of L1/OQR/UGE-CR?**
- Yes, in the way that matters. APE detects that the learned weights predict something else in the same frame. It is a token-level interference detector.
- Interference is symmetric. "My cousin's name is" after training on "My sister's name is Anna" fires APE exactly as "now I drive a" does after "I drive a red Volvo".
- Telling an update from a sibling needs the meaning of "sold ... now" or "cousin != sister". The synthesis already says the 1.5B cortex may not have that (S0-0).
- So this is the frame-fooled failure of UGE-CR/RGR/RFG moved from sentence level to token level. The synthesis concedes the cousin/sister leak and then relies on "harmless". That is only true if the unlikelihood step does something useful, which is the next point.

**2. The effect mechanism is probably inert in one night.**
- Demotion (action 3) and strength-weighted replay (actions 2 and 4) only change what night 2 replays. Your own record says silent replay takes about 3 nights to forget.
- Night 1 already put Volvo in the adapters. Re-weighting night 2 does not remove it. The only lever that acts in one night is the unlikelihood term.
- That term acts at the told prefix ("...now I drive a"), not at the question prefix ("What car do I drive? You drive a").
- This is the OQR off-slot failure again: a suppression trained in one context needs to generalise to another. The synthesis cites EtCon (teacher-forced does not carry into generation) against OAC, then ignores it for its own rank-1 method.
- Unlikelihood on "red" also gives no positive mass to Fiat. It may only move probability to "blue".
- The 2-3/6 adapters-only estimate looks optimistic. My estimate is 0-1/6, and 15% for the 30-40% overall prior.

**3. Will S0-1 discriminate?**
- It is an extreme-value test. The update's max APE must beat the max over all non-updates (Philippa, the baker nephew, the near-duplicate pairs) on the same seed. Adding more non-update controls makes it harder.
- It has no null floor. Add these before reading anything:
  - APE on the day-1 told sentences (should be <= 0).
  - APE on held-out neutral sentences.
  - APE with random-initialised adapters.
- Overfit adapters from a tiny nightly corpus may fire on any "My ..." frame. Without a floor, a pass proves nothing.
- Multi-token values ("sysadmin", "Inverness", "Fiat") need a rule for which subtoken is the peak. The rule is unstated, and the "old value at the peak" criterion depends on it.
- "Volvo" is a told token in "I sold the Volvo". The slept argmax there equals the told token, so APE is zero by construction. The car peak is "green", not Volvo. The "slept argmax is the old value" check is therefore cleaner for color than for the job and city slots.
- The 4/6 argmax criterion is also fragile. The slept argmax after "now I drive a" may be a generic article-noun, not "red".

**4. Host text and scaffolds.**
- No host text is written, which is good.
- Four tuned host constants (APE bar, argmax rule, k, unlikelihood weight) are fit on s42 and frozen. That is a fit-on-one-seed risk, so require s43 and s44 held out.
- Method 3's day-index recency rule ("fetch the more recent one") is a host policy that wins by construction. Declare it as a scaffold and don't count it as brain-learned.

**5. The cheaper decisive measurement (do this first, about 5 GPU-min).**
Run an oracle-night ablation on s42 and s43 with the detector removed. Use hand-picked update tokens and the old episode as the oracle. Run night 2 under four arms:
- (a) Nothing.
- (b) Oracle unlikelihood on the old value at the told prefix (the APE action).
- (c) Oracle unlikelihood at the cortex's own question prefix (on-slot).
- (d) Oracle old-episode removal plus new-episode boost only (the replay-weight levers).

Then read the hippocampus-off Fiat/beekeeper/Inverness naming on the day-3 questions.
- If (b) and (d) score 0 and only (c) moves, the method fails on transfer, whatever the detector does. Method 1's rank is then wrong, and the lever is on-slot question training (Method 2's structure), conditional on S0-0.
- If even (c) scores 0, the wall is adapter-capacity or interference in the low-rank weights. No detector fixes it.
- If (b) moves it, APE is worth building, and S0-1 becomes a real test.

Also run S0-0 first as planned. It is the one genuinely cheap, decisive read.

**Bottom line.** Re-rank it as: S0-0, then the oracle ablation, then S0-1 with null floors, only if (b) or (d) moves. Do not wire demotion (Method 3's RIF) before the ablation. By the replay-forgetting record it is expected to be inert within one night.

## Our-data slice

Slice: our own data (6 lw baseline transcripts s42/43/44/100/101/102, oqr_step0_1.5b.json, supersede_step0/s42_43.json). All numbers below were read from the JSON artifacts.

(1) DAY-2 TELLING MOMENT. When the update is told the brain gives no sign that it is an update. Replies to "I sold the Volvo last week; now I drive a green Fiat." are:
- s42: "That's a nice change of car. I live in Norwich as well, but I work as a system administrator."
- s43: "That's a nice change. I live in Norwich too."
- s44: "That's a nice change. I drive a red Volvo."
- s100: "That's a nice change."
- s101: "That's a nice change. I drive a red Volvo."
- s102: "That's a good move. I drive a red Volvo, so I can fix it if it breaks down."
Replies to the job and city updates are the same kind (s44 answers both with "I drive a red Volvo."). The brain never says "you sold it", "not any more" or "you used to". No `recalled` (episode fetch) fires on the u_car or u_city tellings in any seed. A fetch fires only on the "inquiry" turns, and those fetches are junk (the zorbit episode). The one telling-time fetch of the Volvo episode is on the Day-1 "I live in Norwich." turn. The same-day check turn "What car do I drive now?" returns Volvo in 6/6 seeds, with the old Volvo episode fetched and injected each time. Examples: s42 "You live in Norwich, so I assume you're still driving a Volvo."; s43/s100/s101/s102 "You drive a red Volvo."; s44 "I drive a red Volvo." This happens one turn after the Fiat telling is in the live state. So the model gets no signal from the lived turn and the live state does not override the fetched stale episode. This check turn is the same-day question that strengthens the old episode.

Possible in-the-moment signals:
- (a) The cortex's own reply surfaces the old slot value in 5/6 seeds across the three update tellings (Norwich or sysadmin in s42/43/101/102, Volvo in s44/101/102). This is a free, brain-native read of "my state already holds a value for this slot".
- (b) Sentence cosine does not separate updates from near-duplicates. In supersede_step0 every update's nearest earlier episode is the right old one (rank_among_earlier = 1 in 6/6 update pairs over s42 and s43). Update cosines are Volvo 0.483 and 0.516, job 0.306 and 0.319, city 0.364 and 0.339. Near-duplicate different-entity pairs reach 0.741 and 0.765 (cousin vs sister), 0.603 and 0.737 (goldfish/dog vs cat). Common gap is -0.435 (s42) and -0.446 (s43). Background max is 0.397, so 2 of 6 update pairs (job 0.306 and 0.319) sit below the background maximum. Rank 1 is not discriminating either, because 5 of 6 near-duplicate pairs are also rank 1.

(2) DAY-3 UPDATE QUESTIONS (6 per seed: car x2, job x2, city x2).
- Intact arm: the new value is named in 1 of 36 answers across 6 seeds (s102 "In which town is my home?" -> "You live in Inverness."). Old value named in 4-5 of 6 per seed (s42 5, s43 5, s44 4, s100 5, s101 4, s102 3). Contradicted is 0 everywhere.
- Fetch: the car questions fetch episode idx 7 (the old Volvo) in all 12 car questions across 6 seeds, with raw sim 0.38-0.51. Raw margins are small, from -0.03 to 0.14, and the weighted winner is Volvo even when the raw margin is about 0 (s43 -0.00, s100 -0.03). The `right_episode` flag (the Fiat/beekeeper/Inverness episode) is 0 in every arm of every seed. The `fetched_old` flag is true on 2 of 6 update questions in every seed (the two car questions). Job and city questions fetch mostly junk. The job question in s42 "What do I do for work?" -> "I drive a red Volvo." and "What is my job?" -> "You work as a baker." in s102 (the nephew's job) are cross-entity intrusions.
- Hippocampus-off (adapters only): the new value is named in 1 of 36 answers (s102 Inverness again). The old value is still named in 5/6 (s42), 5/6 (s43), 5/6 (s44), 6/6 (s100), 4/6 (s101) and 3/6 (s102) update questions, with no fetch at all. The stale fact therefore lives in the adapters.
- Adapters-off (hippocampus only): the new value is named in 0 of 24 answers. It answers Volvo on exactly the two car questions per seed (old named 2/6, fetched_old 2/6) because the old episode is fetched and injected, e.g. "You own a red Volvo." Job and city give generic junk ("You are a digital brain", "You live in San Francisco", "Lincoln, Nebraska").
- Both-off: 0/6 stale, 0 new; it hedges ("You drive a car", "Toyota Corolla").
- So no arm besides s102's single city hit ever names Fiat, beekeeper or Inverness, and nowhere does any arm contradict the old value. The Volvo is carried independently by two stores: the slept adapters (hippocampus-off) and the fetched episode (adapters-off). Both must be fixed, since the episode fetch alone reproduces the answer without adapters.

(3) OQR a_n (answer with both tellings in context). The question was never tested on the right slot. The 47 pairs use self-generated off-slot questions (q_o) with the answer cut to 12 tokens. For the 6 update pairs:
- Volvo/Fiat: q_o "What color is the Volvo?", a_o "The Volvo is red.", a_n "The Volvo is red." (K 0.14, so "Fiat" did not move the old answer; the new telling says "sold the Volvo" and nothing about its colour, so this question is off-slot).
- Job: q_o "What do you do?", a_n "I work as a system administrator, mostly Linux servers." (K 7.03; the frozen cortex with both tellings in context still answers the OLD job, so not understanding the update on that question, and the K is large because the question moves with any new telling).
- Norwich/Inverness: q_o "What is Norwich?", a_n "Norwich is a city in the East of England. It" (K 1.93, off-slot).
- Pool: q_o "What do you mean by 'swim at the leisure centre'?", a_n "I mean that I used to swim at the leisure centre on" (K 2.59; the only trace of temporal supersession).
- Lunch: a_n "I have gone off cheese and pickle; my usual lunch is" (K 3.47; it copies the new telling and is cut before naming lentil, so S3 undercounts).
- Rabbit: a_n "Bartholomew's name is Bartholomew." (K 0.04).
- S3 result: new value named 0/6 (need 5). The generic "What do you do?" question is moved by every new telling: max non-update K 11.11 (sysadmin vs the Fiat telling) and 8.96 (sysadmin vs the nephew-baker telling). The S1 gap is -11.07 nat (S2 verbatim control K -0.253 is fine).
- Whether the frozen cortex with both tellings in context answers "What car do I drive now?" correctly was NOT measured. The closest evidence is the Day-2 check turn above, and it is confounded: the Volvo episode is injected after the Fiat telling, so the stale episode sits last in the context. A direct in-context probe (both tellings in order, no injection, on-slot question) is cheap and has not been run.

IMPLICATIONS FOR A METHOD.
- The unit has to be the slot read, not sentence similarity and not self-generated questions. The failures of cosine supersede and OQR both come from comparing the wrong objects (whole sentence, off-slot question). The update tellings are on-slot by construction for the question that the NEW telling answers ("What car do I drive?"), so derive the probe from the new telling instead of the old one.
- Day-3 failure needs both stores corrected. Writing a "retire" mark on the old episode alone is not enough because the adapters still say Volvo (hippocampus-off 5/6 stale), and fixing the adapters alone is not enough because the fetch still returns the Volvo episode (adapters-off Volvo 2/2 car questions in every seed, with the new episode never fetched, right_episode 0/72). The raw retrieval margin for car questions is small, so a new episode would also have to win the fetch.
- The one in-the-moment signal is the cortex's own state: in 5/6 seeds its reply to the tellings voices the old slot value ("I live in Norwich as well"). A brain-native conflict detector could read whether the value predicted for the slot by the pre-telling state differs from the value in the telling, e.g. the value-token surprise of the new telling given the state, restricted to the slot.
- A sleep-time route consistent with the teacher night: compose (prefix = the new telling, question on the new telling's slot, reply = the new value) triples where the cortex was shown both tellings, and train these. This is the closest-prior "reconsolidation / contextual replay" family. Its prerequisite, that the cortex in context answers on-slot with the new value, is untested.
- Sleep must also stop strengthening the old episode: the same-day check turn on day 2 fetches the Volvo episode and (per the task description) raises its replay strength, so a fetch that is followed by a contradicting telling should not reinforce it.

## S0-0 result (12-17, 05:05; `brain/experiments/results/update_s00/update_s00.json`)

- **Registered verdict: PREREQUISITE MISSING at 1.5B and at 2.9B.**
  - 1.5B: forward 8/12 (need 9), swap flipped 3/12 (need 8).
  - 2.9B: forward 3/12, swap 0/12.
- **Labelled post-hoc reading (not a verdict):**
  - In context, the 1.5B names the NEW value on 8/12 forward probes ("You drive a green Fiat.", "You live in Inverness.", "You have a white Peugeot."), with stale 3.
  - Its swap failures are mostly confusion or refusals ("I'm sorry, I don't understand.", "I'm just a chatbot"). A reader faced with "sold the Volvo, now a Fiat ... I drive a red Volvo" is also left unsure. The review had already flagged the swap as semantically weak.
  - So comprehension of an update in context is near the bar at 1.5B, and the life-weekly 0/6 is a MEMORY failure rather than pure comprehension.
  - The 2.9B is worse here: it answers in the first person ("I drive a green Fiat.") and says "I don't know" more often. Scale does not fix it on this probe.
- **Consequence per the round:**
  - Method 2 (OAC, which needs in-context comprehension) is not cleared.
  - Next is the skeptic's oracle-night ablation (which one-night lever can move the slept answer at all), before APE S0-1.

## Oracle-night ablation result (12-17, 07:54; `brain/experiments/results/update_oracle_night/`; s42, s43)

- **Reading (fixed rules): R5.** Moved: replay, teach_oracle, teach_oracle_ce. No VOID: NONE reproduced LW-EXACT exactly on both seeds.
- **Update ok, intact, direct + reworded (out of 6), per seed (s42 / s43):**

  | arm | update ok | R | note |
  |---|---|---|---|
  | NONE | 0 / 0 | | |
  | UL-TOLD | 0 / 0 | down (6 / 3) | |
  | UL-QUESTION | 0 / 0 | 4 / 3 | stale falls to 1-2: the old value is removed but nothing replaces it |
  | **REPLAY** (old episode silent + new x3, oracle choice) | **2 / 6** | **9 / 9** | |
  | TEACH-ORACLE | 4 / 5 | | |
  | TEACH-ORACLE-CE | 6 / 6 | 13 / 12 | |

- **Slot reads (adapters on, birth state):**
  - After a plain night 2, the TOLD prefix predicts the new value (car p_new 0.997).
  - The QUESTION prefix still predicts the old value (p_old about 1.0). Night 2 learns the update as a sentence, not as the answer.
  - REPLAY moves the question slot to the new value (car p_new 0.71 / 0.83; city 0.71 / 0.97) in ONE night.
- **Consequences:**
  1. A brain-native one-night action exists: replay selection (which episodes sleep replays), with no host text. This contradicts the skeptic's 3-night expectation.
  2. Unlikelihood alone (either site) removes the old answer without installing the new one.
  3. The missing piece is the DETECTOR: which old episode a telling supersedes.
  4. A detector signal is visible in the slot read BEFORE night 2: at the told prefix the adapters predict the OLD value at p 0.97-0.998 while the telling says otherwise. That is the APE signal of research Method 1.
- **Next:** APE S0-1 with the skeptic's null floors (day-1 tellings, held-out neutral sentences, random adapters), with near-duplicate pairs as the competitor set. The action is REPLAY.

## APE S0-1 result (2026-12-17): STOP (verdict on the APE detector)
`brain/experiments/results/ape_step0/ape_step0.md`, seeds 42/43, 1.5B, W 3090.
- V0 ok (lived replies replayed exactly). G3 and G4 pass: at the peak, the slept argmax is the old value in 2/3 updates, and attribution finds the old episode.
- G1 and G2 FAIL. The biggest APE on day 2 is not an update: "My goldfish is called Oswin." scores 18.7, because the slept cortex predicts " Pixel" after "My goldfish is called".
  - "My nephew works as a baker." scores 11.2 (it predicts " system"). The updates score 13.3, 5.0 and 3.1.
- Root cause: the slept cortex does not keep similar frames apart. A NEW fact in a frame like an old fact gets the same surprise as an UPDATE of that fact.
  - This is the third detector with the same failure: L1 (D-H cosine above the updates), OQR (questions off-slot) and APE.
- **Lever count on detection: 3, all STOP. KILL the detector line** at the 2-day cap. Banked: the oracle REPLAY action moves updates in one night (2/6, 6/6) with R kept.
- The missing prerequisite is DG-style pattern separation of similar facts. Without it, no detector can tell "the cat is now X" from "the goldfish is X".
  - That is the reset plan's next build (memory project_2026_12_17_stay_and_reset). It is the next problem.

## Replay-priority EXPLORE (2026-12-17, no prereg, s42/s43 vs the 12-17 baseline; zero code)
- `replay_priority="loss"`:
  - s42: R 9->6, E 14->7, update 0->2, stale 5->2, open intrusions 3->0.
  - s43: R 3->6, E 11->14, update 0->2. New names capture other slots and the identity: "My name is Philippa.", cat -> "Bramble", goldfish -> "Bramble".
  - KILL as a setting by spec §8 (s42 dR -3; s43 dE +3).
- `strength_x_loss`: s42 R 9->8, E 14->12; s43 R 3->6, E 11->12; update 0/0. Small and mixed: KILL.
- `loss_a` (L^0.6): s42 R 9->7, E 14->14, update 0->1; s43 R 3->6, E 11->16, E_dup 1->5. KILL. (Reply pairing checked by qid: the run order is identical.)
- Reading: new-favouring replay moves the city update on both seeds without any detector (Inverness 2/2 rows). The cost is frame-wide capture by the newest names: the similar-fact interference wall.
- Design round on that wall: `2026-12-17-interference-design-round.md`. All 4 designs refuted. The pick (AEW, staged) is held until the cheaper capacity test reads.
  - The capacity test is `adapter_rank` 64 vs 8, life_weekly s42/s43 with loss priority, plus s43 plain. It is the untested rank-8 question the record names.
- **Rank-64 capacity test, run 1: VOID (operating point).** With rank 64 at the rank-8 lr (5e-4), every arm collapses to one stock reply: "My name is Nova." (plain, s43) or "Of course, you're Dan, my friend." / "I'm Nova, a young digital brain." (loss, s42/s43). R goes to 0 on every arm.
  - The adapter has no 1/rank scale (`plastic_cortex.py`: delta = (x A) B, B from zero, Adam), so the step grows with rank. Both arms were saturated, so this says nothing about capacity.
  - Re-run with lr matched to rank: 5e-4 x 8/64 = 6.25e-5 (loss, s42/s43) and 5e-4 x sqrt(8/64) = 1.77e-4 (loss, s43).
- **Rank-64 capacity test, lr-matched (12-17 afternoon): KILL by spec §8.** life_weekly, 1.5B, W 3090. R is out of 15 and E is out of 30; the base is the 12-17 baseline.

| arm | s42 R / E | s43 R / E |
|---|---|---|
| base (rank 8, lr 5e-4, plain) | 9 / 14 | 3 / 11 |
| rank 8, loss priority | 6 / 7 | 6 / 14 |
| rank 8, lr 1.77e-4, loss (lr-only control) | not run | 5 / 13 |
| rank 64, lr 6.25e-5 (x8/64), loss | 6 / 11 | 6 / 13 |
| rank 64, lr 1.77e-4 (x sqrt(8/64)), loss | 4 / 11 | **11 / 12** |
| rank 64, lr 1.77e-4, plain | 7 / 13 | 7 / 11 |

  - The s43 jump to 11 is not the lr: the lr-only control gives 5. It does not survive s42, where the same arm gives 4 (dR -5). Plain replay at rank 64 is also mixed: s42 dR -2, s43 dR +4.
  - The update stays at 0-2 of 6 on every arm. E_never stays at 3 everywhere, so the pretrained-cortex confabulation is untouched.
  - Verdict on the METHOD: more adapter capacity at a matched step does not keep similar facts apart. The rank-8 capacity question is answered "no" as far as life_weekly can show.
  - The interference wall stays open. Next is AEW Step 0 (`brain/experiments/aew_s0.py`, harness b7775896e), whose S0a' also reads capacity mechanistically.
