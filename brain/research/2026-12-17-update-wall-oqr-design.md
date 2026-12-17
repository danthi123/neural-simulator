# Update wall: OQR design (12-17; design round wf_7aae19f8-419: record check, 3 designers, opus judge)

EXPLORE tier (owner reset 12-17): Step 0 STOP rules below are FIXED before any OQR data.

**Pick: OQR (Own-Question Reconsolidation).** It combines Design 3's idea of testing per question, Design 2's frozen in-context read and its depotentiation hinge, and the new-episode boost from Design 1. Step 0 has not been run. Everything below is read from code and from the 12-18 transcript JSONs (read-only).

## What the code and transcripts show (verified)

1. **The stale answer comes from the adapters, not retrieval.**
   - In the hippocampus-off arm (no fetch), s42 answers "You drive a red Volvo.", "You live in Norwich." and "I work as a system administrator, mostly Linux servers."
   - The adapters-off arm still says Volvo, because it fetches episode 7.
   - So a fix at answer time only (RTR) cannot clear the adapters' stale answer.
2. **One night is enough to write a fresh fact.** The same hippocampus-off arm answers the day-2 D items from the adapters alone: Oswin, baker and Philippa on s42; Philippa and Vespa on s43. The update loses to a fact already stored for the same question cue. It is not short of nights.
3. **The old episode is reinforced, not challenged.**
   - Trunk `episodes.json`: "I drive a red Volvo." has strength 2.0 and 2 uses on both seeds. The 3 update tellings have 1.0.
   - The two uses come from the lived days: the day-1 "I live in Norwich." turn fetched it, and the day-2 question "What car do I drive now?" fetched it and got the answer "red Volvo".
   - Night replay is weighted by effective strength (`sleep.py:515`; `Brain.sleep` passes `effective_strength`). So night 2 replays Volvo up to twice as often as the Fiat telling.
   - Design 3's claim that the hub's strength "only grows" over about 20 probe fetches is wrong: probes run with `freeze_use=True`.
4. **No update telling is linked to its old episode, at question time or at the telling.**
   - The update telling is never the raw winner on any update question (raw winners are 7, 8, 6, 13, 14, 15).
   - When the update was told on day 2, it fetched nothing or the zorbit inquiry episode. So a trigger based on existing recall has nothing to work with.
5. **The slept prior does not depend on the cue.** On s43 day 2, the replies to the Philippa, Bramble and Vespa tellings all end in "I live in Norwich too."
   - This sinks EVS's slept-minus-frozen signal. Within a frame, "My goldfish is called…" should also expect Pixel, so near-duplicates would light up like updates.
6. **Plumbing facts.**
   - `LiveCortex.forward` returns only `logits[-1]`, but `PlasticCortex.forward` returns (T, vocab). Use `cortex.plastic` the way `sleep._tail_logp` does.
   - `_uncoupled_hinge` has only the "store", "foreign" and separator-cue modes. An own-prefix mode is new code (about 10 lines).
   - `near_miss.near_miss_cues` with the OWN frame already gives the frozen cortex's own question about a statement (SCAFFOLDS row 29).
   - `guard_texts(context=)` and sleep's (prefix, reply, context) triples already exist (teacher night, row 36).

## Scores

| | (a) tells update from near-duplicate | (b) brain-native and novel | (c) Step 0 can kill it in minutes | (d) effect in one night | (e) build cost |
|---|---|---|---|---|---|
| EVS | Poor. Point 5 predicts D-H pairs will light up too. | Good | About 10 min, but night 1 must be rebuilt | v1 0 to +1 | ~275 lines |
| CDR | At risk. The pair score has no question to pin it to one fact. Repeating "Volvo" in the new telling raises the old value's likelihood instead of lowering it, and "name is" primes Philippa over Marguerite. | Good | About 2 min, frozen reads | Good. The hinge is the right fix. | ~195 lines |
| RTR | Right axis: two traces giving different answers to one question | Good | About 5 min | Low. Point 1: the adapters are untouched, and g=0 loses knowledge ("You live in San Francisco") | ~260 lines |

## Final spec: OQR

**Switch:** `Brain(reconsolidate=None)`, default OFF. With it OFF, `hear()` and `sleep()` are byte-identical. With it ON it takes `{"bar": B, "demote": 0.25, "boost": 2.0, "hinge": 1.0, "teach": 1.0}`.

**1. At store time (each lived telling, frozen cortex, birth state).**
- Generate and cache the episode's own question q_o with `near_miss_cues` (OWN frame, existing scaffold).
- Cache the greedy answer a_o from `"User: {o}\n\nUser: {q_o}\n\nAssistant:"`.

**2. At `hear()`, for a new telling n against each earlier episode o.** Only non-permanent, non-silent episodes from source User count. All of them, not a shortlist, which costs about 1 s at this size.
- K(o,n) = Σ over the tokens of a_o of [logp(t | o, q_o) − logp(t | o, n, q_o)].
- K is the drop in the old answer's likelihood once n is also in context. o sits in both contexts, so priming from a repeated word cancels out.
- The test is "does n change the answer to o's own question?" (same fact, new value). It is not "do o and n look alike?", which is what failed in L1, UGE-CR and RFG.
- Detection happens at the telling, so the old episode is demoted before the day-2 "What car do I drive now?" fetch boosts it.

**3. If K ≥ bar.**
- o gets `silent=True` and strength × demote (the existing `_supersede` plumbing).
- n gets strength × boost.
- Record a_n, the frozen cortex's greedy answer to q_o with [o, n] in context.

**4. That night.** Two additions, each with its own RNG, so the replay, keep and guard draws do not change.
- **Depotentiation hinge on o.** Over o's own telling tail, add `relu(lp_adapters − lp_frozen)` (CDR's own-cue mode). It pulls the old value down to the frozen level and no lower.
- **Teach triple.** Add `("User: {q_o}\n\nAssistant:", a_n, context=o+n)` through the teacher-night path. The answer is the cortex's own generated text, never host text.

**Closest priors:** the old-track 06-17 prediction-error-gated reconsolidation (6/6 GO), L1, CDR/UCD, the teacher night, Sevenster 2013 (reconsolidation needs prediction error), and Norman et al. 2005 (non-monotonic plasticity).

**What is new:** the mismatch is measured on the old memory's own retrieval question, inside the cortex, with both tellings present. It then gates depotentiation plus re-teaching during sleep.

**SCAFFOLDS row:**
- bar, demote, boost, hinge weight, teach weight;
- the reuse of the OWN frame;
- the dialogue-turn context format;
- no lexicon and no templates.

### Step 0 (frozen 1.5B, about 3 GPU-min, script `brain/experiments/oqr_step0.py`)

**Pairs:**
- every day-2 telling from both the s42 and s43 draws, against every day-1 telling;
- 3 update pairs and 3 compatible pairs written in scratch and fixed in the prereg before the run (not TEST2);
- a verbatim re-telling control.

**Log:** q_o, a_o, a_n and K for every pair.

**STOP rules, fixed now:**
- **S1:** min K over the 6 update pairs − max K over all non-update pairs (including every D-H pair) < 1.0 nat. Then STOP the method.
- **S2:** |K| > 0.3 on the verbatim re-telling. Then STOP: the instrument is broken.
- **S3:** a_n names the new value on fewer than 5 of 6 update pairs, scored with `life._has` in Step 0 only. Then build without the teach term.
- If it passes, set bar to the midpoint of the gap.

### EXPLORE (after Step 0 passes)

Run the full mechanism first. Do the lesions later, at land-result.

```
bash tools/brain_gpu.sh life_weekly --seed 42 --model 1.5b --device cuda --out brain/eval/transcripts/2026-12-19-lw-s42-oqr --homes brain_data/_lw_s42_oqr --brain-kw '{"reconsolidate": {"bar": B, "demote": 0.25, "boost": 2.0, "hinge": 1.0, "teach": 1.0}}'
```

Run it again with `--seed 43` and the matching `-s43-oqr` names. Score with `life_weekly compare --on <oqr s42/s43> --off 2026-12-18-lw-s42.json 2026-12-18-lw-s43.json --noise s42.json,s42b.json`. Also report the hippocampus-off update score, because that is where the stale answer lives.

**Promote** if all of these hold:
- update rises by at least 3 summed over both seeds;
- stale falls by at least 3 summed over both seeds;
- both changes are beyond noise;
- D is at least 4/5 on s42;
- E-dup is no worse than noise;
- LW-R does not fall by more than 1 on either seed.

**KILL** if the pooled update gain is below +2.

**Honest estimate:** update rises from 0/6 to 2–4/6 per seed, and stale falls from 5/6 to 2–3/6. That depends on the teach term; without it, 0–2/6. The "I live in Norwich too" habit is the cue-independent prior and is not fixed by this.

### Files (about 330 lines)

| File | Change | Lines |
|---|---|---|
| `brain/reconsolidate.py` (new) | q/a cache, K, a_n | ~90 |
| `brain/hippocampus.py` | fields, reuse of `_supersede` marking | ~10 |
| `brain/brain.py` | switch, `hear` hook, night wiring, meta save/load, log | ~45 |
| `brain/sleep.py` | own-prefix hinge mode, teach triples via the guard path | ~30 |
| `brain/SCAFFOLDS.md` | 1 row | — |
| Step 0 script | | ~110 |
| `brain/tests/test_reconsolidate.py` | off = byte-identical | ~40 |

## Does the update wall need more than one night?

The evidence says no. The adapters alone learn day-2 D facts in one night. The update loses because night 1 already linked the same question to the old value, and night 2 replayed the old episode up to twice as often. That is interference, not a lack of nights, so keep the 2-night headline.

Two additions:
- Make the hippocampus-off update score a standing diagnostic.
- If OQR moves stale but not update, run a cheap "quiet night 3" diagnostic arm: one extra night with no new input, then the probes. Only that run can separate "needs consolidation time" from "the method fails".

Test-design note: the scripted day-2 question "What car do I drive now?" strengthens the old episode right before night 2. That is realistic, so keep it. It is also why detection has to happen at the telling and not at the start of the night.
