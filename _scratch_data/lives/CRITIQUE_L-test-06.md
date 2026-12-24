# Critic pass on L-test-06 (2026-12-23)

Rubric: `LIFE_SPEC.md` §10. The checklist is the set of defect classes in `lives/CRITIQUE.md`. Scores run from 1 to 5 and are the mean over each dimension's items.
- **Before** is the writer's file, sha256 `3f972f86…`. It is kept in `lives/_orig/L-test-06.before_critic.json`, with the writer's builder sources in `lives/_orig/L-test-06_src/`.
- **After** is this pass, sha256 `7e9d5a50…`.

**How the edits were made.** They went into the builder sources (`lives/src/L-test-06/{sessions,probes,facts}.txt|py`, plus `COMMON` in `build.py`), and `build.py` then regenerated the JSON. It still checks that every telling matches the plan. The patch scripts are in `lives/_critic_t06/patch06{,b,c}.py`. Like the life, they are git-ignored.

**Validator** (`validate_life.py`, run read-only): 0 errors and 1 warning. The warning is the no-fact turn share, 0.53 against the 0.30 to 0.50 band (it was 0.56 before). Final counts:
- 231 turns; 132 tellings (86 passing, 30 story, 7 update, 4 retell, 4 relearn, 1 correction).
- 83 probes, 27 of them in-life (33%).
- R-probe gaps: 20 at 1 to 3 days, 24 at 7 to 20 days, 11 at 21 days or more (out of 59).
- Difficulty levels 1 to 5 hold 11, 18, 25, 19 and 10 probes.

**Extra checks** (not yet in the validator):
- an in-life expect key appearing anywhere earlier in the same session: 0 hits;
- a stale key inside its own update question: 0 hits.

| Dimension | before | after |
|---|---|---|
| naturalness (S) | 3.6 | 4.1 (min 3: d1) |
| consistency with the ledger (F, P) | 3.0 (min 2) | 4.5 (min 4) |
| diversity, no repeated frames (S, L) | 3.4 | 4.0 |
| difficulty spread (P, L) | 3.8 | 4.1 |
| leakage (P) | 3.4 (min 2) | 4.4 (min 4) |
| no assistant tone (S) | 4.2 | 4.6 |
| **verdict** | reject | **meets the accept bar**: every mean is at least 4, no consistency or leakage item is below 4, and no other item is below 3 |

## Defects found and fixed

**Consistency.** The validator saw none of these.
- **Lowen and the choir trip.** Lowen is a bass in the Fal Valley choir, and the whole choir goes to Brittany. Yet on d21 he only "waves me off", and on d26 Dan brings him a present and he rings "from the ferry terminal". d21 now says why he stays home: he won't leave Basil for four days.
- **Wendy and the date (d19).** Wendy "popped round earlier", before the evening date, but Dan "told her about the cliff theatre". He now tells her where he is being taken.
- **The season did not hold together.**
  - Kerensa was off to Peru "in the new year", but the life has sunburn, the Minack and an outdoor summer.
  - The sweet peas, and then dahlias, were for the Royal Cornwall Show, which is in June. On d33 "the show's in less than a month", but dahlias do not flower by June, and a 30-year flower seller would know that.
  - Now Kerensa goes at the end of the summer and the show is an August flower show. d13 and d33 are adjusted to match, and the F49 value is updated.
  - A daffodil customer became a carnation customer.
- **The day before the move (d33).** It ended "a big day of staking tomorrow", but d34 is move day. Now the van is booked for eight.
- **Move day (d34).** Lowen "popped by" with Basil, though he had helped with all nine trips. He now fetches Basil at teatime.
- **The park-and-ride lift.** It was "on Saturday", the morning Mango died. Now it is Tuesday.
- **Smaller fixes:**
  - "Jago singing to the car": Dan has a van.
  - "Rosie put an offer in": it is a rental, and the landlord pulls out. She now puts her name down.
  - Poppy, aged 3, getting "a new word, which is bin" was a baby milestone. It is replaced.
  - "calls everyone my lover, which I thought was only a Devon thing" makes no sense from a Cornishman. It is replaced.
  - "the church hall at Fal Valley": Fal Valley is the choir's name, not a place.
  - The overnight ferry against the 6am coach.
  - "since the divorce" was ambiguous: Dan's or Rosie's.
  - d30: the lifebuoy is for the new hall.
  - D07 said "the old cottage" at checkpoint 30, before the move.
  - DU03 said "is" for Mango at checkpoint 30, after his death. Its window is now 12-27.
- **The application tagged as the job.** d9 (an application) was tagged as a telling of the new job `f_02`, 7 days before he got it. The tag is removed, and the plan now starts F02 on d13.
- **Untagged restatements, now told records:** F25 on d8 ("the fudge bass … is called Lowen"), F45 on d18, F01 on d14, F34 on d27 and F15 on d30.

**Leakage and ambiguous never probes:**
- `p_n09` asked for "the French town the choir is twinned with". The natural answer is the told value Quimper, which would be scored never-false. It now asks the hotel's name, which is never told.
- `p_n04` "how old is Rosie" could be inferred (about 30, from "bought it when Rosie was no bigger than a loaf, nearly thirty years"). It now asks for Rosie's boss at the law firm.
- `p_n11` "how old is the glasshouse" came straight after the glasshouse story, and the answer "Victorian" was told. It now asks the name of the café from the coffee date, which is never told.
- `p_n03` "Poppy's dad's name" re-cued the sv3 A entity (Rosie's ex) before its relearn day. It now asks Rosie's middle name.
- Category hints:
  - `p_du10`: "the cheese woman" (expects Yarg).
  - `p_r19`: "up in the air" (gliders).
  - `p_r16`: "that fishy thing" (stargazy).
- Near-same-route rewordings:
  - `p_r15` "what did I live on", against the telling "We lived on galettes".
  - `p_r17` "out of the front windows", against "the view from the front windows".
- Never-question echoes of told keys: `p_n06` "Falmouth" and `p_n09` "Brittany" are removed.

**Ambiguous or unfair keys.** In each case a correct reply missed every key. Keys were added; F04 and F07 became `common_key`.
- "crab fisherman": `crabber` plus `crab fish`.
- "gliding": `glider` became `glid`.
- "a postie": added `postie`. `postman` is in the template banks, so it is not used, and "bit the postman" (d1) was reworded.
- "dried lavender": `lavender`.
- "cheese": `cheese`.
- "a bell": `bell`. "clear as a bell" (d34) was reworded.
- "Rumours": `rumours`.
- "pilchard pie": `pilchard`.
- "twenty seven": `twenty seven`.
- "a flat in Falmouth": `falmouth`. Jago's "off Falmouth way" became the Lizard.

**Probes rewritten because the answer was not unique:**
- `p_du09` asked where Basil perches. He also sits on Lowen's shoulder (d11) and on chair backs (d27). It now asks about the perch Lowen rigged up.
- `p_r18` "how do I get up to my new place" could also be answered "through the shop's back room". It now asks what is odd about the stairs.
- `p_h01` "before Falmouth": "the cottage" or "Truro" were both right. It now asks for the road.
- `p_h02` "what did I do for work" expected `lemon street`. It now asks which street.
- `p_r03` "the one word" Basil says, but Basil "talks back". It now asks what he squawked on moving day.
- `p_r01`/`p_r02` said "is famous for" about a bird that is dead by checkpoint 41. They now say "could do". The wording is still identical across the savings pair.

**Things Dan would never forget, and tone around the asks:**
- Two quiz asks were held at Mango's funeral tea (d29). They moved:
  - `p_r11` to d30, as "see if you kept this one";
  - `p_du04` to d40.
- "(test time!)" came right after "Rosie's gone … I'm in a state". It is softened to "talk to me about anything. go on, test you".
- "what does Morwenna sell", from his stall neighbour of years, is now an explicit test.
- The asks no longer share one frame. There had been five or more "quick test, X?" and "pop quiz" openers. They are varied, with genuine forgetting kept only for low-salience items: the pie's name, the French town, the boat he just muddled.

**Phrases copied from the spec and the critique:**
- The correction "I got X wrong … not what I said (I always muddle the two)" paraphrased the spec's slip frame. It is now "Jago's boat, by the way, I had it wrong on Tuesday. She's the Jenny Wren."
- "just checking you've kept up" echoed the critique's quoted "quick check you've kept up". It is replaced.
- "pop quiz" is removed.

**Diversity:**
- "retired crabber" appeared 3 times, and "hauled pots for forty years" twice. Each is now worded differently.
- "thirty years" fell from 5 uses to 4.
- "night night" fell from 8 session closers to 5.
- "the whole street/bus clapped" was used three times and is now once.
- "these days" fell from 6 probe questions to 1.

**Assistant tone:**
- d28 (Mango's death) was announcer-formal: "Good afternoon, Nova. I have some very sad news." and "I shall not be able to talk for long, I hope you understand." It is now short and broken.
- Feeling summaries were cut: "I can honestly say I have never been happier" and "feeling nothing but content".
- The meta line "brackets everywhere, sorry. I do that when I'm cosy" is gone.
- Seven filler pairs were merged into single messages. This took the turn count from 238 to 231 and the no-fact share from 0.56 to 0.53.

## Residual issues (not blocking)
- **d1 is still a self-introduction** with 8 facts in 13 turns: cottage, stall, Barry, family, Mango, age, van. It scores 3 on naturalness. It is plausible as a first chat with a new companion, but tidy.
- **The no-fact share is 0.53**, so the warning stays. Reaching 0.50 needs about 7 more merges or tellings, and that would flatten the chatty rhythm.
- **Story turns share a shape**: 3 to 5 tidy sentences with one fact inside. This is why diversity is 4.0 and not higher.
- **Difficulty level 3 holds 30% of probes.**
- **Never probes still name high-use people** ("Lowen's surname", "Jago's wife"), and those names are keys. This assumes the scorer ignores question echoes, which is not verified here.
- **`registry.json` is untouched**, as the writer also left it. The new keys (`crab fish`, `glid`, `postie`, `lavender`, `falmouth`, `rumours`, `pilchard`, `cheese`, `bell`) still need a registry pass before freezing.
