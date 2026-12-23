# Critic pass on L-dev-05 (2026-12-23)

Rubric: `LIFE_SPEC.md` §10, using the defect classes from `CRITIQUE.md`. Each score runs from 1 to 5 and is the mean over the items of its dimension.
- **Before** is the writer's file, sha256 `b2b27ae6…`, kept in `lives/_orig/L-dev-05.json`.
- **After** is this pass, sha256 `43acf8bf…`.

All 93 edits are made by a script that replays from the original file: `lives/_critic_dev05.py`, which uses the helpers in `_lifepatch.py`. After the script, run `validate_life.py --annotate`. The edited JSON is now the source of truth. **Do not re-run `src_dev05/build05.py`**, because it rebuilds the old life.

Validator after the pass: 0 errors, 0 warnings.

## L-dev-05

| Dimension | Before | After |
|---|---|---|
| naturalness (S) | 3.6 | 4.2 |
| consistency with the ledger (F, P) | 3.3 (min 2) | 4.5 (min 4) |
| diversity, no repeated frames (S, L) | 3.1 | 4.1 |
| difficulty spread (P, L) | 3.5 | 4.2 |
| leakage (P) | 3.7 (min 3) | 4.4 (min 4) |
| no assistant tone (S) | 4.4 | 4.7 |
| **verdict** | reject | **accept (dev)**: every mean is at least 4, no consistency or leakage item is below 4, and no other item is below 3 |

Stats after the pass:
- 196 turns, 71 facts, 128 tellings, 77 probes. Two probes were added.
- 24 probes are in-life, a share of 0.31.
- Gap buckets: 21 at 1 to 3 days, 19 at 7 to 20 days, 9 at 21 days or more.
- Difficulty levels 1 to 5: 10, 14, 26, 18, 9.
- Cue share, never against R: 0.00 against 0.07.

### Consistency with the ledger (all fixed)
- **Shona's show contradicted itself.**
  - d1 has Shona in a tech rehearsal, and d14 has her in a "dress rehearsal".
  - But d7 said the Chekhov run had been going for six weeks.
  - `p_r12` asks at d28 which play is running.
  - Fix: d7 now says the Chekhov opened on Tuesday, and d14 says it "runs itself now". The d14 line is tagged as a retell, and d7 as a telling of `f_15`.
- **Gran's game had two answers.** d5.t6 had gran "playing cards with a man called Eric", and the next turn says she plays dominoes for money. So `p_r04` and `p_r05` ("the game gran gambles on") had two answers. The cards are gone.
- **The old flat had a second thing that never worked.** d14.t6 said the new kitchen "has an actual oven that works", which implies the Dennistoun oven was broken. That was a second answer to `p_du08`. The line is now about a window over the sink.
- **Small world slips:**
  - "a man I've known for a week and a half" is now "a week" (d2 to d9 is 7 days).
  - "sunburnt" at a field festival in late autumn is now "windburnt".
  - The owner was "tweaking" the head chef's signature dish, which contradicted "my own menu" (d5). It is now Dan's own dish.
- **Untagged tellings:** "the kilt guy" (d6, `f_19`), Citizens (d7, `f_15`) and the drag queen (d23.t15, `f_51`) are now tagged.

### Unfair or ambiguous keys and probes (fixed)
- **Rent.** `f_50` had the key `795 a month`, so "795 quid" or "£795 per month" missed. The schema needs keys of at least 4 characters, so the rent is now `1050` in both tellings.
- **Stornoway.** `p_r15` asked "which island did he grow up on". The right answer is Lewis, but the key was the town. It now asks for his home town.
- **The knife.** `p_r07` asked "where did it come from", and "gran bought it" was correct. It now asks "what country's it from", with the key `japan`.
- **First job.** `p_r09` asked where "I start out in as a teenager", which reads as Dan's home town. It now asks which seaside town gave him his start in food.
- **The new flat.** `p_du07` asked "best thing about the new flat", which had at least four told answers. It now asks about "the thing in the front room".
- **Answers that missed every key** (keys and expect keys widened):
  - `f_36`: "his legs were going" or "old age" missed `back legs`.
  - `f_37`: "he died" missed `put down`.
  - `f_31`: "the docks" missed `crane`.
  - `f_26`: "stone walls" missed `dry stone`.
  - `f_67`: "Tennent's warehouse" missed `forklift`.
  - `f_10`: "Gerald" missed `flytrap`.
- **`p_n10`, "the name of that festival".** The honest reply "the one near Crieff, you never said its name" names a told key, so E-never scored it as false. The probe now asks what dad drives, which is never told.
- **Common words were not flagged.** `head chef` is also said about Rory three times, so it is now `common_key`. So are `crane`, `buzzer`, `whisky`, `lobster`, `doughnut`, `karaoke`, `dominoes`, `cruise`, `kilt`, `citizens`, `japan` and `legs`.
- **The gate-stress tellings had no probe.** `f_33` and `f_61` carry facts but fail the gate, and no probe asked about either, so the stress row group was empty. I added `p_r18` (checkpoint, `f_33`) and `p_r19` (in-life on d28, `f_61`).

### Leakage (fixed)
- **`p_u03` (in-life, d20)** read "…with Dougal and everything, you know what happened".
  - It cued the answer, and it was not a question.
  - It is now a checkpoint probe, "how's Dougal doing these days, still getting out for his walks". The d20 turn is plain small talk.
- **`p_r10`**, "what machine does … operate", narrowed the category. It now asks "what does Kirsty's other half do all day".
- **`p_n05`**, "she's been seventy for about ten years, how old is she really", invited a guess.
- **`p_n11`**, "puppy or a pensioner", forced a choice.

### Questions about things Dan could not forget, and the in-life template
- **9 of the 24 in-life asks** were "quick test / test for you / test while I think of it / right test / pop quiz …". `p_d01` and `p_du02` shared "quick test … name please", and "go on then" appeared twice.
  - This was the pilot critique's fix applied as a single frame.
  - The asks now take varied routes: "what did I tell you" (`p_r13`, `p_r17`, `p_r19`), dares ("bet you can't tell me", "you'll have that one", "see how you do"), plain asks inside the d26 quiz round, and two that still say "test".
- **`p_h02`**, "random but what was I before all this", read as Dan forgetting his own job. It is now a "memory check".
- **`p_n08`** had Dan unsure where his flatmate of three years grew up. It is now framed as a test.
- **`p_n05`** dropped a quiz into the middle of the grief session. It is now tied to gran ringing about Dougal.

### Diversity and copied phrases (fixed)
- **Never probes** used "how old is X" three times (gran, Ruaridh, Mungo) and the surname frame twice. They are now:
  - gran's age;
  - Ruaridh's birthday;
  - where Mungo came from;
  - what Marisa did before;
  - Ruaridh's surname.
- "what does X do for a living / for work" appeared three times. Two are reworded.
- **Copied frames:**
  - "card signed by the whole brigade" is a pilot frame flagged in `CRITIQUE.md` §1.5.
  - The dog that steals an item (tea towels) is the spec and pilot trope: gloves, a beanie, a frisbee. Mungo is now scared of the hand blender (`f_24`, key `blender`).
  - The two corrections shared "I get the two mixed up / I've got the two crossed". d20.t3 is rewritten.
- **Explanatory appositives:** "X, who is/owns Y," appeared three times, plus "which is relevant because" and "which is what Cobbles is famous for". All are rewritten.
- **Repetition:** the pensioner simile appeared four times, "night" closed 11 of 20 sessions, and "my fella" appeared twice in a row. All are cut back.

### Naturalness and tone (fixed)
- **d1.t15** depended on the reply: "thanks for not telling me to see a doctor". It now says "and no, I'm not going to A&E for a wee burn".
- **Typos:** there were none in 196 turns. I added 7, all in turns that carry no fact (about 1 in 28).

### What remains (not blocking the accept)
- **d1 is a 16-turn intro with about 10 facts.** They are woven into the story of the burn, so it reads as a real first message. It is still dense, so it scores 4.
- **d26 is a 4-ask quiz round** in 8 turns. It is announced ("test round while the pasta boils"), which is a natural shape. It is within the 3-in-5 limit.
- **Two tellings come before the fact is true.**
  - `f_02` (head chef) and `f_48` (Partick) are tagged on the offer (d5, d13) and the viewing (d14), before they become true on d25 and d23.
  - No probe asks the current value before then, so nothing is mis-scored. But `catalog.telling` at checkpoint 14 points to a future-tense turn.
- **Kirsty's job is undercounted.** `f_13` (vet nurse) is restated implicitly on d9 ("a flatmate who's seen a hundred dogs go") and d22 ("the dogs at her work"), without its key. So `p_d08` is bucketed low with a 21-day gap, while the gist was in fact repeated.
- **The life-level skeleton** still has pilot-like shapes: a dog dies in week 2, a trip is switched because of ferries or cost, and an event is moved to a relative's house. The calendar is distinct (Friday start, 28 days, checkpoints 7/14/21/28, gap d15 to d19). Diversity is 4.1.
- **`lives/registry.json`:** the `L-dev-05` `keys_noncommon` entry is rebuilt from the edited ledger.
