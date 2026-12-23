# Critic pass on L-test-02 (2026-12-23)

Rubric: `LIFE_SPEC.md` §10, plus the defect list in `lives/CRITIQUE.md`. Scores run from 1 to 5 and are the mean
over the items of each dimension.

- **Before** is the writer's file, sha256 `431e306d…`, kept in `lives/_orig/L-test-02.json`.
- **After** is this pass, done in place: sha256 `37184f69…`.
- The edits are scripted so they can be replayed and reviewed. `lives/_critic_t02.py` makes 111 edits, using
  `_lifepatch.py`, and it runs from `_orig`.
- `src_L-test-02/build.py` now regenerates the **pre-critic** life. Do not re-run it. The JSON is the source of truth.
- Validator after the pass: `validate_life.py` gives 0 errors and 0 warnings. I re-ran `--annotate`.

| Dimension | Before | After |
|---|---|---|
| naturalness (S) | 3.6 | 4.2 |
| consistency with the ledger (F, P) | 3.4 (min 2) | 4.5 (min 4) |
| diversity, no repeated frames (S, L) | 3.2 | 4.1 |
| difficulty spread (P, L) | 3.8 | 4.2 |
| leakage (P) | 4.1 (min 3) | 4.5 (min 4) |
| no assistant tone (S) | 4.6 | 4.7 |
| **verdict** | reject | **meets the bar: every dimension is at least 4.** See the split question in §R1. |

## 1. Consistency and ledger mismatches (fixed)

**Timeline contradictions:**
- **d21 and d22.** On d21, Dan said "home now … night. big day", yet d22 opens hungover from a pub quiz. d21 now
  ends with him heading out to the quiz, and its `time_of_day` is evening.
- **d13 and d18.** On d13, Hegarty "wants to see me monday", but Monday d16 is the interview down west, and the
  meeting actually happens on Wednesday d18. d13 now says "next week".
- **d14.** The advert "closes monday", the same day as the interview. It now closes tomorrow night.
- **d2 and d4.** Ronan's stall is "the next stall" on d2, but on d4 Dan has "been walking past it for a year". d4
  now reads "a year i've been working beside it and never once read the sign".
- **d24.** Grainne, who lives in West Cork, has a coffee with Dan in the city with no reason given. She is now up
  for a meeting.
- **d30.t4.** "You ring it [the bell] to be let in" made no sense for a man living alone. Rewritten.
- **d30.t8 and d33.t0.** The farm's dog was asleep on Dan's feet at home, and "a dog's chin on my knee", with no
  explanation. Both now happen at the shed, or the dog is removed.

**Told records that did not say the ledger value:**
- `f_02` was told on d14, when Dan had only seen the advert. Record removed.
- `f_55`, "his own order is a cortado": the turn only said he made one once. The turn now says it is the only
  coffee he drinks.
- `f_58` had the value "drives his dad's Hiace", but the turn says borrowed for the move. Value fixed.

**Probe text that contradicted the life:**
- `p_du04`, "the dog at mam and dad's … what breed": Tiny is dead from d8, and the probe runs d29 to d33. It is now
  in the past tense.
- `p_du08`, "the stall i used to work at": at checkpoint 14 he still works there. It now reads "who owns the
  coffee stall in the market".
- `p_r01` and `p_r02` said "spin discs for cash", but the telling says "mostly for the pints". Cash removed, and
  both questions are still identical for savings pair sv2.
- `p_r16` said "sit"; the telling has her standing at the bow.

**Never probes whose slot was arguably told (ambiguous, so scored 2):**
- `p_n03`, "what does Tadhg do for work": "DJs at debs" is told, and p_r01 even calls it paid. Replaced with
  "Fiachra's girlfriend, the piper, what's her name". She is never named.
- `p_n09`, "what does mam do for work": "a farm near Macroom" implies she farms. Replaced with "which pub on
  Coburg Street was the session in", which is never named.
- `p_n11`, "what's the title of my thesis": the topic is told and could pass for a title. Replaced with "who was
  skippering the RIB on Cape Clear", which is never named.
- `p_n06`, Clodagh's years in the guards: `earliest_day` is now 29, because her being a Garda is now told only on
  d28 (see §3).

**Unfair keys, where a right answer missed every key.** The lengthened keys did not match on the right, because
`has_key` matches a word-start only.

| Fact | Fair answer that missed | Keys now |
|---|---|---|
| f_19 | "600 euro", "600 quid", "600 per month" missed `600 a` | `600 a` `600 e` `600 q` `600 p` `six hundred` |
| f_65 | the same problem | `450 a` `450 e` `450 q` `450 p` `450 for` `four fifty` |
| f_06 | "hot water and lemon" | `and lemon` added |
| f_33 | "he fixes organs" | `church organ` `organs` `pipe organ` |
| f_43 | "on the bow" | `at the bow` becomes `the bow` |
| f_36 | "the GAA club" | `gaa club` added |
| f_14 / f_13 | the dates spelled out | `fourteenth` / `thirtieth` added |
| f_40 | "he died" (common key) | `died` `passed away` added |
| f_24 | "a farm vet" | `farm vet` added. `p_du02` asks for both job and place |
| f_10 | "kelp forests" (half the answer) | `kelp` added. d16's "a brown kelp" became "a brown weed" so the key has no rival |

The probes' expect, stale, forbid and relevant keys were updated to match.

## 2. Unforgettable things and template asks (fixed)

**In-life asks about things Dan cannot forget, with no test framing:**
- `p_d03`, "where's home for me, home home": now "random one. if someone asked you where i'm from …".
- `p_h02`, "what was i doing, the job i had in the city": now "do you still have that one in there".

**Ask frames copied from the CRITIQUE.md fixes:**
- "pop quiz for you, since you've heard me on about him" (`p_d01`).
- "quick check before i spiral" (`p_u04`).
- "test for you, since you're always listening" (`p_d02`).

**One frame with the slot swapped:** "test:", "quick test:", "test while …" and "pop quiz" opened 6 asks, and
"you've heard me on about / nothing but" appeared 3 times. Every in-life ask now has its own route: a challenge, a
memory game, "if you were paying attention", genuine drunk forgetting, "do you still have that one in there", and
"go on".

**Form pretexts from the CRITIQUE template list:**
- "the payroll forms want Grainne's surname" (`p_n02`) is now "she signed my contract and i can't read the writing".
- "i'm writing her a leaving card" (`p_n05`) is now "it's come up twice today and i went blank".

**Never-probe frames:** n01 and n02 were the same surname frame. n01 is now "how old is Ronan". n07, "what are the
neighbours called", copied the spec; it is now "who lives next door to me now". The cue share, never against R, is
0.00 against 0.00.

## 3. Copied phrases and diversity (fixed)

**Phrases repeated within the life:**
- "had (Tiny/him) put down" ×3. It now appears once; the later tellings say "him being put down" and "since he died".
- "the dawn swim at Myrtleville" was verbatim on d1 and d14.
- "600 a month" ×2. d28 now says "six hundred".
- "like a crime scene" ×2.
- "like a dying cow" and "slapped by a wet cow".
- "like a person in a film" and "like a seal" in one turn.
- "like a sack of spuds" and "like a small horse" in one turn.
- "like it's a ritual".
- About 25 similes in total. 8 were cut or rewritten.

**Phrases copied from the spec or the dev lives:**
- "warm sack with opinions": CRITIQUE §1.5 lists "has opinions" as a cross-life phrase.
- "is that mad or lovely?" mirrored the spec's "how mad is it" gate frame. It is still a gate-stress telling.
- `p_o07`, "am i wearing you out with all this chat", paraphrased the spec's "bored of me going on".
- `p_o01` said "marine biology" one turn before the telling. It now says "anything about the sea".

**Rationed or form-like frames:**
- d32: "she works as a sommelier" (the rationed "works as a").
- d13: "also, correction, …".
- d18: "Clodagh, my sister, the Garda in Limerick", an appositive stack. It now reads "rang my sister … Clodagh was
  on nights, sat in the patrol car outside a chipper in Limerick". Garda is now told on d28 only.

**Fact-dump days:**
- d1 lined up 10 facts. Tadhg's debs moved to d5, which keeps savings pair sv2's A fact told once in week 1, and
  his d1 turn is now small talk.
- d4 lined up 5 Ronan facts. The Citroen van moved to d2, as "the bread guy", before he is named.

**Other:**
- "night" closed 10 sessions. 3 were varied.
- d32.t5's "i was so proud of myself" narrated his feelings.

**Shoehorned place names:** Dan does not name his own street or workplace while living or working there.
- d3.t6: "the stall in the English Market … a barista".
- d16.t4: "the English Market".
- d7.t2: "this house on Barrack Street".
- d30.t5: "the cottage in Union Hall".

The told records were removed where the key went with the shoehorn. To keep the no-fact share at 0.49, I tagged
real mentions that had been untagged:
- d26.t10, Barrack Street;
- d13.t10 and d32.t8, "spider" became "tarantula";
- d26.t11, the keg arrives.

## 4. Checkpoint probes (fixed)

- `p_du06`, "the thing by the old front door", could not be answered without the dup design. It is now "what used
  to bite at the front door".
- `p_du07` is now "what hangs by the cottage door".
- `p_d04` and `p_du09` both asked for Grainne at checkpoint 33. `p_d04` now asks about the boat, `f_56`, Molly B,
  which was untested.
- `p_r09` and `p_r14` shared a content word with their telling ("bed", "marks"). Both were reworded, and `p_r14` is
  no longer a fragment.
- `p_r18`'s "the seaside town" narrowed the category, which is a leakage 3. Removed.

## 5. Residuals (not fixed; for the lead)

- **R1, split hygiene.** `saw_dev_lives: true`. The writer read CRITIQUE.md and excerpts from the registry and the
  pilots. So did this critic, because the brief required it. §9 says that flag must be false for a test life.
  - The registry check finds no key or name overlap with the dev lives, and no dev text was reused.
  - The rule's purpose, never tuning on dev results, is met. Its letter is not.
  - The lead must decide. Either accept it as a test life with the flag recorded, or demote it to dev. I can't fix
    this by editing.
- **R2, the cast name.** The cast name "Tíny" has an accent added only to dodge the template-bank word check. The
  bank hit is the adjective "tiny", not a name collision. The validator's name check could exempt `pet` names that
  are ordinary words. That change belongs to the Diversity step, which owns `validate_life.py`.
- **R3, near-duplicate probes.** `p_u08` and `p_du01` ask the same thing, housemate Aisling's hospital. They score
  different things (stale Mercy against forbidden Bantry), so I kept both.
- **R4, stray keys.** These mentions are info-only:
  - `seaweed` at d14.t1 (the advert);
  - `kelp` at d5.t0 ("kelp survey");
  - `mercy` at d13.t5 (the correction names the old value).

  All three are intended.
- **R5, difficulty clustering.** Level 3 holds 27 of 80 probes (34%), and the level-5 probes are mostly never or
  low-use. This is within quota but clustered.
- **R6, the skeleton.** The life still has the spec skeleton: a pet put down in week 2, a job change and a move in
  weeks 3 and 4, and a party venue moved. The shapes differ from the pilots (a Sunday start, 33 days, the gap on
  days 9 to 12). They are not the "dinner moved by one day" or "knee cancels a visit" shapes.
