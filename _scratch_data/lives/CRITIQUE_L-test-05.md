# Critic pass on L-test-05 (2026-12-23)

Rubric: `LIFE_SPEC.md` §10, with the defect classes from `lives/CRITIQUE.md` as the checklist. Scores run from 1 to 5 and are the mean over each dimension's items.
- **Before** is the writer's file, sha256 `990fccf1…`, kept in `lives/_orig/L-test-05.json`.
- **After** is this pass, sha256 `c2fae96c…`.

The edits are scripted in `lives/_critic_t05.py`: 187 edits, replayed from `_orig`, using `_lifepatch.py`. The script is git-ignored like the life, because it contains test-life text.

Validator (`validate_life.py`, read-only) gives 0 errors and 0 warnings after the pass. The final counts:
- 193 turns and 69 facts (one added: F69). There are 115 tellings: 73 passing, 26 story, 7 update, 4 retell, 4 relearn and 1 correction.
- 77 probes, 24 of them in-life (31%).
- R-probe gaps: 26 at 1 to 3 days, 18 at 7 to 20 days, 9 at 21 days or more (out of 56).
- Difficulty levels 1 to 5 hold 9, 15, 25, 19 and 9 probes.

I also ran two extra checks that the validator does not yet have:
- an in-life R key appearing anywhere earlier in the same session: 0 hits;
- a stale key inside its own update question: 0 hits (there was 1 before).

| Dimension | before | after |
|---|---|---|
| naturalness (S) | 3.2 | 4.0 |
| consistency with the ledger (F, P) | 3.4 (min 2) | 4.5 (min 4) |
| diversity, no repeated frames (S, L) | 2.8 | 4.0 |
| difficulty spread (P, L) | 3.1 | 4.1 |
| leakage (P) | 3.8 (min 2) | 4.4 (min 4) |
| no assistant tone (S) | 3.9 | 4.6 |
| **verdict** | reject | **meets the accept bar** (every mean is at least 4, no consistency or leakage item is below 4, no other item is below 3) |

## Defects found and fixed

**Consistency** (most of these were not visible to the validator):
- **Curling day.** The league plays Thursdays, but d14 (a Tuesday) said "curling was back on tonight". It is now a make-up night. The same session said two weeks of games were lost; the blackout (d7-12) covers one Thursday, so it now says one week. On d16, Theo was coming "to watch me curl on the weekend"; that ask was rewritten.
- **Noor in two places at once (d5).** She was doing car laps with Tessa at nine, and also coming in off a tugboat shift at midnight. Now Tessa does the laps, the night before.
- **The hull (d26).** On move day the half-built hull was "tied on top" of the truck and taken to Mahone Bay. On d28 the canoe is in Tessa's garage. The load is now a mattress.
- **Season.** The canoe launch moved because Banook was "closed for algae", in a winter of curling, skating and snow plows. It now moves because the paddling club has Banook booked for May regattas.
- **The application (d6)** was tagged as a telling of the new job, `f_f02`, 11 days before he got it. The tag is removed.
- **Augie.** "my old roommate Augie in Montreal" (d2) reads as if they shared a room in Montreal, against "roommate at Acadia" (d7). That makes `p_r19` ambiguous. d2 and the cast relation are fixed.
- **Waffles, barn cat, in the kitchen fruit bowl (d26 relearn).** Now he sneaks in from the barn.
- **d23.** The session said "nothing on the calendar", then had a viewing. The day is now ordered.
- **d13.** Tessa's school "closed for four days", but she is on leave (d21). The line is removed.
- **d22.** "took the long way to the bus stop" contradicted his own truck.
- **d26.** Time of day was afternoon for a day of three trips that ends in pizza. It is now evening.
- **d26.** "the truck" with Jody's dog was ambiguous between Dan's Tacoma and Jody's plow. It is now his own truck, and `f_f22` value is fixed.
- **d26.** "the whole building smells like bread" was a second right answer to the morning-smell probe. Changed.
- **Probe facts.** `p_d11`/`p_d12` claimed Mom makes rugs "in the evenings", which is never told. `p_du08` asked "once I start *there*" with no antecedent, and re-asked `p_d04` two days later.

**Leakage:**
- `p_u06` named its own stale value in the question ("the Lunenburg flat") and announced the change ("what happened with"). Reworded.
- `p_r11` was a near-paraphrase of its telling: the question said "put … in my hands", the telling "put a spokeshave in my hand".
- `p_n03` carried a mild cue, "his actual day job".
- `p_r01`/`p_r02` overlapped the relearn turn (cat, sleeps) and narrowed the answer by naming the room ("in the kitchen").

**Ambiguous keys and unfair probes.** In each of these, a correct natural answer missed every key:
- `p_d02`: "a canoe" missed `cedar`. The question now asks what the canoe is made of.
- `p_d10`: "folding wooden ruler" missed the contiguous key `folding ruler`.
- `p_du09`/`p_du10`: the keys `500 ` (with a trailing space) and `1150` miss "$500." and "1,150". The rents are now told in words (five hundred, eleven-fifty) and keyed that way.
- Other added keys:
  - gretzky and bobby orr;
  - highway;
  - bluetooth;
  - rug hook;
  - bird house;
  - maple;
  - thirty-one;
  - hurry hard;
  - sable;
  - orchard and the barn for Waffles;
  - basement (history);
  - adjuster;
  - seafood;
  - pushed back and delay;
  - snowplow and plough;
  - tree plant;
  - orange;
  - kink and tabby;
  - racoon;
  - cookie and gingersnap.
- `p_du05` ("what annoyed me about the old place", with many right answers) and `p_du06` (morning at the new flat, with bread as a second right answer) are rebuilt as a real old/new-home dup on heating. The old place has the furnace. The new flat has the radiators, as new fact F69, told d23. Each probe forbids the other's key.
- `p_r07` ("the noisy thing": the baby? the creaks?) now targets the molasses smell.
- `p_r14` and `p_r16` were labelled reworded but asked the slot directly. They now take another route.
- Common English keys are now marked `common_key`: furnace, freezer, chemistry, blackout, vice, cookie, orange, the numbers, and others.
- `p_o04` and `p_o10` are now `relevant`, with relevant keys. Before, a good reply to "what's changed in my life" would have counted as intrusion.

**Diversity and naturalness:**
- 12 of 14 R and never in-life asks carried a quiz preamble ("Quick test", "Pop quiz…", "Test of your memory", "A test of your filing system", "Brain-teaser…"). This was the template the dev critique flagged. The asks now mix three kinds:
  - tests with different syntax ("bet you can't tell me her name", "prove her wrong", "you'll know this one");
  - "what did I tell you" asks;
  - real low-salience forgetting (the rink name).

  Two asks still use the word "test".
- d21 had 3 asks in 5 turns. They are now spread out by reordering, with told records and placements kept.
- 13 of 21 sessions closed with "Night, Nova". Now 2 do.
- Appositive re-introductions are removed: "my sister Tessa" ×4, "Noor, who runs the tugboats" ×2, "Lorne himself, the master boatbuilder", "Tessa the chemistry teacher", "Jody from the shop, the other apprentice".
- The writer's voice had no typos and full capitalisation. It now has about 5 typos and lower-case fragments in late or tired sessions.

**Assistant tone:**
- Over-articulate lines are rewritten: "which is a sad sentence when I read it back", "how much of your life you can leave in one chair", "The strange part is how light I feel…", and the Formula One simile.
- The spec-adjacent self-ask "do you actually enjoy these long ramblings" (a paraphrase of the spec's "bored of me going on") is replaced by a gap-related self question.

**Ask cue:** `p_n05` (never) uses "remind me", which is the same frame as the R probes.

## Residual issues (not blocking)
- d1 is still a 16-turn insomnia ramble that lines up about 10 facts. The motive makes it plausible, but it scores 3 on naturalness.
- d13 (20 turns of storm stories) stays tidy and writerly.
- About 15 turns contain a "like a …" simile. That is a voice trait now, not a template.
- The R gap at 21+ days is 9 of 56 (16%) and difficulty level 5 is 9 of 77 (11.7%). Both are just over the floor.
- "Name mentions do not count as use" is still true: `f_f09` (sister Tessa) has 2 tellings, while Tessa is named in about 20 turns. No probe depends on it.
- The writer's schema notes stay valid: F19 is common, and N09 (dad's first name) is never told.
