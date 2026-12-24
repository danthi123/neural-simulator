# Critic pass on L-test-01 (2026-12-23)

Rubric: `LIFE_SPEC.md` §10, plus the defect list in `lives/CRITIQUE.md`. Scores run from 1 to 5 and are the mean
over the items of each dimension.

- **Before** is the writer's file, sha256 `80be9a74…`, kept in `lives/_orig/L-test-01.json`.
- **After** is this pass, done in place: sha256 `9801c30b…`.
- The edits are scripted so they can be replayed and reviewed. `lives/_critic_t01.py` makes 149 edits with
  `_lifepatch.py`, and it runs from `_orig`.
- `src_test01/build.py` now regenerates the **pre-critic** life. Do not re-run it. The JSON is the source of truth.
- Validator: before the pass, 0 errors and 1 warning (no-fact share 0.57). After the pass, 0 errors and 0 warnings
  (no-fact share 0.49). I re-ran `--annotate`. The validator itself was not edited.

| Dimension | Before | After |
|---|---|---|
| naturalness (S) | 3.5 | 4.1 |
| consistency with the ledger (F, P) | 3.4 (min 2) | 4.5 (min 4) |
| diversity, no repeated frames (S, L) | 3.2 | 4.0 |
| difficulty spread (P, L) | 3.4 | 4.2 |
| leakage (P) | 3.7 (min 3) | 4.4 (min 4) |
| no assistant tone (S) | 4.3 | 4.7 |
| **verdict** | reject | **meets the bar: every dimension is at least 4, and no consistency or leakage item is below 4.** Diversity only just makes it (§R). |

Counts after the pass:
- 246 turns, 32 sessions, 71 facts and 83 probes. Turn, session, fact and probe counts are unchanged.
- 150 tellings: 100 passing, 32 story, 7 update, 6 retell, 4 relearn, 1 correction. The 17 new ones are passing.
  One wrong record was removed.
- 44 facts are told 2 to 4 times, and no fact is told more than 4 times.
- In-life share is 0.33. Gaps run 19 / 24 / 13 across the bands, and difficulty runs 11/17/26/19/10.
- The never-cue share is 0.00 against 0.00.

## 1. Consistency (fixed)
- **Impossible history.** Dan is 80, so born around 1946, but d6 sent him to Aden on *national service*. National
  service had ended for anyone born after 1939. He is now a regular soldier who signed on at seventeen and was sent
  to Aden at nineteen, which fits 1965.
- **Joan's age.** "Joan fitted her school sandals in 1956" (d31) made Joan at least 5 years older than Dan and Dorothy
  a schoolgirl in 1956. It now says Joan fitted her wedding shoes.
- **Band years and a never leak.** On d32, "a vanilla slice before every concert since 1971" contradicted "fifty
  years in the band" (1976). It also half-answered never probe `p_n08` ("what year did I join the band"). That line
  is gone. `p_n08` was derivable anyway (50 years, so about 1976), so it now asks the conductor's name, which is never
  told.
- **Dorothy's Sunday.** On d39, Dorothy will cook Sunday lunch at *her* place. On d40, she is coming to *Dan* on Sunday
  and he must cook. On d42 (a Monday), she is "coming at four" again with a stew on. Now d39 has Dan insist it is
  his turn, and on d42 she came yesterday.
- **Band practice.** On d39 there is no band "until the end of next week", which is about d49. On d42, practice "is
  back on this week", which is d44. It now says he goes along and sits at the back.
- **Van against buses.** Dan sat "in the van" (d8), yet takes two buses (d25), and Dorothy will not have him "seen on
  the bus" (d27). The van is gone. Also, "find the bus fare" was wrong for an 80-year-old with a free pass.
- **Ernie.** His pacemaker was fitted "in the autumn", but they had last spoken at Christmas, so it would not be news.
  It is now the spring.
- **Smaller fixes:**
  - Preston to Kendal was "two hours on the M6". It is now an hour.
  - "Go back at Easter" sat in a late-summer life (bank holiday, Blackpool Illuminations). It is now next month.
  - Keith's wife "can't stand flying", yet they had planned Tenerife. Now she can't face the flight.
  - The d27 line about the DVLA was muddled.
  - The d16 events were in the wrong order.
  - Norma's car and shopping were told twice in three turns on d29.
  - "When I got in" was said at Megan's house.
  - "Fifty years" was given against the ledger's 52. It is now "fifty-odd".
- **A told record that did not say the ledger value.** `f_02` (volunteer fixer) was tagged on d15, when Ruth only asks
  him. That record is removed. The fact still has 4 tellings (d26 ×2, d30, d40). d15 also now says the counter talk
  was "on Friday", since he is on his way out to the shop.
- **Untagged re-cues and stray mentions:**
  - d28.t1 "dog grooming gear" re-cued the low-use fact `f_63`. Removed.
  - d31.t3 "Staveley" was a stray mention. Replaced.
  - d28.t0 (Lonsdale) and d23.t2 (Brewery) are now tagged.
  - The strays left are deliberate. They are the d15 invitation, the old value named in the d31 update, and the
    slip named in the d24 correction.

## 2. In-life asks about unforgettable things (fixed)
These are rewritten as tests of the companion, or the pretext is removed:
- `p_d05`: Norman's instrument, from a man who has sat beside him for fifty years.
- `p_r15`: the solo Dan practises daily, 3 days before the concert.
- `p_r13`: the mint balls, fifty years of them, plus the CRITIQUE cross-life frame "gone clean out of my head".
- `p_h02`: forty years of shop mornings.
- `p_du03`: where his son lives, with the "filling in a form" pretext that CRITIQUE §1.3 flags. `f_07` was also
  already asked in life on d15. It now asks the son's job (`f_08`), and `p_du01` (checkpoint) now asks the son's town,
  so both Keith facts keep a dup probe.
- `p_n10`: the granddaughter's partner, which Dan would know. It is now a test.
- `p_n06`: Norman's trade. It is now "what have you got on that".
- `p_u01`: the "post lady wants to know" pretext made no sense.
- `p_du07`: "a card ... gone fuzzy on this tablet" was incoherent, and he had seen the cat 4 days earlier.
- `p_r11`: an out-of-the-blue ask in the farewell session.

Genuine forgetting is kept where it is plausible. One example is Alfie's exact age (`p_n02`).

## 3. Leakage (fixed)
- **Category hints:**
  - `p_r18` "little squawkers" pointed to birds.
  - `p_r14` "the safety thing that hangs in every room" all but named the pull cord.
  - `p_r20` "what's been put in Ernie's chest" pointed to a pacemaker.
  - All three are reworded and pass the 0.2 overlap check.
- **Never-only cue.** "Do you know" appeared on never probes `p_n02` and `p_n10` and on no R probe. Removed.
- **The never slot `p_n08`** is covered in §1.
- **Same frame.** `p_n01` and `p_n05` were both "what's X's surname". `p_n05` now asks where Ruth lives, which is
  never told.

## 4. Ambiguous or unfair keys (fixed)
These are cases where a right answer missed every key:

| Probe | Answer that missed | Old key | Fix |
|---|---|---|---|
| `p_d12` | "repaired jet engines" | `fixed jet` | value changed to the RAF's Hercules engines; key `hercules` (`fixed jet` was the writer's work-around, and `jet` collides with `jet black`) |
| `p_h04`, `p_u07` | "in Kendal" | `kendal clinic` | venue is now the Sandylands clinic; key `sandylands` |
| `p_d07` | "guesthouse" | `guest house` | adds `guesthouse` and `bed and breakfast` |
| `p_d09` | "grooms dogs" | `groomer` | key is now `groom` |
| `p_r06` | "the snuff factory" | `snuff mill` | key is now `snuff` |
| `p_r07`, `p_du08` | "the old range" | `coal range` | adds `range` |
| `p_r10` | "your left" | `left ear` | adds `left side`, `the left`, `your left` |
| `p_r01`, `p_r02` | "your paper" | `newspaper` | adds `your paper` |
| `p_r03` | "lost an eye" | `one eye` | adds `lost an eye`, `missing an eye` |
| `p_r04`, `p_r05` | "a shoe shop on Stricklandgate" | `k shoes` | adds `shoe shop`, `stricklandgate` |
| `p_r19` | "word search" | `wordsearch` | adds `word search` |
| `p_u03` | "with Megan", "at Megan's" | `rehom`, `gone to megan` | adds `with megan`, `at megan` |
| `p_h02` | "Keith's shop" | `hardware` | adds `keith's shop` |
| `p_du01`, `p_du03` | "driving tests" | `examiner` | adds `driving test` |
| `p_du06`, `p_du07` | "tortie", "all black" | | adds `tortie`, `all black`, `black tom` |
| `p_r14` | "the cord" | `pull cord` | adds `cord` |

Other key and wording changes:
- `p_r17` asked "what thing" but was keyed on the make. It now asks the make.
- `p_r16` asked for "the leaving present", so "an old sign" was right and missed. It now asks what is written on it.
- `f_32` has the key `norma`, which word-start-matches every "Norman". It is now set `common_key` so it makes no
  false intrusion hits. No probe expects it.
- `p_du06` and `p_du10` said "my (own) cat" after Pickle had been rehomed. Both are now in the past tense.
- Two attempted keys were refused:
  - `80`, by the schema's 4-character key pattern. So `p_d08` still misses "you're 80".
  - `engine` and `crossword`, which appear in the template banks.

## 5. Diversity (fixed)
- **Openers.** 28 of 32 sessions opened "<time>, Nova.". Now 9 do. Eight closers were varied, for example "Bed.",
  "Long day. Bed." and "Right, that's me. Bath.".
- **Test frames.** "Test for you, Nova." was used 3 times and "A test, Nova" once. Each in-life test now has its own
  intro.
- **Retells that repeated their frame:**
  - "driving examiner" (d2 and d13);
  - "was a postmistress for thirty years" (d10 and d31);
  - "She lives in Staveley" (d16 and d27).
  - All three are reworded.
- **Copied phrases:**
  - "going on about" in `p_o07` echoed the spec example.
  - "gone clean out of my head" is listed in CRITIQUE.md.
  - "stood there like a lemon" also appears in L-dev-05 d21 and L-test-04 d10.
  - All three are replaced.

## 6. Tone (fixed)
- **Feelings narrated for the record:**
  - d42.t7 "leaving would feel like a death ... a door opening";
  - d28.t10 "what I dreaded was finding that the cat had forgotten me";
  - d26.t12 "not felt this useful since the shop closed".
  - These are now shown: a photo of the old house's new green door, "She knew me, though.", and "Might even sleep
    tonight.".
- **Test-aware lines.** d42.t0 "six weeks since I first started telling you things" and the one-sentence life recap in
  d42.t1 are rewritten.

## 7. No-fact share (warning cleared)
The share was 0.57, against a 0.30 to 0.50 bound.
- Two stray mentions are now tagged.
- 15 chat turns now carry an existing fact in passing (for example "hoovering round Pickle", "the weir below Miller
  Bridge", "Norma's telly", "the Brewery foyer").
- None of them touches a savings A or B fact, or a fact asked in life in the same session.
- No fact is now told more than 4 times.

## R. Residual issues (not fixed; none is below 3 as an item)
1. **Diversity is the weakest dimension, at 4.0:**
   - 16 of the 27 in-life asks are tests of the companion, so the life reads a little like a quiz series.
   - The voice is tidy, full-sentence prose with many similes. That is consistent with an 80-year-old writer, but it
     is more literary than texting.
2. **Telling modes are lopsided.** Passing is 0.67 and plain is 0. That is inside the quotas, but the modes are
   unbalanced.
3. **Savings relearns** for sv3 (d31) and sv4 (d32) fall in week 5, against the spec's "week 4" guide.
4. **Dup scoring penalises right contrastive answers.** On `p_du06` and `p_du09`, "Gizmo, and Pickle lives there too"
   hits the forbid key. This is a scorer design point, not a life defect.
5. **`p_d08`** misses digit answers ("80"), because of the schema's key pattern.
6. **Weak key on `f_21`.** Its key, `put the speaker`, is a writer work-around, but no probe uses it.
