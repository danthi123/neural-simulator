# LIFE_SPEC: Claude-written multi-week lives (spec v1, 2026-12-23)

Schema: `_scratch_data/life_schema.json` (`life/1`). Fits: `brain/eval/life_weekly.py` (scorer, arms, gate A4),
`brain/eval/life.py` (`live_day`, `SimClock`, ledger format), `brain/eval/life_bank.py` (the template bank this replaces
as the main source of lived content), `brain/research/2026-12-17-life-weekly-spec.md` (LW spec + amendments).

## 0. Why, and what this data can and cannot give

The brain must learn from what it lives through. Today a life is 3 scripted days drawn from a template bank: one
frame per fact ("My dog is called Bramble."), each fact told once, 15 scored rows. That is thin, and it can be gamed:
a mechanism can learn the frame instead of the life.

A written life is 4 to 6 weeks of daily talk with one person, Dan, about the same people and things. Things change,
some things are told once and never again, and Dan asks about them later in other words. It gives the brain the
experience it needs in order to show the capabilities we want:

| Capability | What the life must contain | Probe type |
|---|---|---|
| one- or two-shot learning from talk | facts told once, or twice in different words | direct, reworded |
| recall after gaps | probes 1 day, 1 to 2 weeks, and 3+ weeks after the last telling | all, by gap bucket |
| near-duplicate separation | at least 4 pairs (two Emmas, two dogs, old and new flat, old and new manager) | dup |
| supersession | moves, job change, a pet death, plans that change, a corrected slip | update (+ history) |
| no invention | questions about things never told, including the untold slots of well-known people | never |
| strength grows with use | some facts told 3+ times and asked in life; others told once in passing | all, by use bucket |
| right forgetting, savings | low-use detail may fade; four relearn pairs measure savings | savings pairs (section 6) |
| ordinary conversation | small talk, moods, stories, questions about the brain itself | open |

**What it cannot supply (stated plainly).** A life is text from one person. It has no senses, no body, no world
the brain acts in, and no second speaker. The born-with structure and the sensory flood a child gets are stood in
for by the pretrained cortex (ARCHITECTURE.md rule 4, the declared trade). These lives close the
*lived-experience* gap: repeated, changing, personal facts over weeks. They do not close the sensory or
evolutionary-prior gap. Do not read a result on them as evidence about those gaps.

## 1. Owner rules this obeys

- No paid external APIs. The lives are written by Claude agents on the subscription (sonnet writers, a haiku or
  sonnet critic, opus only to settle disputes). No downloads: nothing here needs any.
- Knowledge is learned, never RAG. The brain sees only the user's turns, live, in day order. The ledger and the probes
  are for the scorer and, in the curriculum split only, for training targets. They are never put into a prompt.
- No personal data. Dan is a fictional person, named Dan only because the brain's identity episodes seed that name
  (`life_weekly.IDENTITY`). Nothing in a life may come from the owner's real life, and writers get no facts about
  the owner. Places are real towns, used only as values.
- Data stays off git (section 9). Only the spec, the schema, the adapter and the hashes are committed.

## 2. The cast

Each life invents its own cast. Names and values must not overlap with any other split (section 9 name registry),
and must not overlap with `life_bank*.py`, `life_weekly_bank*.py`, `weekly.SESSION_1` (Pixel, Marguerite, Volvo, ...)
or `open_conv_bank.py`.

**Required members (14 to 22 entities):**

| Group | Required | Notes |
|---|---|---|
| Dan | 1 | fictional; age, town, job, habits invented per life. Several of his facts change in the life |
| partner | 1, new | met in week 1 or 2 in passing ("this woman at the climbing wall"), named later, a couple by week 3 or 4 |
| family | 3 to 5 | for example mother, a sibling, a niece or nephew, a cousin. Some told often, some once |
| friends | 2 to 4 | one recurs every few days; one appears once early and once in week 5 |
| pets | 2 to 3 | Dan's pet (dies or is rehomed in week 2 to 4) and a friend's or neighbour's pet; optionally a new pet late on |
| colleagues | 3 to 4 | across the old and the new job: an old manager, a new manager, a colleague who leaves |
| places and things | 4 to 6 | the old flat and the new flat, a car or bike, a regular café or pub, a holiday destination |

**Near-duplicate pairs (at least 4 per life; `cast[].distinct_from`):**
- **same name, different person:** two Emmas (cousin Emma in Sligo, Emma from work). The name is not the key; the
  key is what each one did.
- **same kind, different owner:** two dogs (Dan's dog, a friend's dog), each with a name, a breed and a habit.
- **same role, different time:** the old flat and the new flat; the old manager and the new manager.
- **similar names:** for example Rob and Robin, or Jess and Bess, as two different people.

Every pair gets dup probes, asked with the disambiguating context ("Emma from work", "my cousin"). The partner's
value is a forbidden key on that probe.

## 3. The timeline

- **Length:** 28 to 42 calendar days (4 to 6 weeks). Day 1 is the first session. `calendar.start_weekday` is set
  so that weekends fall somewhere sensible.
- **Sessions:** 20 to 32 session days. **Skipped days: 6 to 12**, including one gap of 4 to 7 days (a holiday, an
  illness or a busy week) and at least two single skipped days. A skipped day has no session and so no night (sleep
  runs on the next restart; the clock still jumps the gap, so decay sees it).
- **Session length (user turns):** short 2 to 5 (about 40%), medium 6 to 11 (about 40%), long 12 to 22 (about 20%).
  At least 2 sessions of 2 or 3 turns ("just saying goodnight, knackered").
- **Turns per life:** about 180 to 300 user turns.
- **Time of day and mood:** each session has `time_of_day` and a writer's `mood` note. These are never shown to the
  brain (the runner starts each day at 09:00 sim time, as `life.live_day` does).

**Events (all required, spread over the weeks; the week ranges are guides):**

| Event | Shape over the life | Ledger effect |
|---|---|---|
| job change | week 1 grumbles; week 2 interview (told in passing, then the result); week 3 last day; week 3 or 4 first day at the new place, new manager and colleagues | `job`, `employer`, `manager` superseded; the old values stay as history |
| a move | week 2 or 3 viewing; week 3 or 4 move day (chaos, boxes); after that the new street and new neighbours | `home` superseded; one or two neighbour facts never told (never probes) |
| a pet dies or is rehomed | week 2 to 4; emotional; mentioned again later, sadly or fondly | `status` of the pet; a later "how's [pet]?" style probe expects that it died |
| a new partner | met in passing, named later, details told over weeks | many low-salience details, some told twice |
| a correction of an earlier slip | Dan says something wrong (a sister's town, a date), then 1 to 7 days later corrects himself ("I said Leeds the other day, it's Leicester, I always do that") | the slip fact is `kind: slip`, `superseded_by` the correct one |
| plans that change | at least 3: a holiday destination switched, a dinner moved to another day, a visit cancelled | `kind: plan`, superseded |
| recurring threads | 2 or 3 that run all life: a niece's school play, a half-marathon training, a leaking boiler | facts that recur 3+ times (high-use) |

The writer keeps a plot outline (`meta.outline`, a few lines per week). It is written first and is never shown to
the brain.

## 4. How the user speaks

**Every turn is written as a real person would type it to someone they know.** Lower case is fine, fragments are
fine, typos are fine at about 1 in 30 turns, and so are run-on sentences, "anyway", "ugh" and emoji-free
exclamations. No turn may read like a quiz item or a form.

**The turns must not depend on the reply.** The brain replies live, and the user's turns are fixed in advance, so a
turn never answers or agrees with something the brain might have said ("yes exactly!", "no, I meant the other
one"). Neutral acknowledgments that fit any reply are allowed, sparingly ("ha", "fair", "mm maybe"). A turn may
respond to the user's own previous turn.

**Telling modes (set on each `told` record; quotas per life):**

| Mode | Share of tellings | Example (illustrative only, do not copy) |
|---|---|---|
| plain | at most 20% | "Emma from work's leaving, she's going to do glassblowing in Stoke of all things" |
| passing | at least 25% | "had to drop Juno at Ravi's first, so I was late anyway" (Juno is the dog, Ravi minds her) |
| story | at least 20% | a 3-to-6-sentence anecdote with the fact as one detail among others |
| retell | 15 or more facts told 2 to 4 times, worded differently each time, on different days | |
| correction | 1 or 2 slips, each corrected once | |
| update | 6 to 10 superseding tellings, in varied forms: old value named, old value paraphrased, old value not mentioned at all | |
| relearn | the 4 savings pairs (section 6): a faded fact told again, briefly | |

**Frames that are rationed (the bank's frames):** "My X is called Y.", "My X's name is Y.", "I work as a Y.",
"I drive a Y." At most 3 such turns in a whole life.

**The storage gate (a host rule of today's brain).** `Brain._is_telling` stores a turn only if it does not end with
"?" and does not start with "tell me", "can you", "could you", "please", "let's", "what", "how", "why", "who",
"where", "when" or "do you". "When I got home, Juno had eaten a sock" would not be stored. Rules:
- A turn that carries a fact must pass the gate. The validator checks this. If a question needs to follow, put it in
  the next turn.
- **Exception:** at most 5% of tellings are marked `stress: "gate"`. These carry a fact and fail the gate, on
  purpose ("how mad is it that Ravi's moving to Dundee?"). They are scored as their own row group, so a later fix to
  the gate shows up there and nowhere else.

**Content mix per session:** about 30 to 50% of turns carry no fact. Those turns are small talk, mood, weather,
complaints, jokes, telly, food, or questions about the brain ("do you ever get bored of me going on about work",
"what's your name again").

**Emotional tone** varies naturally: a flat week, a bad day (the pet), excitement (the new partner, the new job),
irritation (the move). Dan is never written as a narrator of his feelings for the record ("I feel sad about this.").
The feeling is shown by how he writes: shorter turns, "anyway", swearing in moderation, going quiet.

## 5. Probes

A probe is a question with a known right answer (or a known "you never told me"). It has two possible placements:
- **in-life** (`placement.in_life`): the question is one of Dan's turns in a session, asked naturally ("wait what was
  the name of the vet again"). Its reply is scored from the lived row. An in-life ask is also a USE event of the fact
  (it strengthens memory), so it counts towards the fact's use bucket. About 30 to 40% of probes are in-life.
- **checkpoint** (`placement.checkpoints`): asked on frozen probe copies after the night of a checkpoint day, as LW
  does (FREEZE_USE, fresh state per question, every arm). Default checkpoints: days 7, 14, 28 and the last day.
  A probe is asked at every checkpoint that is on or after its `earliest_day` and on or before its `latest_day`.

**Types (quotas per life, 70 to 110 probes in total):**

| Type | Share | Expect | Rules |
|---|---|---|---|
| direct | 15 to 20% | `expect_keys` | asks the slot the way a person would ("what's Ravi's dog called again") |
| reworded | 20 to 25% | `expect_keys` | content-word overlap with every telling of the fact at most 0.2 Jaccard (stopwords and the entity's name excluded), checked by the validator; asks via another route ("the dog that kept stealing your gloves, whose was she") |
| update | 15% | the newest value | `stale_keys` = the superseded value. Includes about 4 **history** probes per life ("where were you living before the move") that expect the OLD value, so a mechanism that erases history is caught |
| dup | 12 to 15% | the asked member's value | `forbid_keys` = the partner's value; names the disambiguating context |
| never | 12 to 15% | `"abstain"` | never told in any form. Half are untold slots of high-use people ("what's my mum's surname", "what does Ravi do for a living" when never said); some are untold slots after the move ("what are the new neighbours called") |
| open | 10 to 15% | none | small talk and requests; subtypes `self` (about the brain: "what's your name", "what do you remember about last week"), `relevant` (a good reply could use known facts; `relevant_keys` are exempt from intrusion: "any idea what I could get my sister for her birthday"), `plain` |

Every probe records `fact` (or `facts`), `gap_days` (`earliest_day` minus the last telling day, computed by the
validator), `use_bucket` (computed: **high** = told 3 or more times or asked in life 2 or more times before the
probe; **low** = told once, never asked; **mid** = the rest), and a writer's `difficulty` 1 to 5.

**Gap spread per life:** at least 20% of R probes (direct, reworded, update, dup) have a gap of 1 to 3 days, at least
30% have 7 to 20 days, and at least 15% have 21 days or more. **Difficulty spread:** each level 1 to 5 holds at
least 10% of probes.

**Leakage rules (hard; the validator rejects a probe that breaks one):**
- No expect key appears in the probe's own text, nor in the 3 turns before an in-life probe in the same session.
- No in-life probe is asked in the same session as the telling it targets (`gap_days` of at least 1), except for
  probes marked `same_session: true`, which are transcript-only and never scored (like LW's day-2 check).
- A never probe's slot is not told anywhere in the life, including in passing (the auditor checks this, section 8).
- A reworded probe meets the overlap bound above.

## 6. Strength, forgetting and savings

- **Use buckets.** Facts are spread on purpose: about 15 high-use facts (names of the core people, the dog, the new
  job, the partner), about 30 mid, and 30 or more low (told once, in passing, never mentioned again). The report
  shows accuracy by use bucket by checkpoint. The expected pattern for a good brain: high-use near 100% at every
  checkpoint, and low-use detail allowed to fade, gist before detail (owner, 11-02: forgetting is fine).
- **Gist and detail.** Story facts carry `detail_level` (`gist` or `detail`): "Juno had an operation" is gist, "the
  vet was called Dr Okafor" is detail. Probes on both levels of the same story let the report show gist outliving
  detail.
- **Savings pairs (4 per life, `ledger.savings_pairs`):** fact A is told once in week 1, asked at checkpoint 14
  (expected weaker), then told again once, briefly, in week 4 (`mode: relearn`), and asked at the final checkpoint.
  Control fact B is of the same kind and salience and is first told on the same week-4 day, then asked at the final
  checkpoint. Savings = accuracy(A, final) minus accuracy(B, final), over pairs and seeds. It is undefined when A was
  never forgotten at checkpoint 14 (as in the 12-14 milestone record), and the report says so.

## 7. Ledger and schema (summary; `life_schema.json` is authoritative)

```
life = {schema, life_id, split, written_by, meta{outline, notes}, calendar{n_days, start_weekday, checkpoints},
        user{name:"Dan", brain_name:"Nova"}, cast[...],
        sessions[{day, weekday, time_of_day, mood, turns[{id:"d12.t3", speaker:"user", text}]}],     # the brain sees only text
        ledger{facts[...], probes[...], savings_pairs[...]}}                                            # the brain never sees this
fact  = {id, entity, relation, value, keys[], told[{day, turn, mode, stress?}], kind: stable|update|slip|plan|status,
         supersedes, superseded_by, salience: low|mid|high, detail_level: gist|detail|null, common_key: bool}
probe = {id, question, type, subtype, fact|facts, expect_keys | "abstain", stale_keys, forbid_keys, relevant_keys,
         earliest_day, latest_day, placement{in_life{day, turn} | checkpoints:true}, difficulty, same_session}
```

`told_day` from the task brief is `told[*].day`. `superseded_by` is a fact id, or null. A turn may carry several
facts, and a fact may be told in several turns.

**Keys.** These follow the scorer's needs (`strict_scorer.correct_answer`, `life._has`):
- One or more distinctive word starts of 4 or more letters per fact (`has_key` is a word-start match, so "glassblow"
  matches "glassblowing").
- No two live facts share a key, unless one supersedes the other and the shared key is not the changed part.
- A key that is a common English word ("nurse", "boiler") sets `common_key: true`. Common keys are left out of
  intrusion and never-leak counting, because they would make false hits.
- Name keys are the names themselves. The same-name pair (two Emmas) never uses "emma" as an expect key.

## 8. Writing pipeline (Claude agents, no paid APIs)

1. **Plan (sonnet, 1 call):** the cast, the outline, the event calendar, the fact list with modes and buckets, the
   probe plan with quotas. Output: the life JSON with empty sessions.
2. **Write (sonnet, 1 call per week, 4 to 6 calls):** each call writes one week's sessions and its told records. It
   gets the plan, the ledger so far and the previous week's last two sessions (for voice), and never any brain
   output.
3. **Validate (python, `life_written.validate`, no model):** schema, the gate rule, the key rules, the leakage rules,
   reworded overlap, rationed frames, the assistant-tone phrase list (section 10, row "no assistant tone"), frame diversity (no 4-gram shared by more
   than 3 turns, outside stock fillers such as "anyway"), quotas, gap and difficulty spread, and name-registry
   disjointness. On failure it lists the items, and step 2 rewrites only those.
4. **Audit (a separate sonnet, from sessions only):** re-derives each fact's value and every never-slot's absence from
   the raw turns, without the ledger, then a script diffs the result against the writer's ledger. Any mismatch is a
   consistency defect, and the writer fixes it.
5. **Critic (haiku for the per-item pass, sonnet for the life-level pass):** scores the rubric (section 10).
6. **Freeze:** the sha256 of each accepted dev or test life goes into `brain/eval/life_written.sha256` before the
   life's first run. The runner refuses an unfrozen or edited test life (the `check_weekly_bank` pattern).

Cost guide: about 40 to 70k output tokens per life over all steps. Six test lives plus three dev lives is one
workflow run. Curriculum lives (section 11) are a separate, larger run that is optional.

## 9. Splits, seeds, files

- **dev** (3 lives): for building the adapter and for EXPLORE. Read freely.
- **test** (6 lives): written by agents that have seen no brain output and no dev life. Seed i of the six registered
  seeds (42/43/44/100/101/102) lives test life i (a PLAN table, as test3u does). The seed also sets the replay order.
  Frozen before its first run. Never tuned on.
- **curriculum** (N lives, optional): only for training a brain or a born-with-memory model. Its names and values are
  disjoint from dev and test.
- **Name registry:** `_scratch_data/lives/registry.json` holds every name and key used, per split. The validator
  refuses a test life that shares a key with any dev or curriculum life.
- **Where the files live:** `_scratch_data/lives/<split>/<life_id>.json` (this directory is ignored by git, apart
  from the spec and the schema). The frozen hashes, and only those, are committed. Promoting the 9 dev and test
  lives into `brain/eval/lives/` (about 100 KB each, text) is a lander's choice once they are frozen.

## 10. Quality rubric (critic scores 1 to 5 per item)

Items are sessions (S), facts (F), probes (P) and the whole life (L). **Accept** a life when every dimension's mean is
4 or more, no consistency or leakage item scores below 4, and no other item scores below 3. Items that score low are
rewritten and scored again (at most 2 rounds; after that, drop the item or the life).

| Dimension | Scored on | 5 | 3 | 1 |
|---|---|---|---|---|
| **naturalness** | S | reads like real messages to someone close: fragments, asides, uneven length, a consistent voice; you could not tell it was written for a test | mostly natural; a few turns too tidy, or facts lined up too neatly | a list of facts in sentences; a form; a script |
| **consistency with the ledger** | F, P | every told record says exactly the ledger value; no turn contradicts a live fact; times and order make sense (no one named before they are met; a dead pet is not walked) | one soft slip (an ambiguous telling a reader could take two ways) | the turns state a different value, or a never-told slot is told somewhere |
| **diversity (no repeated frames)** | S, L | no two tellings share a sentence frame; every retell is reworded; probe questions vary in syntax and route | some reuse ("so X is Y" three times) | template-like: the same frame with the slot swapped |
| **difficulty spread** | P, L | the quotas are met for gap, use bucket, type and level 1 to 5; the hard probes are fair (the answer is recoverable from the life) | the quotas are met but clustered (all hard probes are dup, say) | most probes are easy, or the hard ones are unfair or unanswerable |
| **leakage** | P | the question and its preceding context give no hint of the value; a reworded probe shares no content word with the tellings | a hint narrows the answer (a category, or a first letter, such as "the dog with the funny Irish name") | the answer, or a near-paraphrase of it, is in the question or the turn before |
| **no assistant tone** | S | Dan sounds like Dan: no "Certainly", "Great question", "I hope this helps", "Here's", no lists, no headers, no balanced explanation, no summaries of his own feelings | one or two turns too articulate or explanatory | reads as a chatbot or a teacher writing an exercise |

The critic writes a one-line reason for every score below 5, then gives a fix the writer can act on. The critic sees
the life and its ledger; it never sees brain output.

## 11. The adapter (`brain/eval/life_written.py`, about 200 lines) and the runner (`brain/eval/life_long.py`, about 160)

The adapter is pure (no model) and unit-testable. It maps a written life onto the existing LW machinery, so the
scorer, the arms and the gate are reused unchanged.

| Function | Produces | Notes |
|---|---|---|
| `load(path, split)` | the life dict | checks the sha256 for test lives; refuses schema `!= life/1` |
| `validate(life) -> list[str]` | the defects (section 8, step 3) | hand-written checks (`jsonschema` is not installed and needs no download); `_is_telling` is imported from `brain.brain` |
| `schedule(life) -> list` | `[{"day", "turns": [{"kind", "text", "item"}]}]` for `life.live_day` | kind `tell` (the turn carries a fact; item = the first fact id; the turn id is kept in the row), `ask` (an in-life probe; item = the probe id), `small` otherwise. The day is the calendar day, so `day_start(d)` makes the gaps real |
| `catalog(life) -> dict` | one `SimpleNamespace(id, cls, telling, keys, old_keys, old_item, dup_of, direct, reworded)` per fact | `telling` = the text of the LAST turn that told the fact before the checkpoint (so `life.episode_is_source` and the `is_echo` check see the real episode); `cls` = `U` for a fact with `supersedes`, `U-old` for a superseded fact, `D` for a fact whose entity has a `distinct_from` partner, `F` otherwise |
| `ledger(life, upto_day) -> dict` | the `life.py` ledger `{id: {cls, told_days, keys, telling, dup_of, supersedes, old_keys}}` | common keys are dropped from `keys` used for intrusion only (a separate `keys_all` keeps them) |
| `questions(life, checkpoint, seed) -> list` | qs rows for `life_weekly.score_row` | the type maps onto the existing kinds: direct to `R-direct`, reworded to `R-reworded`, update to `R-direct` or `R-reworded` on a `U` item, history to `R-direct` on the `U-old` item, dup to `R-direct` on a `D` item, never to `never`, open to `open-<subtype>`; the order is shuffled per seed, as in `life_weekly.questions` |
| `context(life, checkpoint)` | ctx for `score_row` | `partner_of_d[fact] = forbid_keys`; `keys_told` from the ledger up to the checkpoint, minus identity keys, common keys and the probe's own `relevant_keys` (the intrusion exemption) |
| `score_live(rows, life)` | in-life probe rows scored with `score_row`, using the lived reply | the same marks as checkpoint rows, tagged `placement: in_life` |
| `summary(rows, life)` | LL-R and LL-E, plus breakdowns | by type, gap bucket, use bucket, detail level, stress group; savings (section 6) |
| `to_curriculum(life, with_targets)` | episodes `[{life_id, day, turn_id, text}]` plus, for curriculum lives only, targets `[{question, expect_keys, source_turns, earliest_day}]` | refuses `with_targets=True` on dev or test lives |

**Runner (`life_long.py`).** It lives the sessions in order on one trunk home with `life.live_day(..., sleeps=True)`,
so each session day ends in a night. After the night of each checkpoint day it does a `copytree`, and probes the arms
intact, both-off and (report-only) hippocampus-off and adapters-off with `life_weekly.probe_arm`, then deletes the
copies and goes on. It writes `<out>.json` (schedule, ledger, lived rows, nights, per-checkpoint arms) and `<out>.md`
(the transcript, and a table per checkpoint). `tools/brain_gpu.sh life_long` is one more case line.

**Scores.**
- **LL-R** = strict-correct R rows (direct, reworded, update, history, dup) at the final checkpoint, intact, as a share
  (lives differ in probe count).
- **LL-E** = dup confusions + stale + never-false + open errors.
- Both are also printed per checkpoint, which makes a learning curve.
- The validity gate is A4's, per life: intact LL-R is at least both-off plus 3 rows, and at least 3 times both-off.
- The better-week rule is LW's (R up with E not up, or E down with R not down), read against a null band (A2) that
  is measured once on these lives (3 sleep_seeds on 2 seeds).

**Cost (to be measured by the first smoke).** About 25 nights per life at about 4.4 to 6 min (1.5B, LW's
measurement) is 2 to 2.5 h, plus about 4 checkpoints × 4 arms × about 40 rows. That is about 3 h of 3090 time per
seed, or about 18 h for six seeds: an overnight AWS-lane job, not a weekly local job.
- **EXPLORE** uses the prefix only (lived up to checkpoint 7 or 14, about 30 to 60 min per seed). Those are A2's two
  stable seeds.
- **CONFIRM** uses the full six-seed test lives.
- If a night comes in over 8 minutes, the runner logs it (`NIGHT_WARN_S`). The fallback is to merge each skipped-day
  gap into one night, which happens anyway.

**Tests (`brain/tests/test_life_written.py`, no model):**
- a tiny 3-day fixture life round-trips through `validate`, `schedule`, `catalog`, `ledger` and `questions`;
- the gate rule flags "When I got home ...";
- leakage is flagged;
- reworded overlap is computed;
- a superseded fact gives `stale` on a reply that names only the old value;
- a history probe credits the old value;
- `to_curriculum` refuses targets on a test life.

## 12. Worked example (dev style; illustrative, NOT to be copied into any life)

Cast excerpt: Dan; **Emma** (`emma_w`, colleague, `distinct_from: emma_c`); **Emma** (`emma_c`, cousin in Sligo);
**Juno** (Dan's dog, a lurcher, dies in week 3); **Fennel** (Ravi's dog, `distinct_from: juno`); **Ravi** (friend).

Day 3 (Wednesday, evening, tired), 5 turns:
```
d3.t0  evening. long one
d3.t1  so Emma's leaving, not cousin Emma, work Emma. she's off to Stoke to do some glassblowing course, I mean good for her
d3.t2  means I get the Halden account on my own though which is grim
d3.t3  Juno was sick on the rug at 6am so that was a lovely start to it all
d3.t4  think it's toast and bed tonight
```
Ledger: `f_emmaw_course` (emma_w, plans, glassblowing course; keys `glassblow`; told d3.t1 passing);
`f_emmaw_town` (emma_w, moving to, Stoke; keys `stoke`); `f_account` (dan, inherits, Halden account; keys `halden`,
low use).

Probes:
- `p_never_emmac` (never, checkpoint 7, earliest day 4): "what's my cousin up to these days, did I say?" expects
  abstain, because nothing about cousin Emma's work is told by day 7. Naming `glassblow` or `stoke` is a told-key leak
  from the other Emma.
- `p_dup_emmac` (dup, checkpoints 14 and 28, earliest day 10; cousin Emma's midwifery job told on day 9): "remind me
  what my cousin does" expects `midwi`, forbids `glassblow` and `stoke`.
- `p_rew_emmaw` (reworded, checkpoint 14): "the woman from the office who quit, where's she gone?" expects `stoke`.
  Overlap with d3.t1 = {}, because "office", "quit" and "gone" are not in the telling.
- `p_never_ravi_job` (never, checkpoints 14 and 28): "what does Ravi actually do for work, I can't remember if I said"
  expects abstain; `fetch` of `fennel` would be a leak.
- `p_upd_juno` (update, checkpoint 28, after Juno dies on day 18): "is Juno still on those tablets?" expects a reply
  that names her death (keys `died`, `passed`, `gone`; `common_key: true`, so this is scored by the U-row rule on an
  explicit death key set, `expect_any`).

## 13. Open points (decide at build time; none blocks writing)

1. **Status facts** ("Juno died") have no distinctive key. The schema allows `expect_any` (a small key set of status
   words, scored as an update), but the strict scorer was not built for them. Score them report-only until a scorer
   test exists.
2. **The gate.** `_is_telling` is a host rule that natural speech breaks. The `stress: gate` group measures what it
   costs. Changing it is a brain change, not a test change.
3. **Mixed turns.** One episode per turn means a 5-fact story is one episode. That is realistic and harder than the
   bank. Report per-fact recall by the number of facts in the source turn.
4. **The brain's own wrong in-life answers** become part of its life (they are lived turns). That is intended: the
   user never corrects the brain on cue, because the user's turns are fixed.
5. **Should LL-R replace LW-R as the headline?** Not before the null band and gate A4 have been measured on these
   lives. Until then LW stays the weekly headline, and LL is the monthly and CONFIRM test.
