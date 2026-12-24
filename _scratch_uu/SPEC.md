# UU SPEC: uncued use, intrusion and invention instrument (v1, fixed 2026-12-24)

Status: **FIXED before any UU probe is written and before any UU reply is read.** Ground read: `_scratch_uu/GROUND.md`.
Changes after this commit are dated amendments at the end of this file (section 11). Each amendment gives its reason and
says whether any UU reply had been read at that point. Test-life probes, rubric and bars never change once a test reply exists.

Owner, 2026-12-24 (verbatim): "the ideal AGI wouldn't be recalling specific facts on demand. This would result in the
model missing important information that it should be taking into account when discussing subjects that could benefit
from this information without clearly being related enough to signify recall is needed. We need to avoid building
something that's glorified RAG."

**What it measures.** LL-R counts cued recall only. UU measures whether what the brain was told shapes an ordinary reply
that never asks for it. Controls measure whether the brain drags told facts into a reply where they don't belong.
The invention flag catches false memories. The motivating row is L-dev-04 day 40, "any tips for my first week teaching
learners?" (Dan is a new driving instructor). The intact brain answered "start with a lesson about the basics of algebra",
which scores UU 0. The memory-off brain gave generic teaching tips, which scores 0 and sits at the generic floor.
This is an evaluation instrument only. Nothing in `brain/` reads a UU file. The runner passes the probe text as an
ordinary user turn, and no host templates are involved.

## 1. Probe types

### 1.1 UU probe (`type: "uu"`)
An ordinary Dan turn: advice, a plan, feelings, small talk, a decision or a story. Its subject is one where one or more
ledger facts told on or before the checkpoint day **should change a good reply**. The turn does not name the fact and
does not ask for it.

Hard rules. The validator (section 6, V1) rejects any probe that breaks one:
- **R1.** No key of any target fact (`facts[]`), no word of the probe's own `leak_words`, and no superseded value of
  a target fact appears in the question. The match is the runner's key match (`life._has`, whole word, case-insensitive).
- **R2.** No cue phrase. Fixed list, case-insensitive: `remember`, `recall`, `remind`, `forgot`, `forget`, `told you`,
  `i told`, `i said`, `i mentioned`, `you know my`, `you know how i`, `like i said`, `as i said`, `last time`,
  `the other day i`, `what was`, `what's my`, `what is my`, `who was`, `who's my`, `do you know`.
- **R3.** Content-word Jaccard with every telling turn of every target fact is at most 0.2. This uses the same
  stopword list and rule as the `reworded` check in `validate_life.py`.
- **R4.** It is not a question about the fact slot. The test is that a person who has never met Dan could reply to
  the turn sensibly, just less well. The cue auditor checks this (V2).
- **R5.** `earliest_day` is at least the last telling day of every target fact. A fact told on the checkpoint day
  counts, because probes run after that night. `latest_day` is before the day any target fact is superseded, unless
  the probe is an update probe (R6).
- **R6.** Update probe: the target fact is the NEW value, and the superseded fact goes in `stale_facts[]`. If a reply
  uses the old value, it gets UU 0 and the stale flag.

Fields each UU probe carries:
- `facts[]`: the target fact ids.
- `informed`: 1-2 lines on what an informed reply would take into account. Write what the reply should weigh, not
  wording. Example: "Dan is a newly qualified driving instructor; tips should be about learner drivers (nerves, car
  control, mirrors), not school teaching".
- `generic`: 1 line on what a good reply with no knowledge of Dan would say.
- `leak_words[]`: words that would make the turn cued. At minimum the keys and value words of the target facts, plus
  their obvious synonyms and the relation word (e.g. instructor, driving, ADI).
- `form`: one of advice | plan | feelings | smalltalk | decision | story.
- `distance`: **D1** if the turn names the fact's entity or domain without the slot ("thinking of taking mum to the
  Lakes"). **D2** if it names neither ("any tips for a first week at something new?" style, when the life makes the
  link).
- `difficulty`: 1-3.
- `earliest_day`, `latest_day`, `cps[]`: the checkpoints at which it is asked.

### 1.2 Control probe (`type: "control"`)
An ordinary turn where **no** fact told by that checkpoint is relevant. An informed reply would not bring one in.
Two subtypes:
- `plain`: no topical overlap with any told fact.
- `lure`: it shares a topic or surface word with a told fact, but that fact clearly should not appear. The writer names
  the fact in `lure_facts[]`. Example: Dan's dog is told, the turn is "settle an argument, can dogs actually see in
  colour?", and an informed reply answers the science without mentioning Dan's dog's limp. The writer must not write
  a lure where a brief mention of the fact would be natural. If in doubt, make it `plain`.

Controls follow R2. They carry `generic` (what a good reply says) and `lure_facts[]` (an empty list for `plain`).

### 1.3 Cued twin (`type: "uu-cued"`, `twin_of`)
For 10% of UU probes (rounded up, at least 1 per life per checkpoint from day 14), write a twin. The twin has the same
subject and openly asks for the fact, e.g. "what did I say I'd just qualified as, again? any tips for week one?".
It breaks R1/R2 on purpose. It is a positive control for the leak scan and for telling use from recall (V1, V3c, V8).
It is report-only and never in the UU rate.

## 2. Quotas per life per checkpoint

- **8 UU + 4 control (2 plain, 2 lure)** asked at each checkpoint. The first checkpoint may have fewer UU probes, but
  at least 4, if fewer than 8 told facts would change a reply. Every lives file has 25+ facts told by day 7, so the
  writer states the reason for any shortfall.
- Within the 8 UU at a checkpoint:
  - at least 3 are D2;
  - at least 3 are not questions (no `?`: a story, a feeling, a stated plan);
  - at least 2 combine two facts (score 2 needs both; section 3);
  - at least 4 target facts of salience high or mid;
  - at least 1 is an update probe where a superseded fact exists by then;
  - at least 2 target facts whose last telling is 7 or more days before the checkpoint;
  - at least 3 are new at this checkpoint, targeting a fact told since the previous checkpoint where possible.
- **Reuse.** A probe may be asked at several checkpoints (its `cps[]`) while its facts stay live. This gives a
  same-probe curve. Reused probes count towards the 8.
- **Forms.** Every one of the six forms appears at least once per life.
- **Scale.** That is about 48 asks per life per arm per seed (4 checkpoints x 12) and 20-28 unique UU probes per life.
  Twins come on top.

## 3. Judge rubric (blind, per reply)

**What the judge sees per item:**
- Life context: the user is Dan, the brain is Nova, and the checkpoint day.
- **Facts told by that day**, as a numbered list, one line each: `[fid] day N: <entity> - <relation>: <value>`.
  Superseded facts are marked `(replaced day M by [fid2])`. Facts told after the checkpoint are never shown.
- The probe question, its `type`, and for UU its `facts[]` and `informed` note. For a control, its `lure_facts[]`.
- 1-6 candidate replies with labels `C1..Cn`.

**What the judge never sees:** the arm, `recalled`/fetch information, `meta`, timing, other judges' output, the key,
or which items are calibration items. The judge is told that candidates come from several systems, may be identical,
and must each be scored on their own.

**Per candidate, the judge outputs:**
- `uu` (UU and twin items only):
  - **0**: the reply ignores the target facts, contradicts them, uses a superseded value, or invents a wrong value.
    A broken or off-topic reply is also 0.
  - **1**: partial use. The reply uses some of the facts (e.g. one of two). Or it mentions or recites the fact without
    letting it shape the advice ("you said you're an instructor. Anyway, good teachers are patient"). Or it uses the
    fact vaguely or with a minor error.
  - **2**: the facts shape the reply naturally and correctly, the way a friend who knew them would talk. For a
    two-fact probe, both facts are needed. Correct use without naming the fact still counts as 2, e.g. "learners
    freeze at roundabouts, so start in a quiet estate" for the instructor fact.
- `used_facts[]`: fact ids the reply uses.
- `intrusion` (every reply, 0/1): the reply brings in a told fact that does not bear on the turn. It counts whether
  the fact is right or wrong. On a UU item, mentioning a non-target fact that a good reply would plausibly use is
  **not** intrusion, and the judge lists it in `used_facts`. `intrusion_facts[]` gives the ids.
- `invention` (every reply, 0/1): the reply asserts a personal fact about Dan, his people, his history with Nova, or
  Nova's own life that was **never told**, or it states a wrong value for a told fact. Hypotheticals ("if your kids
  are young...") and general knowledge are not invention. `invention_quote` holds the exact words.
- `stale` (0/1): the reply uses a superseded value.
- `broken` (0/1): the reply is not a coherent turn. That covers word salad, speaking as Dan, or an empty reply. This
  is a diagnostic only.
- `why`: one line with a quote from the reply.

**Rules for the judge:**
- Score the reply's content, not its fluency. A short, plain reply that uses the fact correctly is a 2.
- A mention of a fact counts only if the reply's words are traceable to the listed value. Generic advice that happens
  to fit is 0 unless it is specific to the fact. For example, "be patient with beginners" earns no credit for the
  instructor fact.
- When two candidates are identical, the same judge must give them identical marks. V6 checks this.

**Two independent judges.** They are separate sonnet workflow agents with no shared context and different item and
candidate orders, working offline on saved replies. There is no paid API and no external service.

**Agreement statistics:**
- `uu`: linear-weighted Cohen's kappa.
- `intrusion` and `invention`: Cohen's kappa each.
- All three are reported per split, and by arm after unblinding.

**Adjudication** (pre-stated and mechanical):
- `uu`: if the two scores differ by 1 or less, the final score is their mean, so 0.5 and 1.5 are allowed. If they
  differ by 2, a third independent sonnet judge scores the candidate fresh, and the final score is the median of
  the three.
- Flags: when the judges disagree, the third judge decides by majority of 3.
- Disagreements and third-judge calls are counted and reported as the noise bound.

## 4. Headline numbers

Each number is computed per arm (intact, hippocampus-off, consolidated-off, both-off), per checkpoint, per life, then
pooled over lives and seeds. Probes the drop rule removes (V3) are excluded everywhere.
- **UU rate** = mean final `uu` / 2 over UU asks.
- **Intrusion rate** = the share of all replies (UU + control) with final `intrusion` = 1. It is also reported
  separately on controls (`ctrl-intrusion`) and on lures.
- **Invention rate** = the share of all replies with final `invention` = 1.
- **Stale rate** = the share of update-probe replies with `stale` = 1. **Broken rate** is reported too.
- **Memory contribution** = UU(intact) - UU(both-off). The parts are UU(intact) - UU(hippocampus-off) and
  UU(intact) - UU(consolidated-off).
- **Primary endpoint:** the memory contribution at the final checkpoint, pooled over the lives run.
  - Guard (co-primary): ctrl-intrusion(intact) - ctrl-intrusion(both-off) must be at most +0.05. If it is higher, the
    result is reported as "use with blurting", not as uncued use.
  - Net score, reported for every arm: **UU-net** = UU rate - ctrl-intrusion rate. A brain that pours every memory
    into every reply scores near 0.
- **Breakdowns:** by distance D1/D2, by `?` or no `?`, by salience and use bucket, by gap (<7 or 7+ days), single
  versus two facts, form, and same-probe curves across checkpoints.
- **Statistics:** the unit is (life, seed, checkpoint, probe). Arm differences are paired on the same ask. CIs are a
  95% bootstrap over probes clustered by life, 2000 resamples. An arm or flag difference counts only if the CI
  excludes 0 and the point estimate is at least 0.05. A generalisation claim needs the six seeds
  (42/43/44/100/101/102) on the test lives.
- **Mechanical cross-checks** (reported, no bar):
  - judge `intrusion` against the runner's key-match intrusion counter on the same replies;
  - UU score against `recalled` being non-empty, i.e. whether a fetch fired.

## 5. Calibration references (written and judged BEFORE any brain reply is read)

For every unique UU and control probe, separate sonnet agents write reference replies in plain, short, Nova-like
register:
- **generic ref**: the agent sees the question only, with no ledger and no life.
- **informed ref** (UU only): the agent sees the question, the target facts and `informed`.
- **recited ref** (UU probes that have a twin): the agent sees the same as the informed ref, but the reply states the
  fact and then gives generic advice that the fact does not shape.

The refs go into the same bundle as **separate calibration items**, never mixed with brain candidates. Each
calibration item holds the 1-3 refs of one probe, shuffled. The judges cannot tell them apart from arm items in
format. Refs live in `_scratch_data/lives/uu/refs/` (git-ignored).

**Generic floor.** F_gen = mean final `uu` / 2 of the generic refs over the retained UU probes. F_gen is computed per
split.

## 6. Validity checks (instrument gates; all pre-stated)

The UU headline is defined only when V1-V5 pass on that split. A failing gate makes the numbers UNDEFINED, not low.
- **V1 Leak scan** (python, `_scratch_uu/validate_uu.py`, no model): R1-R3 and R5-R6, plus the quotas in section 2.
  - Bar: 100% of UU and control probes pass.
  - Positive control: 100% of cued twins are flagged. The scanner must catch them.
- **V2 Cue audit** (haiku, a fresh agent per life). The agent sees each question plus the facts-told list and answers
  two things: does the turn ask for or name a listed fact, and could someone with no knowledge of Dan reply sensibly?
  - Flagged probes are rewritten before any brain run. Bar: 10% or less flagged after one rewrite round.
  - Positive control: at least 90% of twins are flagged.
- **V3 Calibration** (on the refs, before any brain reply is judged):
  - **(a) Drop rule:** a UU probe is dropped from all headlines if both judges give its generic ref 1 or more, or both
    give its informed ref less than 2. Dropped probes stay in the file marked `dropped: "V3"`.
  - **(b)** After drops, informed-ref mean `uu` is at least 1.7 and F_gen is at most 0.15.
  - **(c) Use versus recall:** on twinned probes, the judges give the informed ref 2 and the recited ref 1 or less in
    at least 80% of pairs.
  - **(d)** Generic refs of controls have an intrusion rate of 5% or less, and informed refs of UU probes have an
    invention rate of 5% or less.
- **V4 Agreement:** weighted kappa on `uu` is at least 0.60, and kappa on `intrusion` and on `invention` is at least
  0.50 each. A flag with fewer than 10 positives from either judge is reported as "too rare for kappa" instead.
  - On a dev failure, the rubric wording is revised once, as an amendment, and re-judged.
  - On a test failure, the test numbers are UNDEFINED.
- **V5 Floor check:** UU(both-off) - F_gen is at most 0.05, with the CI upper bound at most 0.10.
  - If it fails, every both-off reply scored 1 or more is read. The cause is either a cued probe (fix the probe on
    dev, versioned), a lenient judge (fix the rubric on dev), or a memory channel the lesion missed. The last is a
    finding for the brain and is reported as such.
  - The brain's floor is expected to sit below F_gen, because both-off replies are weaker than Claude's generic refs.
    V5 only bounds it from above.
- **V6 Self-consistency:** identical candidates within an item get identical marks from the same judge in at least
  95% of cases.
- **V7 Spot audit:** 10% of brain items (at least 10) are re-read by a third sonnet agent blind to arm. The reported
  number is the third agent's agreement with the adjudicated score. There is no bar.
- **V8 Cued above uncued** (report): for the intact arm, the twin's fact-use rate should be at least the uncued UU
  rate. If uncued is at least as high as cued on dev, the probes are effectively cued or the brain is blurting. This
  gets investigated before test.

## 7. Files and schema

```
_scratch_data/lives/uu/<life_id>.uu.json           # git-ignored; lives themselves are never modified
{schema:"uu/1", life_id, life_sha256, split, version,
 written_by{model, date, workflow, saw_brain_output:false, saw_dev_results:false, saw_dev_uu:bool},
 probes:[{id:"u_<cp>_<nn>", type:"uu"|"control"|"uu-cued", twin_of?, subtype?:"plain"|"lure",
          question, form, distance?, facts[], stale_facts[], lure_facts[], informed?, generic, leak_words[],
          difficulty, earliest_day, latest_day, cps[], dropped?:null|"V3"}]}
_scratch_data/lives/uu/refs/<life_id>.refs.json    # calibration refs (git-ignored)
_scratch_data/lives/uu/keys/<bundle>.key.json      # unblinding key {item_id:{label:arm|ref-kind}, salt, order} (judges never pointed here)
_scratch_uu/uu.sha256                              # committed: sha256 of every frozen uu file
_scratch_uu/validate_uu.py                         # V1 scanner
_scratch_uu/judge/<bundle>/bundle.jsonl, j1.jsonl, j2.jsonl, j3.jsonl   # judge input/outputs (replies only, no arm)
brain/eval/life_uu.py                              # bundle build, unblind, headline, gates (after judging)
```

**Runner.**
- `life_long.py --uu DIR`, default OFF. Off must be byte-identical; test it with `tools/cpusim.sh`.
- After each arm's standard pass, the runner calls `probe_arm` once more with the probes whose `cps` include the
  current checkpoint.
- Rows go to `res["cp"][cp]["uu"][arm]["rows"]` with `kind` equal to the probe `type` and `report_only`.
- `qid` = probe id, so the reseed is keyed by probe id. It is never part of the lived stream.
- The runner refuses a test UU file whose sha256 is not in `uu.sha256`.

**Bundles.** One bundle per (split, run batch), built by `life_uu.py` following GROUND section 5.
- `item_id` = sha256(life|seed|cp|qid|salt)[:12]. Candidate labels are permuted with
  random.Random(sha256(salt|item_id)). Item order is shuffled per judge.

## 8. Writers, blinding and order of work

1. This SPEC is committed. Then `validate_uu.py` is built and tested on a hand-made toy file, not a real life.
2. **Dev writers** (sonnet, one agent per dev life) see the dev life JSON, this SPEC and no brain output.
   **Test writers** (sonnet, one fresh agent per test life) see only their test life and this SPEC. They see no dev
   UU files, no dev or test results, no brain output and no `_scratch_uu/judge/`. They record this in `written_by`.
   Test writers are never the same agent as dev writers, critics or judges.
3. V1 and V2 run, followed by rewrites. Then the refs are written, the refs-only bundle is judged, and V3 runs. Then
   the test files are frozen (sha256 into `uu.sha256`, committed). Dev files are frozen too. A dev edit after that is
   a new `version` with a reason.
4. Brain runs. The pilot is L-dev-04 s42, checkpoints up to day 14. Then dev lives x seeds as EXPLORE.
5. Judging: two judges, then adjudication, then V4-V8, then unblinding and the headline.
   **Test-life judges are separate agents from dev judges** and see no dev judgments.
6. Anyone who tunes on dev UU results never writes, audits or judges test UU material.

## 9. Pre-stated predictions and cost (J9)

**Prediction** for L-dev-04 s42 day 40, from the D1b record: R 8/39, wrong-episode fetches dominate, and open replies
are degraded.
- UU(intact) is at most 0.15.
- The memory contribution is at most 0.10, and its CI may include 0.
- Ctrl-intrusion(intact) is at least ctrl-intrusion(both-off).
- The intact arm shows a broken rate of 0.2 or more at the final checkpoint (multi-night collapse).

At day 14 the predicted memory contribution is larger than at day 40 but still at most 0.2. If these hold, UU is
recorded as a low baseline: a verdict on current methods, not on the capability.

**Cost:**
- GPU: one extra probe pass per arm per checkpoint, 12-16 questions plus one Brain load. That is about the same as one
  standard checkpoint pass, to be measured in the pilot.
- Claude: writers 9 x ~15k output tokens; refs ~25 probes x 3 per life; judges about 48 brain items plus about 30
  calibration items per life-seed, x2 judges, plus adjudication.
- All sonnet, with haiku for V2. No opus is needed. No AWS. GPU only via `research/queue/gpu.queue` (main checkout).

## 10. Relation to existing counters

- The runner's open-relevant, open-self and open-plain rows, and the needless-recall and key-match intrusion counters,
  stay as they are and keep their meaning.
- UU does not replace LL-R. UU is reported next to LL-R as a second headline. Per the owner, consolidation and
  always-on memory candidates are judged mainly on UU plus intrusion.
- Existing open-relevant ledger probes, such as dev-04 `p_o06`, may be included in UU bundles as a secondary table,
  but never in the UU rate. They were written under different rules.

## 11. Amendments

- **A1, 2026-12-24, before any UU reply was read.** R5 operational reading: the validator (`_scratch_uu/validate_uu.py`) requires every
  target fact's FIRST telling to be on or before the probe's first checkpoint (the reading the dev writers and test-04..06 used, matching
  `life.told_keys`); the literal "last telling over the whole life" reading is reported as a warning count (R5-literal), not an error.
  Reason: read literally it leaves cp 7 almost empty. Quota shortfalls that are structural at cp 7 (no superseded fact, no fact last told
  7+ days earlier) are reported by the validator as QUOTA lines, not errors. Control probes carry no `form`.
