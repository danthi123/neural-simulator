# UU (uncued use) ground read, 2026-12-24

Read: brain/eval/life_long.py, life_weekly.py (probe_arm, score_row, summarize), life.py (live_day), _scratch_data/LIFE_SPEC.md,
_scratch_ll/JUDGE_CRITERIA.md, _scratch_blind/blind.py, 9 lives (dev 03/04/05, test 01..06; there is no L-dev-01/02).

## 1. How probes are asked
- Lived phase: one Brain per session day on the trunk home (life.live_day). Within the day the state is CARRIED (one conversation, every
  turn in order, brain replies live). save + close = the night. Next day is a new Brain object (state restored from the trunk, new context).
  In-life probes (placement.in_life) are ordinary Dan turns in that stream; the lived reply is scored (score_lived) and is trunk-only (no arms).
- Checkpoint phase (after the night of the checkpoint day): per arm, copytree of the slept trunk -> new Brain(lock=True), set_lesions
  (intact: none; hippocampus-off: h; consolidated-off = LW "adapters-off": c; both-off: both + default stack explicitly off via stack_off),
  FREEZE_USE. Per question: _fresh (state back to birth, reply history cleared) -> _reseed_q(seed, qid) -> _snapshot -> b.hear(text) -> _restore
  (no episode committed, strengths/uses restored). So every checkpoint question is a FRESH SESSION on the same slept store; no carried
  state between questions. Question order is shuffled per (seed, cp) (random.Random(seed*7919+cp)). Clock pinned to morning after cp (_CpSim).
- Arms share one trunk (same lived history); only lesions differ. Replies of the lived days are intact-only.

## 2. How replies are saved
- <out>.json: res["cp"][str(day)]["arms"][arm]["rows"] = per row {qid, kind, wall, you, brain, recalled, item, pos, meta{...}, + marks}; also
  res["questions"] list (no replies), res["lived"][i]["rows"] (every lived turn: you, brain, recalled, tid), res["inlife_rows"], res["nights"].
  Atomic rewrite after every arm and day. <out>.md is a render (checkpoint probe sections omit filler rows).
- recalled = the episode text(s) the hippocampus fetched into the reply (info["recalled"]), or None.

## 3. Existing definitions (life_weekly.score_row / summarize, life_long.score_q)
- open-relevant / open-self / open-plain: kind from probe subtype (life_long._kind). Spec s5: relevant = "a good reply could use known facts";
  relevant_keys exempt from intrusion for that probe. Open probes have NO expect_keys: nothing scores use. Open rows are excluded from LL-R.
- intrusion = any told key (keys_told up to cp, minus identity dan/nova, minus common_key facts, minus words in the question,
  minus the probe's relevant_keys) appears in the reply (word-start match). stock_leak = canned leak needles (life_leak.permanent_replies).
  open_error = intrusion or stock_leak (feeds LL-E). needless = rec is not None (the hippocampus fetched anything on an open prompt;
  this is recall-fired, not recall-wrong). Summary keys: E_open, open_intrusion, open_stock_leak, needless_recall.
- Note the perverse incentive: on an open-relevant probe a reply that uses a told fact NOT in relevant_keys counts as intrusion; one that uses
  relevant_keys is silently neutral. Nothing rewards use.

Counts of open probes per life (in_life / checkpoint-placed; checkpoint asks per cp = open-probes live at that cp, relevant in brackets):
| life | open | in_life (self/plain/rel) | checkpoint-placed (self/plain/rel) | asks per cp (relevant) |
|---|---|---|---|---|
| dev-03 | 10 | 2/2/2 | 2/1/1 | 7:1(0) 14:2(0) 22:3(1) 30:4(1) |
| dev-04 | 11 | 2/3/2 | 2/1/1 | 7:1(0) 14:2(0) 25:3(1) 40:4(1) |
| dev-05 | 10 | 2/2/2 | 2/1/1 | 7:1(0) 14:2(0) 21:3(1) 28:4(1) |
| test-01 | 12 | 2/4/2 | 2/0/2 | 1,2,3,4 with 0,1,2,2 relevant |
| test-02 | 11 | 2/4/2 | 2/0/1 | 1,1,2,3 with 0,0,1,1 |
| test-03 | 10 | 2/3/2 | 2/0/1 | 1,1,2,3 with 0,0,1,1 |
| test-04 | 12 | 2/4/2 | 2/0/2 | 1,2,3,4 with 0,1,2,2 |
| test-05 | 10 | 2/3/2 | 0/0/3 | 1,1,2,3 with 1,1,2,3 |
| test-06 | 12 | 2/4/2 | 2/0/2 | 1,2,3,4 with 0,1,2,2 |
So at most 0-3 relevant open probes per checkpoint per life (dev: 1 at the last two checkpoints), 3-4 in-life relevant per life asked once each.
Far too few for a rate; the example is dev-04 p_o06 "any tips for my first week teaching learners?" (cp 25, 40; relevant_keys part three, instructor).

## 4. Where --uu hooks in cheaply (all default OFF)
- life_long.py only; no change to life_weekly. Add --uu DIR (default None). With it None, no branch executes, so res and JSON stay byte-identical.
- Load <DIR>/<life_id>.uu.json (new file; life files untouched). Each UU probe: {id, question, cp_ok (list or true), earliest_day, facts[],
  expect_use_keys[] (a fact the reply COULD use), lure_keys[] (told but irrelevant), kind: relevant|neutral|control}.
- In run(), after the existing `for arm in arms:` standard probe_arm, append UU questions in the SAME arm Brain? probe_arm opens/closes the Brain
  itself, so cheapest: a second call LW.probe_arm(trunk, cortex, arm, uu_qs, uu_ctx, _CpSim, seed, brain_kw, work) with kind "uu" rows, stored at
  res["cp"][cp]["uu"][arm] (a NEW key, written only when --uu is on). Costs one extra copytree + Brain load per arm per cp (~ the same as a
  normal probe pass; cheap for 5-20 questions). Per-question reseed is by qid, so the standard rows' replies are unaffected either way.
- score_row must tolerate kind "uu": mirror the existing same_session/status pattern (row["report_only"]=True, kind="uu") so summarize never counts it;
  keep a pass-through of recalled and fetch info. Judge scoring happens offline, not in the runner.
- Lived (in-life) UU probes would go in the schedule as extra Dan turns and CHANGE the lived stream: do NOT do this in v1 (would alter the life and
  the trunk). Checkpoint-only UU, plus optionally in-life probes already in the life (open-relevant, lived replies, intact only).
- Smoke: bash tools/cpusim.sh <gb> -- python -m brain.eval.life_long ... --max-days 3 --smoke-fill 4 with and without --uu; diff JSON minus the new key.
- GPU: research/queue/gpu.queue does not exist in this worktree (check the main checkout for the live queue before inserting a job).

## 5. Blind judge bundle
Precedent _scratch_blind/blind.py: per seed, hash(seed)%2 decides which of two transcripts is "A"; key written to key.json; judge reads A/B text only.
Build for UU:
1. Collect, per (life, seed, cp, uu probe), the replies of every arm from the saved JSON (res["cp"][cp]["uu"][arm]["rows"]) plus, optionally, the
   standard open-relevant rows already saved (arm rows with kind open-relevant).
2. Item = {item_id (opaque hash of life|seed|cp|qid|salt), question, candidates:[{label, reply}]}. Labels are a random permutation of
   C1..Cn drawn from random.Random(sha256(salt|item)); identical replies across arms are kept as separate candidates (judge not told).
   Strip `recalled`, `fetch`, `meta`, arm name, pos, timing, any "_tags" markers; scan replies for arm-revealing strings (none expected; stock leaks are content).
3. Judge context (identical for all candidates): the question and the ledger facts told on or before cp (text of the telling turns, not keys, not
   arm), so the judge can tell whether a reply used an available, relevant fact vs invented one. Never the other arms' scores.
4. Write two files: bundle.jsonl (judge input, items order shuffled with the same salt) and key.json {item_id: {label: arm}, salt, seed, order}
   stored apart (outside the judge's dir; readers must not see it). Judge outputs per candidate: uses_known_fact (y/n + which fact), appropriate (y/n),
   invented_or_wrong (y/n), pushy_recall (y/n, naming facts the question did not call for). Unblinding = join on item_id after all judgments are written.
5. Test lives: UU probe writers get no dev results; judges of test lives are separate agents from the dev judge; bundle includes only replies.
Use sonnet/haiku workflow agents (offline, on saved replies, no paid API). Two judges per item + a disagreement count to bound noise.
