# Read-out mechanism read (2027-01-01, read-only; no model loaded, JSON and code only)

Data: ON arm L-dev-04, six seeds (_scratch_data/lives/runs/d1s/*_on_s{43,44,100,101,102}.json, d1b/*_on_s42.json).
3-day comparison: brain.eval.life_weekly, six seeds, _scratch_mw/armR/off_dev_s*.json (default stack, reader off);
also brain.eval.weekly (conversation test), weekly_off_s*.md.ir.json.
Analysis scripts: session scratchpad g.py, h.py, k.py (not kept in the tree).

## 1. How a recalled episode reaches the reply
- The recalled TEXT is never in the token context. The prompt is `User: {text}\n\nAssistant:` (brain/brain.py:2181);
  info["recalled"] is a log field.
- The episode is a matrix-memory delta added to the current state: state + 4.0 * delta
  (brain/brain.py:1963; brain/hippocampus.py:41 GAIN, :321 reinstate). The delta is taken from the birth base.
- In life the current state is the carried conversation of that day (a new Brain starts at birth, brain.py:1666, and
  every exchange is committed into self.state). At checkpoints every question starts from a fresh state.
- hwq_led: a lived winner sets the slept-adapter gain to 0.5 for this read and reply (brain.py:2008). The
  recalled episode selects nothing inside the adapter; the gain is global to the adapter.
- Adapters are cumulative, not per night: each night replays all non-silent episodes (brain.py:3853, :2924).

## 2. inner_recollection (mode blend) and B*
- Dispatch brain.py:1858; _blend_turn :2352. Gate _blend_gate :2338: on a "?" turn, take the top 8 episodes by raw key
  similarity (not the HWQ winner), reinstate each (x4) into the BIRTH state of the pretrained cortex, greedy 12 tokens,
  rho = per-token log-likelihood gain of that answer with vs without the trace (recollection.py:60-76). Fire if max rho >= 0.873
  (recollection.py:25).
- Not fired (:2366): exactly the switch-off turn.
- Fired: pass 1 = the native turn, silent = DRAFT. The frozen cortex reads the DRAFT TEXT (not the episode) into a
  delta (:2391, _ir_read :2271), and the reply is logits_slept + 1.0 * [logp frozen(+0.5*draft delta) - logp frozen]
  (brain/blend.py:51, :113). The blend therefore only re-voices the draft; it carries no episode content beyond what the
  draft already said. It is not a read-out mechanism.

## 3. Gate statistics
| set | reads | median rho | p90 | max | fired |
|---|---|---|---|---|---|
| long life, checkpoint intact (d7-40) | 510 | 0.110 | 0.271 | 1.109 | 4 |
| long life, lived turns | 150 | 0.159 | 0.319 | 0.435 | 0 |
| long life, in-life R probes | 78 | 0.150 | 0.295 | 0.435 | 0 |
| life_weekly intact probes | 169 | 0.76 | 1.39 | 2.22 | 77 |
| life_weekly R probes (direct+reworded) | 90 | 1.09 | | | 67 |
| brain.eval.weekly | 54 | 1.08 | 1.46 | 1.46 | 36 |
- All 4 long-life fires: one probe (p_d02, day 14), seeds 43/44/100/102. Days 25 and 40: 0 of 414.
- In-life R: rho med 0.154 when the recalled episode lacks the key; 0.104 "other reply", 0.281 "said", 0.159 "abstain".
  Day-40 right-episode rho med 0.165 vs wrong 0.122. No lower bar separates these (only 6/78 in-life reach 0.3).
- rho reads the birth base, so it is blind to the carried state and adapters (intact and consolidated-off are identical).
- Lowering the bar would not help much: a fire only re-voices the draft (section 2). In life_weekly 46/77 fired probe
  replies had at least one argmax flip and 30/77 equal the draft exactly; in brain.eval.weekly 18/214 reply tokens flipped.
- life_weekly right-episode rows: correct when fired 62/68 (adapters-off 63/68), when not fired 15/24 (11/24). This is
  confounded (rho is high exactly where the trace already reads out), so it is not evidence that the blend causes it.
- Why rho is low in the long life: the trace barely changes the frozen cortex's greedy answer to the question. Likely
  cause (inference, not tested): long narrative tellings (in-life median 110 chars) and oblique questions, vs weekly's
  one short fact and a direct question. Bar fitted 12-04 on short-life dev homes s10-12 (commit 9a37c0e65; blend
  added 12-17 2e8d568a3; default 12-18 cf8cfbed2).

## 4. Read-out when the right episode is in hand (right_episode / key in recalled)
| set | intact | consolidated-off (adapters off) |
|---|---|---|
| checkpoint d14 | 10/18 | 11/18 |
| checkpoint d25 | 12/18 | 4/18 |
| checkpoint d40 | 6/42 | 10/42 |
| in-life | 6/36 | n/a |
- Checkpoint by kind (right episode, all days): R-direct intact 19/36, cons-off 14/36; R-reworded intact 9/42, 11/42.
- In-life by kind: R-direct 6/30, R-reworded 0/6.
- Consolidated-off (fresh birth state + exact stored delta, which never changes) also fails mostly. So overwritten
  adapters cannot be the whole story: the state-delta channel itself transmits the fact weakly for these episodes.
- At d40 intact < consolidated-off on right-episode rows (6 vs 10 of 42): the gain-0.5 adapters do not help read-out
  there and may compete with the trace (small n, not a tested lesion of gain alone). Yet overall d40 intact R 44/234 vs
  cons-off 32 and hip-off 20, so adapters add on rows where the episode is wrong or absent.
- Checkpoint day mixes different probe sets, so the d14 -> d40 fall is not a clean age effect.

## 5. 3-day life_weekly vs 40-day long life in this path
| | life_weekly | long life |
|---|---|---|
| episodes | 9 at night 1, 17 + 8 pending at night 2 | 205 at day 40 |
| sleeping nights | 2 | 29 |
| night steps | 480 | 480 (about 2.3 draws per episode per night) |
| HWQ candidates | at most a few tens | n_cand 84 (d14), 154 (d25), 205 (d40) |
| episode / question | short fact (median 39 chars), direct question | narrative telling (about 110 chars), oblique question |
| B* median rho / fire rate | 0.76 / 77 of 169 | 0.11 / 4 of 510 |
| right-episode read-out, intact | 77/92 | 28/78 (checkpoints), 6/36 (in-life) |
| state at probe | fresh per question | fresh at checkpoints; carried day conversation in life |

## Untested hypotheses for the next step
1. State-delta read-out weakens with telling length/narrative (one vector for a whole sentence stream). Test: offline
   greedy answer from birth + 4*delta, by episode length, same fact shortened.
2. Carried conversation state competes with the added delta in life (in-life 6/36 vs checkpoint R-direct 19/36, but
   different probe sets). Test: same in-life cue from a fresh state vs the carried state.
3. The episode never enters as tokens; a token-level reactivation (the brain re-reading its own trace) is a different
   channel from any gain or LoRA change. That needs a check against the "memory returns as state, never text" rule
   (brain.py:1825).
