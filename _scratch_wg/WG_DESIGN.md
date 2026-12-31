# WG design: held-out test of a recall winner rule (encoding-reactivation guard, ERG). 2026-12-31

Design only. Written before any held-out data was scored and before any ERG number exists. Bars: `WG_BARS.md` (same commit).
Inputs read: `_scratch_wn/WN_DIAG.md`, `WN_RECORD.md`, `WN_DESIGN.md`, `WN_BARS.md`, `OFFLINE_RESULT.md`, `wn_offline.py`,
`classify.py`, `reader.py`, `off/rbench.json`, `off/bars.out`, `brain/recall_choice.py`, `2026-12-23-lived-learning-round.md`
(r1_math2 corefer_supersede KILL), `2026-12-23-lived-learning-plan.md` (test-life rule), `_scratch_dn/six/`.
Record check: `bash tools/before_you_build.sh "hippocampus episode winner selection argmax recency update guard supersession"`
(no hit addresses the choice rule; the record is in git log and the files above).
No GPU was used, no model weights were loaded and nothing was queued by this design.

## 1. What the record already decides (before any new number)
1. **kap 0.25 cannot reach GO.** WN's own offline file `_scratch_wn/off/rbench.json` already holds it on the 8 rbench
   trunks: TOP1 .783 (production .958), U-NEW 24/48 (production 45), OLD-ERR 24 (production 0). Plain argmax is the same
   (TOP1 .800, U-NEW 24/48, OLD-ERR 24). On the short-store update bench, a narrower tie or no tie throws away half of the
   restated updates. Any rule without an update guard fails an O5-style bar on data that exists today. So kap 0.25 and
   argmax are reported as reference columns only; neither is a candidate. (Their LL-R gains, 192 and 201 of 406, are
   in-sample and come with this known update loss.)
2. **Assembly links (RGR) are too sparse on long stores** (NULL: partner in G on 36/406 rows, O2/O4/O6b fail). A guard
   must link many more update pairs than mutual nearest neighbours over the whole store do.
3. **Write-side supersession has failed several times** (L1 supersede-at-write, supersession gain, assembly replay
   priority, corefer_supersede r1_math2, r2_hip2 rejected): the detectors fired on siblings and non-update re-mentions
   (corefer Step 0: non-update tellings linked 5-7 of 11). That is the main risk for the rule below, and its first
   falsifier (F1).
4. Seeds do not give independent choice data on the same life script (WN_RECORD 1: identical winners on s42 and s102).
   The independent units for a choice bar are LIFE SCRIPTS. Every LL-R row in WN's 406 comes from L-dev-03/04/05.

## 2. The candidate (one; the task allows two, the second slot is left empty on purpose)
**ERG = argmax plus an encoding-reactivation guard.** Reconsolidation needs the old trace to be retrieved by the new
experience. The hippocampus here can retrieve at encoding: when lived episode n is stored, the brain's own HWQ choice is
run once with n's heard part as the cue, over the episodes stored before n. Its argmax (if it fires, z >= Z0) is
`react(n)`, the trace n reactivated. That is one edge per stored lived episode, n -> react(n). No text rule, no English
template, no new constant: Z0 = 2.0 and KAP = 1.0 are production's, and the score is production's `decide`.

At a question turn (production's statistics and scores, unchanged):
1. Rule D does not fire (z(best) < Z0): abstain, exactly as now. Abstentions are never touched.
2. Rule D fires: b = the pooled argmax; G = rule D's near set (s >= s_b - KAP * MAD, KAP = 1.0, as now).
3. Winner = `recall_choice.chain_head(eps, b, G)` with each episode's `supersedes = [{"idx": react(n)}]`: from b, move to
   the newest episode in G whose edge points at the current one, and repeat. With no such edge in G, the winner is b.

So a newer near-tie wins only if, when it was stored, it reactivated the trace that the cue now prefers (an update
reconsolidates the old trace); a later mention that reactivated some other episode no longer takes the tie.
Identities: ERG = argmax when no lived episode has an edge into G; ERG = rule D when every newer member of G has an
edge chain to b. The chain rule is the existing `chain_head` (reused verbatim). What is new is only the edge source:
the brain's own retrieval at the moment of encoding, not a co-reference detector and not a symmetric assembly test.

Difference from corefer_supersede (r1_math2, KILL): that switch kept rule D's winner unless a chain existed (base = rule
D) and its edges came from a co-reference detector in the re-mention family; its lever never moved a pick in the life.
ERG's base is argmax and its edges are HWQ retrievals. Difference from RGR: RGR needed b and n to be mutual nearest
neighbours across the whole store; ERG needs only that n, at its own encoding, retrieved b as top-1.

Prior art (training knowledge, no downloads): reconsolidation on retrieval (Nader 2000; Lee 2009 prediction-error
gating), memory systems that overwrite on write-time similarity (MemoryBank / Mem0-style update-or-add, version chains).
The write-time "is this an update of a stored item" decision is industry plumbing; it is used here only as plumbing for
the behaviour (the right memory shapes the reply). Novelty by behaviour: none claimed.

Expected (predictions, not bars): dev in-sample good 185-200 of 406; superseded picks 8-11; rbench U-NEW 45-48 (restated
updates such as "now I drive a green Fiat" should retrieve "I drive a red Volvo" at encoding). Main risk (F1): hub
chatter ("dad came in from the shed going on about mabli") retrieves the very telling it later beats, so ERG keeps rule
D's error on many (b) rows. Second risk: indirect updates ("Portrush is off, it's Newcastle instead") retrieve the old
plan less often than restatements do.

## 3. Held-out inventory (what exists, what can be scored, at what cost)
"Used" = the row set WN used to pick kap / argmax (the 406 rows) or rbench (where HWQ itself was tuned).

| # | set | status | life scripts | used? | scorable now with NO weights | needs |
|---|---|---|---|---|---|---|
| 1 | WN 406 rows: D s42/s102 L-dev-03/04/05 cp7/14; d1s L-dev-04 s43/44/100/101 cp<=40; d1b s42 L-dev-03/04 | stores + run JSONs local | 3 | YES (in-sample) | ERG from the row cache `_scratch_wn/cache/rows` (3155 files, 563 MB): episode rows, heard prefixes and cues are all cached, so Stage 0 runs with the reader's model load disabled | 0 GPU; about 5 CPU-min |
| 2 | rbench 8 dumps `brain/experiments/results/rbench/*.pt` | local | weekly-life trunks | YES (HWQ tuned there) | ERG from the dumps (episode, heard-only and cue rows are in the dump) | 0 GPU; about 3 CPU-min |
| 3 | six D s101 L-dev-04 (`_scratch_dn/six/res/D_L-dev-04_s101.json`, `brain_data/_six_D_L-dev-04_s101`) | complete | L-dev-04 | no (new seed), but same probes as #1 | production and plain argmax only: the run record has `chosen` and `argmax` per row, the store has the texts | ERG/kap need rows: trunc9 CPU reader about 3 CPU-min (weights on CPU) or a GPU dump |
| 4 | six D s101 L-dev-05 | running now (started 15:52) | L-dev-05 | as #3 | as #3 once written | as #3 |
| 5 | six D s101 L-dev-03 | stopped at day 4 (12:54), no checkpoint rows | - | - | nothing | rerun (about 30 GPU-min) |
| 6 | six D / DV s43 L-dev-03 (AWS) | run JSONs only, no store pulled | L-dev-03 | as #3 | production text only (the record carries the winner text, the argmax only as an index) | the AWS store, or a rerun |
| 7 | d1s L-dev-04 s102 on/off | queued (`research/queue/gpu.queue`, 2 lines) | L-dev-04 | as #3; adds cp22-40 long stores | after it runs: production + argmax from the record | rows as #3 |
| 8 | seed-42 dev arms DV/DC/MX/cs/mg/rm (`_scratch_dn/res_dd`, `res_dr`, `res_arm_mx`, ...) | local | L-dev-03/04/05 | same seed, same probes | production + argmax from records | duplicates #1 (same script, same seed); report only, never a bar |
| 9 | life_weekly test2 / test3u lives (`_scratch_cf/test3u/lives/`: 12 t3base + 12 t3asm, 6 seeds x 2 sleep seeds; `_lw5_t2*`) | local, records carry `argmax` | short update banks, not rbench's | HWQ not tuned there | production + argmax OLD-ERR from records (argmax's update loss can be re-read on held-out update banks with no weights) | ERG needs heard rows: rbench-style GPU dump about 1-2 min per trunk, or trunc9 CPU |
| 10 | **L-dev-01 (pilot1), L-dev-02 (pilot2)** | scripts only; never lived past a 3-day pre-HWQ smoke | 2 new | NO | nothing | 2 GPU lives, 14 days, intact arm only: about 30 min each |
| 11 | **L-test-01..06** (frozen test lives, plan: one per seed 42/43/44/100/101/102) | scripts only; never lived | 6 new | NO | nothing | 6 GPU lives, 14 days, intact arm only: 8-13 sessions each, about 25-40 min each, about 3 h total |

Only #10 and #11 are held out in the sense that matters (new life scripts: new people, new probes, new stores). #3-#9
are new runs on old scripts or short update banks; they are secondary and report-only, except #2 (and #9 for argmax) as
update no-regression checks.

Weights rule: scoring ERG on any new store needs layer-8 rows of its texts. `_scratch_wn/reader.py` builds them on CPU
from the 1.5B cut to blocks 0..8: that IS a cortex weight load (on CPU), so it is not done while the current session
rule forbids it. Two routes, the orchestrator picks: (a) `tools/cpusim.sh 6 -- ... reader.py` replay after the rule is
lifted (about 2-3 CPU-min per 14-day store, about 25 CPU-min for the 8 held-out lives); (b) a GPU line that dumps the rows
(about 2 min per store with the model already loaded). Stage 0 and rbench need neither.

Test-life rule (lived-learning plan: "Test lives are used only for CONFIRM"): the rule and the bars are fixed here
before any held-out data, so the L-test read is a confirm-grade read of a frozen rule. The D lives (default stack,
no switch) are also the OFF arm for any later live check on these scripts. No `--uu`: the frozen test UU keys are not
asked and stay unread. Checkpoints after day 14 stay unread.

## 4. Order of work (each step gated by `WG_BARS.md`)
1. **Stage 0 (dev, in-sample, CPU, minutes):** `_scratch_wg/wg_offline.py` (new, about 150 lines; imports
   `classify.replay`, `wn_offline.near_set`, `recall_choice.decide/chain_head`). `reader.Read` runs with an env guard
   `WG_CACHE_ONLY=1` that makes `_load()` raise, so a model load is impossible; any uncached text = VOID.
   - react(n) for each lived episode of each (run, cp) store: `decide(S, full[:n], created[:n], cand=range(n), Xq=heard
     rows of n, text=heard of n)`; react(n) = info["argmax"] if z >= Z0, else no edge. Heard rows = the prefix slice of
     n's cached full rows (`classify.replay`'s `honly`). S = the probe-time statistics (approximation, see section 6).
   - ERG winner per row, beside prod / argmax / kap0.25 / RGR columns. rbench: the same on each dump, with the dump's
     heard-only rows and the bench statistics space (`S1Space`).
   - Commands (worktree root):
     ```
     cd /home/dant123/Projects/sim/_scratch/wt-mixday && mkdir -p _scratch_wg/s0
     WG_CACHE_ONLY=1 bash tools/cpusim.sh 6 -- /home/dant123/Projects/sim/.venv/bin/python -u _scratch_wg/wg_offline.py --part dev    --out _scratch_wg/s0/dev.json    > _scratch_wg/s0/dev.log 2>&1
     WG_CACHE_ONLY=1 bash tools/cpusim.sh 6 -- /home/dant123/Projects/sim/.venv/bin/python -u _scratch_wg/wg_offline.py --part rbench --out _scratch_wg/s0/rbench.json > _scratch_wg/s0/rbench.log 2>&1
     /home/dant123/Projects/sim/.venv/bin/python -I _scratch_wg/wg_bars.py s0 _scratch_wg/s0/dev.json _scratch_wg/s0/rbench.json
     ```
2. **Stage H (held-out), only after Stage 0 = PASS-TO-HELD-OUT.** Queue the 8 D lives (lines below; appended under the
   queue lock after a backup, printed first). H-a = L-dev-01/02 first (about 1 h). Early stop (pre-written): if after H-a
   ERG's unique-probe net is < 0 on both scripts, the L-test lines are removed from the queue unrun and the label is NULL
   (predicted to fail; no test life spent). Otherwise H-b = L-test-01..06 (about 3 h). Then the row replay (route a or b
   above) and `wg_bars.py held`.
   Expanded queue lines (NOT appended by this design):
   ```
   cd /home/dant123/Projects/sim/_scratch/wt-mixday && mkdir -p _scratch_wg/lives && bash tools/mem_ok.sh 16 && bash tools/memcap.sh 16 -- /home/dant123/Projects/sim/.venv/bin/python -u -m brain.eval.life_long --device cuda --model 1.5b --seed 42 --life _scratch_data/lives/pilot1.json --max-days 14 --arms intact --homes brain_data/_wg_D_L-dev-01_s42 --out _scratch_wg/lives/D_L-dev-01_s42 > _scratch_wg/lives/D_L-dev-01_s42.log 2>&1
   cd /home/dant123/Projects/sim/_scratch/wt-mixday && mkdir -p _scratch_wg/lives && bash tools/mem_ok.sh 16 && bash tools/memcap.sh 16 -- /home/dant123/Projects/sim/.venv/bin/python -u -m brain.eval.life_long --device cuda --model 1.5b --seed 42 --life _scratch_data/lives/pilot2.json --max-days 14 --arms intact --homes brain_data/_wg_D_L-dev-02_s42 --out _scratch_wg/lives/D_L-dev-02_s42 > _scratch_wg/lives/D_L-dev-02_s42.log 2>&1
   # then, for (L, S) in (01,42) (02,43) (03,44) (04,100) (05,101) (06,102):
   cd /home/dant123/Projects/sim/_scratch/wt-mixday && mkdir -p _scratch_wg/lives && bash tools/mem_ok.sh 16 && bash tools/memcap.sh 16 -- /home/dant123/Projects/sim/.venv/bin/python -u -m brain.eval.life_long --device cuda --model 1.5b --seed S --life _scratch_data/lives/L-test-0L.json --max-days 14 --arms intact --homes brain_data/_wg_D_L-test-0L_sS --out _scratch_wg/lives/D_L-test-0L_sS > _scratch_wg/lives/D_L-test-0L_sS.log 2>&1
   ```
   Before queueing: `sha256sum _scratch_data/lives/L-test-0*.json` recorded in `_scratch_wg/lives/test_sha.txt`; the
   working tree's `brain/` is clean and its commit is stamped in each run JSON (`provenance`).
3. **Live check, only after GO-TO-LIVE** (section 5 and `WG_BARS.md` Stage L).

## 5. After GO-TO-LIVE (build, live check, six-seed plan)
- Switch `Brain(recall_reactivation_guard: bool = False)`, default OFF, byte-identical when off. Needs `recall_choice` in
  ('hwq', 'hwq_led'); otherwise OFF with a recorded reason, as `recall_assembly_tie`. At each lived store (switch on) the
  chooser runs `decide` once with the heard part and saves `react` on the episode (`episodes.json` field, written only
  when on). On a fired choice it applies `chain_head` from b over `react` edges in G. Record (only when on):
  `info["recall_choice"]["erg"] = {argmax, rule_d, winner, path, moved}`. Not a scaffold, no host text. About +60 lines
  in `recall_choice.py` / `hippocampus.py` / `brain.py`.
- Tests `brain/tests/test_recall_reactivation_guard.py`: (1) OFF: meta.json, episodes.json, recall_stats.pt and every
  choose/recall record byte-identical to HEAD on the fixture store (the existing corefer test fixture pattern); (2) rule
  units (no edge -> b; edge into G -> newest linked; chain of 2; abstain untouched; permanent b); (3) live react equals the
  offline react on a fixture life; (4) the offline script's numbers unchanged after the function moves into `brain/`.
- Live check: the 6 L-test lives (seeds as above) with the switch ON, same commit; OFF arm = the Stage H D lives if an
  OFF smoke (L-test-01, `--max-days 2`) on the build commit reproduces their day-1/2 lived replies exactly; otherwise fresh
  OFF lives in the same queue block. Plus the weekly (`brain.eval.weekly --shared-sleep`) ON vs OFF on seeds 42 and 102.
  About 3 h + 0.5 h GPU (3 h more if fresh OFF lives are needed).
- Six-seed plan toward a flip of the recall rule (prereg written before its data, skeptic, land-result): L-dev-03/04/05 x
  42/43/44/100/101/102, 14 days, ON vs OFF same commit, plus the weekly on six seeds; the flip bar uses the LL-R intact sum
  and the weekly identity/recall rows; AWS only for parallel speed within the remaining credit.

## 6. Limits fixed in advance
- Offline ERG uses the probe-time statistics for react(n), not the statistics at n's encoding (the live switch uses the
  latter). The contrast term moves slowly over a life, but this is a real difference; the live check measures it (L0).
- 14-day stores hold about 80-100 episodes, the regime where class (b) dominates (WN_DIAG). Class (c) (> 100 episodes) is
  only in the secondary sets #1 and #7. A held-out pass says nothing about cp > 14.
- ERG fixes at most class (b). (c) 53, (d) 68, (a) 7 rows are out of scope; (e) superseded tellings are its guard.
- Ranking only: offline good rows are winner-good, not reply-good (with a good winner the reply passes about 52%). The
  live check is where replies are read.
- Uncued use: none. This is a cued-recall repair and is not progress on the uncued-use milestone.

## 7. Separate storage item (NOT in this round)
The `_REQUEST` prefix test in `brain/brain.py` `_is_telling` uses `startswith` with no word boundary and drops tellings
that open with a wh-word ("what kind of man eats pickled onions ... at seven in the morning.", "how is my mother going to
line dancing tonight ...") and anything starting "please..." ("Pleased with myself tonight."). It causes class (a), 7
rows (2 probes) at seed 42/102 and 3 more dropped turns on days 1-14. It changes the STORE, not the ranking, so mixing it
in would confound every bar here. It is its own item: word-boundary prefix match, and a wh-opening without "?" that ends
in "." treated as a telling; CPU unit test; default OFF switch or a declared-scaffold fix with a weekly + identity check.
In this round, (a) rows are counted, reported separately, and identical for every column (the store is the same).
