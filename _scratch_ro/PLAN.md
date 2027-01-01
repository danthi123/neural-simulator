# Read-out plan: "right episode recalled, reply does not say it" (2027-01-01, read-only; no model, no GPU used)

Inputs: _scratch_ro/TAXONOMY.md, MECHANISM.md, RECORD.md; ON-arm L-dev-04 jsons (d1s s43/44/100/101/102, d1b s42).
Two extra JSON counts were made for this plan (stdlib only; checkpoint rows are fresh-state, intact arm, R rows whose
recalled text holds a key, n=144):
- Read-out by recalled-telling length: 80-130 chars 50/72 (69%); >130 chars 18/66 (27%).
- Read-out by question length: <7 words 36/54 (67%); 7-8 words 14/48 (29%); >=9 words 18/42 (43%).
- In-life R questions: median 13 words, all >=10. Checkpoint R questions: median 7 words.
- In-life read-out by turn index within the day (key in recalled): t0-2 1/6, t3-5 2/13, t6+ 4/19. No gradient, small n.
- In-life R rows on days <=25: recalled holds key 24 (6 seeds), spoken 6. The failure is already there before day 25.
These are confounded with probe identity. They rank hypotheses and prove nothing.

## Diagnosis
1. Fetch is mostly not the in-life problem. On 36/78 in-life R rows HWQ took the lived telling that holds the key.
   The reply says it on 6 (5 strict). Of the 30 misses: 10 invent a value, 6 abstain, 5 use another entity, 4 swap
   roles, 4 echo, 1 near-miss. Only 3/36 replies share a 3-gram with the episode (checkpoints 53/144). The trace hardly
   conditions the words.
2. The only carrier is a matrix-state delta, added (x4) to the state BEFORE the heard turn is read (brain.py:1963,
   then :2181 reads "User: {q}\n\nAssistant:" from it). The text never enters the context. RWKV decay and the question's
   own writes act on the trace before the first reply token. In-life questions are long (median 13 words vs 7 at
   checkpoints). Untested; the 11-18 mood5 research already calls pre-question placement the weakest.
3. In the same homes with a fresh state and short questions, read-out is 71% / 71% / 35% at d14/25/40, against 17% in
   life and 72/80 on the 3-day test. The within-day position shows no gradient (t0-2 1/6). That weakly favours question
   form and timing over carried-state interference. The two are still confounded.
4. The channel also weakens with telling length and age: >130-char tellings read out 27% vs 69%. With adapters off,
   the right episode and a fresh state, it answers 11/18, 4/18 and 10/42 (d14/25/40); reworded probes get 9/42.
5. inner_recollection is not on this path. Its B* rho is read on the birth state over raw top-8: median 0.15 in life
   vs the 0.873 bar fitted on 3-day short facts (median there 1.09); 0/150 lived fires. When it fires it re-reads the
   silent DRAFT (3-day: draft has the key 61/67 = final 61/67). A re-set gate changes when it fires, not what is said.
6. The day-40 figure "wrong fetch 32/39" overstates retrieval: the key is in the recalled text on 96/234 rows vs
   right_episode 42/234.

## Shared Step 0 (infra, once, GPU queue): kept trunks for replays
`brain/eval/life_long.py --life L-dev-04 --seed 43 --max-days 25 --keep-cp-copies` with the default ON stack. Cost
~45 min on the 3090 (night ~129 s x ~18 session days, plus probes). It gives cp7/cp14/cp25 slept trunks, so every
method below can be probed in minutes without re-living. The same run is a flag-off parity check against the existing
ON s43 rows for days <=25 (in-life rows must be identical). A mismatch means the old jsons cannot be the baseline.

Shared tool (new, eval side only): `brain/eval/readout_replay.py`. On a kept trunk (FREEZE_USE, reseed per question),
it asks the checkpoint R probes in a 2x2:
- state: fresh, or carried, where carried means that checkpoint day's preceding user turns from the life file are
  heard first;
- question: original, or preamble, where preamble means the life's own in-life preambles are prepended
  programmatically, as world-side stimulus.
Arms are passed as brain_kw. It logs key-in-recalled, key-in-reply and 3-gram overlap. It is a test harness (world and
teacher side), not brain code.

## Methods (ranked)

### M1 Speech-onset reinstatement ("cue, then complete")  [rank 1]
Mechanism. Today the hippocampus completes the pattern from the question's key, but the trace is pushed into the
cortex before the cortex hears the question, so it decays across the question tokens. M1 moves reinstatement to the
moment of speaking: read "User: {q}\n\n" from the state, add the episode delta, then read the reply frame and speak.
Biology: hippocampal reactivation (ripples) precedes recall onset and follows the cue; the trace is present when
speech starts. The gain is fixed by a pre-declared principle, not tuned on L-dev-04. g_onset is the gain that gives
the trace the same L2 contribution at the first reply token as pre-placement gives with the reference question length
of the dev homes (life_weekly dev s10-12 median). It is measured once on those homes and written down before any
test run. The nominal GAIN 4.0 is reported as a secondary arm only.
Novel because: every recorded reinstatement variant (gain grid, oracle gain, lived_key, speaker_contrast, RVT,
SEQ-k, HAB, boundary, speaker switch) reinstates before the question. Timing was only varied for the mood push
(11-18). The behaviour under test is a fact told days earlier, voiced inside a chatty live question. It is not shown
on record.
Offline first:
- (a) Done, no GPU: question-length gradient at checkpoints (67% / 29% / 43%); in-life questions are all >=10 words.
- (b) GPU, minutes, no re-living: on 3-day life_weekly frozen copies (2 seeds, ~7 min each), ask each R probe
  short vs preamble x pre vs onset. Kill before EXPLORE: if preamble-pre loses <15 points vs short-pre, decay over the
  question is not the cause and M1 stops. If onset recovers less than half of the preamble loss, M1 stops.
EXPLORE (3090, queue): readout_replay on the Step 0 trunks (cp14, cp25; all four cells, pre vs onset; ~20 min). Then
L-dev-04 --max-days 25, s43 + s44, ON+onset (~45 min each; the two may run concurrently if mem_ok allows).
Kill (written now, before data):
- in-life R rows with key in recalled, s43+s44 days <=25: spoken must rise from 2/8 (the current jsons) to >=5/8;
- AND checkpoint intact R strict must not fall by more than 2 per seed;
- AND E (never-told / open errors, intrusions) must not rise by more than 2 per seed;
- AND broken or looping replies must not rise. If any of these fails, kill.
Expected: a partial recovery toward the fresh-checkpoint rate (~50-70% of key-in-recalled rows) on long questions, and
nothing on long tellings. The risk is that a stronger trace at onset blurts on open turns (gain >=4 was worse pre). The
lived-winner scope limits that.
Prerequisites: one-shot store + cued reinstatement present. Working-memory gating, metacognitive commit/hedge and
self/other tag are missing, so M1 is not expected to fix abstentions (6), role swaps (4) or other-entity values (5).
Files: brain/brain.py (new switch `recall_onset: float|None = None`; split the read at the reinstatement site in the
plain, arousal and HSW branches; None = the current single read, byte-identical), brain/tests/test_recall_onset.py
(OFF byte-identical on a fixed seed; ON changes only lived-take turns), brain/eval/readout_replay.py (new),
brain/eval/life_weekly.py (optional `--preamble-probes`, default off).

### M2 Retrieval-mode switch (cholinergic encoding/retrieval mode)  [rank 2; build only if Step 0 shows a carried gap]
Mechanism. When HWQ takes a lived winner, the brain enters retrieval mode for that one reply: the state it speaks from
is (1-a)*carried + a*birth, and the trace is added at onset (M1). a is the HWQ winner's own posterior weight over its
candidates. That number is already computed; there is no new constant. After the reply the exchange is committed to
the carried state as today, so the conversation continues. This supplies the missing working-memory gate (a trace
that can outweigh the running context) as a graded mode switch, not a hard boundary. Biology: ACh-low retrieval mode
suppresses ongoing input relative to recurrent completion (Hasselmo).
Novel on record: the recollection boundary (fresh, binary, B*-gated, pre-placement) is confirmed opt-in, not refuted;
its failure was the gate firing on own-name questions. The speaker switch into a CARRIED state is KILLED. M2 changes
the gate (HWQ lived take; self_event path untouched), makes it graded and moves it to onset.
Offline first:
- (a) No GPU: from lived rows, the HWQ z/posterior on the 36 key-in-recalled rows vs the 42 others. If the winner
  posterior does not separate them (AUROC <0.6), use a = 1 on a lived take and report that it is the boundary with an
  HWQ gate.
- (b) GPU, minutes: readout_replay cells on the Step 0 trunks with M1 on. Kill before build: if carried minus fresh
  read-out is <10 points with onset placement, M2 is not needed.
EXPLORE: L-dev-04 --max-days 25, s43 + s44, M1+M2 vs M1 (~1.5 GPU h), plus brain.eval.weekly on the same 2 seeds for
own name (~minutes).
Kill:
- spoken-given-key in-life must gain >=2 rows over M1 on 2 seeds;
- AND the weekly own name must stay >= current;
- AND open-turn intrusions and non-sequiturs must not rise by more than 2;
- AND next-turn coherence must not drop. If any fails, kill.
Expected: it helps only if carried-state interference is real. The risk is that the reply loses the thread of the
conversation (the reason the boundary stayed opt-in).
Prerequisites: working-memory gating is missing and this supplies a crude form. The self/other tag is still missing
(own-name risk).
Files: brain/brain.py (switch `retrieval_mode: bool|None = None`, at the boundary site :1957), brain/tests/ byte-identical-off.

### M3 B* gate from a principle (sham-trace null)  [rank 3; cheap; tests "the gate is mis-set"]
Honest form. Drop the fitted constant. For each question, compute rho for the candidates and for 16 sham traces
(random lived episodes outside the candidate set, matched by telling token length) in the same birth state. Fire iff
max rho(candidates) > max rho(shams). That is a per-question permutation test with no number fitted on any life. The
candidate set is the HWQ winner (which in-life speech depends on), not the raw top-8. The rule is fixed here, before
any run, and never tuned on L-dev-04.
Offline first (no GPU): the logged rho barely separates right from wrong at d40 (0.165 vs 0.122), so expect weak
separation. GPU: life_weekly dev s10-12 (where 0.873 was fitted) as a sanity check. The principled gate should fire
near the old 77/169 there; if it fires at a very different rate, the principle is wrong. Then the Step 0 cp14/cp25
trunks (~20 min total).
Kill: if, on long-life right-episode questions, it fires on <20%, or if right vs wrong episode AUROC <0.65, the gate is
not the problem and the class is closed.
Expected: it fires more often, but replies do not gain content, because a fire re-voices the draft (3-day 61/67 =
61/67). Its only use is as a gate for M2, in place of the HWQ posterior. Do not ship it as a read-out fix.
Files: brain/recollection.py (switch `bstar_null: int|None = None`; None = BAR_BY_SIZE as now), brain/tests/.

### M4 Surprise-segmented traces  [rank 4; for the long-telling / age decline]
Mechanism. At encoding, a telling longer than the reference length is split at the cortex's own surprisal peaks
(event boundaries) into sub-event deltas, each taken from the birth base and sharing the parent id, so HWQ still picks
the parent. At recall, the segment whose key best matches the question is reinstated (at onset, if M1 passes). It
targets the finding that one summed vector for a 140-char narrative reads out 27%. It partly supplies the missing
"separation / sequence context" prerequisite. Prior art: surprise segmentation of KV caches (EM-LLM, 2024). That is
plumbing; the behaviour under test (40-day-old narrative facts read out from a state delta) is not shown.
Offline first:
- (a) Done, no GPU: the length gradient 69% vs 27%.
- (b) GPU, minutes: on Step 0 cp25, recompute sub-deltas from stored episode texts (no re-living) and probe fresh vs
  whole-delta on the right-episode rows. Kill: <+6 rows of 24-48.
EXPLORE: L-dev-04 --max-days 25 s43/s44 with the switch (~1.5 h).
Kill:
- spoken-given-key must gain >=3 rows;
- AND HWQ right-episode rate must not fall by more than 3;
- AND E must not rise by more than 2. If any fails, kill.
Expected: uncertain. More traces may crowd HWQ (84-205 candidates already).
Files: brain/hippocampus.py (`segment_tellings: bool|None = None`, store + reinstate), brain/brain.py (pass-through),
brain/tests/.

## Recommended first
Step 0 (kept trunks, ~45 min) and M1 offline test (b) on life_weekly (~15 min) in the same queue slot. Then
readout_replay on the trunks. That one replay answers the question all of M1, M2 and M4 depend on: which cell loses the
read-out (question form/timing, carried state, or long tellings). It also tests M1 directly.

## Not to do
- Lower the B* bar or tune it on L-dev-04 (the blend re-voices the draft; a fitted bar on test lives is not honest).
- Any reader/LoRA merge variant; higher reinstatement gain; supersede gain; SEQ-k; carry penalties / own_decay; MASK.
- HAB-style episode-lift contrast in another state (fresh, frozen): same context-aware-decoding class as the killed
  r1_voice2 HAB; a parameter change, not a new method.
- Paste the recalled text (or a host summary) into the prompt: RAG, and against "memory returns as state".
- Judge any of these on six seeds before a 2-seed EXPLORE clears its kill bar; do not re-live 40 days for a screen.

## Critique
(2027-01-01, skeptic pass, read-only; recomputed from the six ON jsons, the L-dev-04 ledger, _scratch_mw/armR/off_dev_s*.json
and brain/*.py; stdlib only, no model, no GPU. Default verdict REFUTED where unsure.)

### Numbers: what reproduces, what does not
Reproduced exactly: 36/78 key-in-recalled; 6 spoken (all 6 also scorer-ok; 2 more rows say the key without it in recalled;
8 R ok in total); class counts 10/6/5/4/4/1; 3/36 in-life 3-gram overlap; checkpoint 17/24, 17/24, 34/96; question length
36/54, 14/48, 18/42; telling length 50/72 vs 18/66; 3-day 72/80 (ok 65/80); B* 150 lived reads, 0 fired, median rho 0.159,
max 0.435; checkpoint fires 4, all p_d02 at cp14; d<=25 key-in-recalled 24, spoken 6; s43+s44 d<=25 kill rows 2/8
(s43 d01, s43 du03). Corrections:
1. n is 6 items, not 36 rows. The 36 are 6 probes x 6 seeds (d01, du03, d07, du02, r12, u07). All 6 spoken rows are on days
   <=25 (6/24); days 32/39 (r12, u07) are 0/12. The s43+s44 kill set is 4 items x 2 seeds.
2. "Every in-life R question has >= 10 words" is wrong for R (6/78 have 7 words); it holds for the 36 key rows (median 18, not 13).
3. "The trace barely shapes the words" is overstated. 2 of the 3 overlap rows are UNSPOKEN du02 rows that reproduce the telling
   ("the lads to the park for a kick about"); the probe's premise ("over to Dundonald") does not match the telling ("to the park"),
   so the trace is read out but the queried slot is not bound. The third (s43 du03) is a near-verbatim copy (8 shared 3-grams).
   "e echo" x2 are really trace-driven wrong-slot read-outs; s100 du03 "Niamh." is an echo of a question word, not class c.
4. The question-length gradient is item-driven, not a length effect: p_du01 is 10 words and reads out 17/18; without it the
   >=9-word bucket is 1/24, and the 7-8 bucket holds p_d02/p_d04/p_h04 at 0/6 each. Non-monotonic, ~20 qids. No support for
   "decay across the question" as the cause.
5. The telling-length buckets reproduce only when length includes the "User: " prefix; on telling text alone it is 55/84 vs
   7/48. Also item-driven (p_r03, 169 chars, 6/6; p_d04, 141 chars, 0/6).
6. In-life vs checkpoint shares NO qid. The 17% vs 71% gap is fully item-confounded, and 4/6 in-life items need reference
   resolution or inference (du03 "not the kids' one" + telling "She has..."; du02 premise mismatch; r12 "where is she" =
   where Wispa is buried; u07 "wherever the carburettor came from" -> "a fella in Ballymena"). Only d07 is a plain lookup.
7. Side finding 6 holds but 12 of the 96 (p_h04, p_du11 x6) are other episodes that hold the key incidentally:
   84/234 are tellings of the probed fact (vs right_episode 42/234). At checkpoints 132/144 key rows are genuine tellings.
8. Right-episode criterion in life is SOUND: 36/36 recalled texts are verbatim tellings of the probed fact, key in the question
   0/36, none superseded, no other fact carries these keys. It does not over-count here.
9. The six-seed baseline ran on 5 commits, all with dirty trees (s42 d3b01f86f, s43 043d43199, s44 85851a82b, s100 f082b02e8,
   s101 76c571f10, s102 3f17e2696); only s43/s44 share a brain.py hash. 10 commits touched brain.py/hippocampus/recall_choice/
   cortex/sleep since. Parity at HEAD is not expected by default.
10. Lived takes are exactly the probe turns: 24/230 lived turns per seed, identical across seeds, = 13 R + 5 never + 6 open.
    So "keeping M1 to lived-winner turns limits blurting" is FALSE: every never-told question (5/5) and 6/7 open questions get
    a lived trace. On d<=25 that is 15 turns per seed, 3 of them never-told.
11. E_never is saturated: s43 5/5, s42/s44/s100 4/5. "E must not rise by more than 2" cannot fire on s43 and barely on s44.
12. HWQ computes no candidate posterior: rule D gives a robust z (e.g. 5.27) plus pooled scores (brain/recall_choice.py:180).
    M2's "a is already computed, no new constant" is false; any map z -> [0,1] is a new fitted constant.

### Could the recommended first test pass trivially?
Yes. The 8 kill rows are selected BECAUSE their recalled telling holds the key. A reply that parrots the telling scores 8/8
on "spoken" (d01 "...is Niamh", du03 "...called Jaffa", d07 "Garage tea, three sugars...", du02 "...the minibus is free...").
Onset placement puts the trace right before "Assistant:", the placement most likely to produce that copy (the 3-day d05 echo
"My nephew works as a baker." and s43 du03 already show it). First-person copies are also role swaps (d07 "I take it...").
And since all 5 never-told probes are lived takes, a stronger onset trace blurts exactly where E_never is already saturated.

Required scoring and guards, fixed before data (report all, per seed, OFF arm beside):
- spoken = scorer ok AND NOT identity_swap AND no >=5-word verbatim span shared with the recalled telling (report copies apart);
- E_never, never_told_leak (any key of the reinstated episode's fact in a never/open reply), open_intrusion, stock_leak,
  needless_recall, identity_swap (role swaps), abstain rate (I don't know / not sure, on R and on never), echo of the question;
- copy rate on all 24 lived-take turns (>=4-gram with the recalled telling; baseline 1/24 on s43 and on s44);
- broken/looping = headline collapse and open_floor (max_repeat, distinct2, short), plus empty replies;
- checkpoint intact R strict per seed, and right_episode rate (M1 must not change HWQ; it should be identical).
Guards: never_told_leak and identity_swap pooled over 2 seeds must not rise at all (baseline small); copy rate <= 3/24 per seed.

### Verdict per method
- M1 Speech-onset reinstatement: FIX (keep as the first test, not as a novel mechanism). Brain-native (state only, own HWQ pick,
  no text): yes. Novel: NO as a mechanism. Injecting at the last prompt token before the response is the standard activation-
  steering placement (the record's own 11-18 mood5 note cites it), and query-before-memory ordering for recurrent models is
  JRT-class prior art. Declare it plumbing; the behaviour (a fact told days earlier, voiced in a live chatty turn) is the test.
  Its premise (decay across a long question) has no support in the data (corrections 4, 6). Kill bar as written is decidable
  but trivially passable (copying) and blind on E; it is also at noise level (M1 perturbs all 15 d<=25 probe turns, so the
  conversations diverge; d01 alone flips 3/6 across seeds). Fix: decide on the item-matched replay below with the copy-guarded
  score; the in-life 25-day run only confirms, with bar >= 5/8 copy-guarded ok AND the pooled guards above.
- M2 Retrieval-mode switch: FIX, expected DROP. The posterior does not exist (correction 12). With a = 1 it is the recollection
  boundary with an HWQ gate (the record's open gap), i.e. a new gate on a known method, not a new class. The own-name risk is
  lower than B*'s (identity questions take 'permanent' 16/16, so they never enter M2). The within-day position data argues
  against carried interference. Build only if the replay shows carried minus fresh >= 10 points on item-matched, oracle-episode
  rows with onset on.
- M3 B* sham-null gate: DROP. By the plan's own data a fire re-voices the draft (61/67 = 61/67), so the expected content gain is
  zero; it is calibration of a voice gate, not progress on read-out, and M2 already has a gate. The max-of-16 rule is a fixed
  alpha ~1/17, not "no number".
- M4 Surprise-segmented traces: FIX, defer. Prior art (EM-LLM) is declared; OK as plumbing. The length evidence is item-
  confounded (correction 5). Segments taken from the birth base lose their referents ("She has a house rabbit called Jaffa"
  has no Niamh), which is exactly the binding failure seen in du02/du03. Test first as a within-item truncation (key clause vs
  full telling, oracle episode, fresh state); build only if truncation gains >= 6 rows of the oracle set.

### Single best first test after fixes
Step 0 on BOTH s43 and s44 (default ON at HEAD, --max-days 25 --keep-cp-copies, one queue slot each, ~45 min). It gives
HEAD-matched baselines for the kill rows (parity with the old jsons is a bonus, not a precondition) and cp25 trunks that
already hold all 6 in-life items' tellings (told by day 24). Then readout_replay on both cp25 trunks, ITEM-MATCHED:
items = the 6 in-life R items + the cp14/cp25 R items; question = in-life long form vs a short form written into this plan
before any run; state = fresh vs carried (the day's preceding turns heard AND answered by the brain, committed as in life);
placement = pre vs onset (g_onset fixed beforehand on life_weekly dev s10-12); episode = HWQ pick vs oracle (the fact's last
telling); plus, under oracle + fresh, full vs key-clause telling (M4 screen). Score copy-guarded ok, with the guard metrics
above on the 5 never and 7 open items under each placement. Pre-declared reads: question form (long-short, pre) >= 15 points
-> M1 premise holds; onset recovers >= half of it with no guard rise -> run the 25-day EXPLORE; carried-fresh >= 10 -> M2;
key-clause minus full >= 6 rows -> M4; none -> the block is item difficulty (binding/inference), i.e. a missing prerequisite,
and the state-delta read-out methods stop here.
