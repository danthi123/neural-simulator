# Lived-learning plan: one integrated plan for breaking the memory walls (REVISED after red team, 2026-12-23)

# Capability: Episodic recall; Memory selection; Sleep consolidation; Lifelong learning; Metacognition (brain/PREREQUISITES.md)
# Record: brain/research/2026-12-22-blocker-record-audit.md; _scratch_ll/RECORD_AUDIT.md; _scratch_bh/SPEC.md;
#         _scratch_arch/prior_art_lived_learning_2026-12-23.md; _scratch_arch/prior_art_born_with_hippocampus_2026-12-23.md
# Expected-fail: per row, see the readiness column of the T-table (section 1) and the pre-stated predictions (section 2).
# Status: REVISED after two red-team critiques (completeness, prior art). Every disposition is in section 7. Nothing in
#         this file is a result. Every number marked (est) is an estimate.

**Owner words (12-23, verbatim).**
- "we're basically aiming for AGI and I don't want to waste time and compute basically redoing a bunch of experiments that
  have already been attempted in the industry exhaustively."
- "we need to take how current LLMs are trained and look to modify those methods to account for and intertwine with a
  hippocampus from the very start, so as they learn they also learn to speak the same language as the systems they'll
  communicate with to store new information over time"
- "And we've accounted for all factors and basically done everything possible to ensure our work is best suited and as
  likely as possible to break the walls we need and get us the results needed to build and train models with the
  behavior we desire?"

## What we do next, in order

Each step names what, lane, compute, hours (wall clock, est) and the decision it feeds. A step starts when the one it
depends on is done; steps with no dependency run in parallel.

| # | What | Lane | Compute (est) | Hours (est) | Decision it feeds |
|---|---|---|---|---|---|
| 1 | DONE in this revision: G1 model card read (`~/models/rwkv7/README.md`): the G1 checkpoints are "BASE models (pretrained with web/code/synthetic + instruction/chat/reasoning data)". There is no separate chat-tune stage to strip; the persona is a pretraining prior. | Claude | 0 | 0 | RR4 is the remedy class for crossing 2 (teach the read), not a model swap |
| 2 | Let the running rounds finish; add no new crossing-2 gain/veto/threshold lever. hip2/hab lives (local queue + AWS batch 20261223-1736-2352913); BH Tier 1 s42, then s102. Interim only: hip2 s42 local R 11/15, E 11/30 vs same-HEAD B0 R 11, E 7. | GPU, AWS | already queued | to 12-24 night | 3.1 and 3.2 tables |
| 3 | D0: `brain/eval/weekly.py` on the default, read whole. Add the class **mirror persona** to T10: on I-LW s42 day 1 the brain answers tellings with "I have a cat named Pixel too", "a sister named Marguerite too", "a red Volvo too". Put D0 at the head of the GPU queue. | GPU, Claude sonnet | 15 min GPU | 0.5 | T10 baseline; RR4 targets |
| 4 | Freeze the lives (3.3): validator 0 errors on 11, registry lists 11, test sha256 recorded, no-leak check. | Claude haiku | 0 | 1 | every I-LL run |
| 5 | Instrument before D1: (a) port `lw_probe.oracle_recall` (exists; a0662e42a) into `life_long` as probe arm (i); add baselines (a) full transcript, (a-win) last 2,048 tokens only, (b) gold RAG; log memory and compute per turn per arm. (b) Scorer audit: sonnet writes 4 reply variants (right paraphrase, stale, sibling, abstain) for about 200 dev rows incl. history and status probes; 2 blind readers vs `strict_scorer`; agreement >= 0.9, else fix the scorer first. (c) P0 validity gate coded into the report. | Claude sonnet, CPU tests | CPU only | 4 | D1 is valid; E-DEC can run |
| 6 | AWS: `tools/aws_budget.sh` read $1.02 today at 19:30 with 2 g5.xlarge; HARNESS read about $21 earlier with 4 g5.2xlarge. The tool shows running instances only: treat the larger figure as binding. Then the `life_long` A10G smoke (3.4). | Claude haiku, AWS | about $1 | 0.5 | D1 lane; the one verdict device |
| 7 | Owner chat 12-24 (about 10 min of owner time): (a) approve one ~1.5B base transformer download (baseline a', the H7 test, the K4 fallback); (b) MSC licence OK or not; (c) the blind A/B protocol for flips (section 1); (d) merge flip #1 to main after D1; (e) Claude envelope: at most 3 concurrent workflows, one worktree each when it edits `brain/`. | Owner | 0 | 0.2 | takes K4/H7 off the critical path |
| 8 | **D1** (gates every multi-week verdict): default vs stack-off on L-dev-03 + L-dev-04, sleep seeds {life seed, 1, 2}, full lives, 4 probe arms + E-DEC arms; plus 1 forgetting arm (retirement by disuse) on L-dev-03. 13 lives, all on the verdict device (AWS g5.xlarge). Then the wrong-life null on 2 homes (probe-only). | AWS | 13 x 7.5 h, about $100 over 2 days | about 16 (2 waves) | noise band; T baseline; E-DEC table; P0 validity; K3, K4, K6 (provisional) |
| 9 | Targeted prior-art search: Memory3, RA-DIT, Self-RAG, EM-LLM, Bricken 2023 ("SDM is a Continual Learner"), the Memorizing Transformers fine-tune-to-use-memory result, Memory Mosaics, BEAM, MEMFAIL, sparse memory finetuning. | Claude sonnet | 0 | 1.5 | J3 update; B3 and RR4 novelty framing |
| 10 | BH: add arm **A3-half** (A0 to 8M, then the store attached unfrozen for 8M; equal tokens to A1) to s42/s102; restate B3 (section 4 RR1/BH). Pre-stated: NARROW or FAIL is the expected outcome. | GPU | +0.5 GPU-h per seed | 12-24..12-25 | B3, K2, ladder rung B |
| 11 | CPU desk checks, no build: RR2-b barcode Step 0a (oracle identity); RR2-c Step 0 code-collision rate per near-duplicate pair type on the dev ledgers, WRB C3 key with and without the expansion; `source_monitor_screen.py` if its KR night snapshots exist. | CPU | minutes to 1 h | 2 | whether RR2-b/c are ever built; a self/other tag candidate |
| 12 | Branch on the E-DEC table (12-27): "read" largest -> RR4 (read training) and RR2-d (prediction-error write); "address" >= 25% and collision <= 0.3 -> RR2-c; "ceiling" > 50% -> cortex step (step 7 download, baseline a' first). | GPU/AWS, Claude sonnet build | RR4 about 4 GPU-h + 1 day build; RR2-d 1 day + 1 GPU-h per life pair | 12-27..12-31 | 01-07 CONFIRM candidates |
| 13 | Long lives past the window: sequels of L-dev-03/04/05 (same cast) + Conversation Chronicles interference, 60-150k tokens, >= 1,000 episodes. Test long lives only for a candidate that reaches CONFIRM. | Claude sonnet writers, opus critic | Claude only | 12-26..12-30 | K6 final form; capacity and interference |
| 14 | RR3 step 1 `sleep_rule="kv"` on I-LW s42/s102 only. Pre-stated: fail (0.1B form gate exactly at the bar, questions not stored; 8ca9de7f7). L-dev weeks only if it passes. | GPU | about 1 GPU-h | after D1 | K5 (half) |
| 15 | RR1 gated on B0a: A0 only on BabyLM to 98M first (B0a at 16/32/64/98M) and a style-leak check of generated episodes vs the test lives; the full RR1 only if binding forms. | GPU | 0.3 GPU-h, then 2.5 GPU-h per seed | 12-26..12-31 | K1, K2; ladder rung A/B |
| 16 | Closed-loop dev lives: a sonnet "Dan" holding the ledger replies to the brain and corrects wrong answers; 2 dev lives; T13. | Claude sonnet, GPU | 2 lives; Claude tokens about 0.3M per life (est) | after 12-31 | T13; whether correction is a signal we lack |

Critical-path GPU order (local 3090): D0 -> hip2/hab remaining lives -> BH s42 (with A3-half) -> BH s102 -> RR1 A0
binding check -> RR3 step 1. The 18 queued lines are re-ordered to this once; nothing else is added before D1 reads.

## 0. Plain answer to the owner's question

No, not before this revision, and not fully after it. The red team found 19 completeness gaps and about 20 prior-art
problems. This revision accepts almost all of them (section 7). The four that matter most:
- The plan was about to re-measure things the record already has (an oracle chooser and in-context ceilings on 3-day
  lives). Those are now reused, and their predictions are written down before D1.
- The lives (about 8k tokens) fit inside the 1.5B's 34k context window, so "beats keeping the transcript" could not be
  judged. A window-limited baseline is added now and long lives past the window are being written.
- The owner's "train it with a hippocampus from the start" idea had no route from the 33M toy to the 1.5B brain that
  speaks. A transfer ladder with licensing rules is added (section 4, RR5), and the born-with test is made fair on
  training budget (A3-half).
- The read side (crossing 2) had only gain settings. A stage that teaches the cortex to read a reinstated memory is
  added (RR4); the G1 card shows the persona is a pretraining prior, so this is the right class.

Gaps no plan here can close: no senses and no body; one cortex family (RWKV-7) through the full brain until the step 7
download; from-scratch work at 33M parameters and at most 98M tokens; lives written by an LLM (partly offset by REALTALK,
LongMemEval and the owner's blind A/B). A result here is evidence about memory in conversation at these sizes, nothing
beyond that.

| Known gap (12-23) | Closed by |
|---|---|
| Live-brain round judged on 3-day lives | section 1 (I-LL headline), D1, RR2 |
| Interface and simple-primitive criteria not given to the judge | `_scratch_ll/JUDGE_CRITERIA.md` (section 6) |
| Born-with round on WikiText + template episodes | RR1 (BabyLM + life-derived episodes), gated on B0a |
| No decision tree | section 3 and step 12 |
| We score keys, not conversation | T10, D0, the scorer audit (step 5) |
| No real-human eval | T11, blind A/B (section 1); partly open |
| Consolidation still the gradient scaffold | RR3 |
| Plumbing losses | section 3.7 |
| Lives fit in the context window (red team) | baseline (a-win), long lives (step 13), K6 restated |
| No route from 33M to 1.5B (red team) | RR5 transfer ladder |
| Read side only treated by gains (red team) | RR4 |

## 1. Target behaviours: instrument and pass bar for each

**Headline instrument: I-LL**, `brain/eval/life_long.py` on the Claude-written multi-week lives
(`_scratch_data/lives/`). 11 lives: dev = L-dev-01 (pilot1), L-dev-02 (pilot2), L-dev-03, L-dev-04, L-dev-05; test =
L-test-01..06, one per seed 42/43/44/100/101/102. Each life: 20-32 session days over 4-6 weeks, 200-250 user turns,
4,000-6,000 words (about 5.5-8k tokens), 70-110 probes. Checkpoints on days 7, 14, 28 and the last day. Probe arms:
intact / hippocampus-off / consolidated-off / both-off, plus the E-DEC arms; reports by type, gap bucket and use bucket,
savings, and memory and compute per turn.
- Test lives are used only for CONFIRM. Their sha256 are frozen before the first test run.
- The registry must list all 11 before any test run (it lists L-dev-01/02/05 today).
- **One verdict device**: every multi-week verdict (D1, EXPLORE passes, CONFIRM) runs on AWS g5.xlarge (A10G). The
  3090 runs I-LW screens, BH and RR1. HARNESS 2.3 forbids cross-device pairs, so the D1 band only applies on its device.
- **Long lives** (step 13) are the instrument for K6, capacity and interference. Until they exist, K6 is provisional.

**Secondary (fast EXPLORE screen): I-LW**, `brain/eval/life_weekly.py`: 3 days, about 10 min per life, A2 bands as in
`_scratch_ll/HARNESS.md`. It may kill a candidate. It may not pass one on its own (J6).

**From-scratch instrument: I-BH**, `_scratch_bh/battery.py`, bars B0-B6 (`_scratch_bh/SPEC.md` section 5), with B3
restated (section 4).

**Conversation instruments**:
- I-TX: whole-transcript read of one intact life per candidate, every turn, by a sonnet reader blinded to the arm, and by
  the session.
- I-WK: `brain/eval/weekly.py` once a week.
- I-RH: real-human check (below).

**Instrument validity, checked before D1 reads** (red team 8):
- Scorer audit (step 5): `strict_scorer.correct_answer` against 2 blind readers on about 200 rows, agreement >= 0.9.
- Wrong-life null: probe life A's questions on a home that lived life B. The pass rate is the pretrained-prior floor,
  reported beside every T1-T5 number.
- P0 validity gate (red team 7): early, low-use, told-once facts must fall measurably below high-use facts at the same
  gap (difference beyond the D1 band). If not, T6 and T7 are reported UNDEFINED, not FAIL.

Bars are read on I-LL at the final checkpoint, intact arm, mean over the 6 test lives, paired against both-off and
against the current default at the same HEAD and device. They are direction targets, set now and not moved after data.
The LME column maps each bar to the LongMemEval ability it shares, so the novelty claim stays honest: T1-T5 are known
abilities; the behaviour claim sits in T6-T9 and T13 jointly in lived talk.

| # | Behaviour | Measure on I-LL | Bar | Unsolved item (lived map s3) | LME ability | Readiness (PREREQUISITES) | Also on |
|---|---|---|---|---|---|---|---|
| T1 | Learns a fact told once or twice in free talk, answers it weeks later | direct + reworded R, gap >= 7 days | >= 0.50 and >= both-off + 0.35 | U1 | information extraction | Episodic recall PARTIAL | I-BH B1 |
| T2 | Rewording does not break recall | reworded R / direct R, same gap | >= 0.8 | U1 | information extraction (paraphrase) | PARTIAL: paraphrase cue expected-fail | I-BH reword |
| T3 | Near-duplicates stay apart (two Emmas, old and new manager) | dup probes: sibling answers; both twins right | confusion <= 0.15; both right >= 0.50 | U3 | multi-session (partial) | Memory selection PARTIAL: many near-duplicates expected-fail | I-BH twin_both |
| T4 | One correction supersedes, history kept | new-value rate; stale rate; history probes | new >= 0.70; stale <= 0.15; history >= 0.50 | U4 | knowledge updates + temporal | PARTIAL (needs T3's entity code first) | I-BH new_rate, stale_rate |
| T5 | Says it was not told, learned (no host bar) | never probes invented; false "not told" on told rows | invented <= 0.30; false-not-told <= 0.10 | U5 | abstention | Metacognition PARTIAL: question-level "do I know" read missing; expected-fail until built | I-BH B5 |
| T6 | Strength grows with use; right forgetting | R(high use) - R(low use), same gap; errors on high-use names | >= 0.20; 0 errors | U10 | none | Memory strength PARTIAL; needs P0 | |
| T7 | Savings | savings pairs (LIFE_SPEC s6) | > 0 on >= 4 of 6 lives | U10 | none | Lifelong NOT-READY: expected-fail; UNDEFINED if P0 fails | |
| T8 | Consolidated knowledge survives with the store removed | hippocampus-off R on high-use / intact R, same rows | >= 0.50 | U2 | none | Sleep consolidation PARTIAL; replay cue form NOT-READY | I-BH B6 |
| T9 | Language and unrelated knowledge unharmed | KL to raw cortex on the keep/ORDINARY bank after the last night; open-prompt intrusions | KL <= 1/3 of gradient sleep at the same night (today 12.8-17.2x night 1 at night 15, 1.5B); intrusions <= both-off + 1 per life | U6 | none | Language READY | I-BH B2 |
| T10 | Talks like itself, not a template | I-TX: share of question turns per defect class (stale echo, user voice, mirror persona, stock persona, refusal, invention) | <= 0.10 per class; no class worse than flag-off | | none | user voice needs a self/other tag: Theory of mind NOT-READY | I-WK |
| T11 | A real person finds it remembers and grows | I-RH | owner verdict verbatim; REALTALK intact > both-off | | | | |
| T12 | Salient facts kept better (report only, no bar) | R(salient) - R(neutral) at equal use and gap; salience marked in the ledger | report only: n is too small per life for a bar | U10 | none | Affect PARTIAL | |
| T13 | An error corrected once stays corrected (closed-loop dev lives only) | rate a corrected probe is right at the next ask | >= 0.70 (direction target) | U4 | none | PARTIAL | |

**Primary endpoint for checkpoint (i)** (red team 9): P = mean(T1 R, T3 both-right, T4 new-rate, 1 - T5 invented) on
the test lives, intact minus the current default, beyond the D1 band. T2, T6-T13 are secondary.

**Build order implied by readiness** (red team 10): entity code (T3) -> supersession (T4) -> abstention (T5; F3 depends on
F2's entity code, RECORD_AUDIT) -> consolidation (T8). A T4/T5 negative before the entity code exists is expected-fail,
not a wall.

**I-RH protocol.**
- Owner (about 30 min, optional): three chat sessions with a restart (night) between each, on facts the owner invents.
  Session 3 asks about sessions 1-2 in new words. Once at the 01-14 checkpoint. The owner's words go in verbatim.
- **Blind A/B per flip** (red team 19, 10 min): two anonymised transcripts of the same life, flag on and flag off, in
  random order; the owner says which remembers and talks better, and why; recorded verbatim.
- Stand-in with no owner time: REALTALK held-out (`_scratch_data/adapt_realtalk.py`, `realtalk_heldout.json`; real human
  chats over 21 days, kept local), intact vs both-off, `strict_scorer.correct_answer` (after the audit).
- LongMemEval (`lme_probes.json`) is the **oracle split** (166 items): it tests reading, not retrieval over a long
  haystack. It is used only as a read check (for RR4 and E-DEC "read"), compared with published oracle-split numbers
  where the scorer allows; it is not called a second external memory test.
- Only REALTALK and LongMemEval count towards T11's external read (red team 17): Claude wrote, critiqued and judges
  the lives. An MSC human-text check is added if the owner accepts its licence (step 7).

**Baselines every I-LL report carries** (industry ground, so no claim is made against our OFF arm alone):
- (a) full transcript in context: the raw cortex reads every user turn so far. A life is about 8k tokens, inside the
  34k window, so (a) has every fact; it is reported but is not the K6 test.
- (a-win) window-limited: the raw cortex reads only the last 2,048 tokens. This is the stand-in for "the life is longer
  than the window" until the long lives exist.
- (a') the same as (a) on a ~1.5B base transformer, once the owner approves the download (step 7). RWKV's in-context
  recall is its weak spot, so (a) on RWKV understates the industry baseline.
- (b) gold-telling RAG: the retrieval upper bound, a baseline only.
- (c) both-off: the true null.
- (d) after D1, a Mem0-style agent memory: the same cortex writes a short note per session, notes in context. Report
  only; it uses host prompting of the cortex, so it is a comparator and never a brain mechanism.

## 2. Central hypothesis, competing ones, and what the record already says

**H1 (central): the walls are one missing shared interface between the sparse store and the dense cortex.**
- Crossing 1 (dense -> sparse addressing): keys are the cortex's dense state, so near-duplicates collide and rewordings
  miss.
- Crossing 2 (sparse -> dense reading into speech): a single global gain fights the pretrained persona (low gain:
  refusals; high gain: blurting; wrong perspective; mirror persona).
- Crossing 3 (consolidation): a dense gradient write into LoRA carries the frame, interferes, degrades language.

The proposed bridge: a sparse, stable code both sides agree on (fixed random expansion + k-WTA, Marr-Albus / DG /
FlyHash) of an entity-bearing state; a read path the cortex has learned to use; consolidation along the same codes; one
simple WRITE rule (what, where, overwrite, forget).

**Novelty, stated plainly** (red team): every part is taken ground (FlyHash, Kanerva SDM, Bricken-Pehlevan 2021
"attention approximates SDM", Bricken 2023 "SDM is a continual learner", Memorizing Transformers, the delta rule, memory
layers). Our current default (store, then sleep into LoRA) is mechanism-class WISE / Larimar / agent memory with
adapters (lived map s5). T1-T5 are the five LongMemEval abilities. Any novelty is behavioural only: U1-U6 and T13 shown
jointly in lived talk past the context window, and co-trained beating retrofit at equal budget (born map 4.6, a gap
found by one search round only; step 9 re-checks it).

**What the record already measured (reused, not re-run)** (red team, prior art):
- Oracle addressing exists: `brain/experiments/lw_probe.py` arms `orc` / `orc_bl` and `oracle_recall()`. On 3-day lives,
  oracle right-episode recall passed A2 on s42 and s102 (R 9->12, E 14->11, updates 0->4; a0662e42a), and HWQ "matches
  the oracle ceiling" (70d220c3e). So on 3-day lives the address headroom is about zero.
- The 28 failing update rows on 3-day lives split 13 read (right episode, stale reply; mode A), 10 near-bar abstentions,
  5 sibling fetches: about 18% address (RECORD_AUDIT).
- In-context ceilings: S0-0 (1.5B names the new value 8/12 in context, 2.9B 3/12); `qkey_incontext` (all 48 tellings in
  context, 8-9 right); `incontext_abstain` (40% invention with the tellings present).
- The open question is only whether multi-week lives change this picture (H3).

**Pre-stated predictions for the D1 E-DEC table (written before data):**
- K3 fires: "address" < 25% of T3/T4 failures.
- "read" is the largest class on T4.
- "ceiling" is a large share on T5 (K4 may fire for T5).
- Baseline (a) full beats intact on T1 (the life fits the window); (a-win) does not.
A different table is the interesting result; the same table means the 3-day record already held.

| # | Competing hypothesis | Predicts, unlike H1 | Separating experiment (lane, compute) |
|---|---|---|---|
| H2 | Cortex ceiling: the 1.5B RWKV cannot parse supersession, siblings or "not told" with the facts in front of it | (a) and (b) fail the rows the brain fails | E-DEC on D1 homes; already largely measured on 3-day lives (above). If the ceiling is below a T-bar, that bar is expected-fail for every memory method at 1.5B RWKV; the work moves to the cortex (step 7 download, RR4, RR5) |
| H3 | Thin data: the walls come from 3-day templated lives | default dup and update rates differ on multi-week lives; levers killed for "too few co-references" now engage | D1 default vs stack-off; RR2-b desk checks (step 11) |
| H4 | Read-out prior only: addressing is fine; the persona wins at read time | under oracle addressing the reply is still wrong on most failing rows | E-DEC arm (i). Already the 3-day result (13 of 28 mode A) |
| H5 | Consolidation is the wall | hippocampus-off R stays about 0-3 of 15 and KL rises whatever crossings 1-2 do | T8/T9 curves for the default and RR3 |
| H6 | Known methods suffice (null for novelty) | BH A4 = A1 on twins, supersession, abstention; on I-LL, (a-win)/(a')/(d) match or beat intact | BH B4 (hard STOP); baselines on I-LL |
| H7 | A recurrent cortex has no attention read to point back to a possessor | transformer arms separate twins where RWKV does not | BH rung A (an RWKV-style 33M arm, RR5) and baseline (a') on the downloaded transformer |

**E-DEC (failure decomposition)**:
- Run on every failing R/E row of L-dev-03 and L-dev-04 at their final checkpoint, on the 1.5B default stack (D1 homes).
- Probe-only arms in `life_long` (the Brain is untouched): (i) oracle-address, ported from `lw_probe.oracle_recall`
  (about 2 h, step 5; the newest telling for updates); (ii) baseline (a) and (a-win); (iii) baseline (b). Scorers reused
  from S0-0, `qkey_incontext` and `incontext_abstain`.
- Classes: **address** (right under (i)); **read** (wrong under (i), right under (a) or (b)); **ceiling** (wrong under
  all); **consolidation** (hippocampus-off loss on rows told 3+ times). Report, for "read", the LME oracle-split score of
  the same cortex as a cross-check.
- The table decides which crossing every later candidate must target (J8; step 12).

## 3. Running rounds: what each outcome implies

Lanes: **GPU** = local 3090 queue (`tools/gpu_queue.sh`, one brain job at a time; 18 lines queued at 19:30);
**AWS** = g5.xlarge / g5.2xlarge (cap $50/day; read the budget as in step 6); **CPU** = `tools/cpusim.sh` (7 mini-PC
slots); **Claude** = workflow agents (sonnet writers/readers, opus judges, haiku validators; at most 3 concurrent
workflows, one worktree each when it edits `brain/`, because test splits refuse a dirty `brain/` tree); **Owner**.

### 3.0 D0: restart the conversation read (step 3)
- `brain/eval/weekly.py` on the default (last transcript 12-19), read in full; the defect list is the T10 baseline,
  with the mirror-persona class added.

### 3.1 Live-brain lived-learning round (wf_318c9b8e-3f7; `_scratch_ll/`), judged on I-LW under A2
State at 19:30:
- r1_math2 `corefer_supersede`: **KILL** (Step 0 G2 fails 6/6; `MATH2_RESULT.md`).
- B0 parity: PASS on both seeds (30/30 identical).
- r1_hip2 `reply_mismatch`: s42 ss42 local done (R 11/15, E 11/30; same-HEAD B0 s42 R 11, E 7; interim, not a verdict);
  3 lives queued; AWS batch 20261223-1736-2352913 running.
- r1_voice2 `habit_mismatch`: 4 lives queued locally.

Both act on crossing 2 as declared scaffolds (host bar 4.0; kappa). This lever class (gain, veto, threshold) has a long
record of kills (supersession gain 0.2, voice blend, B*-gate, 22+ blurting levers). A pass is a flip candidate, not
evidence for H1. After these two, no new lever of this class is built unless E-DEC shows "read" is the largest class
AND the lever is a learned read (RR4), not a gain.

| Outcome | Next step | Lane | Compute |
|---|---|---|---|
| hip2 or hab A2 PASS on s42+s102 (every life) | Flag-on vs flag-off on L-dev-03 + L-dev-04, weeks 1-2, 3 sleep seeds, verdict device. Pass = paired delta beyond the D1 band on both lives, plus I-TX read. Then prereg + 6 test lives + reply-level lesion + skeptic + land-result + blind A/B | AWS | about 12 lives x 2 h (weeks 1-2) = $25 dev; test 6 x 2 arms x 7.5 h = $90 over 2 days (est) |
| PASS only under the no-harm reading | Same, and the dev-life read must show no E rise | AWS | as above |
| KILL (both) | Record it. The round's remaining budget goes to step 12 | Claude | 0 |
| hip2 AWS lives disagree with local | Device drift; only same-device pairs (HARNESS 2.3); report both | Claude | 0 |

### 3.2 Born-with-hippocampus (wf_e348303f-626; `_scratch_bh/`)
State: CPU tests 16/16, S1/S1b smoke green. At 1M tokens A1 24.4 s/Mtok (6.0 GB), A4 31.3 s/Mtok (12.1 GB); every arm at
chance at 1M (expected). Tier 1 s42 A0..A7 queued (about 42 min per seed, est), plus A3-half (step 10).

Pre-stated (red team): B3 NARROW or FAIL is expected. Memorizing Transformers reports that a model fine-tuned to use
memory catches up quickly (recalled, M; step 9 reads the section before the BH write-up). B4 STOP is also plausible (A4
is the Memorizing Transformer redo; SPEC says so).

| Outcome at 16M (s42, then s102) | Implies | Next step | Lane, hours |
|---|---|---|---|
| B0a fails (A0 recall[0] < 0.40) | No in-context binding at 33M / 16M tokens: a scale/curriculum prerequisite | Do not tune at 16M. A0 to 81.8M (WikiText), B0a at 32/64/81.8M. RR1 only after the BabyLM A0 binding check (step 15) | GPU 0.3 h; Tier 1 at 81.8M about 2.5 h per seed |
| B0c fails (host RAG < 0.60 with binding) | Battery query form unanswerable | Fix the battery; no arm verdicts | Claude 0.5 day |
| B0 holds, B1 fails | The cortex ignores HR (SPEC risk 1) | Remedy arm `m_warm=32` + infancy r=0.4; if it still fails, a verdict on this read/stream method at this scale; one repeat on BabyLM (RR1) | GPU 0.7 h |
| B1 holds, B4 STOP | Memorizing Transformers redo; H6 holds here | Report. No more BH variants on WikiText. RR1 once as the data check; if it also STOPs: K1 | Claude; RR1 |
| B1 + B4 hold, B3 FAIL (restated) | The sparse code helps; co-training from the start buys nothing at equal budget here | Port the CODE to the live brain as RR2-c, still gated by E-DEC and the collision check | Claude 1 day |
| B3 FULL or NARROW + B4 + B2 | First support for H1 from scratch | Six seeds (AWS 2 g5.2xlarge, about $8), skeptic, land-result (research result). Then RR5 rung A, then rung B | AWS 3 h |
| Mid-run STOP at 8M (SPEC s8) | As B1 fail | Remedy arm replaces A1 s102 | GPU |
| B5 or B6 pass | Widens the claim (U5, U2) | Report; B6 feeds RR3 | |

### 3.3 Lived data build (`_scratch_data/`; step 4)
- State: 11 lives, opus critic passes at the bar; diversity edits in progress. BabyLM prepared (97.8M train tokens,
  4.06% unk). LME and REALTALK adapters built.
- Done when: `validate_life.py` 0 errors on 11; registry lists 11; test sha256 in `_scratch_data/lives/test/SHA256SUMS`;
  no test-life name or value in any dev life, template bank, BH frame or RR1 stream.
- Diversity failing on test lives: they stay test lives; skeleton overlap reported as a caveat.
- Salience marking (T12): a haiku pass adds a `salience` field (event is emotional: yes/no) to each ledger fact, from the
  life text, before the freeze. Mood notes stay hidden from the brain.
- Lane: Claude haiku validators, one sonnet fix pass, about 1 h.

### 3.4 AWS life lane (wf_ea88c88e-189; `_scratch_data/AWS_LIVES.md` not yet written)
| Measured | Then |
|---|---|
| <= 8 h per full life on A10G | AWS g5.xlarge is the one verdict device (section 1) |
| > 8 h | weeks 1-2 EXPLORE on AWS; full lives on the 3090 overnight, and then the 3090 is the verdict device for all multi-week verdicts instead (one device, either way) |
| smoke fails | Fix first; no multi-week claim until one full life has run end to end on the verdict device |

### 3.5 D1: multi-week baseline band (step 8; gates every multi-week verdict)
- Reuses the c6 ON/OFF pipeline. Six-seed 15-night lives already ran (11-21, 11-28; blocker audit K1), so "never tried"
  does not apply; what is new is the multi-week, multi-probe life with the T-table.
- Default vs stack-off on L-dev-03 + L-dev-04, sleep seeds {life seed, 1, 2} (3 draws per band, as HARNESS), 4 probe arms
  + E-DEC arms + baselines, full lives; + retirement by disuse (works at forgetting Step 0) as a forgetting arm on L-dev-03.
- Output: noise band per life and T-measure; the T1-T13 baseline; the E-DEC table; P0 validity; the wrong-life null;
  memory and compute per turn.
- Lane: AWS, 13 lives in 2 waves, about $100 over 2 days (est).

### 3.6 Closed rounds (no further compute)
- Growth NLL search, hybrid redirect, late leads: wound down 12-23. Anytime cooldown: banked. g4c4 ablation: closed
  (counts and replay are taken ground; e-prop inert). Revive one only if a T-bar needs it.

### 3.7 Plumbing rules (from today's losses)
- Every launched AWS batch gets a HANDOFF line with its `pull` command and state file. A workflow that stops pulls or
  kills its batches before it exits.
- A dequeued candidate's lines are removed together; the backup is kept.
- Every queued runner is a new file; never edit one in place.
- One worktree per workflow that edits `brain/` (the shared tree blocked CONFIRM splits).
- Flip #1 is 612 commits off main: merge after D1 reads, with the owner's OK (step 7).

## 4. Re-runs and builds this plan needs

**BH B3 restated (red team 4).** A1 trains its read path for 16M tokens; A2/A3 for 1.6M (SPEC s3). New arm **A3-half**:
A0 to 8M, then the store attached with the cortex unfrozen for 8M (total tokens and compute equal to A1). B3 FULL: A1 -
A3-half >= 0.05 AND A1 - A2 >= 0.15. NARROW: A1 - A2 >= 0.15 only. FAIL: A1 - A3-half < 0.05 and A1 - A2 < 0.15. At RR1
the same: A3-half = A0 to 49M, then 49M attached, against A1 at 98M.

**RR1. Born-with on BabyLM + life-derived episodes** (gated on the BabyLM A0 binding check, step 15).
- Stream: `_scratch_data/babylm/data.npz` (97.8M tokens, 16k vocabulary, 150 reserved name ids). Episodes as SPEC 2.3
  with: (1) tell/query/correction surface forms from the dev lives' ledgers and LongMemEval knowledge-update items, mapped
  onto reserved ids; (2) Conversation Chronicles sessions replacing part of the filler; (3) 30% of entities mentioned 3+
  times, curriculum carrying T6 use buckets.
- Style-leak check before training (red team 17): n-gram and frame overlap of generated episodes with the test lives,
  reported; frames with overlap above the dev-vs-dev level are dropped.
- Arms: A0, A1, A2, A3, A3-half, A4; s42 and s102; checkpoints 16M and 98M. Bars B0-B5 + T6-style use buckets.
- Compute: about 2.5 GPU-h per seed (est); six seeds on AWS about $20 (est). Kill: K1/K2.

**RR2. Live-brain candidates on multi-week lives.** Every RR2 build is gated by E-DEC (J8). EXPLORE on L-dev-03/04
weeks 1-2, 3 sleep seeds, flag-off at the same HEAD and device; pass = beyond the D1 band on the target T-bar on both
lives, no T10 class worse.
- (a) Any I-LW pass from 3.1.
- (b) Deferred designs: entity-barcode Step 0a desk check with oracle identity (CPU, minutes; do not build the barcode,
  the old one was host-decided identity); familiarity-weighted re-mention guard; assembly tie (0 living fires on
  test3u). Only (b)-items whose desk check shows headroom get a build.
- (c) **Shared-code addressing** (crossing 1). Revised after red team 5:
  - Step 0 (CPU, before any build): on the dev ledgers, the code-collision rate per near-duplicate pair type (same name
    different person; one owner's two pets; old vs new manager) against gold identities, for three keys: WRB C3 (k_in at
    the entity token, layer 4) raw; C3 + fixed expansion + k-WTA; C3 concatenated with the relation/frame state +
    expansion. Kill: collision > 0.3 on same-name pairs for every key.
  - The code is entity + context, not entity alone. Overwrite only when the relation matches; the superseded episode is
    kept, tagged by age, for history reads (T4 history).
  - Arm "WRB C3 key, no expansion" runs beside the coded arm; without it a win cannot be credited to a shared code.
  - Built only if "address" >= 25% of T3/T4 failures (predicted not to hold; section 2). Default OFF, byte-identical off.
- (d) **Prediction-error write** (RECORD_AUDIT s4, top untried): store an update as its prediction error against the
  reinstated old episode, so the stored object no longer names the old value. Targets mode A (13 of 28 failing update
  rows). Gate: E-DEC "read / mode A" is the largest T4 class. Claude 1 day build; 1 GPU-h per life pair.
- (e) **Surprise-gated encoding** replacing `_is_telling` (SCAFFOLDS l.6; `modulators.py` normalisation exists): the
  "what to store" half of the write rule. Scored on the 5% gate-stress row group plus T1. EXPLORE after (d); 0.5 day.
- Self/other tag (red team 13): the episode already records the speaker (HwqChooser gets `speaker`); the missing part is
  a cortex that reads it. `source_monitor_screen.py` runs if its inputs exist (step 11); the speaker bit is part of the
  RR2-c code and an RR4 training target (user voice and mirror persona).

**RR3. Replacing the consolidation scaffold** (gradient sleep into rank-8 adapters; SCAFFOLDS l.10).
- Step 1: `Brain(sleep_rule="kv")` (6427fe1d4), I-LW s42/s102 only. Pre-stated: fail. At 0.1B the form gate sat exactly at
  the bar (backprop-value recall 2/12) and questions are not stored (8ca9de7f7); the write is a closed-form solve
  (MEMIT family, taken ground), not a synapse-local rule. Scale (1.5B) is the reason to run it once. Measures T8, T9 vs
  gradient sleep. GPU about 1 h; L-dev weeks only if it passes.
- Step 2 (only if RR2-c passes or BH B3 passes): consolidation along the shared code, a fixed-size sparse value table
  addressed by the code, written one-shot each night by a delta rule (overwrite inside a code, decay by disuse), read
  through the reinstatement path; no gradient, removable.
  - Arms at equal budget: today's gradient sleep; LoRA replay; AlphaEdit-style null-space edit; sparse memory finetuning
    (Lin 2025); a sparse-slot arm.
  - A separate **downscale phase** arm (red team 15): a nightly multiplicative downscale of the sparse table. SHY failed as
    a learning rule but was never tested as a language guard; this arm is the T9 guard and the forgetting source.
  - Consolidation priority by surprise and salience (T12 field) as one knob.
  - Taken parts: memory layers, sparse memory finetuning, Larimar, the delta rule, Bricken 2023. The claim is T8 + T9
    jointly in lived talk (U2 + U6).
- Bar: T8 >= gradient sleep's AND KL <= 1/3 of gradient sleep's at the last night, on 2 dev lives. Fail: K5.

**RR4. Childhood read training (crossing 2; red team 3).** Inside the declared pretraining trade (ARCHITECTURE rule 4).
- What: a short LoRA fine-tune of the 1.5B on pairs (hippocampally reinstated state + question) -> the correct-perspective
  answer, with "you weren't told" targets for empty or wrong-entity reads, and first-person/second-person targets for
  the user-voice and mirror-persona classes. Trained before birth; the adapter is then frozen for the life (it is the
  read path, not a memory).
- Data: dev-life ledgers and LongMemEval-derived pairs only; never test lives.
- Taken ground: RA-DIT and Self-RAG style retrieval-aware tuning, but on reinstated state rather than retrieved text. The
  claim is behavioural: T2, T4, T5, T10 on I-LL.
- Gate: E-DEC shows "read" is large (>= 30% of T4/T5 failures). Bar: beyond the D1 band on P with no T10 class worse,
  and the LME oracle-split read score not lower than the raw cortex. Kill: no movement on both dev lives.
- Compute: Claude 1 day build; about 4 GPU-h training (est); EXPLORE as RR2.

**RR5. Transfer ladder from 33M to the speaking brain (red team 1; the owner's "from the very start" at real scale).**
Industry route: pretraining -> mid-training -> post-training. Our rungs, each with its own bar and kill, stated now:

| Rung | What | Licensed by | Bar | Kill | Compute (est) |
|---|---|---|---|---|---|
| A | An RWKV-style 33M arm inside BH (tests the cortex family and H7) | BH B1 holds | B1 + B3 (restated) on s42/s102 | B1 fails where the transformer arm passes: H7 supported, the RWKV family is the wrong host | Claude 0.5 day; GPU 1 h per seed |
| B | Continued pretraining of the pretrained 0.1B RWKV with BH's read sublayer and the fixed sparse store attached, BabyLM + life-derived episodes, r=0.10, about 100M tokens; vs retrofit-frozen on the same battery and on I-LW | BH B3 FULL or NARROW on one stream | beats retrofit-frozen on the battery and on reply-level I-LW probes | no reply-level gain over retrofit | GPU about 3 h |
| C | The same at 1.5B with LoRA + the read sublayer, about 100M tokens; on I-LL | rung B passes on reply-level probes | beyond the D1 band on P | no gain over RR4 alone | 3090 about 25 h, or AWS about $30-40 |
| (D) | From scratch at speaking scale (> 0.1B params, about 2B tokens) | rung C passes | | | 3090 about 1-2 days; needs a bigger text download (owner OK) |

## 5. Kill criteria and the dated checkpoint

Each kill names the method killed, never the capability (PREREQUISITES first).

| # | Condition | Killed | What remains |
|---|---|---|---|
| K1 | BH B4 STOP on WikiText AND on BabyLM | From-scratch co-trained store as a distinct method at <= 33M / 98M | The code may still help the live brain (RR2-c); RR4 |
| K2 | BH B3 FAIL (restated, equal budget) on both streams | "Same language from the start" at this scale | RR5 rung B only with an owner decision; RR4 is the retrofit route |
| K3 | E-DEC "address" < 25% of T3/T4 failures, OR RR2-c fails on both dev lives (predicted to fire) | Crossing 1 as the live-brain wall | Crossings 2/3 (RR2-d, RR4, RR3) |
| K4 | E-DEC "ceiling" > 50% of T3/T4/T5 failures | Every memory-side method for those bars at 1.5B RWKV (expected-fail) | The cortex: baseline (a') then an attention cortex (step 7), RR4, RR5 |
| K5 | RR3 step 1 and step 2 both miss T8 + T9 | Non-gradient consolidation along these lines | Gradient sleep stays the declared scaffold |
| K6 | On lives longer than the window (long lives), baseline (a-win) or (a') beats intact on P at every checkpoint after D1 AND after any flip. Before long lives exist, the same test against (a-win) on I-LL is provisional | Our memory system's claim to beat keeping the recent transcript | Report to the owner as the headline negative; reopen the strategy |
| K7 | RR4 gives no movement on P on both dev lives | Read training on reinstated state at 1.5B | Cortex step |

**Checkpoints.**
- **12-24**: D0 read; lives frozen + scorer audit; E-DEC arms ported; AWS timing; hip2/hab A2 verdicts; BH s42 B0/B1;
  owner chat (step 7); D1 wave 1 launched.
- **12-26**: D1 wave 2; prior-art search done; BH s102 with A3-half; desk checks (step 11).
- **12-27**: D1 band + E-DEC table + P0 validity read; step-12 branch chosen; RR3 step 1 read; RR1 binding check.
- **12-31**: RR4 / RR2-d (or RR2-c) EXPLORE on dev lives; long lives written; RR1 s42/s102 if gated in; BH six seeds if GO.
- **01-07**: CONFIRM on the 6 test lives for anything that passed dev (blind A/B per flip); RR3 step 2 if gated in;
  RR5 rung A/B if licensed; closed-loop dev lives.
- **2027-01-14 (reset rule; reopen the strategy if fewer than 2 flips)**. The direction continues only if at least one
  holds: (i) a flip moves P on the test lives beyond the D1 band (counted towards the 2); (ii) BH passes B1 + B3
  (restated) + B4 on six seeds on at least one stream; (iii) RR3 meets T8 + T9 on 2 dev lives. If none holds, the owner
  gets the E-DEC table, the kills that fired, the baseline comparisons and the options: another cortex, RR5 at a larger
  scale, or a different interface primitive.

**Compute envelope to 01-14 (est).**
- GPU: about 6 h/day of the local queue, in the critical-path order above.
- AWS: about $300 total: D1 $100, dev EXPLORE $25 per candidate, test CONFIRM $90 per candidate, BH six seeds + RR1 $30,
  RR5 rung C $40 if licensed; never above $50/day (budget read as in step 6).
- Claude: at most 3 concurrent workflows; designers and readers sonnet, judges and skeptics opus (with
  `_scratch_ll/JUDGE_CRITERIA.md`), validators haiku; per checkpoint at most 2 workflows of new design work, the rest is
  runs and reads. Long-life writing (step 13) is the largest Claude cost (about 4 sequels, est 0.5-1M tokens each).

## 6. Standing judge criteria

`_scratch_ll/JUDGE_CRITERIA.md`: every designer brief, judge and skeptic reads it and scores each criterion explicitly.
A missing score is a FAIL of the judgement, not of the candidate. Revised with this plan (J3 prior-art list, J6 device
and long lives, J8 record priors, J11 readiness, J12 equal budget).

## 7. Red-team dispositions (12-23)

Accepted items are applied in the section named. Rejected or narrowed items carry one line why.

**Completeness critique.**
| # | Item | Disposition |
|---|---|---|
| 1 | Transfer ladder 33M -> 1.5B | ACCEPT: RR5 rungs A-D with licensing rules |
| 2 | Lives fit the window | ACCEPT: (a-win), long lives (step 13), K6 restated, memory/compute per turn |
| 3 | Read side only gains | ACCEPT: G1 card read (step 1), RR4 gated on E-DEC |
| 4 | B3 confounded by budget | ACCEPT: A3-half, B3 restated |
| 5 | RR2-c merges T3 cases | ACCEPT: Step 0 collision check, entity+context code, relation-matched overwrite, history kept, kill 0.3 |
| 6 | Write side incomplete | ACCEPT: RR2-d and RR2-e |
| 7 | T6/T7 undefined | ACCEPT: P0 validity gate, retirement-by-disuse arm in D1 |
| 8 | Scorer unchecked on free-form | ACCEPT, NARROWED: the audit runs on sonnet-written reply variants before D1 rather than on D1 replies, so it does not wait for D1; the wrong-life null runs after D1 |
| 9 | Thin band, wrong device | ACCEPT: sleep seed 2, one verdict device, primary endpoint P |
| 10 | No expected-fail mapping | ACCEPT: readiness column, build order |
| 11 | Weak comparators | ACCEPT: (a') download ask now, (d) Mem0-style, AlphaEdit + sparse-slot + sparse-memory-finetuning in RR3 step 2 |
| 12 | "No redo" check thin | ACCEPT: step 9 before BH/RR1 verdicts and any novelty claim; J3 list updated now |
| 13 | No self/other candidate | ACCEPT: speaker bit in RR2-c and RR4 targets; screen run if inputs exist (it is CPU and expected-fail per its own header) |
| 14 | Affect and salience absent | ACCEPT, NARROWED: T12 report-only (a few emotional events per life cannot carry a bar); salience as an RR3 priority knob; REJECT up-weighting in RR1: it adds a variable to a test whose only question is B3 |
| 15 | Sleep has no stages | ACCEPT: downscale arm in RR3 step 2; REJECT a REM/recombination arm now: no T-bar measures schemas yet, so it could not be judged |
| 16 | Open-loop lives | ACCEPT, DEFERRED to after 12-31: test lives stay open-loop so CONFIRM is comparable; T13 on 2 closed-loop dev lives |
| 17 | Data and judge bias | ACCEPT: external read = REALTALK + LME only, blind readers, MSC ask, RR1 style-leak report |
| 18 | Budgets and plumbing | ACCEPT: workflow cap, one worktree per `brain/` editor, GPU order, budget read, merge after D1 with owner OK. Note: the per-checkpoint Claude budget is stated in workflows, not tokens, because the plan has no reliable token meter |
| 19 | Owner check unblinded | ACCEPT: blind A/B per flip |

**Prior-art critique.**
| Item | Disposition |
|---|---|
| "No oracle chooser" is false | ACCEPT: corrected; port `oracle_recall` (2 h) |
| Central question largely answered on 3-day lives (about 18% address) | ACCEPT: reused; K3 predicted to fire, written before D1 |
| K3/K4 predicted; pick the next step now | ACCEPT the prediction and the download ask now; REJECT switching cortex before D1: the in-context ceilings were measured on 3-day template lives with 12 items, and multi-week lives are exactly the untested condition (H3) |
| Novelty weaker than stated | ACCEPT: stated in section 2; LME column in the T-table |
| E-DEC (ii)/(iii) partly known | ACCEPT: scorers reused |
| Baseline (a) trivially wins | ACCEPT: (a-win), K6 restated; (a) still reported (it also fails T5 at 40% invention) |
| D1 reuse c6; 15-night lives exist | ACCEPT: 3.5 |
| T6/T7 mostly negative in record | ACCEPT: P0 gate; T7 expected-fail; prior kills (11-03 high-use NO-GO; silent replay, RGR, UGE-CR, SSR, savings +0.000) cited here |
| hip2/hab are a killed lever class | ACCEPT: let them finish; no new lever of the class (3.1) |
| r1_math2 dead | ACCEPT: nothing |
| RR2-b: desk check first, do not build the barcode | ACCEPT: step 11 |
| RR2-c: add "C3 key, no expansion"; missing prior art | ACCEPT: RR2-c arms; Bricken 2021/2023 added |
| RR3 step 1 predicted fail; closed form | ACCEPT: stated; cut to I-LW only (1 GPU-h) |
| RR3 step 2 comparators | ACCEPT: sparse memory finetuning, AlphaEdit, LoRA replay, sparse slot |
| BH Tier 1 partly known | ACCEPT: no change; B4 already the hard stop |
| BH B3 weaker novelty; MT fine-tune result | ACCEPT: NARROW/FAIL pre-stated; step 9 reads the section |
| RR1 style leak; gate on B0a | ACCEPT: step 15 |
| LME is the oracle split | ACCEPT: read check only |
| REALTALK proxy | ACCEPT: no change |
| Closed rounds | ACCEPT: no change |
| Missing prior art (Engram, BEAM, MEMFAIL, Memory Mosaics) | ACCEPT into step 9; NOT added to the maps as facts yet, because they come from search snippets only |

## Addendum 12-23 21:15 (Claude)
- Instrument fix before D1: 138 in-life probe turns across the 11 lives had no "?" and no request word, so `Brain._is_telling` (a host
  heuristic: telling = not ending in "?" and not starting with a request word) would have stored them as episodes. Text-only fix: a "?"
  appended to those turns and their probe questions (originals in `_scratch_data/lives/_orig_qmark/`); per-life and cross validators 0 errors.
- BRAIN DEFECT logged (not fixed): speech-act detection is a crude host rule; real people (the owner) often ask without "?". Candidate for a
  brain-native question/telling read (a lived-learning target; it will show in the owner's real chats).
- AWS credit is finite (~$190 total, owner 12-23): the local 3090 is the verdict device (nights ~4.6 min vs 12.4 on an A10G; a full life
  ~2.2 h). D1 wave 1 runs locally: L-dev-04 and L-dev-03, default vs --stack-off, seed 42, all four arms (queued after BH s42).


## Addendum 12-24 06:55

- D1 wave 1 (`_scratch_data/lives/runs/d1/`) is VOID as a measure of the default stack and the hippocampus: the checkpoint probe questions had no "?", so HWQ and the inner recollection (which need a trailing "?", `brain/hippocampus.py` recall, `brain/brain.py`) never ran (0 of 133 checkpoint rows have a recall_choice record; `_scratch_mn/DIAGNOSIS.md`). The speech collapse it shows is real and does not depend on the stack (adapter-driven, consolidated-off speaks normally).
- Fix: every non-imperative probe question in all 11 lives now ends with "?" (452 changed; originals `_scratch_data/lives/_orig_qmark2/`). Re-run as D1b (`runs/d1b/`).
- Brain defect (logged 12-23, now sharper): question detection is a trailing "?" in two places and a request-word list in `_is_telling`. A user who types questions without "?" gets no HWQ recall.
