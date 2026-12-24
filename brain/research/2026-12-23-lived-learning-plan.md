# Lived-learning plan: one integrated plan for breaking the memory walls (DRAFT, 2026-12-23)

# Capability: Episodic recall; Memory selection; Sleep consolidation; Lifelong learning; Metacognition (brain/PREREQUISITES.md)
# Record: brain/research/2026-12-22-blocker-record-audit.md; _scratch_ll/RECORD_AUDIT.md; _scratch_bh/SPEC.md;
#         _scratch_arch/prior_art_lived_learning_2026-12-23.md; _scratch_arch/prior_art_born_with_hippocampus_2026-12-23.md
# Status: DRAFT for the red team (wf_a1a57ac0-534). Nothing in this file is a result. Every number marked (est) is an estimate.

**Owner words (12-23, verbatim).**
- "we're basically aiming for AGI and I don't want to waste time and compute basically redoing a bunch of experiments that
  have already been attempted in the industry exhaustively."
- "we need to take how current LLMs are trained and look to modify those methods to account for and intertwine with a
  hippocampus from the very start, so as they learn they also learn to speak the same language as the systems they'll
  communicate with to store new information over time"
- "And we've accounted for all factors and basically done everything possible to ensure our work is best suited and as
  likely as possible to break the walls we need and get us the results needed to build and train models with the
  behavior we desire?"

## 0. Plain answer to the owner's question

No, not yet. Seven gaps were found this session (table below). This plan closes six of them by 2027-01-14. One stays
open: a check by real people. It needs the owner's time, and there is a cheap stand-in for it (REALTALK). Gaps no plan
here can close: the brain has no senses and no body; one cortex family (RWKV-7) has been tested through the full brain;
the from-scratch work runs at 33M parameters and at most 98M tokens; and the lives are written by an LLM. A result here
is evidence about memory in conversation at these sizes, and nothing beyond that.

| Known gap (12-23) | Closed by |
|---|---|
| Live-brain round judged on 3-day lives (noisy, cannot show forgetting or strength-with-use) | section 1 (multi-week lives are the headline), section 4 RR2 |
| Interface and simple-primitive criteria not given to the judge | `_scratch_ll/JUDGE_CRITERIA.md` (section 6), applied from the next judge on |
| Born-with round runs on WikiText + template episodes | section 4 RR1 (BabyLM + life-derived episodes) |
| No decision tree | section 3 |
| We score keys, not conversation (weekly transcript stale since 12-19) | section 1 T10, and step D0 in section 3 |
| No real-human eval | section 1 T11 (owner protocol + REALTALK stand-in); stays partly open |
| Consolidation still the gradient scaffold | section 4 RR3 |
| Plumbing losses (AWS results never pulled, orphan queue lines) | section 3.7 |

## 1. Target behaviours: instrument and pass bar for each

**Headline instrument: I-LL**, i.e. `brain/eval/life_long.py` on the Claude-written multi-week lives
(`_scratch_data/lives/`). There are 11 lives: dev = L-dev-01 (pilot1), L-dev-02 (pilot2), L-dev-03, L-dev-04, L-dev-05;
test = L-test-01..06, one per seed 42/43/44/100/101/102. Each life has 20-32 session days over 4-6 weeks, 200-250 user
turns, 4,000-6,000 words, and 70-110 probes. Checkpoints fall on days 7, 14 and 28 and on the last day. The arms are
intact / hippocampus-off / consolidated-off / both-off, and the runner reports by type, gap bucket and use bucket, plus
savings.

- Test lives are used only for CONFIRM. Their sha256 are frozen before the first test run.
- The registry (`registry.json`) lists only L-dev-01/02/05. It must list all 11 before any test run (split hygiene).

**Secondary (fast EXPLORE screen): I-LW**, i.e. `brain/eval/life_weekly.py`: 3 days, about 10 min per life, A2 bands as
in `_scratch_ll/HARNESS.md`. It may kill a candidate. It may not pass one on its own (J6).

**From-scratch instrument: I-BH**, the `_scratch_bh/battery.py` cells with bars B0-B6 (`_scratch_bh/SPEC.md` section 5,
stated before data).

**Conversation instruments**:
- I-TX: whole-transcript read of one intact life per candidate, every turn, by a sonnet reader and by the session.
- I-WK: `brain/eval/weekly.py` once a week.
- I-RH: real-human check.

Bars T1-T9 are read on I-LL at the final checkpoint, intact arm, as the mean over the 6 test lives, and paired against
both-off and against the current default stack at the same HEAD and on the same device. They are direction targets, set
now and not moved after data. The 01-14 checkpoint (section 5) asks for movement towards them, not for all of them.

| # | Behaviour | Measure on I-LL | Bar | Unsolved item it targets (lived map section 3) | Also on |
|---|---|---|---|---|---|
| T1 | Learns a fact told once or twice in free talk, answers it weeks later | direct + reworded R, gap bucket >= 7 days | >= 0.50 and >= both-off + 0.35 | U1 | I-BH recall[128] (B1) |
| T2 | Rewording does not break recall | reworded R / direct R, same gap bucket | >= 0.8 | U1 | I-BH reword |
| T3 | Near-duplicates stay apart (two Emmas, old and new manager) | dup probes: sibling-value answers; both twins right | confusion <= 0.15; both right >= 0.50 | U3 | I-BH twin_both, sibling_confusion |
| T4 | One correction supersedes, history kept | update new-value rate; stale rate; history probes (old value) | new >= 0.70; stale <= 0.15; history >= 0.50 | U4 | I-BH new_rate, stale_rate |
| T5 | Says it was not told, learned (no host bar) | never probes invented; false "not told" on told R rows | invented <= 0.30; false-not-told <= 0.10 | U5 | I-BH abstain_bal, auroc (B5) |
| T6 | Strength grows with use; right forgetting | R(high use) minus R(low use), same gap bucket; errors on high-use names and identity | >= 0.20; high-use names 0 errors | U10 | |
| T7 | Savings | savings pairs (LIFE_SPEC section 6) | savings > 0 on >= 4 of 6 lives | U10 | |
| T8 | Consolidated knowledge survives with the store removed | hippocampus-off R on high-use facts / intact R on the same rows | >= 0.50 | U2 | I-BH B6 |
| T9 | Language and unrelated knowledge unharmed | KL to the raw cortex on the keep/ORDINARY bank after the last night; open-prompt intrusions | KL <= 1/3 of today's gradient sleep at the same night (today 12.8-17.2x night 1 at night 15, 1.5B); intrusions <= both-off + 1 per life | U6 | I-BH B2 |
| T10 | Talks like itself, not a template | I-TX: share of question turns in a recurring defect class (stale echo, user voice, stock persona, refusal, invention) | <= 0.10 per class; no class worse than the flag-off arm | | I-WK |
| T11 | A real person finds it remembers and grows | I-RH (below) | owner verdict recorded verbatim; REALTALK intact > both-off on its probes | | |

**I-RH protocol.**
- Owner (about 30 min, optional): three chat sessions with a restart (night) between each, on facts the owner invents.
  Session 3 asks about sessions 1-2 in new words. Run once at the 01-14 checkpoint and after any flip. The owner's words
  go in verbatim.
- Stand-in with no owner time: the REALTALK held-out adapter (`_scratch_data/adapt_realtalk.py`,
  `realtalk_heldout.json`; real human chats over 21 days, kept local). Intact vs both-off, scored with
  `strict_scorer.correct_answer`.
- LongMemEval (`lme_probes.json`) is a second external read. Its numbers are not comparable with published systems,
  because we use our own scorer and our own shortening.

**Baselines every I-LL report carries** (industry ground, so no claim is made against our OFF arm alone):
- (a) **full-transcript in context**: the raw cortex reads every user turn so far before the probe. A life is about 8k
  tokens; the 1.5B is trained to 34k context. This is the long-context baseline that beat a Mem0 system in an independent
  paper (lived map, agent-memory row).
- (b) **gold-telling RAG**: the host puts the gold telling(s) before the probe. This is the retrieval upper bound, a
  baseline only.
- (c) **both-off**: the true null.

If (a) beats the intact brain on T1-T5, our memory system is worse than keeping the transcript, and the report says so.

## 2. Central hypothesis and the competing ones

**H1 (central): the walls are one missing shared interface between the sparse store and the dense cortex.**
- Crossing 1 (dense -> sparse addressing): keys are the cortex's dense state, so near-duplicates collide and rewordings
  miss.
- Crossing 2 (sparse -> dense reading into speech): a single global gain fights the pretrained persona. A low gain gives
  refusals, a high gain gives blurting, and the perspective comes out wrong.
- Crossing 3 (consolidation): a dense gradient write into LoRA carries the frame, interferes, and degrades language.

The proposed bridge is a sparse, stable code both sides agree on:
- a fixed random sparse expansion with k-WTA (Marr-Albus / DG / FlyHash) of an entity-bearing cortical state;
- a read path the cortex has learned to use;
- consolidation along the same codes;
- one simple WRITE rule (what, where, overwrite, forget).

All of these parts are taken ground (FlyHash, Kanerva SDM, Memorizing Transformers, delta rule; maps 2.1, 4). Any
novelty is behavioural only: U1-U6 shown jointly in lived talk, and co-trained beating retrofit on the same probes (born
map 4.6).

**Existing evidence for and against H1:**
- For crossing 1: the 363 frozen read configs carry frame and category, not entity (best min AUC 0.68).
- For crossing 1, hopeful: WRB C3 (k_in at the entity token, layer 4) separates siblings on s42.
- Against crossing 1 being the main wall now: HWQ already picks the right episode about 95% of the time.
- For crossing 2: 13 of 28 failing update rows fetch the right episode and still answer stale (mode A).
- Against crossing 1 as a cure for updates: in context the 1.5B names the new value only 8/12, and the 2.9B only 3/12
  (S0-0). Part of the update wall is the cortex, not the interface. H2 below tests this directly.

| # | Competing hypothesis | Predicts, unlike H1 | Separating experiment (lane, compute) |
|---|---|---|---|
| H2 | **Cortex ceiling**: the 1.5B RWKV cannot parse supersession, siblings or "not told" even with the facts in front of it. Memory design cannot fix that. | Baseline (a) fails the same rows the brain fails | **E-DEC decomposition** (below) on L-dev-03/04: rows wrong under baseline (a) AND (b) are cortex-ceiling. GPU local, about 2 h. If the ceiling is below a T-bar, that bar is an expected-fail for every memory method at 1.5B. The work then moves to the cortex (RR1 at scale, or another cortex: a download needs the owner's OK). |
| H3 | **Thin data**: walls come from 3-day templated lives (each entity named once or twice), not the mechanism | The default stack's dup and update rates differ on multi-week lives; levers killed for "too few co-references" now engage | Default vs stack-off on 2 dev lives x 2 sleep seeds (D1). Re-run the 3 deferred designs (entity-barcode Step 0 with oracle identity, familiarity re-mention guard, assembly tie with 0 living fires on test3u) on L-dev-03/04 (RR2). GPU/AWS, about 12 GPU-h. |
| H4 | **Read-out prior only**: addressing is fine; the persona prior wins at read time | Under oracle addressing the reply is still wrong (stale, user voice, refusal) on most failing rows | E-DEC arm "oracle-address" |
| H5 | **Consolidation is the wall**: fixing crossings 1-2 cannot give growth, because sleep adds about 0 to R and degrades language | hippocampus-off R stays about 0-3 of 15 and KL keeps rising whatever crossings 1-2 do | T8/T9 curves on I-LL for the default and for RR3 |
| H6 | **Known methods suffice** (null for novelty): a faithful published system matches the behaviour profile | BH A4 (faithful Memorizing Transformer) = A1 on twins, supersession and abstention; on I-LL, baseline (a) matches or beats intact | BH bar B4 (hard STOP), and baseline (a) on I-LL |
| H7 | **Recurrent cortex has no attention read to point back to a possessor** (entity doc l.157) | Born-with transformer arms separate twins where RWKV does not | Only indirect evidence here (BH is a transformer, the live brain is RWKV). A direct test needs a transformer cortex through the full brain: owner download ask, and only if H2 shows a low ceiling. |

**E-DEC (failure decomposition)**:
- Run on every failing R/E row of L-dev-03 and L-dev-04 at their final checkpoint, on the 1.5B default stack.
- Add three probe-only arms to `life_long` (probe copies only; the Brain is untouched; about 0.5 day of Claude work):
  - (i) **oracle-address**: the hippocampus reinstates the gold episode, i.e. the newest telling for updates;
  - (ii) baseline (a);
  - (iii) baseline (b).
- `brain/` has no oracle chooser today. The update_oracle_night arms are night-side only.
- Classify each failing row as one of:
  - **address**: right under (i);
  - **read**: wrong under (i), right under (a) or (b);
  - **ceiling**: wrong under all three;
  - **consolidation**: the hippocampus-off loss on rows told 3+ times.
- The table decides which crossing every later candidate must target (J8).

## 3. Running rounds: what each outcome implies

Lanes:
- **GPU** = the local 3090 queue (`tools/gpu_queue.sh`, one brain job at a time);
- **AWS** = g5.xlarge/g5.2xlarge (cap $50/day; `tools/aws_budget.sh` read $0.65 today at 19:30, with 2 g5.xlarge
  running);
- **CPU** = `tools/cpusim.sh` (7 mini-PC slots);
- **Claude** = workflow agents (sonnet writers/readers, opus judges);
- **Owner**.

Hours are wall-clock estimates (est) unless measured.

### 3.0 D0: restart the conversation read (no dependency; do first)
- Run `brain/eval/weekly.py` on the current default (the 19th is the last transcript) and read it in full. The defect
  list goes into the T10 baseline. GPU about 15 min, Claude about 30 min.

### 3.1 Live-brain lived-learning round (wf_318c9b8e-3f7; `_scratch_ll/`), judged on I-LW under A2
State at 19:30:
- r1_math2 `corefer_supersede`: **KILL** (Step 0 G2 fails on 6/6 seeds; life s42 R 10, E 8, no chain moved;
  `MATH2_RESULT.md`).
- B0 parity: **PASS** on both seeds (30/30 identical; R/E = c6).
- r1_hip2 `reply_mismatch`: s42 ss42 running locally, 3 lives queued. On AWS, 4 lives plus 4 base lives are running
  (batch 20261223-1736-2352913).
- r1_voice2 `habit_mismatch`: 4 lives queued locally.

Both remaining candidates act on crossing 2 as declared scaffolds (a host bar 4.0; kappa). Neither builds a shared
code, so a pass is a flip candidate, not evidence for H1.

| Outcome | Next step | Lane | Compute |
|---|---|---|---|
| hip2 or hab A2 PASS on s42+s102 (every life) | Not a flip yet. Run flag-on vs flag-off on L-dev-03 + L-dev-04, weeks 1-2 (`--max-days 14`), 2 sleep seeds, same HEAD and device. Pass = paired delta beyond the D1 band on both lives, plus I-TX read. Then prereg + 6 test lives + reply-level lesion + skeptic + land-result. | GPU (dev) then AWS (test) | about 4 GPU-h dev (est); test 6 lives x 2 arms on AWS about 12 x 7.5 h = $90 over 2 days (est), or 3090 overnight x 2 |
| PASS only under the no-harm reading | Same as PASS, but the dev-life read must show no E rise | GPU | as above |
| KILL (both) | Record it. No third read-side gain or veto lever without an E-DEC table showing "read" is the biggest class (J8). The round's remaining budget goes to RR2. | Claude | 0 |
| hip2 AWS lives disagree with local | Device drift. Use only same-device pairs (HARNESS section 2.3); report both | Claude | 0 |

### 3.2 Born-with-hippocampus (wf_e348303f-626; `_scratch_bh/`)
State: CPU tests 16/16 and the S1/S1b smoke are green. At 1M tokens, A1 runs at 24.4 s/Mtok (2.3x tfm_small) with
6.0 GB peak, and A4 at 31.3 s/Mtok with 12.1 GB. Every arm, host RAG A6 included, is at chance at 1M (A0 recall[0]
0.023, A6 recall[16] 0.0): there is no in-context binding yet at 1M, which is expected that early. Tier 1 s42
A0..A7 is queued (about 42 min per seed, est).

| Outcome at 16M (s42, then s102) | Implies | Next step | Lane, hours |
|---|---|---|---|
| **B0a fails** (A0 recall[0] < 0.40) | In-context binding has not formed at 33M params / 16M tokens. This is a scale/curriculum prerequisite, not a verdict on the store | Do not tune at 16M. Run A0 to 81.8M (WikiText) and read B0a at 32/64/81.8M. If it forms, run Tier 1 at that budget. Either way, RR1 (BabyLM) is next | GPU about 0.3 h for A0 81.8M; Tier 1 at 81.8M about 2.5 h per seed (est) |
| B0c fails (host RAG < 0.60 with binding present) | The battery's query form is unanswerable even with the information | Fix the battery (a harness bug class); no arm verdicts | Claude 0.5 day |
| B0 holds, **B1 fails** (A1 recall[128] < 0.50, null_mass about 1) | The cortex ignores HR (SPEC risk 1) | The one remedy arm `m_warm=32` + infancy r=0.4. If it still fails: a verdict on this read/stream method at this scale; repeat once on BabyLM (RR1) before any wider claim | GPU about 0.7 h |
| B1 holds, **B4 STOP** (A4 within 0.15 on twins, supersession and abstention) | Redo of Memorizing Transformers on this battery. H6 holds here | Report it. No more BH variants on WikiText. RR1 runs ONCE as the data check (H3 for from-scratch). If RR1 also STOPs: kill K1 | Claude report; RR1 as below |
| B1 + B4 hold, **B3 FAIL** (A1 - A2 < 0.15) | The fixed sparse code helps, but co-training from the start buys nothing at this scale; the owner's "same language" claim is unsupported here | Port the CODE (not the co-training) to the live brain as a crossing-1 candidate (RR2-c). RR1 tests B3 again on BabyLM | Claude 1 day build; GPU |
| **B3 FULL or NARROW + B4 + B2** | First support for H1 from scratch | Six seeds (43/44/100/101 on AWS, 2 g5.2xlarge), skeptic, land-result (as a research result, not a flip). Then RR1, then a scale step (medium d=768, 81.8M) | AWS about 3 h, about $8 (est) |
| Mid-run STOP rule fires at 8M (SPEC section 8) | As B1 fail | Remedy arm replaces A1 s102 | GPU |
| B5 or B6 pass | Widens the claim (U5, U2) | Report only. B6 (sleep) feeds RR3 | |

### 3.3 Lived data build (wf_b92daa03-78b, wf_f6fe2b98-70c; `_scratch_data/`)
- State: 11 lives written. Each has had an opus critic pass that meets the bar (the L-test-01 diversity pass is at 4.0).
  The diversity edits are in progress (19:12). BabyLM is prepared (`babylm/data.npz`, 97.8M train tokens, 4.06% unk). The
  LME and REALTALK adapters are built.
- Done when: `validate_life.py` passes all 11 with 0 errors; the registry lists all 11; test sha256 are recorded in
  `_scratch_data/lives/test/SHA256SUMS`; and a no-leak check confirms that no test-life name or value occurs in any
  dev life, the template banks or the BH episode frames.
- If diversity fails on the test lives: they stay test lives (the instrument is valid). The skeleton overlap is reported as
  a caveat. No rewrite unless a validator error.
- Lane: Claude (haiku validators, one sonnet fix pass), about 1 h.

### 3.4 AWS life lane (wf_ea88c88e-189; `_scratch_data/AWS_LIVES.md`, not yet written at 19:30)
- The `life_long` smoke on an A10G (pilot1 staged) gives the first measured minutes per life.

| Measured | Then |
|---|---|
| <= 8 h per full life on A10G | Use AWS for test-life CONFIRM. The flag-off arm is always re-lived on AWS (HARNESS 2.3) |
| > 8 h | AWS for EXPLORE weeks 1-2 only; full test lives on the 3090 overnight (6 lives about 18 h, est) |
| smoke fails | Fix first. No multi-week claim until one full life has run end to end on each device |

### 3.5 D1: multi-week baseline band (new; it gates every multi-week verdict)
- Default stack vs stack-off on L-dev-03 + L-dev-04, sleep seeds {life seed, 1}, all 4 arms, full lives.
- Then E-DEC on the same homes.
- Output:
  - the noise band per life (|ss delta| on every T-measure);
  - the T1-T9 baseline;
  - the decomposition table.
- Lane: AWS 8 lives in parallel (about 7.5 h, about $60 if 8 x g5.xlarge; est) or GPU about 24 h. Pick AWS if the
  3.4 smoke shows <= 8 h.

### 3.6 Closed rounds (no further compute)
- Growth NLL search, hybrid redirect, late leads: wound down 12-23.
- Anytime cooldown: banked (r1_math2 is an EMA-family ensemble).
- g4c4 ablation: closed; counts and replay are taken ground, and e-prop is inert.
- Revive one only if a T-bar needs it: anytime averaging could serve the cortex that RR3 writes into.

### 3.7 Plumbing rules (from today's losses)
- Every launched AWS batch gets a HANDOFF line with its `pull` command and state file. A workflow that stops must pull
  or kill its batches before it exits. Today the ablation results stayed on AWS after the 13:45 workflow stop and were pulled by hand only
  at 18:30.
- A dequeued candidate's lines are removed together, and the backup is kept: b0 lines stayed queued after the math2
  KILL.
- Every queued runner is a new file; never edit one in place.

## 4. Re-runs this plan needs

**RR1. Born-with on BabyLM + life-derived episodes** (after the WikiText Tier 1 reads B0).
- Stream: `_scratch_data/babylm/data.npz` (97.8M train tokens, same 16k vocabulary and 150 reserved name ids). Episodic
  events are generated as in SPEC 2.3, with three changes:
  - (1) tell, query and correction surface forms come from the **dev** lives' ledgers (L-dev-01..05) and the LongMemEval
    knowledge-update items, mapped onto reserved-id names. Test lives never enter training: the no-leak check of 3.3
    runs on the generated stream.
  - (2) Conversation Chronicles sessions (sampled, about 17 MB) replace part of the filler, so the stream has two-person
    dialogue.
  - (3) Co-reference: 30% of entities are mentioned 3+ times (the H3 lever), and the curriculum carries T6 use buckets.
- Arms: A0, A1, A2, A3, A4 (the B3/B4 tests), s42 and s102. Checkpoints at 16M and 98M.
- Bars: B0-B5 unchanged, plus T6-style use-bucket recall reported.
- Compute: per seed about 2.5 GPU-h (A1 24 s/Mtok x 98M = 40 min; A4 51 min; est); six seeds on AWS 2 x g5.2xlarge
  about 8 h, about $20 (est).
- Kill: K1/K2 in section 5.

**RR2. Live-brain candidates on multi-week lives.**
- (a) Any I-LW pass from 3.1.
- (b) The three designs the record deferred for thin lives:
  - entity-barcode Step 0 with oracle identity (`2026-12-22-entity-barcode-port-audit.md`: untested, not killed);
  - the familiarity-weighted re-mention guard (`2026-12-20-entity-identity-research.md` l.181; designed, never run);
  - the assembly tie (`recall_assembly_tie`, opt-in; its test3u failure had 0 living-phase fires).
- (c) The **shared-code addressing candidate** (crossing 1, the H1 test in the live brain):
  - Key every episode by a fixed seeded random expansion + k-WTA of the entity-token state (WRB C3 locus: k_in at the
    entity token, layer 4), stored beside today's key.
  - Recall uses code overlap; the newest episode wins inside one code (the overwrite rule).
  - Default OFF, byte-identical when off.
  - Why this is not the killed DG port: that port expanded rows that carry no entity (d527aca04, 624278109). This one
    expands the only state shown to carry the entity. Taken parts: FlyHash and DG.
- Gate:
  - Built only after E-DEC shows "address" holds >= 25% of the T3/T4 failing rows. If it holds less, (c) is
    expected-fail and is not built.
  - EXPLORE on L-dev-03/04 weeks 1-2: 2 sleep seeds, flag-off at the same HEAD; pass = beyond the D1 band on T3 or T4 on
    both lives, with no T10 class worse.
- Compute: about 1 GPU-h per candidate-life pair at weeks 1-2 (est). Claude: 1 day build for (c), 0.5 day each for (b).

**RR3. Replacing the consolidation scaffold** (gradient sleep into rank-8 adapters; SCAFFOLDS l.10).
- Step 1: run what is already built. `Brain(sleep_rule="kv")` (6427fe1d4) writes a plastic value layer on the frozen
  cortex with the forward-only kv_write night. It was built and never run. I-LW s42/s102, then L-dev-03 weeks 1-4.
  Measures: T8 (hippocampus-off recall of high-use facts) and T9 (KL curve per night) against gradient sleep at the same
  nights. GPU about 3 h.
- Step 2 (only if (c) passes or BH B3 passes): consolidation along the shared code. Each night, episodes above a strength
  bar are written one-shot into a fixed-size sparse value table addressed by the same code, by a delta rule (overwrite
  inside a code, decay by disuse). The cortex reads it through the hippocampal reinstatement path. This means no
  gradient, no frame-keyed LoRA, and the store is removable.
  - Taken parts: memory layers, sparse memory finetuning (Lin 2025), Larimar, the delta rule. The claim is T8 + T9
    jointly in lived talk (U2 + U6).
  - Comparators at equal budget: today's gradient sleep, and a LoRA-replay arm (lived map section 5 fairness note).
- Bar: T8 >= gradient sleep's AND KL <= 1/3 of gradient sleep's at the last night, on 2 dev lives. If it fails: kill K5.

## 5. Kill criteria and the dated checkpoint

**Kill criteria** (each names the method killed. A kill is a verdict on the method, never on the capability; PREREQUISITES
first):

| # | Condition | Killed | What remains |
|---|---|---|---|
| K1 | BH B4 STOP on WikiText AND on BabyLM (RR1) | From-scratch co-trained store as a distinct method at <= 33M / 98M | The code may still help the live brain (RR2-c) |
| K2 | BH B3 FAIL on both streams | The "same language from the start" claim at this scale | A scale step only with an owner decision (compute) |
| K3 | E-DEC: "address" < 25% of T3/T4 failures, OR RR2-c fails on both dev lives | Crossing 1 as the live-brain wall | Crossings 2/3 |
| K4 | E-DEC: "ceiling" > 50% of T3/T4/T5 failures | Every memory-side method for those bars at 1.5B RWKV (they become expected-fail) | The cortex: RR1 at scale, or an attention cortex (owner download ask) |
| K5 | RR3 step 1 and step 2 both miss the T8 + T9 bar | Non-gradient consolidation along these lines | Gradient sleep stays the declared scaffold |
| K6 | Baseline (a), full transcript in context, beats intact on T1-T5 at every checkpoint after the D1 baseline AND after any flip | Our memory system's claim to beat keeping the transcript | Report to the owner as the headline negative; reopen the strategy |

**Checkpoints.**
- **12-24**: D0 read; hip2/hab A2 verdicts; BH s42 B0/B1 read; AWS life timing measured; lives frozen (3.3).
- **12-27**: D1 band + E-DEC table; BH s102 done; RR1 stream built and queued; RR3 step 1 read.
- **12-31**: RR2 (b)/(c) EXPLORE reads on dev lives; BH six seeds if GO; RR1 s42/s102 read.
- **01-07**: CONFIRM on the 6 test lives for anything that passed dev; RR3 step 2 EXPLORE (if gated in).
- **2027-01-14 (the reset rule; HANDOFF: reopen the strategy if fewer than 2 flips)**. The direction continues only if at
  least one of these holds:
  - (i) a flip lands that moves T1-T5 on the test lives beyond the D1 band (counted towards the 2);
  - (ii) BH passes B1 + B3 + B4 on six seeds on at least one stream;
  - (iii) RR3 meets T8 + T9 on 2 dev lives.

  If none holds, the owner gets: the E-DEC table, the K-criteria that fired, and the baseline (a) comparison. The
  options then are another cortex, a larger from-scratch scale, or a different interface primitive. If fewer than 2
  flips land, the HANDOFF reopen rule applies on top of this.

**Compute envelope to 01-14 (est).** GPU: about 6 h/day of the local queue. AWS: about $180 total (D1 $60, test CONFIRM
$90, BH six seeds + RR1 $30), within the $50/day cap when spread over at least 4 days. Claude: designers sonnet, judges
opus (with `_scratch_ll/JUDGE_CRITERIA.md`), readers sonnet, validators haiku.

## 6. Standing judge criteria

`_scratch_ll/JUDGE_CRITERIA.md`: every future designer brief, judge and skeptic reads it and scores each criterion
explicitly. A missing score is a FAIL of the judgement, not of the candidate.
