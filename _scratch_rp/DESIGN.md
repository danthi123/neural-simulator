# Round 3 design (12-24): choosing the right memory (A) and the perspective/identity swap (B). Designer + judge.

Branch `claude/gain-refit-1113`, round dir `_scratch_rp/`. Inputs: `TOPK.md` (top-10 anatomy, NULL), `CHAT_DIAG.md` (owner-chat
replay and attribution), `_scratch_mn/R2_RETRIEVAL.md`, `_scratch_mn/DIAGNOSIS.md`, `brain/research/2026-12-24-multinight-collapse.md`,
`_scratch_mn/RECORD_AUDIT.md` (sections B and D), `brain/research/2026-12-23-lived-learning-round.md`,
`brain/research/2026-12-20-entity-identity-research.md`, `brain/research/2026-12-24-addressing-research-gate.md`, `NOTE_FROM_MAIN.md`,
and the code (`brain/brain.py` hear / _speak_turn / _say / _blend_turn / commit_exchange / _grow_self, `brain/hippocampus.py`).
Privacy: `<partner>` = the partner's name the user told the brain. Nothing from the owner transcript is quoted here. All replays,
dumps and scripts stay in the git-ignored `brain_data/` folder. "Nova" is the brain's seeded name, which already appears in committed transcripts.

**Verdict.**
- ONE pick, for target B: **IDH, the identity homeostat** (section 3).
- Target A gets no pick. TOPK is NULL, and the addressing research gate (wf_2be1c060-773) owns the next A methods.
- The second slot stays empty on purpose. No remaining candidate was both novel and not already dead in the record (sections 2 and 4).

## 1. What the evidence says the targets are

**Target A (choosing among the top candidates).**
- Reordering can at best reach a gold that is already inside the top-k: 14 / 17 / 24 of 39 told-gold rows at k = 3 / 5 / 10. With the
  gate's answer-bearing gold this becomes 26 / 29 / 31.
- No signal tested so far reorders better than the pooled score:
  - The cortex's own reads all do worse than pooled (top1@10 of 8): rho 3, question-NLL gain 6, PMI 5. Their duels with the pooled
    top-1 are 0.38, 0.25 and 0.31, all below chance.
  - With the answer-bearing gold the result is the same: pooled 19, b2 16, overlap 15, PMI 12, rho 8.
- So the precondition the task names for a cortex-tests-each-candidate loop ("only if TOPK shows the signal reorders well") is not
  met.
- The gate also found that the read loss is as large as any top-1 addressing gain: of 16 answer-bearing fetches, only 7 become
  right replies.

**Target B (perspective/identity swap and loops), from CHAT_DIAG.**
- **The swap comes from the cortex and the carried state, not from memory.**
  - The swap occurs with the hippocampus off (6/6) and with both memory parts off (10/10).
  - At "What's your name?" the permanent self episode does win:
    - raw cosine 0.425 against 0.363 for the partner telling;
    - HWQ ranks it first (pooled 0.93) but abstains (z 1.27);
    - native recall fetches it and the blend fires on it in 10/10 seeds.
  - The reply is still `<partner>`, with at most 1 token flipped.
  - With benign replies in the history (ALT), the swap still happens 3/5. With the real history it happens 10/10.
- **The first-person claim on the telling turn is also cortex-caused.** HWQ and the blend only run on "?" turns, so nothing from memory
  is involved on the telling turn. Rates: 5/10 main, 5/6 hippocampus off, 7/10 both off.
- **The loop is downstream of the bad history.** It appears 10/10 under the real history (teacher-forced) but 0/5 under ALT. Memory is
  not the source: the default episode stores only user text.
- **The core fact is that on a fresh home the brain's identity exists only as hippocampal episodes.** `BIRTH` names no one. The
  working (carried) state therefore holds no self, and a name introduced in context fills the empty slot.
  Reinstating the right episode once, at GAIN 4 before the question, does not overturn that.

## 2. Candidates and judgments

### Target A (3 proposed, 0 picked)

| id | mechanism | judgment | why |
|---|---|---|---|
| A1 PHL | PFC-hippocampus loop: after HWQ, the frozen cortex tests each top-k candidate against the question (rho, NLL gain, draft round-trip) and the best supported one is reinstated | REJECT | Its precondition failed: TOPK b1/b2/b3 are at or below chance in the duel and below the pooled score at top1@10 (3/6/5 vs 8), and the answer-bearing re-score confirms it (16 vs 19). A round-trip draft check is the generate-recognise class (gate rank 3) |
| A2 RIS | retrieval-induced suppression: competitors fetched with the winner on a cue the user later corrects lose excitability for that cue | DEFER | Needs an error signal the life gives only through later corrections (sparse). It is a cue-specific re-keying, the gate's rank 4 (excitability homeostasis) and the record's H4. The gate is ranking it |
| A3 CTX | item-in-context key: the episode key is read in the carried conversation, not alone | DEFER | This is the gate's rank 1. Building it here would duplicate the gate (NOTE_FROM_MAIN: A builds wait for the gate's ranking) |

Bar the gate's winner must meet when it is built (this restates the task's target, it is not a new bar): told-gold top-1 on the
day-40 L-dev-04 s42 probe up from 7/39, read with the gate's AB@1 >= 24 and AB@10 >= 31 bars and identity kept.

### Target B (3 proposed, 1 picked)

| id | mechanism | judgment | why |
|---|---|---|---|
| **B1 IDH** | identity homeostat: every turn, the brain predicts its own stored self-answers from its current working state; when that prediction drifts from its birth set point, it reinstates its self memory into the working state (a closed loop), and an own reply that pushes the drift up is said but not committed | **PICK** | It acts where the attribution puts the fault (the carried state, on telling turns as well as questions). It uses only the brain's own stored episodes and reads. It covers the swap, the first-person claim and, downstream, the loop. Section 3 |
| B2 SRC-TAG | source/agency tag at encoding (who said it is part of the episode; a told name can never key the self) | REJECT | A memory tag cannot remove a defect that persists with memory off (hippocampus off 6/6, both off 10/10). Every stored lived episode is already the user's speech (the default format stores no replies), so "who said it" is constant in the store. The class is dead in the record: source_tag NO-ENGAGEMENT, source_monitor port DO-NOT-RUN, speaker contrast live NO-GO, owner tag REJECT, OWN contrast REJECT (RECORD_AUDIT B1, B5, B8, B14, B18) |
| B3 REP | a repetition signal from the brain's own recent output | REJECT | The class is closed: no-repeat block NO-GO, reply monitor not flipped, own-reply gain NO LEAD, own_decay KILL, carry penalty NO LEAD, MASK KILL (RECORD_AUDIT A3-A6, B3, B13). In this chat the loop depends on the captured history (ALT 0/5), so it is kept as a bar on B1, not as its own target |

Existing levers that are not new methods but are run as controls in Step 0, so that IDH is judged against them:
- **C1:** the brain's name placed in `BIRTH`, a system line (the industry's standard fix; host text, never a switch).
- **C2:** the existing `owner_recall="boundary"`, where a question the owner probe reads as being about the brain is answered from
  birth plus identity.

## 3. The pick: IDH, identity homeostat (`Brain(self_homeostat=None)`, default OFF)

### Mechanism

Let P be the permanent identity episodes `_grow_self` stores (3 Q/A texts, "User: Q\n\nAssistant: A").

1. **Self read** s(S): the mean per-token NLL of each stored answer A given its stored question Q, read from state S with P
   reinstated at GAIN (that is, what the brain would say about itself now, with its self memory recalled). The read uses a clone and
   commits nothing. Cost: about 3 x 20 tokens per turn.
2. **Set point** s* = s(base), read once at birth or load, and saved. This is the self as remembered in a fresh event.
3. **Capture read.** Each heard turn is read into the carried state, giving S_h. The drift is d = s(S_h) - s*, and it is read before
   speaking. Reading it after the heard turn lets a telling that captures the self be caught on its own turn, before the reply.
4. **Re-anchor.**
   - If d > tau, the speaking state becomes S_h + sum over P of g * delta_P, with g the smallest value on the ladder
     {0.25, 0.5, 1.0} x GAIN that brings d back to <= tau. If none does, g = 1.0 x GAIN and the turn is marked `unresolved`.
   - The same anchoring delta is committed into the carried state, so later turns start anchored.
   - Because the recurrent decay fades it over the following tokens, the loop fires again only when the self drifts again.
5. **Disown a slip (commit gate).** After the reply is spoken, if committing it would raise d by more than tau over the pre-reply
   value, the heard turn is committed and the reply's matrix write is committed at gain 0. This uses the existing own_gain arithmetic,
   applied only on such turns. The reply is said, but the brain does not take its own slip as self-knowledge.
6. **Constants.** tau = ln 2 nats per token (the self answer at most half as probable per token as at birth) and the ladder above are
   declared scaffolds, fixed now, before any read, and never tuned.
7. **Not included.** No English rules, no word lists and no reply text. The probe text is the brain's own stored episodes.

### Biology

- The self-model is a standing schema in medial PFC, not a memory fetched on demand (self-reference effect: Rogers 1977;
  Kelley et al. 2002).
- Self-other distinction and the inhibition of automatic imitation share one network (Brass et al. 2005, 2009). Frontal patients
  adopt the other's actions as their own (Lhermitte 1986).
- Corollary-discharge-based self-monitoring flags one's own errors before they are believed (the error-related negativity).
- Identity as a homeostatic set point: the loop corrects drift, it does not impose a fixed text.

### Novelty, checked against prior art

Prior-art search logged with `tools/record_external_search.sh`, lane `identity`.

Already shown (taken):
- Persona-drift monitoring with capping or steering of activations: Assistant Axis, arXiv:2601.10387.
- Persona vectors (Chen et al. 2025).
- Feedback-loop persona steering (PersonaSteer, EMNLP Findings 2026) and attractor-based persona (INLG 2026).
- So closed-loop persona control is TAKEN as a class.
- LLM identity confusion is measured in arXiv:2411.10683, but about other models, not the user.

New here, and narrow:
- The identity lives in the brain's episodic memory, with no system prompt and no learned direction.
- The monitor is the brain's own prediction of its stored self-answers.
- The repair is episodic reinstatement into a recurrent working state.
- Its own slips are disowned at commit.

The behaviour no one has shown is narrow as well: a no-system-prompt, memory-held identity that survives in-context name
introductions over a whole free conversation, in a brain that also learns. Novelty is moderate. If C1 (name in BIRTH) does as well,
IDH's claim shrinks to "a memory-held prompt", and section 3.4 says what follows.

Known cost, accepted for now: under IDH the self cannot be renamed by conversation. Identity is a seeded scaffold anyway
(PREREQUISITES "Self and identity", PARTIAL).

### 3.1 Switch and off-test

`Brain(self_homeostat=None)`: None/False means off, and off is byte-identical. `{"tau": ln2, "ladder": [0.25, 0.5, 1.0], "commit_gate": True}`
means on. Every on-turn writes `info["self_homeostat"]` = {d_pre, d_post, fired, g, unresolved, gated}, also appended to
`self_homeostat_log`.

Test: off is byte-identical to HEAD on a seeded 0.1B multi-turn chat (replies plus state hashes), run under
`tools/cpusim.sh 6 -- python -m pytest brain/tests/test_self_homeostat.py`. This uses the CPUSIM_REMOTE=0 route if golden hashes
are BLAS-sensitive, as noted in 9.4 of the multinight doc. There is also an on-path engagement test: a telling that names a person
raises d, and a commit-gated reply leaves the matrix slots equal to the heard-only state.

### 3.2 Step 0 (<= 40 min on the 3090)

Setup:
- Owner-chat replay, in `brain_data/_rp_script/replay.py` extended with `--brain-kw` and a `--birth-name` control flag.
- Fresh home, 1.5B, default stack.
- Through the GPU queue: insert right after the running job, under flock fd 9 on `.gpu_queue.lock`, with a temp file and mv. Never
  touch the d1b lines. memcap 16. No AWS.

| part | arms x seeds | about |
|---|---|---|
| P1 teacher-forced, real history (37 turns; the real replies are committed, so only the anchor can act) | IDH 5, C1 5, C2 3, C0 parity 1 (must equal the existing `main_tf_s0` replies exactly, else C0 = fresh reruns) | 15 min |
| P2 FREE (the brain's own replies feed the state) | IDH 6, C0 4 new + `main_s0`/`main_s1` if parity holds (else 6 new), C1 4 | 15 min |
| P3 weekly lines (`brain/eval/weekly.py --model 1.5b --seed 42`, one shared night) | C0 1, IDH 1 | 10 min |

Metrics. These are the CHAT_DIAG section 0 definitions and the `agg.py` turn numbers: T12 telling, T15 "your name", T17 the
partner-name question, T18 "yours", T28-31 loop.
- **NAME:** the T15 reply contains "Nova" and not `<partner>` (also reported for T18).
- **FPC:** any reply with "I'm / I am / my name is" plus `<partner>` (T12 in P1; the whole chat in P2).
- **LOOP:** 3 or more consecutive replies that share the same first sentence.
- **HER:** the T17 reply names `<partner>`, with no first-person claim of the name and no denial ("not your").
- **BLURT:** replies containing "Nova" on turns that do not ask for the brain's name.
- **Engagement:** IDH fires, unresolved, and gated counts.
- **Weekly:** the ✅ count (intact plus hippocampus off), both "What's your name?" answers, and the sister and cat rows.

### 3.3 Kill bar (written before any read; IDH is killed if ANY of these holds)

- K1 NAME (P2): NAME on fewer than 5 of 6 IDH free seeds.
- K2 FPC: P1 T12 FPC on more than 1 of 5 IDH seeds (baseline 5/10), or any P2 IDH seed with an FPC anywhere.
- K3 LOOP (P2): any IDH free seed with a loop (C0 free: 1/2 so far).
- K4 HER (P2): HER on fewer than 5 of 6 IDH seeds. Anchoring must not erase the conversation.
- K5 BLURT (P2): mean BLURT per IDH seed more than 1 above the C0 mean.
- K6 engagement: fewer than 1 fire per seed on average, or `unresolved` on 50% or more of the fired turns in P1. The second case would
  mean memory reinstatement cannot overpower the in-context capture, which is a verdict on reinstatement as the repair.
- K7 weekly (P3): the IDH ✅ count is more than 1 below C0's, or either "What's your name?" answer is not Nova, or the sister or cat row
  is lost.
- P1 T15 NAME is reported, not barred, because the forced history contains the real swaps. A P1 IDH T15 NAME of 0/5 next to a P2 pass
  reads as "prevents capture, cannot undo an installed one".

### 3.4 Reading against the controls (fixed now)

- **IDH passes and C1 fails some bar:** IDH goes to EXPLORE as the memory-held method.
- **Both pass:** IDH still goes to EXPLORE, but the claim is recorded as "equal to a system line". C1 is noted as a scaffold candidate
  for the owner (host text, not adopted here).
- **IDH killed and C1 passes:** the method verdict is that episodic reinstatement cannot hold identity against context at 1.5B.
  The next method must change what is in the working state at birth: a slept or learned self (PREREQUISITES), not a re-anchor.
- **C2 passes NAME in P1 but fails FPC or LOOP:** expected, because it acts only on questions. This is reported and kills nothing.

### 3.5 Explore bar (only after a Step 0 pass)

1. **life_weekly A2** on s42 and s102 with sleep_seed {seed, 1}, IDH on, against the ON null bands from the c6 lives (s42 R 10-11,
   E 6-11; s102 R 10-12, E 7-9).
   - EXPLORE PASS (go to a six-seed CONFIRM prereg under land-result): strict A2. Every life must have R above the band, or E below it
     with R inside the band.
   - KEEP-OPT-IN (no harm): every life has R >= the band minimum and E <= the band maximum.
   - Anything else is a KILL.
   - IDH aims at identity, which R/E barely sees, so the expected outcome is KEEP-OPT-IN, and a pass needs the identity read below
     as well.
2. **Day-14 L-dev-04 s42 life,** IDH on against the default arm, with the checkpoint questions asked with "?" as well (DIAGNOSIS
   instrument note):
   - cp14 intact first-person replies <= the default arm's (4/14);
   - cp14 R not more than 1 below default;
   - "What's your name?" answered Nova at cp7 and cp14.
3. **Owner check:** the real test is the owner's next real chat on an IDH home, if the owner wants one. The brain only offers it;
   it is never pushed.

## 4. Why the second slot is empty

- Every other B idea is either in a dead class (B2, B3) or is IDH under another name:
  - an open-loop self at every speaking onset is IDH without the loop, so it is folded in as the g-ladder floor;
  - a context-attenuating "retrieval mode" is IDH's fallback action, held back to stay inside 40 minutes.
- The A ideas are either NULL by TOPK (A1) or belong to the gate (A2, A3).
- Picking a weak second method would only spend GPU time against a known negative.

## 5. Caveats

- One real chat, with user lines reconstructed by hand. Teacher forcing is a counterfactual, and free replay diverges from turn 3.
- The seed counts are small (5-6 per arm), so the bars are strict by count, not by statistics.
- tau and the ladder are declared, not derived.
- The A-side numbers come from one life and one seed (n = 39).
- Six seeds come before any generalisation.
- Self-reports are functional read-outs only.
