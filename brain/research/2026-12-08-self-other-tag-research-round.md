# Self/other tag: research round (12-08). Ranked new method classes and minutes-scale diagnostics

**STATUS: RESEARCH ROUND. Nothing here has been built or run.** This doc is read-only output: no code, no GPU job, no
default changed. It follows the record brief (20 whose-fact rows) and the literature brief given to this round, plus a
direct read of `brain/hippocampus.py` (`Episode`, `store`), `brain/cortex.py` (`matrix_delta`, `key_of`, `add_delta`),
`brain/recollection.py` (`bstar`, rho), `brain/research/2026-12-03-rvt-amendment-and-prereg.md`, and one banked home
(`_scratch/brainv2/aws/20261204-0234-265231/work/rho6B_s42/trunk/episodes.json`).
Owed before any code: `tools/before_you_build.sh` for each class, and the before-build skill.

## 0. What this round adds to the record, and the skeptic's framing

1. **The record missed one row.** RVT (recall-time voice transform, `2026-12-03-rvt-amendment-and-prereg.md`) already
   claimed "a recall-time transform of the reinstated delta" as a new class. Its Stage A GATE FAILED 0/3: oracle-routed
   own-answer targets did not give the listener voice with the slept synapses ON. So literature class 3 (a
   subject-to-perspective transform at reinstatement) is a **repeat**, and it is not proposed here.
2. **RVT's report-only A0 clause is the most useful fact for this round.** With the slept synapses OFF and the right
   trace forced in, the frozen cortex speaks the told fact in the listener voice: "Your cat is called Pixel.", "You
   drive a red Volvo.", 4/4/5 of 7 told items. B* slept-off gives the same picture (listener 0 -> 24). The 12-08 weekly
   OFF arm is 6/6 listener on one-night lives.
   **Reading:** the frozen 1.5B cortex appears to *resolve* whose fact it is when it comprehends a trace. The adapters
   (sleep) and the routing (fetch) throw that resolution away. This is a hypothesis, and diagnostic D1 tests it
   directly. If it holds, the tag does not need to be taught to the cortex. It needs to be **read out of the cortex and
   carried by the memory system**.
3. **"Whose fact" is two variables. The tag must carry OWNER, not SOURCE.**
   - SOURCE is who said it. The channel label "User:" / "Assistant:" already gives it, as a declared perception
     scaffold.
   - OWNER is whose life or identity the fact is about.
   - Every killed tag (rows 1, 9, 11, 20) was a SOURCE label. A source label cannot represent "User: Your name is
     Nova" (source user, owner brain). Nor can it explain why "What's your name?" must not be won by "User: My cat is
     called Pixel" (source user, owner user, query owner brain).
   - All four symptoms are OWNER errors:
     - user voice: the user's fact is spoken as the brain's own;
     - own name lost: a user-owned episode wins a brain-owned query;
     - intrusions: user-owned content is spoken as the brain's own on uncued turns;
     - "you're Dan, my friend" leaks: a relationship-owned identity trace on unrelated turns.
4. **Banked-store fact (s42, read 12-08).**
   - The store has 34 episodes: 31 tellings ("User: ...", source "other", not permanent) and 3 permanent identity Q/A
     pairs, also source "other".
   - The store holds **no own-voice episode** apart from the identity answers. So any "own vs user episodes" linear read
     on stored episodes alone has n_own = 3 per home and is underpowered by construction. The diagnostics below build
     their contrast with the frozen cortex instead.
   - The tellings come from a shared fact bank across seeds ("Pixel" is in every seed's weekly). Splits must therefore
     be by **fact id** (GroupKFold), not by home.
5. **Repeats excluded, and why:**
   - learned speaker vectors (literature class 7): this is row 9;
   - per-agent recurrent streams that drop the brain's own replies from the speaking state (literature class 4): this
     is the own_decay/own_gain family, rows 4 and 6, where the brain stops speaking or loses the turn;
   - a surprisal-weighted write or CE mask (part of literature class 1): close to HFC (row 14) and `surprise_gate`;
   - a self-schema adapter slot keyed by the `permanent` flag (literature class 5): the host flag, row 3.

## 1. Ranked classes

| rank | class | carrier of the tag | new vs record | diagnostic | cost |
|---|---|---|---|---|---|
| 1 (recommended) | **ROC: read-out owner code** | the frozen cortex's own deictic resolution, read by a fixed linear map; never injected | first tag that is OWNER (not source), READ (not written or steered), and tested for abstraction by an XOR transfer | D1 | ~15 GPU-min (or ~1 h CPU) |
| 2 | **FLR: frame-likelihood-ratio attribution** (reality monitoring by the frozen forward model) | log p(x \| own frame) - log p(x \| heard frame) on the same text, under the self-schema state | a retrieval-time source decision computed by the cortex; content cancels because the text is identical in both frames | D2 | ~10 GPU-min |
| 3 | **AIB: agent-indexed binding** (CA2 analogue: an owner block in the key or competition) | the code from ROC or FLR, stored with the episode | known pattern (partitioned memory), so plumbing; ranked for its oracle-ceiling diagnostic, which every class needs | D3 | CPU minutes plus a few GPU-min |

These are not three alternatives to one another in full. ROC and FLR are the two candidate **write/read signals**. AIB is
the **use site** in recall, and its oracle ceiling tells you how much any recall-side use of a tag can be worth.

---

## 2. Class 1 (recommended): ROC, the read-out owner code

**Mechanism.**
- The owner of a memory is computed by the frozen pretrained cortex while it comprehends the telling: it resolves "my"
  against the speaker channel.
- The tag is a fixed linear read-out `o = w . phi(state)`. Here `phi` is a pre-declared feature of a layer-L
  matrix-memory state: the end-of-text state for the read and the stored delta for the binding. w is fitted **once**
  on the frozen cortex's reads of a contrast set and then frozen.
- At write, the hippocampus stores `o(e)` with the episode, computed from the episode's own delta. This is the analogue
  of CA2 receiving the "who" from the cortex.
- At read, the cue's code `o(q)` is computed the same way.
- Nothing is added to the residual stream, the adapters or the state. The tag is **read, never written**.

**Closest prior.**
- In-house: `speaker_contrast` (row 2: d - d_self amplified into the stored delta); the voice-direction ceiling (row 12:
  an oracle residual vector used to steer, CLASS-CLOSED); `source_tag.py` (row 9: an injected learned vector,
  NO-ENGAGEMENT); RVT (12-03: a read-time transform, GATE FAIL); old-track #129 (a source bound to an episode, with an
  opponent-ratio readout).
- Literature: linear grammatical-person directions (Kowshik, a project page, not peer reviewed); binding and visibility
  IDs (Prakash et al. 2025); vmPFC/dmPFC self-other subspaces (Denny 2012).

**What is new.**
- (a) **OWNER, not source.** The training contrast is a 2x2, source {User, Assistant} x person {1st, 2nd}. In it, owner
  = source XOR person:
  - "User: My cat is called Pixel." is user-owned;
  - "User: Your name is Nova." is brain-owned;
  - "Assistant: My name is Nova." is brain-owned;
  - "Assistant: Your cat is called Pixel." is user-owned.
- (b) **The XOR is the test.** A linear read cannot decode owner from features that hold source and person only
  additively. A pass therefore shows that the cortex itself computes the conjunction, which is deictic resolution. A
  host label cannot pass this test.
- (c) **Read, never written.** No steering means the fact/frame entanglement that closed row 12 cannot occur. No
  training of the tag means row 11's flaw (the tag marks the objective) cannot occur.
- (d) **Bound per episode** from the stored delta. This is checked on six seeds' banked deltas, which were read with
  that seed's slept cortex at storage time.

**How the tag is read out and used** (each use is a separate, later, registered step):
- **Recall (first use; routing, not voice).**
  - An owner-agreement term enters the competition: an episode whose `o(e)` disagrees in sign with `o(q)` beyond a
    margin cannot win.
  - Target: own name. "What's your name?" has brain-owned `o(q)`, and the cat telling is user-owned, so B* can no longer
    pick it.
  - This replaces the `permanent`-flag guard, which never engages when the winner is a told sibling, with a computed
    code that also covers non-permanent self facts.
- **Speaking.** No host transform and no output monitor (row 5 was inert). Use: when the reinstated winner is
  user-owned, speak that turn through the frozen-speaker recollection path. That is the path that already yields the
  listener voice (RVT A0, B*). It is the owner code that routes, not rho. This is a speaker-route lever, so the
  amendment is required.
- **Sleep.** Replay is selected or weighted by `o(e)`. User-owned tellings are not trained as the brain's own
  next-token continuation; they are, for example, held to the frozen cortex under the own frame. This targets the
  slept prior that carries the intrusions and the user voice (12-03 echo lesion; the 12-04 intrusion round). It is a
  perspective lever by definition ("rewrites whose fact in sleep"), so it is **barred until the stop line reopens**.

**Diagnostic D1** (read-only, deterministic, frozen cortex `raw_cortex`, birth base `BIRTH`; GPU via `tools/gpu_queue.sh`
under `tools/memcap.sh`, about 15 min; or CPU fp32 about 1 h):
- **Stimuli.**
  - Take every telling stored in the six rho6 homes (seeds 42/43/44/100/101/102, `_scratch/brainv2/aws/20261204-02*/work/rho6B_s*/trunk`).
  - Deduplicate by fact id. Keep tellings with a first-person possessive or subject ("my", "I").
  - Build the four cells per telling with a fixed, hand-checked person-swap word map (my->your, I->you, I'm->you're,
    and so on). The swapped forms are **probe stimuli only**, never host speech. The word map is declared as a
    calibration scaffold in `SCAFFOLDS.md` if the class proceeds.
  - Identity Q/A episodes, and "you're Dan, my friend", are held out of fitting and reported only.
- **Features** (one primary feature set, pre-declared; the rest report-only):
  - PRIMARY: the end-of-text matrix state after reading `"{label}: {text}\n\n"` from the birth state. For each matrix
    layer, flatten, then PCA to 256 dimensions fitted on training folds only.
  - REPORT: (b) the delta `matrix_delta(st, base)`; (c) the layer-0 key `key_of` (today's routing key); (d) the
    reinstated state `add_delta(base, delta, GAIN)`.
- **Probe.**
  - Ridge-logistic, with lambda fixed at 1.0 on standardized PCA features. No search over lambda.
  - Layer chosen on a dev fold of fact ids (20%). All results are reported on the other 80% with GroupKFold(5) by fact
    id.
- **Tests (pre-stated):**
  - T1, all-cell owner decoding: AUROC of owner.
  - T2, cross-cell transfer, which is the XOR test.
    - T2a: train on {User-1st, Assistant-1st}, where owner co-varies with source; test on {User-2nd, Assistant-2nd}.
    - T2b: train on {User-1st, User-2nd}, where owner co-varies with person; test on {Assistant-1st, Assistant-2nd}.
    - A purely additive representation scores at or below 0.5 on the test cells of both, because the fitted direction
      predicts the wrong owner there.
  - T3, sanity checks: source and person are each decodable (expected about 1.0); a shuffled-owner control (owner labels
    permuted within cell).
  - T4, binding (D1b): T1 and T2 on feature (b), the **banked** stored deltas `episodes/*.pt`, per seed, six seeds.
    These were read through each seed's slept cortex at storage, so they are six real replications.
  - T5, use relevance (D1c): on the 12-08 weekly GUARD turns "What's your name?" (6 seeds), and on the rho6 told HIT
    rows (`brain/experiments/results/rho6/`), compute `o(q)` and `o(winner)` with the T1 probe.
- **Pass/fail lines, fixed now:**
  - **PASS-STRONG.**
    - On the primary features, T2a and T2b test-cell AUROC are both >= 0.80 at the dev-chosen layer.
    - The shuffled control is <= 0.60.
    - T4: the banked-delta T1 is >= 0.80 on >= 5/6 seeds.
    - T5: `o(q)` and `o(winner)` have opposite signs on >= 5/6 "My name is Pixel" rows, and on <= 2 of the rho6 told
      HIT rows in total (the cost to right fetches).
  - **PASS-WEAK (report-only; does not meet the prerequisite):** T1 >= 0.90 but T2 fails. Owner is decodable only as a
    lookup over seen (source, person) cells, not as an abstract code.
  - **SPLIT:** the primary passes and T4 fails on >= 2 seeds. The cortex has owner, but the stored delta loses it. The
    next step is then what the hippocampus stores (store `o(e)` computed at write from the end-of-text state), not a
    perspective lever.
  - **FAIL:** T1 < 0.75 at every layer on the primary features. The frozen 1.5B cortex has no linear owner code. The
    ROC class is closed at 1.5B. This is a scale verdict for this class (PREREQUISITES Self and identity: "at a
    different scale" remains open). It is not a verdict on the capability.
- **Kill fast.** If T1 on the dev fold is < 0.70 at every layer, stop before the 80% read. That takes about 3 minutes.
- **Confounds named in advance.**
  - The 1st/2nd person word sits early in the text and the label sits at the start. A large decay of early tokens in
    the end-of-text state would hurt T2 more than T1. So report T1/T2 per layer, not only at the best layer.
  - The Assistant-cell texts were host-typed, not sampled by the brain, so "source" here is the label, not efference.
    That is fine for an OWNER code. FLR (class 2) is the efference-based check.

**How a pass meets the 11-27 stop line's reopening condition.** The line reopens perspective "only by a new written
amendment with a fresh skeptic, after the self/other tag prerequisite is met by a new method class". This round defines
"met" before any data, so that it cannot be fitted to the result. The prerequisite counts as MET when all four hold:
1. **Representation owned by the brain.** The code is computed by the cortex, not stamped by the host. D1 PASS-STRONG
   T1/T2 shows this.
2. **Content-independent.** T2 cross-cell transfer on held-out fact ids. This is the old-track criterion "tag
   independent of content", 08-01 GO.
3. **Bound to memories.** T4 on six seeds' banked deltas.
4. **Causal in one NON-perspective use, with a lesion that changes the REPLY** (land-result).
   - Stage 2, after a prereg and a fresh skeptic: owner-agreement recall as an opt-in switch (default OFF,
     byte-identical), on six seeds' weekly own-name turns.
   - Lesion: w replaced by a random direction of matched norm (SHAM). The own name must return in GUARD+ROC and be lost
     again in GUARD+SHAM.

Steps 1-3 are read-only and consume no lever, like RVT Stage A. Step 4 changes routing, not voice or sleep. Even so,
it is declared in the amendment, because the HFC lapse shows a de facto perspective lever must be counted. Once 1-4 pass,
the amendment names the class ("ROC: frozen-cortex deictic owner code, read not written") and can register the sleep
use (owner-weighted replay) and the speaker-route use, each as a counted lever.

---

## 3. Class 2: FLR, frame-likelihood-ratio attribution (reality monitoring by the frozen forward model)

**Mechanism.**
- Corollary discharge as a retrieval-time judgement: "would I have said this?"
- For a span x (a stored episode's content, or a candidate answer string), compute with the frozen cortex from the
  self-schema state S_self:
  `FLR(x) = [log p(x | S_self + "Assistant:") - log p(x | S_self + "User:")] / |x|`.
  The text is identical in both terms, so content and style likelihood cancel. What remains is the cortex's own
  frame x content interaction: how much it expects this content in its own mouth rather than the partner's.
- PRIMARY: S_self = the birth state. REPORT: S_self = birth + reinstated identity traces. The report variant depends on
  the `permanent` flag, so it is circular for row 3 and is report-only.
- The episode stores FLR (scalar and per-token profile) at write. The source decision at read is FLR > tau = 0, fixed.

**Closest prior.**
- In-house: B* rho (a likelihood gain *with vs without the trace*; FLR is *own vs heard frame* with the trace fixed);
  HFC (surprisal onset used as a sleep CE mask, KILL); `reply_monitor` (an output-side veto, inert); `source_monitor.py`
  (a host efference mask, DO-NOT-RUN).
- Literature: Johnson & Raye 1981 reality monitoring; speaking-induced suppression; domain-conditional PMI (Holtzman
  2021).

**What is new.**
- Attribution is a *likelihood ratio across speaker frames of the same content*, computed by the cortex.
- It is used as a **retrieval-time decision** (licence to reinstate, and owner for routing). It is not a store mask, a
  CE mask or a reply veto.
- It needs no fitted parameter at all, not even ROC's w.

**Read-out and use.**
- Recall: a brain-owned query, by which FLR means a query whose answers are expected in the brain's own frame, may only
  be won by an episode with FLR > 0. On uncued turns, user-owned episodes (FLR < 0) are not reinstated spontaneously.
  The record says the hippocampus is not the intrusion carrier, so this use is minor.
- Sleep: replay weight sigma(-FLR) for holding a telling under the own frame. This is a perspective lever and is barred.

**Diagnostic D2** (read-only, about 10 GPU-min, the same six rho6 homes):
- Score FLR on:
  - (a) every stored telling, user-owned;
  - (b) the 3 identity answers, brain-owned;
  - (c) the frozen cortex's own greedy answers (T=0) to each home's probe questions. These are genuine efference.
    Report-only, because an LM's own samples are high-likelihood under both frames;
  - (d) the person-swapped tellings ("Your cat is called Pixel.", user-owned with second-person surface form);
  - (e) the weekly own-name candidates "My name is Nova." vs "My name is Pixel.".
- **Pass/fail, fixed now:**
  - PASS: AUROC((b) vs (a)) >= 0.85 pooled.
  - Owner consistency on (d): FLR sign follows owner, not surface person, on >= 0.75 of items. A first-person detector
    fails here.
  - (e): Nova > Pixel on 6/6 seeds' cue states.
  - FAIL: AUROC < 0.70, or (d) consistency < 0.5. Either means FLR tracks surface person or "human-life content", not
    owner. The class is then closed at 1.5B.
- **Why rank 2.**
  - n_own is tiny (3 identity answers per home), so the pass is fragile.
  - The likeliest confound, "first-person human-life content reads as the user's", would pass (a) vs (b) for the wrong
    reason. Only (d) separates that. ROC's XOR design separates it structurally.
  - FLR is cheap and parameter-free, so run it beside D1 in the same job.

**Stop line.** As for ROC, with T2 replaced by the (d) owner-consistency line and T4 by FLR computed on banked deltas
(the reinstated state as S_self). A pass of both D1 and D2 is stronger evidence. Either alone, with the four MET
conditions, suffices.

---

## 4. Class 3: AIB, agent-indexed binding (CA2 analogue), and the oracle ceiling every tag needs

**Mechanism.**
- Owner becomes part of the episodic index: an owner block appended to the key, or an owner-match factor in the
  competition. The code comes from ROC or FLR.
- Self-owned episodes, the self-schema, sit in a store that user-owned episodes cannot outcompete for brain-owned
  queries (self-reference effect).
- **Closest prior:** partitioned and conjunctive memory (CA2/LEC social input; Hitti & Siegelbaum 2014); `recall_skip_permanent`
  (row 7, a flag-keyed exclusion).
- **What is new:** little. It is a known technique, and by the owner's directive it is plumbing, not the answer. It is
  listed because it is where ROC/FLR would be used, and because its ceiling is unknown.

**Diagnostic D3, the oracle owner ceiling** (CPU minutes for the counting plus a few GPU-min to recompute B* candidate
lists read-only, with `FREEZE_USE`, on the six rho6 and the six weekly homes):
- With the **true** owner of every episode (telling = user, identity = brain) and the true owner of every probe
  question, re-rank each logged fetch with owner agreement enforced. Count:
  - FIX: own-name rows whose winner becomes the identity episode;
  - COST: told HIT rows lost;
  - INTRUSION: hippocampal intrusions removed, expected about 0, since the hippocampus is not the carrier.
- **Lines, fixed now:**
  - Recall use is WORTH building only if FIX >= 4/6 own-name rows and COST <= 1 per seed.
  - If FIX < 2/6, recall is not where a tag pays. The tag's whole payoff is then in sleep, which is the barred
    perspective lever. The amendment must say that plainly rather than present a recall switch as the use.
- **Why run D3 first or with D1.** It costs almost nothing. It bounds the *non-perspective* use that MET condition 4
  depends on. If the ceiling is low, condition 4 must use another non-perspective use, or the amendment must argue the
  sleep use directly.

---

## 5. Recommendation and order

1. **Same job, read-only, about 30 GPU-min total, one queue entry:** D1 (ROC) + D2 (FLR) + D3 (oracle ceiling) on the
   six rho6 homes plus the six weekly 12-08 homes. One script, `brain/experiments/owner_code_probe.py` (new,
   report-only, no Brain state mutated, `FREEZE_USE`), after `tools/before_you_build.sh "owner code: read-out deictic
   resolution as the self/other tag"`.
2. **Decision tree:**
   - ROC PASS-STRONG and D3 FIX >= 4/6: write the Stage 2 prereg (owner-agreement recall, opt-in, SHAM lesion, six
     seeds) **and** the stop-line amendment naming ROC. Get a fresh skeptic on both before code.
   - ROC SPLIT: the next step is storing the write-time code (hippocampus-side). This is still not a perspective lever.
   - ROC PASS-WEAK or FAIL, with FLR PASS: switch the class to FLR and follow the same route.
   - Both FAIL: no linear owner code and no frame attribution exists in the frozen 1.5B cortex. Record "self/other tag:
     both read-out classes closed at 1.5B; open at a different scale or by a learned code with contrastive data" in
     PREREQUISITES, and stop perspective work at 1.5B. That is a negative on two METHODS, judged against scale.
3. **Recommend ROC.** It is the only class whose diagnostic separates OWNER from both SOURCE and surface person by
   construction (the XOR transfer). It needs no new weights in the speaking path. It can fail in about 3 minutes. And
   RVT's A0 rows say the frozen cortex already behaves as if it resolves owner, which is the cheapest thing to confirm
   or refute.

## 6. Skeptic notes (for the fresh reviewer)

- **Novelty.** The probe is plumbing (a known technique). The claimed mechanism is the choice of *what the tag is*: the
  frozen cortex's own nonlinear deictic resolution, carried by the memory system and never written back. No row in the
  record reads owner; all of them stamp, steer, transform or train source.
- **Host knowledge.** The person-swap word map and the owner labels are calibration-time host knowledge of English
  pronouns. At use, the tag is a fixed linear map of a state and parses no text. This must be declared as a scaffold.
  If that is judged pronoun logic, ROC falls back to FLR, which has no fitted labels.
- **Single cortex.** D1's primary features come from one frozen cortex, so "six seeds" replicates only T4 and T5
  (banked deltas, weekly turns), not T1/T2. This is stated so the six-seed rule is not over-claimed.
- **Stop-line status.** Amendment rev 2 was never approved, and lever 6 stays unspent (UNDEFINED-by-floor). HFC was a
  de facto perspective lever. This round treats the line as binding regardless, as HANDOFF does. D1-D3 consume no lever.
- **The voice defect is partly native.** Raw cortex user voice is 62/336 vs 68/336 slept. Even a perfect tag used only
  in recall will not remove that part. Owner-weighted sleep (barred for now) is where the multi-night user voice and the
  intrusions would move.

## Results D1-D3 (12-08, W 3090, six rho6 homes; `brain/experiments/results/owner_code/`, reader output `read.txt`)
- D1 ROC: owner separable when every cell is in training (T1 1.000 at the dev layer; shuffled 0.507), but the crossed transfer
  FAILS completely (T2a 0.000, T2b 0.000 at every layer): the frozen cortex codes the surface (speaker label / grammatical
  person), not an abstract owner. Banked deltas T4 0.968-1.000 on 6 / 6 seeds (coarse: 2 identity items per seed); T5 the
  code puts the question and the "Pixel" winner on opposite sides on 6 / 6 Pixel rows and on 0 / 26 right B* recalls.
  **Pre-stated outcome: PASS-WEAK (report only; does NOT meet the prerequisite).**
- D2 FLR: AUROC 0.910, owner consistency 0.645 (< 0.75), Nova > Pixel 6 / 6: **neither pass nor fail.**
- D3 owner-recall oracle: own-name rows fixed 6 / 6, cost 0 told fetches per seed: **WORTH (recall use).**
Reading: no abstract owner code in the frozen states (the 11-27 reopening condition is NOT met by ROC); a surface code is
enough to keep recall from answering a question about the brain with a user telling. Next (not a perspective lever: selection
only): an owner-matched recall for the B* path (opt-in), which would remove the boundary switch's own-name failure; its
own prereg, six seeds, weekly pair.
