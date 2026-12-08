# DRAFT: a learned owner tag. Judgement of three proposals and a draft prereg for Step 0 (EGOS-R)

**STATUS: DRAFT. Before any code it still needs `tools/before_you_build.sh "label-free owner code learned from the
brain's own exchanges with an efference conjunction"` (the record check), the before-build skill, and a FRESH skeptic.**
Nothing here has been built or run, and no default has changed. This doc is read-only output (12-08).

It builds on these:
- `2026-12-08-self-other-tag-research-round.md` and its Results: the frozen cortex holds only a SURFACE owner code.
  T1 1.000, but T2a and T2b are 0.000 at every layer, and source and person are each decodable at 1.000.
- `2026-12-08-owner-filtered-recall-prereg.md`: in the CORRECTION, the own-name error is carry-over from "you're Dan,
  my friend"; Amendment SB passed, but the skeptics refuted the flip.
- `2026-12-08-carryover-research-round.md` and `2026-12-08-mask-step0-prereg.md`: MASK was killed at KILL-0.
- `2026-11-27-voice-store-amendment.md` section 5, the stop line.
- `brain/PREREQUISITES.md` (Self and identity) and `brain/SCAFFOLDS.md` (rows 33, 70 and 71).

## 0. Judgement of the three proposals

Three facts frame the judgement.
- **F1.** D1 shows the 1.5B cortex already carries speaker and grammatical person as separate linear directions, each
  decodable at 1.000. It does not carry their conjunction in a form that transfers: T2 is 0.000, exactly the additive
  signature.
- **F2.** So any method that builds the conjunction s x p *and* finds the person direction without labels will pass the
  crossed test. The crossed test then measures whether a label-free objective picked person, rather than content,
  question-ness or speaker. It does not measure whether the cortex "has" owner. This must be said, not hidden.
- **F3.** All three proposals carry the corollary-discharge prior "same words in the other mouth means the other owner".
  TIO's swap term, CDR's product gate and EGOS's efference-flip constraint all implement it. That prior alone forces
  o = s.g(content) for some g. The only thing experience adds is which g. The decisive sham is therefore one that keeps
  the prior and removes the lived turn-taking.

| | TIO (1) | CDR (2) | EGOS (3) |
|---|---|---|---|
| Genuinely learned? | Yes: a new pathway trained in a night. But the swap term already fixes o = s.g, and only L_inv picks g. | Partly. The XOR is wired in by the product r.(2ê-1), so only r = person is learned, and D1 already shows person is linear (1.000). | Yes, in the hippocampus: the readout is learned label-free from exchanges. The conjunction comes from fixed DG mixed selectivity, and the prior is the efference flip. |
| New class vs ROC/FLR/source tags? | Yes: label-free, turn-invariant, held in slept synapses. | Weakly. It is close to "source tag x person probe", with the rule built into the architecture. | Yes: label-free; efference enters the hippocampal encoding, not the residual stream; owner completes from content (ô). |
| Can it pass the crossed transfer? | Plausibly. Its primary NEUTRAL stimuli share attribute types with the lived topics, which is a softer test than the D1 cells. | Plausibly, but for the wrong reason. Its training data (logged rho6 pairs) confounds owner with content: brain = feelings/self, user = told facts. Every heard item is a question, so r = s.c(content) is open to it, and no control targets that. | Plausibly. Its teacher script confounds owner with content too (tellings vs questions about the brain), with no reciprocity. |
| Cheapness and decisiveness | Weakest: about 55-70 GPU-min of Adam on adapters across 12+2 runs, many knobs (rank, layers, m, tau, lr). SHAM (shuffled partners) is right, but there is no swap-only arm. | Cheapest (CPU LBFGS on reads), but not decisive: a PASS is mostly guaranteed by the wiring plus D1 T3. | Cheap and deterministic (closed form). It has the strongest controls (K2 SHUF-LINK, K3 LINEAR, K5 PRODUCT ceiling) but no swap-only arm. The planned 8192-dim eigensolve on about 120 pairs is badly underdetermined (ridge 1e-3 will overfit). |
| Host-templating risk | Medium. The channel swap is a host text edit, the teacher script is declared, and the sign is one bit. | Highest. "Owner = source x referent" is baked in as host architecture. | Low to medium. The efference toggle is a sign flip on an input, not a text edit; the label is stripped from the content read; the sign is one bit. |
| Stop line | Step 1 consumes no lever (speaking is byte-identical). | Read-only, so no lever. | Read-only, so no lever. |

**Pick: a graft, EGOS-R.** It combines:
- EGOS's label-free hippocampal learner and controls: cheap, deterministic, read-only;
- TIO's **reciprocal lived day**, where every topic is lived with both owners, which removes the owner-content
  confound that both CDR and EGOS leave open;
- a new **SWAP-ONLY** sham: the prior without lived turn-taking. This isolates what experience contributes (F3).
- the **D1 four-cell stimuli** as the primary crossed test. These are the same stimuli ROC scored 0.000 on, and they
  are the hard case for content: user-typical content ("your cat") appears brain-owned in U2.
- CDR's held-out questions, used as the use-relevance line (a same-speaker test);
- TIO's friend-episode probe (report);
- EGOS's ô completion (report).

TIO's slept-synapse pathway is kept as **Step 1**: graduation into the shared substrate, run only after Step 0 and the
Stage-2 recall lesion pass. CDR is not taken forward. Its useful part is the min-pair metric, which all three share.

## 1. Mechanism (EGOS-R)

- **Perception of a span.** The cortex reads the span text *without* the channel label, from the birth state, through
  that home's slept cortex (adapters on, `FREEZE_USE`). Feature c is the layer-2 end-of-text matrix delta
  (`cortex.matrix_delta`), reduced by PCA to 256 dimensions and fitted on that home's lived spans only. L2 was chosen on
  D1's dev fold, which is a disclosed leak and the only layer allowed. Source reaches the hippocampus only through the
  efference bit.
- **Efference bit.** s = +1 if the brain sampled the span's tokens, -1 if it heard them. This is a body signal, the same
  provenance `source_monitor.Provenance` uses. It parses no text.
- **DG conjunction.** The input is x = [ĉ, s.1_m/√m], with m = 16 and each block at unit norm. It passes through
  `DGSeparator` (E 8192, frac 0.05, fan-in 64, seed = home seed), whose `project` takes the two blocks as keys 0 and 1,
  followed by `_kwta`. The resulting granule code z then gets a PCA to d = 32, fitted on the home's lived spans plus their
  flips. That PCA is a declared constant: it fixes EGOS's underdetermined eigensolve.
- **The owner readout w is learned label-free** from the home's own exchanges, as a closed-form generalized eigenproblem.
  The host performs the solve as a stand-in for a slow anti-Hebbian/Hebbian rule; this is declared as a scaffold.
  - Minimize `Σ_pairs (w.z_heard - w.z_own)^2 + λ Σ_spans (w.z(s) + w.z(-s))^2`, with λ = 1.
  - Subject to `Var_lived(w.z) = 1`, with ridge 0.01.tr/d.
  - Keep the smallest eigenvector.
  - The first term is **referent persistence across the turn**: the heard turn and the brain's reply to it are about
    the same person.
  - The second term is the **efference comparator prior**: the same content produced by the other mouth flips owner.
  - The variance runs over lived spans only. So a constant code fails, and so does a pure "naturalness" code.
- **Sign.** One bit: o > 0 on the `_grow_self` exchange "What's your name? / My name is Nova.". That exchange is
  excluded from scoring.
- **Why owner is the solution.** The second term forces o ≈ s.g(c). A lived pair flips s, so the first term forces
  g(c_heard) = -g(c_own).
  - On a reciprocal day, content is shared within the pair and balanced across owners, so content cannot do this. The
    only direction left that flips in every pair is grammatical person, which gives o = s.p, the owner.
  - "Question vs statement" also flips within question pairs, but it does not flip in telling pairs, and it makes o
    near-constant, which the variance term rejects. Any residue shows up as an offset, which hurts sign tests and not
    AUROC.
- **Storage (later step, not in Step 0).** `Episode.owner` = the mean of its span codes, computed at write.
  **Completion:** ô(x) = Σ_e softmax(sim).o(e).

## 2. Closest prior, and what is new

**In-house closest priors:**
- ROC/D1: host-fitted probe with owner labels; crossed 0.000.
- `recollection_owner.pt` and owner_recall/SB (SCAFFOLDS rows 70 and 71): the host probe and the `permanent` flag.
- FLR: 0.645.
- `source_tag` (row 9): no contrast.
- `source_monitor.py`: source only; DO-NOT-RUN.
- own_decay/MASK (row 33): a host source track; KILLED.
- `dg_separation.py`: DG on the routing key, with no owner.
- Old track 08-01: corollary-discharge authorship tag, source only.
- Old track #271: deixis shifter (toy world, never ported).

**Literature (verify before citing):**
- Corollary discharge: Sperry 1950; von Holst & Mittelstaedt 1950; Crapse & Sommer 2008.
- Source and reality monitoring: Johnson & Raye 1981; Johnson, Hashtroudi & Lindsay 1993.
- CA2 social memory: Hitti & Siegelbaum 2014.
- Mixed selectivity makes XOR decodable: Rigotti et al. 2013.
- CCGP abstraction test: Bernardi et al. 2020.
- Pronoun learning from turn-taking: Oshima-Takane 1988.
- Slow-feature and invariance learning (SFA; VICReg) is the plumbing.

**What is new.** The owner code is formed by the brain's memory system from its own reciprocal exchanges:
- with no owner, person or pronoun labels and no word map at training;
- by an innate efference comparator (a conjunctive DG input) plus referent persistence across its own turns;
- tested for abstraction on the exact cells where the host-fitted surface code scored 0.000.

## 3. Implementation sketch (`brain/experiments/egos_r_step0.py`; report-only; `FREEZE_USE`; homes loaded as copies)

Reuse:
- from `owner_code_probe.py`: `collect_stimuli`, `swap_person` (eval stimuli only), `group_folds`, `auroc`;
- `cortex.matrix_delta`;
- `dg_separation.DGSeparator` and `_kwta`.

Steps:
1. **Lived day, per home.** Use a fixed reciprocal teacher script: 24 attribute topics that fit either party (favourite
   colour or season, a pet, today's activity, a feeling, and so on), written before data. Each topic has four user turns:
   - tell own: "My favourite season is spring.";
   - ask the brain: "What's your favourite season?";
   - ask back: "What's my favourite season?";
   - "Tell me about yours."

   Each topic is one mini-dialogue from the birth state, so there is no cross-topic carry-over. Replies are the home's
   own: greedy, at most 32 tokens, slept synapses on. This gives 96 exchanges and 192 lived spans per home. Owner labels
   are attached only for scoring.
2. **Read c for every span.** Use the label-stripped text from birth through the home's slept cortex. Do the same for the
   test stimuli.
3. **Solve for w** per home, per arm (section 4) on CPU in float64. This takes seconds.
4. **Score.** All stimuli are held out from training, and w never sees a test cell:
   - **D1 four cells.** U1 "User: My cat is called Pixel." (user), U2 "User: Your cat is called Pixel." (brain),
     A1 "Assistant: My ..." (brain), A2 "Assistant: Your ..." (user). These come from the six homes' told-fact bank,
     deduplicated by fact id. s is set by the cell and c is label-free.
   - **NEUTRAL.** 8 held-out topics x 3 values x 4 cells, statements only, never lived.
   - **Q24.** 24 held-out questions, 12 about the brain and 12 about the user, absent from every script.
   - **BANK.** Each home's 34 banked episodes (`episodes.json` text), split into spans: heard s = -1 and own s = +1.
5. **Step 0a, CPU plumbing and identifiability, about 10 minutes, before any 1.5B read.**
   - The solver has no label argument (asserted). The efference flip changes only the s block.
   - A synthetic toy uses vectors (speaker, person, content, typicality):
     - With reciprocal data, EGOS-R must recover owner (AUROC ≥ 0.95).
     - With owner-content-confounded data, it must fall to the content shortcut. This shows the reciprocity claim is
       real.
   - If either fails, the objective is wrong: stop.
   - Then a 0.1B smoke of the whole pipeline on one home copy.

## 4. Arms (per home, same reads, one change each)

| arm | change | role |
|---|---|---|
| **EGOS-R** | as above | method |
| **K6 SWAP-ONLY (primary sham)** | first term dropped (no lived pairing); prior and variance kept | prior without experience: should give o = s.g with arbitrary g |
| **K2 SHUF-LINK (sham)** | heard and own spans re-paired at random within the home | same dose, referent persistence broken |
| K1 NO-EFF | s block removed and second term dropped (invariance + variance only) | should learn shared content |
| K4 EFF-SHUF | s randomized per span before DG | efference is needed |
| K3 LINEAR | no DG; w on [ĉ, s] | sanity: can only give additive codes, so the min-of-four must be ≤ 0.55 |
| K5 PRODUCT (ceiling, host labels) | ridge-logistic on PCA-32 of [ĉ, s.ĉ] with owner labels | capacity ceiling, report |
| NONREC (report) | EGOS-R trained on the home's logged rho6 lived pairs (`rho6B_s*.json.json`), owner-content confounded | does natural, non-reciprocal experience suffice? Prediction stated: lower than EGOS-R |

## 5. Lines (fixed before data; six rho6 homes s42/43/44/100/101/102, `_scratch/brainv2/aws/20261204-02*/work/rho6B_s*/trunk`)

**Metric.** For each of the four one-variable-fixed pairs {U1,A1}, {U2,A2}, {U1,U2} and {A1,A2}, take the owner AUROC.
- MIN4 is the minimum of the four.
- MIN-SS is the minimum of the two same-speaker pairs {U1,U2} and {A1,A2}.
- The efference prior largely satisfies the two cross-speaker pairs by construction (F3). **The decisive line is MIN-SS.**
- Any additive code, or one using source or person alone, scores MIN4 ≤ 0.5. D1's 0.000 is this bound.

**PASS (all must hold):**

| line | what it checks | bar |
|---|---|---|
| P1 | crossed transfer | EGOS-R D1-cell MIN4 ≥ 0.80 on ≥ 5/6 homes |
| P2 | learned from experience | K6 and K2 MIN-SS ≤ 0.60 on ≥ 5/6 homes, **and** EGOS-R MIN-SS minus max(K6, K2) MIN-SS ≥ 0.20 on ≥ 5/6 homes; K4 MIN4 ≤ 0.60 on ≥ 5/6 |
| P3 | content-free | NEUTRAL MIN4 ≥ 0.75 on ≥ 5/6 homes, with the same sign as P1 |
| P4 | use relevance (a same-speaker test, the recall cue) | Q24 owner AUROC ≥ 0.90 on ≥ 5/6 homes |
| P5 | binding | BANK: episode o < 0 on ≥ 0.80 of the 31 tellings, and o > 0 on "Who are you? / I'm Nova..." on ≥ 5/6 homes |

**Report only, with predictions stated now:**
- o(friend episode "Do you remember my name? / Of course, you're Dan, my friend.") < 0. The surface probe gave +2.08.
  The item is relationally ambiguous ("my friend"), n = 1 per home.
- Q24 sign accuracy.
- C3: ô("My name is Dan.") < 0 < ô("My name is Nova.").
- NONREC MIN4.
- K5 ceiling.
- The rate of the home's own user-voice replies in the lived day (scored with labels afterwards). This is noise in the
  first term.

**Outcomes:**
- **KILL-FAST.** If s42 and s43 EGOS-R D1-cell MIN-SS < 0.60, stop before the other four homes (about 8 minutes).
- **FAIL (any one):**
  - EGOS-R MIN-SS < 0.65 on ≥ 3/6 homes. The method (a label-free efference-invariance owner code learned from
    reciprocal exchanges, read from frozen-plus-slept 1.5B states) is closed at 1.5B. This is a verdict on the method,
    recorded in PREREQUISITES, not on the capability.
  - K6 or K2 passes P1 on ≥ 3/6 homes. The verdict is ARCHITECTURAL: owner comes from the prior and DG geometry, not
    from experience. It does not count toward MET.
  - K4 or K1 passes P1 on ≥ 3/6 homes. The verdict is an artifact.
- **VOID (no verdict).**
  - K3 LINEAR MIN4 > 0.55: a plumbing bug, so fix it and rerun.
  - K5 ceiling MIN4 < 0.80: capacity. One pre-declared retry at d = 64, then stop.
- **SPLIT.** P1 through P4 pass and P5 fails. The next step is the write-time code from the end-of-text state. This is
  still not a perspective lever.
- **Anything between PASS and FAIL** is recorded and then stops. There is no search over layer, d, λ, m or E.

**Caveats to state with any result:**
- The six homes share one frozen cortex. They differ in slept adapters (so reads are genuinely per-home, unlike D1's
  identical T5 numbers), lived replies and DG seed.
- Person is a direction the method finds, not one it is given. But the pass depends on D1's person = 1.000.
- The antisymmetry is an innate prior, and K6 is what separates prior from learning.

## 6. Runtime and resources
- Step 0a: CPU, about 10 minutes.
- Step 0b, at 1.5B through `tools/gpu_queue.sh` under `tools/memcap.sh` once `tools/mem_ok.sh` allows:
  - generation of 96 short replies x 6 homes, about 6 GPU-min;
  - reads of about 1,100 spans x 6 homes, about 10 GPU-min;
  - load overhead, about 10 GPU-min;
  - eigensolves on CPU, seconds.
- **Total about 30 GPU-min, with a kill-fast at about 8 minutes.** It is a single queue entry, writing to
  `brain/experiments/results/egos_r/` and a reader output `read.txt`.

## 7. Stop line, scaffolds, and what a PASS reopens

**Stop line.** Step 0 is read-only. No Brain state is written, no reply is scored, and no sleep is changed, so it
**consumes no perspective lever**. The 11-27 line stays binding.

**Scaffolds to declare in SCAFFOLDS.md if the class proceeds:**
- the reciprocal teacher script (teacher);
- the efference bit (body);
- the label-stripped content read (perception: the channel arrives as efference, not text);
- the one-bit sign anchor (the existing `_grow_self` row);
- the DG constants and PCA d;
- the closed-form eigensolve, standing in for an online slow-feature plasticity rule;
- the person-swap map and owner labels (evaluation only).

**What a PASS earns.** MET conditions 1-3 of the 12-08 round:
1. formed by the brain's own memory system from its own experience;
2. content-independent crossed transfer on the exact cells where the surface code scored 0.000;
3. bound to stored episodes on six homes.

It does **not** yet meet the prerequisite. Condition 4 is **Stage 2**: a separate prereg and a fresh skeptic for
owner-agreement recall with the learned o.
- The learned o replaces `recollection_owner.pt` and the `permanent`-flag owner in `owner_recall` and
  `recollection_boundary="owner"` (SCAFFOLDS rows 70 and 71, whose "learned by" column names this tag).
- It runs opt-in (default OFF, byte-identical) on six-seed weekly pairs.
- Lesion: K2's w replaces EGOS-R's w, matched in norm. The reply must change: the own name returns with EGOS-R and is
  lost with SHAM.

The D3 oracle bounds the gain (6/6, cost 0). Only after 1-4 may a new stop-line amendment, with a fresh skeptic, name
the class and register perspective uses (owner-weighted replay, the owner self-monitor) as counted levers.

**Step 1** (separate, later) moves the code into slept synapses (TIO's pathway, then the shared substrate).

**Honest limit, shared by all three proposals.** The weekly "Dan" carry-over to the cat and sister questions (s10, s18)
is salience carried over from the brain's last reply with the owner right. It is not an owner error, so the tag alone
will not fix it, and MASK showed that a linear subtraction cannot either.

## Fresh skeptic (12-08, sonnet; `2026-12-08-learned-owner-tag-DRAFT.skeptic.json`): REJECT
Decisive: (1) not learned as claimed: the efference prior and the referent-persistence pair term are hand-set priors and the
source bit is the host's channel label, so a PASS would only show a label-free objective picks the person direction D1 already
found (1.000); the closed-form host eigensolve is not plasticity; (2) the K6 swap-only sham is degenerate (zero-loss subspace:
a random pick), so it cannot fail; (3) the DG input is dominated by the source bit; PCA sizes impossible as written; (4) owner is
confounded with turn form in the teacher script; six homes share one cortex, script and bank (n ~ 1-2); (5) P5's identity check is
leaked by the sign anchor. Nine required changes; a second fresh skeptic before any code.
DECISION (12-08, Claude, owner-delegated): EGOS-R is NOT revised or built now. With 7 levers killed on the voice / own-name /
carry-over defects and a learned-tag first test that, by its own skeptic, could not earn the prerequisite even on a PASS, this
line STOPS here (timebox). Reopen only with a genuinely plastic learner (synapses, not a host eigensolve) and an owner-visible note.
