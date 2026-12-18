# Interference research round, 2026-12-17 (synthesis)

Scratch note. No tracked file was edited and no GPU job was run. Inputs: three sweeps (the record, ML, biology), the
three 12-17 design notes, and `brain/experiments/results/elw_s0/elw_s0.json`.

## 0. What the wall is, read again

- Fact (4): in a 30-step mini-night, sibling transfer is at least the own question gain in every arm (U 1.19 nats per
  nat; ENT 1.44; VAL 1.18; RAND 1.70).
- Two things in the ELW JSON narrow this.
  - **A large part of "transfer" is not frame-specific.** U raises the new value by 12.7 nats at the IDENTITY prefixes
    ("What is my name?"), against 19.1 at sibling prefixes and 16.0 at its own question. So about two thirds of the
    sibling number is a value-word prior that rises everywhere. The rest (about 6 nats) is frame-specific.
  - **The number is dlog p from a very low baseline.** The before/after values are thrown away (`elw_s0.py` line 374).
    A 19-nat rise from -30 does not surface. The margin against the sibling's own value is never read.
- Why every arm transfers (the linear algebra, from Ren and Sutherland's eNTK and from ROME):
  - A step on the own prefix moves the output at another prefix by about <k_other, k_own> in the adapter's input space.
  - The adapter's key is RAW: `plastic_cortex.py` `_cmix` line 315 computes `(k_in @ A_k) * gk @ B_k` on uncentred
    `k_in`. Raw cosines are 0.69-0.99 for every pair (AEW S0a), including the entity token.
  - The shared mean direction of `k_in` works as a bias input. Gradient descent learns the strongest mode first (Saxe,
    McClelland and Ganguli). That mode is "mean input -> new value word", which fires at every prefix.
  - ELW moved the credit to the entity row but kept the raw key. Its identity transfer fell 5x (2.9 vs 12.7 nats), but
    the sibling transfer did not. "My cat" and "My goldfish" share most of their raw entity-token key.
- So no tested arm has changed the key's GEOMETRY at the write. AEW projected off raw competitor rows. ELW masked rows.
  WRB read a frame-dominated readout. Rank 64 added capacity on the same key. The three picks below each change what
  the write sees: the key's geometry, the key's code, or the target at the sibling's prefix.

## 1. Shared instrument fix (run before any method, about 10 GPU-min, report-only)

Every Step 0 below uses these reads. They change only `aew_s0.mini_read` / `mini_metrics` and the `elw_s0` report.

- Keep the absolute log p before and after. Do not strip them.
- Split TRANSFER-SIB into told-prefix rows and question-prefix rows.
- Add the margin at each sibling question prefix: M = lp(sibling's own value) - lp(new value). This needs the
  siblings' own value tokens in `mini_read`.
- Define selectivity S_Q = TRANSFER-SIB(question rows) / OWN-Q. U is about 1.2 today. All gates below use S_Q.
  A ratio of ratios cannot be passed by shrinkage alone.
- Trajectory (the Saxe test): U with `--steps 480` and `sleep(trace=...)` reads at steps 30, 60, 120, 240 and 480,
  plus one arm at lr 1.25e-4 for 480 steps (Brain `sleep_lr`). Both seeds.
- Rules, fixed now:
  - If U's S_Q at step 480 is at most 0.5 on both seeds, fact (4) is the early broad-mode phase of a night. Then the
    method gates below are also read at step 120, not only at 30.
  - If U's S_Q stays at 0.8 or more at step 480 and in the low-lr arm, the shared mode is not outgrown by a longer or
    slower night. A slow-cortex regime alone is then ruled out (this is why it is not a top-3 method).
  - If median M at sibling question rows stays at +3 nats or more after 480 steps, on 80% of rows or more, the
    mini-night overstates capture. Then the method gates use M instead of S_Q.

## 2. Ranked methods

### Method 1: experience-whitened entity key (anti-Hebbian decorrelated write)

**Mechanism.**
- The brain keeps a running second-moment matrix C_l of each layer's adapter input `k_in`, from its own wake activity.
  This is the role of lateral anti-Hebbian inhibition and subtractive normalisation.
- In sleep, the write uses the whitened key. The A credit for a replayed token becomes (C_l^-1 k)^T g instead of k^T g.
  The B credit becomes (C_z^-1 z)^T g, where z = k A and C_z = A^T C_l A (r x r).
- The forward is unchanged. Afterwards, a change made at the own prefix reaches another prefix only in proportion to
  k_other^T C^-1 k_own (the whitened similarity), not the raw dot product.
- The mean direction and the frame directions carry the most variance in C, so the write mostly bypasses them. The
  entity directions are rare in wake text, so the write mostly lands on them.
- Two forms: W-ALL whitens credit at every row, with no host locus, and is the deployable form. W-ENT whitens only at
  the entity rows the catalog labels, and is a diagnostic.

**Code anchors.**
- The credit hook goes into `brain/experiments/aew_s0.py` `CreditHook` (line 520) and `_make_centred_cmix` (line 639),
  as a new straight-through mode. The A and B paths of `plastic_cortex.py` `_cmix` (line 315) both get it.
- The masks come from `elw_s0.py` `build_masks` / `mask_specs`. The SGD path is `aew_s0.sgd_swap` (line 666) with
  `pick_sgd_lr` (line 975).
- C comes from the WRB calibration source (`wrb_s0.py` CALIB_SOURCE = `mix_night_screen.py` PROMPTS), adapters off,
  frozen once. Ridge lambda = 1e-2 x trace(C)/d. Report the number of rows and the effective rank.
- If deployed: a `Brain(write_key='whiten')` switch, with C updated in wake (`brain.py` turn path). Default OFF.

**Evidence.**
- ROME and MEMIT get their specificity from the C^-1 key (Meng et al. 2022, 2023). Hu et al. 2024: the interference
  term vanishes only for orthogonal keys.
- Ren and Sutherland 2025: transfer equals the gradient-feature kernel.
- Saxe et al. 2019: whitening equalises the speed at which modes are learned, so the discriminating mode is no longer
  last.
- Old track: subtractive normalisation (sum dw = 0) was the one effective selectivity lever (N=8, 3/6 to 5/6).
  systems-consolidation: a BTSP subtractive-normalised write plus a read-only read was 6/6. BCM broke a V1 common-mode
  input on 3/6 seeds.
- New core: centring takes unrelated value-token pairs to cos about 0.1 (geo). The C3 entity-token read separates
  siblings (s42 WIN 0.87, CAP 0.10; s43 WIN 0.70, CAP 0.375).

**Novel vs plumbing.**
- Plumbing: the C^-1 credit (ROME), and SGD instead of Adam.
- New: the brain's own lived wake statistics set the plastic synapses' credit metric. It acts as a sleep-time
  plasticity rule on a recurrent cortex, not as a one-off edit. W-ALL has no locating step at all. Nothing in the
  record has whitened the adapter key. The 11-28 kv_write design closed at 0.1B for a form reason and was never run on
  the adapters at 1.5B.

**Step 0a (read-only, about 2 GPU-min, both seeds).**
- Homes: `brain_data/_uon_s4{2,3}/pre_night2` via `aew_s0.brain_copy`, adapters ON. Rows come from `aew_s0` and
  `wrb_s0` (C3 entity rows, value rows).
- Read the whitened similarity ws(a,b) = k_a^T C^-1 k_b / sqrt(k_a^T C^-1 k_a x k_b^T C^-1 k_b). Read it at the entity
  token and at the value token, for layers {4, 8, 12, 16, 20}, for three pair classes: same-frame sibling, update,
  unrelated.
- GO-0a: at the entity token, median sibling ws is at most 0.35, and at most the unrelated median + 0.15, on both
  seeds, at 3 or more of the 5 layers.
- KILL-0a: entity-token sibling ws is 0.6 or more on either seed at every layer. Whitening cannot separate there.
  Go to Method 2.
- Report only: the value-token ws (predicted to stay at 0.8 or more), and the whitened update-pair ws.

**Step 0b (mini-night, about 15 GPU-min).**
- Harness: `elw_s0.run_seed` / `aew_s0.mini_night`, 30 steps, loss priority, pre_night2, s42 and s43.
- Arms, judged under SGD, each against U-SGD at the `pick_sgd_lr` lr matched on own told gain:
  - U-SGD
  - W-ALL
  - W-ENT
  - W-SHAM: a covariance with the same eigenvalues but random eigenvectors, credit norm-matched to W-ALL
  - W-RAND: whitened credit at the ELW RAND rows
- The Adam versions of U, W-ALL and W-ENT are report-only. Adam's per-element preconditioner breaks the C^-1
  structure, which was the AEW refuter's point.
- GO (pooled and on each seed):
  - G1: S_Q(W-ALL) <= 0.4 x S_Q(U-SGD)
  - G2: OWN-Q(W-ALL) >= 0.5 x U-SGD
  - G3: S_Q(W-SHAM) >= 0.75 x S_Q(U-SGD). Otherwise the cut comes from the spectrum, not the eigenvectors: KILL.
  - G4: the median sibling margin M is not below U-SGD's by more than 1 nat
- Outcomes:
  - KILL if G1 fails for both W-ALL and W-ENT.
  - LOCUS-ONLY if W-ENT passes and W-ALL fails. Record it. The deployable form then needs a brain-native locus, so go
    to Method 3.
  - STOP-OWN if G1 holds and G2 fails. That is the reliability side: the whitened key is too selective to fire on the
    question.
- Engagement: U-SGD must equal the plain SGD night bit-exactly. The whitened credit must change the update direction
  (cos(dW, dW_U) < 0.9).

**Expected.** Whitening should cut TRANSFER-ID strongly, since that is the mean mode. S_Q should fall on s42, where
the entity key is clean. On s43 the C3 CAP is 0.375, so it is less clear. Prior for a pooled GO: about 25-30%.

### Method 2: wake-binder distillation at sibling question prefixes (REM-like self-quiz with juxtaposed siblings)

**Mechanism.**
- Before the night, the brain quizzes itself. For every told episode (old and new), the cortex writes its own question
  about it, using the existing paired-night path (`brain.py` block near line 2639, `near_miss.guard_texts` line 54).
- The teacher is the pre-night slept cortex with the day's tellings in its context (`Brain._teacher_context`,
  line 2661). It reads each question and gives a full next-token distribution at the reply. Its in-context binding
  keeps cat -> Pixel apart from goldfish -> Oswin.
- In sleep, every replay step of a new episode also gets a KL term to that teacher at one own question and one
  same-frame sibling question, in the same optimiser step. The student has no context. The term goes through
  `sleep(extra_loss=...)` (`sleep.py` line 752) for Step 0, and the guard triple path for a deployed switch.
- The sibling term has a live gradient at the moment of transfer. Today the sibling's CE is about 0 at its told prefix,
  so nothing resists the frame-wide boost. Here the shared-direction gradients of own and sibling cancel inside the
  step, and the discriminating direction is what remains.
- This needs no detector and no separated key. The separation comes from the target.

**Evidence.**
- MEMIT's joint least squares (siblings as constraints). Discriminative contrast in human interleaving, which works
  only if the items are adjacent (Birnbaum 2013; Carvalho and Goldstone).
- SWIL (Saxena, Shobe and McNaughton 2022): interleave only similar old items. NREM/REM alternation (Singh, Norman and
  Schapiro 2022): the cortex replays what it already knows.
- Prompt and context distillation (Kujanpaa 2024; Padmanabhan 2023). The reversal curse: in-context use is reliable
  where weight learning is not.
- Record:
  - The question-form target is the missing piece. The plain night learns the update at the told prefix (p_new 0.997)
    but not at the question.
  - TEACH-ORACLE moved updates 4/5 and TEACH-ORACLE-CE 6/6 with R kept, but with host answers.
  - S0-0: the 1.5B in context names the new value on 8/12.

**Novel vs plumbing.**
- Plumbing: the KL-to-teacher loss and the guard triple path.
- New: the brain's own working-memory binding (context) supervises the slow store at the COMPETITORS' question
  prefixes, inside the same step as the new write. The separation is moved from the key, which the cortex lacks at
  the value token, into the target, which it already has in context.
- How it differs from the record:
  - The 11-17 teacher night failed because the condition (what was told) sat only in the teacher's context, so a
    refusal distilled as an unconditional reply. Here the condition (the entity word) is in the student's own prefix.
  - CACR and ECR replayed told-form sentences as a dose. Here the targets are question-form and juxtaposed.
  - KL holds (M4, MSH) held the cortex to its own or the pretrained answer, with no binder. The NOCTX arm below is
    exactly that hold, so it controls for it.

**Step 0a (read-only, about 3 GPU-min).**
- Teacher = the pre_night2 cortex, adapters ON, with the day-2 tellings in one user turn (the `_teacher_context`
  layout). Read at the direct and reworded question prefixes of every day-2 new item, every same-frame sibling, the
  identity items and the updates.
- GO-0a, on each seed:
  - on sibling rows, the teacher's p(sibling's own value) > p(new value) on 80% of rows or more, with median margin
    at least +2 nats
  - on own new rows, the new value is the top value on 70% or more
  - the context must not create capture: the sibling margin with context is at least the no-context slept margin
    minus 1 nat (the "edit in context" failure of Hoelscher-Obermaier et al. 2023)
- KILL-0a: sibling-row correctness below 70% on either seed.
- Report only: updates p_new > p_old. S0-0 gives 8/12.

**Step 0b (mini-night, about 12 GPU-min).**
- Harness as Method 1, Adam (the plain night's optimiser), 30 steps. Teacher distributions are read before the night,
  so no RNG is drawn in the loop.
- Arms:
  - U
  - SQD: own + sibling question terms, same step, weight = the night's kl_weight
  - SQD-OWN: own question terms only, the same number of terms
  - SQD-NOCTX: the same prefixes, with targets from the slept cortex without context (a plain hold)
- Reads use the host direct and reworded frames. Any row whose prefix string equals a self-generated training question
  is dropped from the read and counted.
- GO (pooled and on each seed):
  - S_Q(SQD) <= 0.4 x S_Q(U)
  - OWN-Q(SQD) >= 0.7 x U
  - S_Q(SQD-OWN) >= 0.75 x S_Q(U): the juxtaposed sibling term does the work, not the question form
  - S_Q(SQD) <= S_Q(SQD-NOCTX) - 0.25 x S_Q(U): the in-context binder matters, not the hold
- KILL if the first rule fails. STOP-HOLD if only the NOCTX rule fails. That is a hold, a known class.
- Report: TRANSFER-ID (never trained), the update p_new at the question, and held-out siblings (a seeded half split,
  run both ways) as a generalisation read.

**Expected.** The teacher read should pass. In the mini-night, the trained siblings will be protected, so the
held-out-sibling read and TRANSFER-ID decide whether this is frame-level or per-item. Risk: protection holds only for
the siblings that get quizzed. In the life, REM would quiz every known fact, which is fine at about 20 facts and costs
steps at 200. Prior for a GO: about 35%. It also covers updates, which the other two do not.

### Method 3: DG item pathway (sparse conjunctive entity code feeding an additive plastic branch)

**Mechanism.**
- At the layers where the entity token separates (around layer 4; try 2-6), add a second plastic path beside the dense
  rank-8 adapter.
- code = k-WTA(P (k_in - mu)): P is a fixed seeded sparse sign expansion to N = 8 x d units, fan-in 16, top 2%. mu is
  frozen at birth from the calibration set.
- out += code @ W_dg, with W_dg zero at the start. The forward is byte-identical until W_dg is written.
- W_dg is trained by plain SGD with no momentum, so units that are not active stay bit-exact (the lazy-Adam flaw WRB
  noted).
- In the arm, the dense path is frozen for the mini-night, so the branch must carry the write alone. In deployment,
  the dense path keeps frame and voice at a lower lr (Schapiro's two pathways).
- A told fact then writes only to the few units its entity code turns on. A sibling's code overlaps by the C3 CAP
  (0.10-0.375), not by 0.9.

**Code anchors.**
- `brain/dg_separation.py` `_kwta` (line 36) and `code_similarity` (line 88); `aew_s0.centred_geometry` (line 1162)
  for the code.
- A branch hook in the `CreditHook` style around `plastic_cortex.py` `_cmix` (line 298).
- `elw_s0` masks for W_dg's credit at ALL rows or at ENT rows. About 150 lines, report-only.

**Evidence.**
- Board #43: a DG separator before the replay write, 6/6. DR3 self-schema: 8x expansion at 2% fixed a shared
  2-of-3 constituent case, 5/6 to 6/6, while 4x failed. The 07-29 G.20 note: composed facts need a bound code before a
  sparse store.
- Biology: Leutgeb 2007, Yassa and Stark 2011 (DG decorrelation of the conjunctive input). Stefanelli 2016 (inhibition
  centres and sparsifies). Quian Quiroga and Ison 2015 (a sparse entity code becomes the handle for a new attribute).
  McClelland 2013: fast schema-consistent learning lands in the item's own input pathway.
- The 12-17 owner directive names a DG build. PREREQUISITES lists "separation of near-duplicate episodes" as MISSING.

**Novel vs plumbing.**
- Plumbing: a k-WTA expansion and an additive adapter.
- New: DG separation put on the WRITE side of a pretrained recurrent cortex's own plastic synapses, keyed at the entity
  token. This is the record's one untested gap. The 11-27 Fable review closed the READ-side DG and left the write side
  open. The geo read showed a DG of the value-token input cannot work, so this one reads where the entity is present.

**Step 0 (mini-night, about 15 GPU-min after the code; CPU tests on 0.1B first).**
- CPU tests: off is byte-identical; W_dg = 0 gives the same forward; inactive rows stay bit-exact over 48 SGD steps;
  exactly k units are active per row.
- Arms, 30 steps, both seeds:
  - U
  - DG-ALL: branch only, credit at all rows (deployable)
  - DG-ENT: branch only, entity rows (diagnostic)
  - DG-DENSE: an equal-width dense random projection with no k-WTA (capacity control)
  - DG-PERM: a read-time permutation of DG-ALL's code units (a lesion, no new night)
- GO (pooled and on each seed):
  - S_Q(DG-ALL) <= 0.4 x S_Q(U)
  - OWN-Q(DG-ALL) >= 0.5 x U
  - S_Q(DG-DENSE) >= 0.75 x S_Q(U)
  - DG-PERM removes 50% or more of DG-ALL's OWN-Q gain
- KILL otherwise. LOCUS-ONLY if only DG-ENT passes. Then the deployable form needs a brain-native entity gate (a
  concept-cell code held to the value position). That is a separate build with NHK's failure on record.

**Expected.** DG-ALL writes at value tokens too, where the codes overlap 0.66-0.85, so it is likely to transfer.
DG-ENT is likely to pass on s42 and miss on s43. Prior for a DG-ALL GO: about 20%. Run it third. Method 1's Step 0a
tells whether the entity token is separable in a linear metric first.

## 3. Order and stop rules

1. The instrument fix and trajectory (section 1), about 10 GPU-min.
2. Method 1 Step 0a (2 GPU-min), then 0b (15 GPU-min) if GO-0a.
3. Method 2 Step 0a (3 GPU-min) runs in the same queue slot whatever Method 1 shows. It is independent of the key.
   Then 0b.
4. Method 3 only if Method 1 is LOCUS-ONLY or STOP-OWN, or if Method 2 KILLs.

- All jobs go through `tools/gpu_queue.sh` under `tools/memcap.sh`. All rules above are fixed now and not refit.
- A GO is a mini-night lead only. Next comes from-birth `life_weekly` on s42 and s43 (E down by 3 or more, R not below
  loss, update not below loss, no new identity swaps), then six seeds under land-result.
- Not in the top 3, and why:
  - A slow cortex or dose budget alone: the trajectory read in section 1 decides it, and the 05-21 intensity finding is
    single-substrate.
  - Layer-selective plasticity (Zhang et al. 2024): a cheap report-only per-layer split can run inside step 1.
  - Engram allocation: it has a prior negative (135ee1afd) and needs a separated key first.
  - Oscillating inhibition and NMPH repulsion: both need a selective key first.

## 4. Is the wall below this substrate's scale or prerequisites?

- **Not scale.** The record says so in three places.
  - The 1.5B cortex already separates siblings at the entity token (C3: s42 WIN 0.87, FALSE 0.04).
  - It binds them correctly in context (S0-0: 8/12 updates; the reversal-curse pattern).
  - More scale or capacity did not help: 2.9B was worse on S0-0, and rank 64 lr-matched was a KILL.
  - The information is present. The write's key does not use it.
- **A prerequisite is missing, and it is a build target, not a limit.** PREREQUISITES.md lists "separation of
  near-duplicate episodes" (Episodic recall) and "separation of confusable facts" (Memory selection) as MISSING.
  Biology puts that step before the store: DG decorrelation and inhibitory centring. In this system the store is the
  adapters.
  - Tse et al. 2007: fast one-night cortical assimilation is legitimate only when each new item has a distinct cue.
    Ours share the frame cue. So the speed of one-night learning is not the problem. The missing distinct cue is.
- The five stopped levers are verdicts on methods that kept the raw key or the raw target. They are not verdicts on
  the capability.
- One part is outside this wall: E_never (the pretrained cortex inventing never-told facts) stayed at 3 in every arm.
  None of the three methods is expected to fix it.

## Critique (refuter, 2026-12-17)

Read: `brain/sleep.py` (loop 640-770), `brain/plastic_cortex.py` (`__init__` 160-180, `_cmix` 298-336),
`brain/experiments/elw_s0.py`, `aew_s0.py` (`CreditHook` 520-637, `_make_centred_cmix`, `sgd_swap`, `mini_metrics`),
`elw_s0.md`, `wrb_s0.py` CALIB_SOURCE, `mix_night_screen.py` PROMPTS, `results/2026-11-17-paired-night-proto.md`.

### 0. Cross-cutting: fact (4) was only ever measured under Adam, and Adam erases credit geometry

- `elw_s0.md`: every masked arm has update-norm ratio 0.92-0.96 to U. That holds for ENT, VAL and each RAND draw,
  although on told episodes they keep 1 row of about 10 (3312 of 9816 rows over the night). Adam's per-element
  normaliser gives the same step size whatever the credit. In 30 steps after bias correction, m/sqrt(v) is close to
  sign(g). A single credited row c gives an A step of about sign(c) x sign(gB^T). That is a sign outer product, so
  the geometry of c is lost to its sign pattern. For a raw key with a shared mean, that pattern is the mean's.
- RAND (one random row, often " User" or ":") still adds 10.8 / 4.3 nats at sibling prefixes. That matches a
  value-word bias written through Adam's renormalised step. It is not a key-geometry result.
- No SGD mini-night has ever been read: AEW S0a' never ran, and ELW ran Adam only. So the synthesis's claim that the
  raw key causes the transfer (section 0) is a hypothesis, and U-SGD's S_Q is unknown.
- **Add to section 1:** U-SGD, ENT-SGD (the ELW entity mask under SGD with no whitening), and CENTRE-SGD (credit
  k - mu, where mu is the mean from the same source as C). Use the `pick_sgd_lr` match. All are report-only. If ENT-SGD
  or CENTRE-SGD already gives S_Q <= 0.4 x U-SGD, then whitening is plumbing and Methods 1 and 3 change.
- **Instrument note.** dlog p from -30 is unbounded, but OWN-Q saturates near log p = 0. A weaker arm therefore shows
  a lower S_Q partly through less saturation. Read the margin M and the change in the value token's logit (which is
  linear in dW to first order) beside dlog p.

### Method 1: experience-whitened key, score 2 / 5

- **Would it reduce fact (4)?** Probably not in W-ALL. Maybe in W-ENT, which is the case the synthesis calls
  LOCUS-ONLY.
  - **The value row decides W-ALL.** ELW: VAL alone reproduces U (sibling 1.00x, own Q 1.01x). The synthesis itself
    predicts value-token ws >= 0.8. S_Q compares the value row at the own question prefix with the value row at the
    sibling's question prefix. Those two prefixes differ only by the entity word, with centred cos 0.89-0.98. Any
    C^-1 metric leaves that ratio near 1. Whitening scales the transfer to everything about equally. It does not
    separate the own question from the sibling question at the row that carries the loss.
  - **The calibration C is not "lived wake statistics".** CALIB_SOURCE is 24 short prompts (`mix_night_screen.py`
    PROMPTS), about 300 token rows. The k path has d = 2048 and the h path has 8192, so C has rank at most about 300.
    With the ridge, C^-1 is about (1/lambda) x the projection off the span of those 24 prompts. The frame "My <X> is
    called" is not in that span, so the frame directions are NOT down-weighted. The mechanism as written (frame and
    mean carry the most variance, so the write bypasses them) is not what this C computes.
  - **The B path is whitened only inside an 8-dim subspace chosen by C.** With M = C^{1/2} A, the B-path similarity
    is k_o^T A (A^T C A)^-1 A^T k = (C^{-1/2} k_o)^T Pi_M (C^{-1/2} k). Pi_M projects onto C^{1/2} A, which leans
    toward C's high-variance directions, where siblings agree. So the full-space ws that Step 0a gates on
    overestimates the separation the B credit gets. At pre_night2, B is nonzero and both paths write, and their
    shares are unknown.
- **Step 0 validity: partly valid.**
  - Good: null arms (W-SHAM and W-RAND), fixed rules, a 30-step harness, and an engagement check.
  - Gaps:
    - G1 has no ENT-SGD or CENTRE-SGD comparison, so a W-ENT pass cannot be credited to whitening rather than to the
      locus plus SGD.
    - GO-0a reads ws in the full space, not in the space the credit acts in. Read A-path and B-path ws separately, and
      split TRANSFER-SIB by path, freezing A or B for one arm each.
    - KILL-0a ("sibling ws >= 0.6 at every layer") is loose next to GO-0a (<= 0.35 at 3 or more layers). The 0.35-0.6
      band goes on to 0b with no rule.
- **Re-proposal?** Partly. It is the sixth credit change through the same `CreditHook` straight-through path, after
  AEW's projection and ELW's mask, on the same forward. It does fix AEW's two refuted flaws (the B path and Adam).
- **Host templating?** No. W-ENT uses the catalog's entity rows as a diagnostic only, which is acceptable.
- **The change that would raise the score most:** build C from the brain's own lived token stream: days 1-2,
  including the tellings and the evening chat, at least 10 x d rows, k path only. Gate 0b on ENT-SGD and CENTRE-SGD
  as well as U-SGD. Without the first, the experiment does not test the stated mechanism. Without the second, a
  pass cannot be credited to whitening.

### Method 2: sibling-question distillation from the in-context binder, score 1.5 / 5

- **Would it reduce fact (4)?** On the quizzed rows, almost surely, because it trains the measured quantity. The
  question is whether the targets are right and whether the effect is more than a hold.
  - **The record contradicts the premise.** The 11-17 paired-night prototype (`2026-11-17-paired-night-proto.md`)
    used this exact teacher: the 1.5B, the `_teacher_context` layout, and the cortex's own question frames. It named
    a WRONG told fact as often as the right one (9 vs 7 of 64 topic cues), for example "Your dog is named Pixel."
    It declined 27 and invented 22. The OWN frames came out second person, and the teacher answered as itself. That
    is in-context sibling capture. The synthesis cites S0-0 (8/12 on updates) and leaves this out. This is the
    `near_miss_frame="P:<frame>"` path that was left OFF because its targets would "teach the cross-binding the night
    already over-teaches". Method 2 is that paired night plus sibling rows. It is a re-proposal of a stopped line
    (teacher night: NARROWED; paired night: never run because the targets were bad), though not of the 5 levers.
  - **On sibling rows the teacher and the no-context hold say the same thing.** Both say Pixel, because pre_night2
    already holds night 1. SQD's sibling term is then a neighbourhood KL hold, a known class that the record lists
    under "suppression ruled out" (M4, MSH).
- **Step 0 validity: not valid as specified.**
  - SQD-NOCTX swaps the targets at the OWN rows too, holding them to the no-context answer. That pushes against the
    own write, lowers OWN-Q(NOCTX) and inflates S_Q(NOCTX). The rule S_Q(SQD) <= S_Q(NOCTX) - 0.25 x S_Q(U) is
    therefore biased toward a pass. The right control is SQD-HOLDSIB: teacher targets at own rows, no-context hold at
    sibling rows.
  - The gate is judged on the quizzed siblings, with only exact string matches dropped. Reworded host frames are
    near-paraphrases of the self-generated questions, so the gate measures fit to the constraint. The held-out-sibling
    read is report-only, and on s43 it has 2 items per half.
  - GO-0a reads the teacher at host direct questions, but training uses self-generated questions, which on record are
    second person. The read does not test the targets that would be trained.
- **Host templating?** Not text templating. It does depend on the declared teacher-context scaffold (the hand-written
  opening and acknowledgement). The deployed form also needs a choice of which siblings to quiz, or a quiz of all.
- **The change that would raise the score most:** make Step 0a read the targets that would actually be trained.
  Those are the cortex's own self-generated questions, scored for sibling cross-binding with the prototype's
  4-class table, with KILL if wrong-told >= 0.5 x right. Add SQD-HOLDSIB, and judge GO on held-out siblings plus
  TRANSFER-ID. Without that read, Step 0b distils the 11-17 failure mode.

### Method 3: DG item pathway, score 1 / 5

- **Would it reduce fact (4)?** Not in the deployable DG-ALL arm.
  - The credit lands at every row, and the value row carries the CE gradient. Geo measured the DG code at the value
    token at 0.66-0.85 sibling overlap, and the synthesis concedes this. With plain SGD, a sibling's value row reuses
    66-85% of the units just written. That transfer cannot be cut to 0.4x.
  - **DG-ALL is WRB's designated null.** WRB-TOK ("branches routed by k_in at the same layer, equal capacity, frame
    key") was named in the entity-key round as the arm that MUST fail. DG-ALL is WRB-TOK with a wider code.
  - DG-ENT is ELW's entity mask with a sparse code. It needs a host locus, so it is LOCUS-ONLY by construction, and
    the brain-native gate it would need (NHK) has failed on record.
  - A single-layer branch (around layer 4) must carry the fact to the value token through 20 frozen layers and the
    time-mix. ELW, writing at all 24 layers, got only 0.5x own Q.
  - The C3 separation (CAP 0.10 / 0.375) was measured with a 128-unit, k = 4 code. The 8 x d, 2%, fan-in-16 code here
    has not been read at the entity token.
- **Step 0 validity:** formally valid. It has nulls (DG-DENSE, the DG-PERM lesion), fixed rules and 30 steps. But
  the outcome is predicted by data already in hand, so it spends about 150 lines and 15 GPU-min to confirm the WRB-TOK
  prediction.
- **Re-proposal?** Yes: WRB's branches plus ELW's locus. The 12-17 owner note "build DG" is a directive to build the
  prerequisite, not evidence that this placement works.
- **Host templating?** No. DG-ENT's catalog locus is a diagnostic.
- **The change that would raise the score most:** give DG-ALL a brain-native locus inside the code itself. Scale each
  unit's plasticity by the inverse of its wake firing rate, a homeostatic or metaplastic sliding threshold counted
  from the lived token stream. Frame units ("is", "called", "a") fire often and barely learn. Entity units fire rarely
  and carry the write. Then DG-ALL tests a mechanism instead of repeating WRB-TOK. Read the deployed code's entity-
  and value-token overlap first, at about 1 GPU-min.

### Order the refuter would run

1. The section 1 instrument fix plus U-SGD, ENT-SGD and CENTRE-SGD (about 12 GPU-min). This settles whether fact (4)
   is a property of Adam or of the key.
2. Method 1 with C from the lived stream, only if ENT-SGD fails and CENTRE-SGD fails. Otherwise the cheaper arm is the
   finding.
3. Method 2 Step 0a on the self-generated questions (3 GPU-min). A KILL there is likely, given the 11-17 record.
4. Method 3 only with the usage-scaled plasticity change. Otherwise drop it.

## Result: SQ Step 0 (`brain/experiments/results/sq_s0/sq_s0.md`; harness fb26f1581; s42/s43, 1.5B)
- **Arms (30 steps): MIXED** (s42 MIXED, s43 KEY-WALL). Fact (4) is NOT an Adam artifact.
  - Pooled S_Q (sibling question gain / own question gain): U-SGD 1.27, CENTRE-SGD 1.30 (centring on the lived mean changes nothing), ENT-SGD 1.06.
  - ENT-SGD also loses about 60% of the own gain (OWN-Q 0.39x).
  - Engagement is bit-exact: U-SGD equals the plain SGD night, and every arm has the same draws.
- **Absolute capture is now measured.** M = the sibling's own value minus the new value, at the sibling's question prefix. Before the night it is +22.6 (s42) and +17.9 (s43) nats.
  - After 30 Adam steps: −5.3 on s42 (the new name now WINS at the sibling's question) and +8.0 on s43.
- **Trajectory (480 steps): T1, T2 and T3 all false.**
  - Adam, s42: capture persists all night (S_Q 1.41, M −1.8 at step 480).
  - Adam, s43: separates late (S_Q 0.93 → 0.43, M +13.8 at step 480).
  - Plain SGD and Adam at lr 1.25e-4 keep the sibling's own value ahead on s42 (M +4.1 / +4.8 at 480, share M ≥ 3 at 0.7 / 0.6, sibling lp about −7 to −8 against −3.5 under Adam), with the same own-question gain (14.3-14.7 vs 15.3).
- **Reading:** the key is the wall, and a full night does not reliably undo it. A slower write lowers ABSOLUTE capture on s42 at no own-question cost. That is a zero-code operating point, worth one life_weekly EXPLORE before the next method: `sleep_lr` 1.25e-4, plain priority, s42/s43.

## Result: EIX Step 0, usage-weighted token index for hippocampal recall: STOP-EIX (`brain/experiments/results/eix_s0/eix_s0.md`; harness 055b609fa)
- l* = 6 (chosen on s42), tau 0.8, adapters OFF. The result is the same on both homes of a seed.
- E1 and E3 fail on every home. TOP1_w is 0.69 (bar 0.80). FALSE_w is 0.33 on s42 and 0.83 on s43 (bar 0.25).
- What passes or is large:
  - SIB-ERR is 0-0.08.
  - Today's hippocampus TOP1 is **0.25**: the shipped recall finds the right episode for a told-fact question 1 time in 4. This explains hippocampus-off ≈ intact.
  - Direct questions reach 0.875-1.0. Reworded questions reach 0.375-0.5, and those with no shared word fail, as the header predicted.
  - Without the self-count (w_loo, report-only), TOP1 is 0.81 / 0.75 and FALSE is 0 / 0.5.
- E4_ex fails: the gain over the unweighted control without the shared prefix is only 0.06-0.125. So the usage weight is NOT what does the work. A plain token-level max match is about as good.
- **Reading:** a token-level episode index finds the right told episode about 2.75x more often than the shipped recall, with almost no sibling errors. It fails on reworded questions (lexical) and on never-told frames (no familiarity floor). The hippocampal side is a large, cheap lever that has gone unused: shipped recall is at 0.25.

## Close-out of the cortical-write route (2026-12-17 night)
- lr 1.25e-4 plain, life_weekly: s42 R 4 E 11 (R below the null band 8-9: real harm), s43 R 9 E 12 (+1 over its band). A2 FAIL. Lever count 6.
- **The cortical-write class is CLOSED for this wall:** lr, rank, replay-priority exponent, credit mask, credit projection and centring.
  - Reopen bar: a 30-step mini-night (sq_s0 harness) with S_Q ≤ 0.4 × U-SGD and OWN-Q ≥ 0.5 × U-SGD on s42 and s43.
- Next: `2026-12-17-next-step-decision.md`. It pairs the probe harness with loss priority plus the B*-gated blend on E, the stable metric, and adds oracle-episode arms on the stable seeds.
