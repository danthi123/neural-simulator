# Interference design round, 2026-12-17

The wall: similar facts interfere after sleep. Four designs were proposed. A fresh refuter judged each one, and all four were refuted. This note sums up the record, gives each verdict and its fixes, and names one Step 0 to run first. The refuters' fixes are folded into that Step 0.

## 1. What the record rules out, and why

- **Suppression is ruled out.** This covers unlikelihood, hinges, KL holds and global downscaling (UCD, HFC, M4, MSH, M-scale, UL-TOLD, UL-QUESTION). The dense rank-8 adapters have no cue-selective term, so suppression trades told recall for false recall at a fixed ratio. When something is suppressed, the freed mass goes to the next told sentence or to "you're Dan".
- **Detectors that compare whole tellings or read surprise are ruled out.** This covers L1 cosine, OQR, APE, UGE-CR, RGR, CKG, ACS-2 and RMR. A new fact in the same frame looks like an update, or more like one than a real update does. Sibling cosine is 0.60-0.77, update cosine is 0.31-0.52, and APE scores the goldfish telling at 18.7.
- **Gates at read time and fixes to the fetch are ruled out.** This covers HIL, SBL, CEX, KILL-A, the DG read port, S_all live and the routing arc. Recall and capture live in the slept adapters: hippocampus-off is about equal to intact, and with the adapters off the intrusions drop to 0/72.
- **Shifting replay mass alone is ruled out.** Loss priority and strength_x_loss move one dose along an old-versus-new frontier. Updates move (s42 0 -> 2), but new names capture every slot in the same frame (s43: Philippa, Bramble).
- **Fixing the voice is ruled out.** The blend changes only the form of the reply. Swaps remain.
- **What the record does show:**
  - An action that keeps R and moves updates exists: the oracle REPLAY arm (old episode silenced, new one boosted x3) got 2/6 and 6/6 in one night.
  - The update is learned at the told prefix (p_new 0.997) but not at the question prefix.
  - The adapters bind a frame ("<relative>/<pet> is called ->") to the slept values, not to the item.
- **The prerequisite still missing is separation of similar facts in the place where they are written (the adapters).** The rank-8 capacity question was named in the record but never tested.

## 2. The four designs and their verdicts

### CACR: collision-assembly co-replay (score 3, refuted, Step 0 invalid)

Siblings whose S_all cosine is at least 0.55 are linked when they are stored. Sleep then replays each linked group as one sequence, at the group's maximum weight.

**Fatal flaws:**
- The 1e-4 reproduction gate cannot pass. The banked homes read their day-2 deltas through the slept cortex. L1 read them through the unslept one.
- Fixed creation order means the old sibling is always trained from the birth state, at the new sibling's high weight. That pushes mass toward the old name.
- The record predicts that in-context differentiation will not carry over to the question prefix. What is left is group-max reweighting, which is one more dose lever.
- PLAIN is read from the banked run while the other arms are re-slept. There is no noise floor.
- The KILL rule needs a cut on both seeds, but the s42 defect is voice drift, not sibling capture.
- It is in-context pretraining packing dressed in biology. The SHUF sham was only optional.

**Fixes:**
- Split the gate into (a) a plumbing check on the scratch path and (b) a link gate on the real slept-read deltas. Do not refit the bar.
- Randomise member order on every draw, and read OWN for each member.
- Re-sleep PLAIN, and run LOSS twice to get a noise floor.
- Apply the CAP KILL only on seeds where LOSS shows capture.
- Make SHUF mandatory, and add a singleton arm with tied weights.
- Add a read comparing the told prefix with the question prefix.
- Add ValueError clashes with replay_strengthen, slept_gate, sleep_route and sleep_hold.

### ECR: erosion-coupled co-reactivation (score 2.5, refuted, Step 0 invalid)

Each episode gets a set-point, the lowest NLL it has reached. Draw weights rise when an episode erodes above that level. A new or eroded episode is co-replayed in the same step with its S_all nearest neighbour.

**Fatal flaws:**
- **It works against updates.** For an update, the neighbour is the old telling. The update makes the old telling erode, so ECR boosts it and co-replays it.
- **Erosion is read at the wrong site.** It uses the whole told sentence, while capture happens at the question prefix.
- **The CLS premise is false here.** Default replay already interleaves every episode, and a same-step mean of two CE terms is just dose redistribution.
- **It is MIR or PER under a new name.**
- **G5 lesions only the partner's identity.** There are no NOCO or ADJ arms.
- **There is no noise floor.**

**Fixes:**
- Exclude same-cue partners, or drop the update claim.
- Measure erosion on the value tokens only.
- Add ECR-NOCO, ECR-ADJ and a second NONE run.
- First check whether LOSS actually starved old episodes. This can be read for free from the replay weights in `brain_data/_lw_rp_loss_s4{2,3}`.
- Correct the theta and partner indexing.
- If kept, reframe it as a rank-8 capacity test.

### AEW: ACh expected-uncertainty write (score 3.5, refuted, Step 0 invalid)

**Mechanism:**
- Loss priority still picks what to replay.
- The new part changes only which inputs get credit, not the loss. A "competitor" is another episode whose best-matching channel-mix input row is followed by a different next token. For each told token, the presynaptic credit is projected off the competitors' input rows (straight-through, so the forward pass and the loss are unchanged).
- A competitor's weight is divisively normalised.

**Fatal flaws:**
- **The B path breaks it.** Only the A path is orthogonal. A sibling row reads x_s A Aᵀ k_cᵀ g, which is not zero.
- **Adam breaks it.** `sleep.py:509-517` uses Adam, whose per-element preconditioner re-couples the sibling rows.
- **The dose control does not work.** L-dose scales by update-norm ratio, and under Adam that ratio is about 1.
- **The SHUF sham is not norm-matched.**
- **The budget is wrong.** Nights take 245-352 s, not about 1 min.
- **There is no noise floor.**
- **CAPTURE has no floor guard and is too narrow.** It ignores day-1 captors such as Pixel and system.

**Fixes:**
- Centre the B credit in the image of A.
- Handle Adam: centre in Adam's metric, run arms under SGD, or gate on a measured effect.
- Add a mechanistic mini-night pre-gate on the real 1.5B home.
- Use a dose control matched on effect.
- Norm-match SHUF.
- Run L twice.
- Add CAPTURE floors, and count day-1 values.
- Build the bank with the current adapters on.
- Use OWN at the question prefix as a first-class gate.
- Re-budget to about 1-1.3 GPU-h.

The code anchors are confirmed: `plastic_cortex.py` 176/178 (B is initialised to zero) and 324-326 (the plain `_cmix` path).

### BIND-CHECK: CA1-style check after retrieval (score 3, refuted, Step 0 valid)

After a reply is drafted, two reads run on the frozen cortex with each episode reinstated. One finds the episode that raises the value token (e_v). The other finds the episode that raises the cue's most surprising token (e_q). If they differ, the reply is re-spoken from e_q with the adapters off.

**Fatal flaws:**
- **The centroid term does not cancel the frame.** It is constant across episodes, so both argmaxes are M1's C and G reads. Those are recorded as dominated by topic and frame (AUROC 0.57-0.71).
- **Duplicates of untold frames pass.** E_dup, the largest capture class, is predicted to pass as MATCH.
- **Update tellings name both values.** That can approve stale replies and veto correct ones.
- **The re-speak route is mis-cited.** The 6-8/8 figure had the adapters on. With the adapters off it is 0-3/8 carried and 3-5/8 fresh.
- **The read gain is wrong.** It reads at GAIN 4.0, but at 1.5B the gain is 0.5.

**Fixes:**
- Add a PASS/KILL line on update rows.
- Read a confusion table of e_q and e_v first, with a STOP if e_q is right on less than 70% of rows.
- Make the explainer truly relational, with a margin, so ties stay silent.
- Treat an episode holding both the value and the cue as ambiguous.
- Use h.GAIN.
- Add a re-speak arm with the adapters on.
- Restore side effects the way `_selfmon_turn` does.

It is also a read-time veto, and the record says told-fact intrusions need a change in the store, not another gate.

## 3. Pick: AEW with the refuters' fixes, staged so the cheap gates can kill it

**Why this one:**
- It is the only design that acts where the record locates the wall: the write into the adapters.
- It adds no suppression term, no detector and no gate.
- Its novel part is choosing the subspace by "matched context, different next token" over the night's own bank. Projecting credit is plumbing.
- Its flaws are algebraic, so a 5-minute mechanistic pre-gate settles them before any full night runs.
- It also gives the first direct read on the untested rank-8 capacity question. If centred credit cannot keep its own question-prefix gain, a rank-8 shared store cannot hold entity x value apart. The next method is then a conjunctive or per-fact store, not another lever.

**Switch:** `Brain(ach_write=None|'soft'|'flat'|'shuf')`, default OFF and byte-identical when off. The ten AEW fixes from section 2 are folded in.

### S0-cal: instrument calibration (no new night, about 2 GPU-min)

Reads are logit reads only: no gradients, birth state, adapters on, no hippocampus.

Read CAPTURE on four homes:
- `brain_data/_lw_rp_loss_s4{2,3}/trunk` (full loss lives)
- `brain_data/_uon_s4{2,3}/trunk` (plain night 2)

CAPTURE definitions:
- **CAPTURE** is the summed p of the first tokens of all OTHER told or identity values. It covers day-1 and day-2 values (Pixel, system, Bramble, Philippa, Marguerite and so on). It is read at three kinds of prefix:
  - every told item's direct and reworded question prefix plus the host answer frame
  - the identity prefixes
  - the never-told D frames
- Also read **OWN-Q**, the item's own value at its question prefix.

Rules:
- **VOID the instrument** if CAPTURE(loss) is not at least CAPTURE(plain) + 0.05 on s43. The read would then miss the transcript's capture, so stop.
- **Per-seed eligibility:** a seed counts for the capture rule only if CAPTURE(L) is at least CAPTURE(B) + 0.02. This is re-checked in S0b.
- **Free CPU side read:** pull the loss trunks' replay weights to check ECR's starvation premise. Report only.

### S0a: geometry gate (about 1 GPU-min, both seeds)

Build the bank on `brain_data/_uon_s4{2,3}/pre_night2` with the night-1 adapters ON, because that is the state being replayed. Read a_ij at the value rows labelled from the catalog.

GO only if all three hold:
- the pooled median sibling a is at least 2x the median update a
- on each seed, at least 2 of 3 update pairs have a below that seed's median sibling a
- at least 70% of value rows have at least one competitor with a > 0

Otherwise STOP-a.

### S0a': mechanistic mini-night (about 5 GPU-min)

- 30-step `sleep()` on pre_night2, `replay_priority='loss'`, real Adam, both seeds.
- Arms:
  - **U**: uncentred
  - **CA**: centred on the A path only (shows the B-path flaw)
  - **CAB**: A path plus B centred in the image of A
  - **CAB-SGD**: the same under SGD, with lr set so the own told-prefix gain matches U at step 30
  - **SHUF-n**: norm-matched random non-competitor rows
- Read Δlog p of each day-2 new value at three kinds of prefix:
  - its own told prefix
  - its own question prefix
  - its siblings' told and question prefixes plus the identity prefixes
- **GO to S0b** if CAB (Adam) or CAB-SGD meets all three:
  - sibling transfer is at most 0.4x that of U
  - own told-prefix gain is at least 0.7x that of U
  - own **question**-prefix gain is at least 0.7x that of U
- SHUF-n transfer must also stay above 0.75x U. Otherwise the cut is shrinkage, not separation, so KILL.
- If only CAB-SGD passes, S0b runs every arm under SGD.
- **STOP with a capacity verdict** if sibling transfer falls but question-prefix gain falls with it. That would mean the shared component carries question transfer. Record it as evidence for the rank-8 capacity verdict.

### S0b: full night 2 (only on GO)

- 480 steps per night, from copies of pre_night2, via `update_oracle_night.night2`.
- B (plain) is reused from the banked NONE arm.
- Arms per seed:

| Arm | Description |
|---|---|
| L | replay_priority='loss' |
| L' | Same as L, second run (noise floor) |
| L+AEW | ach_write='soft', B path centred, optimiser from S0a' |
| L+AEW-shufn | Norm-matched sham |
| L-dose | L with steps cut to match L+AEW's own told-prefix gain, read off the S0a' curves |

- `flat` is dropped unless time allows; it is report-only.
- **Reads:**
  - CAPTURE and OWN-Q as in S0-cal
  - **UPD:** `slot_read` p_new minus p_old at the direct and reworded question prefixes, 6 per seed
  - **VOICE:** p of the user-voice openers " My" and " I" at the start of the assistant turn, unforced, on the question prefixes
- **noise** = |L − L'| per metric per seed.

**Rule** (fixed before data; pooled unless a seed is named):

LEAD only if all four hold:
1. **Capture cut:** CAPTURE(L+AEW) ≤ 0.5 × CAPTURE(L), and the drop is more than 2 × noise. This must hold on every eligible seed, and at least one seed must be eligible.
2. **Own recall kept:** OWN-Q(L+AEW) ≥ 0.8 × OWN-Q(L) pooled, with no seed below 0.7x. This is checked for old and new members separately.
3. **Updates kept:** UPD(L+AEW) ≥ UPD(L) − max(0.10, 2 × noise) on at least 2 of 3 updates per seed.
4. **Not dose or shrinkage:** CAPTURE(L-dose) > 0.75 × CAPTURE(L), and CAPTURE(shufn) > 0.75 × CAPTURE(L).

Outcomes:
- **KILL** if rule 1 or rule 4 fails.
- **STOP** if rule 2 or rule 3 fails. Report which one: did the shared frame carry question transfer, or the update?
- **UNDEFINED** if no seed is eligible.
- VOICE is reported only. No retuning after data.

**After a LEAD (Step 1):** from-birth `life_weekly` on s42 and s43, loss versus loss+AEW, about 20 GPU-min. It counts as a lead if:
- LW-E falls by at least 3 per seed
- LW-R is not below loss alone
- update is at least that of loss alone

Then six seeds.

### GPU budget

| Stage | GPU-min |
|---|---|
| S0-cal | 2 |
| S0a | 1 |
| S0a' | 5 |
| S0b (10 nights at about 5 min, plus reads) | about 55 |

The 8-minute gates run first and most likely decide it. Everything goes through `tools/gpu_queue.sh` under `memcap`.

### Code to write

Total is about 520 lines, all default OFF.

1. **`brain/plastic_cortex.py`** (about 60 lines):
   - Add `write_centre` and `cmix_tap` attributes.
   - In the plain `_cmix` path only, add centred credit through a straight-through split:
     - A path: k_c, with a straight-through residual.
     - B path: z = k_in A_k projected against the orthonormalised images {u_j A_k}, recomputed every step.
     - Same for the v path with A_v and B_v.
   - Raise an error if combined with slept_gate, expr_gain or live blocks.
   - The tap appends inputs only when it is set.
2. **`brain/sleep.py`** (about 25 lines):
   - Add a `write_centre=None` kwarg, set only around episode i's replay forward and cleared in `try`/`finally`.
   - Add an `optim='adam'|'sgd'` kwarg (default `adam`, unchanged).
   - Record the removed-norm fraction. Draw no RNG.
3. **`brain/brain.py`** (about 140 lines):
   - Add the `ach_write` switch, validated and saved in meta.
   - Add `_ach_write_specs`:
     - the bank is read with the current adapters on and refreshed every 120 steps
     - competitor = matched row with a different next token; weight a is divisive; top K=4; per-layer Gram-Schmidt
     - specs are aligned to eps, with None for `sleep_extra` entries
   - `shuf` uses its own RNG offset and norm-matched a.
   - Add `last_ach_write_record`.
   - Raise ValueError when combined with uncoupled, sleep_frame_bind, any slept_gate mode, sleep_route, replay_strengthen or sleep_hold.
4. **`brain/experiments/ach_write_step0.py`** (about 230 lines): S0-cal, S0a, S0a' and S0b with the fixed rules. It reuses `update_oracle_night.night2`, `slot_read` and `token_sets`, plus the `life_weekly` item banks.
5. **`brain/tests/test_ach_write.py`** (about 70 lines), on 0.1B CPU:
   - off is byte-identical
   - the forward with centring equals the forward without it (atol 1e-5)
   - no RNG drift
   - **an Adam-step test:** after one real Adam step on a toy pair, the change in the sibling's read-out is about 0 with the B path centred and clearly non-zero with A-only centring
6. **`brain/SCAFFOLDS.md`:** add the constants K=4, the bank refresh interval of 120, and the question frames used for reads only.

## 4. Runner-up: CACR, reduced to its fixed, cheap form

Run this if AEW stops at S0a or S0a' for a reason other than the capacity verdict. If AEW gives the capacity verdict, go to a conjunctive or per-fact store instead.

**First, S0a-link** (CPU, seconds): a link gate on the real slept-read pre_night2 deltas.
- Siblings must link, 0/6 updates may link, and no group may exceed 4 members.
- The bar stays fixed at 0.55.
- STOP before any GPU if the margin has collapsed.

**Then night 2** on s42 and s43, about 50 GPU-min.

Arms:

| Arm | Description |
|---|---|
| PLAIN | Re-slept in the same harness |
| LOSS | Loss priority |
| LOSS' | Second LOSS run (noise floor) |
| CACR | Member order randomised on every draw |
| CACR-SEP | Same groups, members replayed separately |
| CACR-SHUF | Mandatory |
| TIED | Singletons at group-max weight |

Reads:
- CAP, with the 30% cut required only on seeds where LOSS shows capture
- OWN for each member, with a KILL if either member is more than 0.05 below LOSS
- UPD
- VOICE
- the told-versus-question-prefix transfer read

Attribution:
- CACR must beat TIED and SHUF. Otherwise there is no mechanism claim.
- If CACR equals SEP, the result is recorded as mass balancing only.

Expected outcome, per the record: CACR ≈ TIED. That is why it ranks second.
## 4. AEW Step 0 result (2026-12-17 evening; `brain/experiments/results/aew_s0/`; s42/s43, 1.5B, W 3090; harness b7775896e)
- **S0-cal: PASS.** CAPTURE(L) − CAPTURE(B) is +0.205 on s43 (eligible) and −0.200 on s42 (not eligible). The s42 loss life captures LESS than plain night 2, consistent with its life_weekly E 14 → 7.
  - Identity and D-frame prefixes carry most of the capture: on s43, L identity is 0.997 and L D-frame is 0.883.
- **S0a: STOP-a.** Pooled median raw a: sibling 0.932, update 0.857.
  - Per seed, 3 of 3 updates sit below the sibling median on s42 and 0 of 3 on s43.
  - A-1 (sibling ≥ 2 × update) cannot pass on raw cosines: every pair sits at 0.69-0.99, so 2 × 0.86 > 1. This is an instrument defect in the rule, recorded openly and NOT relaxed.
  - A-2 can pass and fails on s43 independently. So the STOP stands: in the adapters' raw input space, an update pair (old vs new value of one slot) is as close as a sibling pair (cat vs goldfish).
  - A competitor projection chosen by raw input similarity would therefore cut the update's credit as much as the sibling's.
- S0a' and S0b were not run (stop per doc). Lever count on the interference wall: 3 (replay priority, capacity, AEW), all stopped. A report-only centred / DG-coded geometry read (`--stage geo`) is queued, to measure where in the input separation is possible before the next method is chosen.
- **Centred / DG geometry read (report-only, `aew_s0_geo.md`):** each value row is centred on its layer's pool mean; the read takes the direct cosine and a fixed sparse-expansion k-WTA overlap (2%).
  - Unrelated value-row pairs fall to cos ≈ 0.09-0.12 and dg ≈ 0.09, which is chance. So centring works as an instrument.
  - Same-frame siblings stay at cos 0.89-0.98 and dg 0.66-0.85 on both seeds, at EVERY layer:
    - cat/goldfish "is called": 0.93 and 0.98
    - sister/cousin "name is": 0.97 and 0.92
  - Update pairs (same slot, new value) sit LOWER, at 0.61-0.84, because the update tellings are worded differently.
  - The s43 sibling median (0.48) is low only because two of its "siblings" are cross-frame (Volvo / bike, 0.16-0.19).
- **Reading:** at the token that predicts a value, the cortex input carries the FRAME and almost none of the ENTITY. A per-token write keyed on that input cannot bind cat→Pixel apart from goldfish→Oswin, at any rank and with any credit projection.
  - A fixed random sparse expansion (DG as a fixed map) keeps that order, as the `dg_separation.py` header predicts.
  - This locates the wall: the KEY of the slept write, not its capacity, its replay order or its credit.
  - The next method must give the write a key that carries the entity (conjunctive with the earlier tokens), not a better write on the frame key.
