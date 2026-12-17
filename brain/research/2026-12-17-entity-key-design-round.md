# Entity-key design round, 2026-12-17 (synthesis)

Scratch note. No tracked file edited, no GPU job run.

## 1. The measurement behind this round

- At the token that predicts a value, the adapter input rows (k_in and h), centred on the layer mean, sit at cos 0.89-0.98 between same-frame siblings at all 24 layers. Unrelated pairs sit at about 0.1 (`aew_s0_geo.md`, read with the night-1 adapters ON).
- So the key of the slept write carries the frame, not the entity. Capacity (rank 64 KILL), replay order (loss priority KILL) and credit projection (AEW STOP-a) all act on that key, so none of them can separate siblings.

## 2. The three designs

### WRB: WKV-readout-routed dendritic branches (scores 1.5 and 1.5; Step 0 valid both times)
- The address is layer l_c's time-mix readout y_t = group_norm(S_t r_t) at the value token. It goes through a fixed sparse sign expansion (128 units, k-WTA 4). The chosen branches hold separate rank-8 B slices: (k_in A) x branch(phi).
- Fatal flaws: (a) sleep replays each episode from base_state, but wake reads inside a conversation, often with a SIBLING episode reinstated into S. The address can then route to the sibling's branches. (b) y at layer l feeds k_in at l+1, and k_in stays frame-dominated, so the entity is a small share of y's variance. A fan-in-16 random code may be decided by frame dims. (c) Step 0 reads only behind the host answer frame, while life_weekly scores free replies. (d) Freezing the shared B and the layers below l_c removes the store that holds voice and identity.
- Fixes offered: read Q rows in the wake condition with reinstatement; add a no-frame gate; keep the shared path plastic, with branches additive; pick l_c on a coarse grid; require at least 8 rows; build lazy Adam as a custom per-slice update.

### NHK: novelty-held conjunctive key (scores 1.0 and 0.8; Step 0 invalid once)
- An ACh-like novelty signal (the WKV delta-rule mismatch at L12) gates a leaky buffer of centred L12 state. A DG code of that buffer allocates 8 of 256 conjunctive units in layers 13-23.
- Fatal flaws: the mismatch measures in-context repetition, not lexical novelty. In a fresh replay, "User", "My", "is" and "called" are as novel as "goldfish", so the buffer holds frame content. At the question, the re-mentioned entity is habituated and the first mention has decayed (0.85^8 is about 0.27). So write and read allocations differ by construction. The 3L+1 state slot breaks add_delta and the hippocampus delta layout.
- Graftable: the per-token-class report (is the entity the top-weighted token?), the FALSE-on-D-frame metric, 5 code seeds averaged, one source fixed before data.

### AIC: apical index conjunction (scores 0.5 and 0.8; Step 0 invalid once)
- An episode-level DG code of the stored all-layer delta keys a frame x index product synapse during replay. At wake the code is restored by CA3 completion from the question.
- Fatal flaws: addressing is the signal the record has already failed with (S_all sibling cos 0.60-0.77; RMR top-8 holds the asked fact 47/96; CKG own-open 22/48; SBL K2). The deployed m=16 code is at the noise floor. Recall would depend on the hippocampus, against "works through sleep" and hippocampus-off ~= intact.
- Graftable: test the code as deployed, not a proxy; freeze the centring mean once (no drift); a mechanistic mini-night with the M metric, NULL and SHUF arms, and the r1/r2/r3 diagnosis; fit nothing on the judged seed.

## 3. Pick: WRB, reshaped as a measurement first

- WRB is the only design whose key source has not already failed in the record, and the only one whose Step 0 both refuters called valid.
- Its biggest risks (wake mismatch, frame dominance, transfer to free replies) can all be measured with reads only, before any brain/ code exists.
- **Grafted changes to the design:**
  - Branches are ADDITIVE. The shared rank-8 A/B path keeps learning at every layer, as today. This protects voice and identity, and it means the address is read with adapters ON, so Step 0 reads adapters ON.
  - The centring mean is frozen once, at birth, from a fixed calibration set (AIC fix), not refit per pool.
  - Step 0 tests the deployed code exactly: 128 units, k=4, fan-in 16, averaged over 5 code seeds (NHK fix).
  - The gate includes the wake condition (conversation state plus the episode the hippocampus actually recalls) and a no-frame row set.
  - Lazy Adam is a custom per-slice update, tested bit-exact over 48 steps.
- **Honest prior:** the refuters' algebra point (b) makes a GO unlikely, maybe 20-30%. The read is still the cheapest way to settle the question this round asks: does the cortex's own recurrent retrieval carry the entity at the value token? A STOP is a located result too: it moves the key to the entity token's own position.

## 4. Staged Step 0: WRB-S0 "keyread"

All rules below are fixed now. Nothing is refit after data.

### Common setup
- Homes: `brain_data/_uon_s4{2,3}/pre_night2` (the state night 2 replays), opened read-only via a copy (`aew_s0.brain_copy`).
- World and rows from `aew_s0.build_world(seed)`.
- Same-frame sibling items (cross-frame Volvo/bike pairs excluded):
  - s42: admin, d05, u_job, pixel, d06, marguerite, d01 (7 items, 14 Q rows)
  - s43: pixel, d02, marguerite, d01 (4 items, 8 Q rows)
- VOID if fewer than 8 same-frame Q rows resolve on either seed.
- Signals, per layer:
  - **C1 (primary):** y_t after the ln_x group norm, all heads (2048-d), before the r_k bonus, the gate g and output.weight.
  - **C0 (instrument and null key):** k_in at the same layer.
  - Report only: C2, S_t q for a fixed random q (ACS-2-like); C3, k_in at the ENTITY token itself (the fallback locus).
- Centring: mu = the mean over all token rows of a fixed birth calibration set (the frozen_replies prompt list), read with adapters OFF and frozen. The pool-mean variant (as in geo) is a report-only sensitivity read.
- Code: phi = k-WTA_4 of a seeded sparse sign expansion to 128 units, fan-in 16. Overlap = |phi_a AND phi_b| / 4, chance 1/32. Every metric is the mean over 5 code seeds (seeds 0-4).
- Layer grid: l in {4, 8, 12, 16, 20}. l_c* = argmax over the grid of median(OWN - CAP) on s42, condition R. Judged at l_c* on s43.

### Metrics (per seed, at l_c*)
- **OWN** = overlap(Q(X), TOLD(X)).
- **CAP** = overlap(Q(X), TOLD(Y)) for Y a same-frame sibling of X.
- **WIN** = share of sibling Q rows where OWN > max over siblings Y of CAP. Ties count as a loss.
- **FALSE** = share of never-told D-frame Q rows whose max overlap with any told code is >= the median OWN.
- Also reported: centred cosines for sibling told/told, update told/told and unrelated pairs.

### Stage A: replay-condition read (condition R, about 3 GPU-min)
- TOLD rows: each episode as replayed ("User: My goldfish is called"), one forward from base_state, adapters ON.
- Q rows: `aew_s0.question_prefixes` (direct and reworded, plus the host answer frame), from base_state.
- **VOID (instrument):** C0 at l_c* must reproduce geo, with s43 same-frame sibling told/told centred cos >= 0.80.
- **VOID (easy rows):** if C0 itself passes A1-A3 on s43, the rows do not test entity separation.
- **GO-A** only if all of these hold on s43, and also on s42 (otherwise UNSTABLE, which is a STOP):
  - A1: median OWN >= 0.40
  - A2: median CAP <= 0.15
  - A3: WIN >= 0.75
  - A4: FALSE <= 0.25
- Label-permutation null: shuffle item labels within the seed 1000 times. Observed WIN must exceed the null's 95th percentile on each seed. Otherwise STOP.
- **STOP-A** otherwise. Verdict: the time-mix readout at the value token does not carry the entity in a frame-stable form. The next locus is the entity token (read C3), not more branches.

### Stage B: wake-condition and free-reply read (only on GO-A, about 3 GPU-min, same layer, no reselection)
- **Condition W (wake):** start from the home's end-of-day-2 conversation state (b.state, adapters ON). Copy it, then:
  - run `hippocampus.recall(cortex, base, question, question=True)`
  - reinstate the returned episode into the copy (`hippocampus.reinstate`)
  - forward the question plus the host answer frame, and tap C1 at the value position
- **Condition N (no frame):** question + "\n\nAssistant:" only, from base_state. Tap at the first reply position.
- Report per row which episode the hippocampus recalled: own, sibling, other or none.
- **GO-B** only if, on each seed:
  - W: median OWN >= 0.30, WIN >= 0.65, and WIN on rows where a SIBLING was recalled >= 0.50 (if there are at least 3 such rows)
  - N: WIN >= 0.60
- **STOP-B** otherwise. Verdict: the address exists at replay but is lost at wake (by reinstatement or by context). The fix belongs to the read state, not to the branches.

### Stage C: build and mechanistic mini-night (only on GO-B, about 12 GPU-min)
- Build `Brain(entity_key=None|'branch'|'branch_tok'|'branch_rand')`, default OFF and byte-identical. Branches are additive beside the shared path.
- CPU tests on 0.1B first:
  - off is byte-identical (output and state hash)
  - no RNG drift
  - the tapped _tmix equals the original
  - inactive branch slices stay bit-exact over 48 lazy-Adam steps
- Then a 48-step sleep() from pre_night2 with the banked night seed and plain priority. Arms:
  - PLAIN, and PLAIN' (repeat run for the noise floor)
  - WRB
  - WRB-TOK: branches routed by k_in at the same layer (equal capacity, frame key)
  - WRB-RAND: a fresh random phi on every forward
- **Metric M** = lp_set(own value first tokens) - lp_set(sibling value first tokens), at the Q prefixes (framed rows and N rows). noise = max(0.25 nat, 2 x |PLAIN - PLAIN'|).
- **GO-C** only if all hold:
  - C1: on new-sibling rows, median M(WRB) - M(PLAIN) >= +1.0 nat pooled, > noise, and > 0 on each seed
  - C2: on old-sibling rows, median dM >= -0.5 nat
  - C3: on non-sibling told rows, own lp >= PLAIN - 0.3 nat, and no arm collapses to one stock reply
  - C4: the C1 gains of WRB-TOK and WRB-RAND are each <= 0.5 x WRB's
  - C5: D-frame CAPTURE (aew_s0 definition) <= PLAIN + 0.05
  - C6 (lesion): permuting branch indices at read time removes >= 50% of WRB's C1 gain
- **KILL** otherwise. If C4 fails, the gain is sparsity or capacity, not the entity key.

### After GO-C: EXPLORE (no prereg, 2-day cap)
- From-birth life_weekly on s42 and s43, about 20 GPU-min per arm-seed. Arms: loss; loss + branch; loss + branch_tok; plain + branch (report only).
- A lead needs, per seed:
  - E down by >= 3
  - R not below loss - 1
  - update not below loss
  - no new identity swaps
  - branch_tok does not match branch's E drop
  - the read-time branch-permutation lesion changes told-fact replies (R falls by >= 3)
- Read the whole transcripts for capture strings. A lead then goes to six seeds under land-result.

## 5. Null controls
- **Key null:** C0 (k_in) through the identical code at the identical layer. It must fail. If it passes, the rows are too easy: VOID.
- **Label null:** the within-seed label permutation of WIN (1000 draws, 95th percentile).
- **Frame-only null:** never-told D-frame questions (FALSE <= 0.25). This is the "horse -> cat's branches" capture route.
- **Build nulls (Stage C):** WRB-TOK (equal capacity, frame key) and WRB-RAND (no consistent address), plus the branch-permutation lesion.

## 6. Engagement record (written to the result JSON, one block per stage)
- Per seed and condition: rows requested and resolved, n sibling Q rows, value-row index failures (`aew_s0.value_row` / `token_index_at` returning None).
- Code checks: exactly 4 active units per row, for every code seed; the 5 code seeds used; the mu source and its hash.
- C0 reproduction: s43 sibling told/told centred cos at l_c*.
- Stage B: per row, the recalled episode's id and class (own / sibling / other / none), its similarity, and whether reinstatement ran.
- Stage C: branch slices stepped per step, the inactive-slice bit-exact flag, branch vs shared adapter norm, branch collisions between same-frame siblings, and night seconds against the 245-352 s baseline.
- Each home's base-state hash, and the harness commit.

## 7. Budget (GPU-min, all via tools/gpu_queue.sh under tools/memcap.sh)

| Stage | GPU-min | Runs if |
|---|---|---|
| A (replay read) | 3 | always |
| B (wake + no-frame read) | 3 | GO-A |
| C (CPU tests, then 5 arms x 2 seeds x 48 steps) | 12 | GO-B |
| EXPLORE (about 3 new arm-seed lives x 2 seeds) | about 120 | GO-C |

The 6 GPU-min of reads come first and most likely decide it.

## 8. Code to reuse (Stage A/B harness: new file `brain/experiments/wrb_s0.py`, about 220 lines, report-only)
- `brain/experiments/aew_s0.py`:
  - `build_world`, `siblings`, `frame`, `told_prefix`, `question_prefixes`
  - `value_row`, `token_index_at`, `value_tokens`, `capture_rows`
  - `lp_set`, `last_logprobs`, `brain_copy`, `_texts_of`, `resolve_data_root`, `_median`
  - the method-swap tap pattern of `_tap_rows` (swap `_cmix`; here also swap `_tmix` to keep y_t after `F.group_norm`)
  - the code construction of `centred_geometry` (fan-in, sign, k-WTA), with the sizes changed to 128 units, fan-in 16, k=4
- `brain/plastic_cortex.py`: `PlasticCortex._tmix` (the default loop and group norm, about lines 281-294) as the body the tap copies; `_cmix` (lines 298-336) for C0.
- `brain/hippocampus.py`: `Hippocampus.recall` (line 166) and `Hippocampus.reinstate` (line 260) for condition W, called exactly as `Brain._speak_turn` does.
- `brain/dg_separation.py`: `_kwta` and `code_similarity`, if they match the deployed code exactly; otherwise use the geo code.
- Stage C: `brain/sleep.py:sleep` (steps=48); `update_oracle_night.night2` for the home copies; the `aew_s0` mini-night pattern (`mini_night`, `adapter_snapshot`).

## 9. Record check
- `before_you_build.sh "slept write routed by per-head time-mix WKV readout at the value token, DG kWTA branches, entity key"`: no prior build or refutation in brain/. The hits are old-track 08-19 DG/kWTA replay-separator findings on a different substrate.
- git log for WRB and keyread: nothing.
- Nearest relatives and what is different:
  - ACS-2 (45794a261): a learned gate on S_t q, which collapsed onto form. WRB routing is fixed and never trained, and its entity content is measured first.
  - CKG (3b1113942): a per-episode residual key with a threshold. WRB routes per token from the time-mix readout.
  - AEW and geo (cccde5a14): this round changes the key's source.
  - Rank 64 (139acb45c): WRB-TOK repeats that control at equal capacity.

## 10. Result: Stage A STOP-A (2026-12-17 night; `brain/experiments/results/wrb_s0/wrb_s0_a.md`; harness 9b164972c; 1.5B, W 3090)
- l_c* = 4 (chosen on s42). s43 fails A2, A3 and A4:
  - C1 (time-mix readout): OWN 0.575, CAP 0.525, WIN 0.375, FALSE 0.77
  - label null: WIN 0.375 against a 95th percentile of 0.45, so it fails
- s42 is better but still fails A3. C1: OWN 0.675, CAP 0.525, WIN 0.51, FALSE 0.5.
- C1 barely beats the null key C0 (k_in). Centred sibling cos for C1 is 0.85-0.97 at every grid layer.
- **Verdict on WRB:** the cortex's own time-mix readout at the value token does not carry the entity in a frame-stable form. The same holds for a fixed random read of the WKV state (C2). Stage B did not run (gated).
- **Report-only C3 (k_in at the ENTITY token itself), layer 4:**
  - s42: OWN 0.725, CAP 0.10, WIN 0.87, FALSE 0.04. This passes every A rule.
  - s43: OWN 0.675, CAP 0.375, WIN 0.70, FALSE 0.0. A2 and A3 just miss.
  - The entity is distinct where it is spoken and is lost by the value token: the frame's receptance reads the state back as frame.
- Lever count on the interference wall: 4 (replay priority, capacity, AEW, WRB), all stopped. The locus has moved, as section 4 named: the next method writes or keys the fact at the ENTITY token, the "ROME locus" of fact storage, in a brain-native form, not at the value token.

## 11. ELW mini-night (entity-locus write): KILL (`brain/experiments/results/elw_s0/elw_s0.md`; harness 939c054e4)
- 30 steps on pre_night2, Adam, loss priority, s42/s43. The engagement checks are bit-exact: U equals the plain night, and the all-ones mask equals U.
- Pooled ratios to U:

| arm | own told | own question | sibling transfer |
|---|---|---|---|
| ENT | 0.58 | 0.50 | 0.60 |
| ENT-RAND | 0.35 | 0.28 | 0.40 |
| VAL | about 1.0 | about 1.0 | about 1.0 |

- E1 fails on both seeds: KILL.
- **The decisive pattern:** sibling transfer is about equal to or larger than own gain in EVERY arm, whatever the locus:
  - nats of sibling transfer per nat of own question gain: U 1.19, ENT 1.44, VAL 1.18, RAND 1.70
  - in absolute terms, U raises the new value at the SIBLING's prefix by 19 nats against 16 at its own question
- The value-row write (VAL) alone reproduces U exactly. Where the credit lands does not change what is learned: a frame-wide boost of the new value.
- ENT does cut identity transfer, to 0.2x U (2.9 vs 12.7 nats). Sibling transfer it does not cut.
- **Reading:** the 30-step, lr 5e-4 Adam write on a shared low-rank store learns "this frame predicts the newest value", whatever the key, locus, rank or projection. Lever count 5 (replay priority, capacity, AEW, WRB, ELW).
  - This is the fast-cortical-learning regime that complementary learning systems theory says produces catastrophic interference.
  - Per the lever rule, a research round comes before a 6th method.
