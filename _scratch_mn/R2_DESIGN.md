# R2 design (12-24): one mechanism per track, Step 0 and kill bars fixed BEFORE any read

Designer and judge in one pass. No runs; nothing is built. Inputs read: DIAGNOSIS.md, RECORD_AUDIT.md, JUDGE.md, RESULTS.md,
NOTE_FROM_MAIN.md, R2_RETRIEVAL.md (probe not yet run; it is line 2 of the GPU queue), R2_ABLATION.md + r2_ablation_aws.json,
`_scratch_arch/prior_art_multinight_2026-12-24.md`, `brain/research/2026-12-24-multinight-collapse.md`,
`brain/research/2026-12-20-entity-identity-research.md`, `brain/recall_choice.py` (decide / rule_D / pool_scores).
Killed in round 1 and not redone: uniform adapter cuts (A9/A10), HSW, DCR, RSD, M1-SIC, ETR.
Evidence base: one life (L-dev-04), seed 42, two trunks (d1 = old files, d1b = fixed '?' files, same seed). Directions only.

New fact read today (from the file, host dant123-wk): the fixed-file default life `d1b/L-dev-04_on_s42.json` finished
(life_sha256 6c81ea62..., the same file sha as r2_ablation). Intact LL-R 8/39 at day 40, curve 0.75 (6/8, day 14) /
0.455 (5/11, day 25) / 0.205 (8/39, day 40). Hippocampus-off 5/39, consolidated-off 5/39, both-off 0/39. cp14 right episode 3/8.
No `night_log` (the flag was not on), so no per-night KL or norm exists for the default arm.

## 0. Exploratory CPU read that motivates Track A (post hoc, descriptive; judges nothing)

Script `_scratch_mn/r2_design_cpu_read.py`, output `r2_design_cpu_read.json`. It uses the V1 rows of probe_collapse.json and a BROAD
gold (any telling of the probed fact up to day 40, matched on its first 40 characters). That is not R2_RETRIEVAL section 0's
last-telling gold, so these counts are not comparable to right_episode (7) and are not a finding.
- Rule D's newest-near-tie moved the winner off the argmax on 20/50 rows. On R rows, the argmax was a gold telling on 17/39 and the
  chosen one on 14/39. The tie lost a gold argmax on 5 rows (near sets 2 to 17) and gained one on 2.
- Crowding by the same entity: on R rows whose entity name appears in at most 4 stored episodes the chosen episode is gold on 10/16;
  where it appears in 5 or more (Odhran 27, Declan 19, Aoife 14, Sean 8, Wispa 6, Dan 6) on 4/23.
- Reading: at 205 episodes the cue lands on the right ENTITY and the wrong TELLING of it (sibling tellings of one person), and the
  near-tie set fills with those siblings, so newest-wins picks a sibling. With 5 facts each entity has one telling, which is why HWQ
  picks right about 95% there. The preregistered R2 retrieval probe (SIBLING / TIE_NEWEST classes, truncation table) is the formal
  test of this reading. Track A's Step 0 does not depend on that probe's verdict: it has its own bars, below.

## Track A: raising right-episode picks among about 200 episodes

### Candidates (3) and the cut

| id | mechanism | verdict | why |
|---|---|---|---|
| **A1 SRC** | schema-relative contrast: sleep links episodes by the hippocampus's own self-retrieval; on a question the winner's schema mean is subtracted from cue and candidates, then rule D runs again inside the schema | **PICK** | aimed at the failure in section 0 (same entity, wrong telling); reuses the chooser's reads and rule D's constants; reduces to today's choice exactly when no schema has formed (small stores) |
| A2 | entity index built at write time (concept units keyed on rare cue tokens, an inverted index) | reject | near-redo of D10 EIX (STOP, TOP1 0.69) and BM25-style inverted indexing (known IR); keying on tokens risks a host text rule; 12-20 entity research: the layer-8 read does not separate entities from category, and its Rank-2 entity units are gated on an unbuilt Rank-1 guard |
| A3 | gate the newest-near-tie on supersession evidence (newer wins only if it re-mentions the older) | reject | a patch to rule D's tie; the assembly tie (D12, opt-in, FAIL 0/6) and the chain mode exist; section 0 says the tie costs about 3 rows net, a ceiling too small for +5; SRC shrinks the near set by itself |

### A1 SRC: schema-relative contrast (`Brain(recall_schema=True)`, default OFF)

**Mechanism (the definitions are fixed now).** All quantities are the chooser's existing ones (`decide`): PE_i = X_i - mu_H
(episode rows, layer 8, adapters off, birth base), mE = frame mean, Ehat_i = normalize(PE_i - mE), Qraw = cue rows contrasted with the
past-question history. No new read and no new constant.
1. **Schema links, formed at night.** Each stored episode e is replayed as a cue against the store: Q_e = PE_e - mE (the salience
   weights pi come from ||Q_e||), pooled 'sal' score s_e(j) against every other episode's Ehat_j, then rule D's robust z
   z_e(j) = (s_e(j) - median)/(1.4826 MAD). Link e -> j if z_e(j) >= Z0 (2.0, rule D's own). Keep a link only if it is MUTUAL
   (e -> j and j -> e). N(e) = e's mutual neighbours. The table is kept in RecallStats, saved only when the switch is on, and rebuilt
   every night over the whole store. Episodes stored since the last night have no links (schemas consolidate in sleep).
2. **Two-stage choice on a '?' turn.** Stage 1 is today's `decide` unchanged: scores s, argmax b, rule D outcome j0.
   - If j0 is None (abstain), or N(b) is empty, return j0. This is byte-identical to today.
   - Otherwise S = {b} plus N(b). mu_S = mean of (PE_i - mE) over all rows of the members of S.
   - The candidates of stage 2 are S plus rule D's near set G. For each: Ehat'_i = normalize(PE_i - mE - mu_S).
   - The cue is Q' = Qraw - mu_S, with salience pi recomputed from ||Q'_t||. Salience therefore moves off the schema's shared tokens
     (the entity) onto what the schema does not explain (the relation: "final", "rent", "breed").
   - Score s'_i = sum over t of pi'_t max_u cos(Q'_t, Ehat'_i,u), the same 'sal' pool. Winner = rule D's near-tie rule on s'
     (KAP 1.0 MAD, newest among near-ties). There is no second abstention test: stage 1 already decided whether to answer.
   - Permanent episodes stay candidates as in hwq_led; the identity episode has no lived siblings and so keeps its stage-1 path.

**Biology.**
- Hippocampal indexing with schema assimilation (Tse 2007; van Kesteren 2012 SLIMM): schema-congruent memories are coded relative to
  the schema, and what is stored is the deviation from it.
- Memory linking through overlapping reactivation (Cai 2016) supplies the links, and they are formed in sleep replay.
- Concept cells (Quian Quiroga 2005) give the entity-level first stage, and pattern separation then works inside the concept.
- The depth of separation scales with sibling density, because it exists only where interference exists (Yassa and Stark 2011).
- This is the "schema-like clustering during sleep / pattern separation that scales" class.

**Novelty against record and prior art.**
- Record:
  - D9 DG separation and its lure gate were killed. They recode every episode the same way, with no store-relative contrast.
  - D10 EIX (token index) was STOPPED.
  - D3 skip-permanent and D7 rho changed weighting.
  - The 12-20 entity research found no frozen read that separates update from sibling across entities. SRC targets same-entity
    siblings that differ in relation, which is a different contrast.
  - HWQ (D11) was never scored on a store of 100 or more before D1.
  - No record lever forms links during sleep and contrasts inside them.
- Prior art:
  - The operator is close to localized centering for hubness reduction (Hara et al., AAAI 2015: subtract the local-neighbourhood
    centroid) and to cluster-then-retrieve indexing (RAPTOR-style). Both are known, so the operator is plumbing.
  - "Semantic crowding among related memories" is a measured failure of dense memory retrieval in LLM agents (CMI 2608.07622,
    MINTEVAL, SubtleMemory). These are 2026 preprints, read from search snippets only. The problem is shown; a fix is not.
  - The novelty claimed is by BEHAVIOUR: right-episode picks that hold while each entity's sibling count grows from 1 to about 27,
    over 40 days of free conversation in a brain-native store, with links grown by the brain's own sleep replay. No such curve was
    found (prior-art U5).

**Switch.**
- `Brain(recall_schema=True)`, default None. Off means: no link pass in the night, no key in recall_stats.pt, and HwqChooser.choose
  unchanged.
- Off test: `tools/cpusim.sh` on 0.1B. One restart night plus 6 '?' turns. The SHA of recall_stats.pt, episodes.json and
  cortex_adapters.pt, and the reply texts, must equal pins taken at commit e5b976f43 (regenerate on this host if they are
  environment-specific, and record the regeneration).
- On test: with a store that has no mutual link, the choice equals off on every turn.

**Step 0 (about 15 min GPU, 3090, queue + memcap 10; read-only on disk copies).**
- Job `_scratch_mn/r2_src_step0.py`.
  - It loads the d1 day-40 trunk and runs the 50 day-40 questions with '?' appended, exactly as r2_retrieval does.
  - It dumps every episode's and cue's layer-8 rows (fp16) plus the RecallStats state to `_scratch_mn/work/src_rows_d1.pt`.
  - It computes the default and the SRC choice from the same rows, at the D7/D14/D21/D28/D40 truncations. Links are rebuilt per
    truncation, because a night at that day would have built them from that store.
  - It then repeats the whole procedure on the d1b day-40 trunk, whose questions already end with '?'.
  - It adds the identity cue "What's your name?".
  - Host, GPU and git sha are stamped in the JSON.
- Gold and population are R2_RETRIEVAL section 0 unchanged: last-telling gold, 39 R rows, 11 NA rows.
- Parity gate: default choices on d1 must equal V1 `recall_choice.chosen` on 50/50, or the run is VOID.
- Metric: top1(R) = number of the 39 R rows whose winner is in G(q). The baseline is the default top1 from the same job (7 expected).

**Kill bar (fixed now).**
- Engagement pre-kill, read before top1. STOP as "did not engage" if either holds:
  - fewer than 20% of lived episodes at D40 on d1 have at least one mutual link;
  - SRC changes the winner on fewer than 3 of 50 rows.
- PASS requires all of the following:
  - d1 D40 top1(R)_SRC >= default + 5;
  - D7 top1 over the R rows whose gold is in the D7 store >= default - 1;
  - the identity cue chooses a permanent episode under SRC whenever it does under default;
  - d1b D40 top1(R)_SRC - default >= +2.
- KILL if any of the following holds:
  - d1 gain <= +2;
  - D7 regression of 2 or more rows;
  - identity lost;
  - d1b gain < 0.
- Anything in between is INCONCLUSIVE. Stop at the 2-day cap. No change to the link rule after reading.
- Reported, with no bar:
  - ceiling = R rows with gold in S(b) plus G;
  - link count and schema size distribution;
  - near-set sizes, default against SRC;
  - per-class changes under r2_classify's classes, once r2_retrieval.json exists.

**Day-14 life prediction (only after PASS).**
- Setup:
  - L-dev-04 s42, fixed file (life_sha256 6c81ea62...), 3090, capped at day 14, `--night-log`.
  - SRC arm, compared against the finished d1b `L-dev-04_on_s42` cp14 as the default arm: same host, same file sha, same seed.
    The caveat that default is not rerun is stated.
- The store at night 14 holds about 84 episodes, so the predicted effect is SMALL at day 14 and grows with the store.
- Prediction at cp14 (8 R rows):
  - right episode >= 5/8 (default 3/8);
  - LL-R >= 6/8 (default 6/8, no regression);
  - mutual links on at least 15% of lived episodes.
- KILL at day 14:
  - right episode below default (< 3/8);
  - LL-R < 5/8;
  - any identity swap on "What's your name?".
- The day-40 prediction, which is the read that matters, would come from a full life if time allows: right episode >= 12/39
  (default 7) and LL-R >= 11/39 (default 8).

## Track B: adapter damage versus memory

### R2_ABLATION outcome decides the branch
Rank-1 SVD components are NOT separable. P1 fails (0.49 retained at norm 0.40) and P2 fails: uniform gain 0.397 keeps 0.72 of the
memory credit at KL 0.73 and beats every selection. Credit is distributed and redundant (singles sum to 47 against 588 nats).
KL is near-additive (2.74 against 2.71). Credit and damage co-locate in layers 17-23, with Spearman 0.07 at the component level.
So the "nightly ablation-credit consolidation" candidate fails its own precondition and is not built.

### Candidates (3) and the cut

| id | mechanism | verdict | why |
|---|---|---|---|
| B1 | nightly ablation-credit consolidation (keep credited components, return the rest to base) | reject | its precondition (separable components) failed in R2_ABLATION |
| **B2 M2-XCR** | cross-cycle habit contraction: what independent replay cycles on DISJOINT content all write is content-independent habit; contract the accumulated adapter on that output subspace by the measured consistency | **PICK (as a decisive, cheap Step 0)** | the agreed fallback once DCR was killed (JUDGE.md); it partitions by content-independence, not by component credit, so R2_ABLATION does not refute it. Its priors are against it (A24 deltas 88% shared, A28 frame -> newest value), and Step 0 tests exactly that |
| B3 | joint-effect selection: a learned per-component gate maximising credit - lambda KL, or a layer-17-23 group cut | reject | a learned gate trained on credit minus KL is a KL-anchored retrain (A12 K-P keep bank family) or known mask pruning (movement pruning, DiffMask): plumbing. The group cut is a uniform cut inside co-located layers (A9/A10 family) |

### B2 M2-XCR: cross-cycle habit contraction (`Brain(sleep_habit_contract=True)`, default OFF)

**Mechanism.**
- The night's replay set is split by a seeded 3-way partition of the lived episodes, with the permanent texts in every part.
- It is replayed as 3 sequential cycles of 160 steps (480 in all, as today).
- Per (layer, proj) the adapters are the channel-mix x A B. Let D_k be the change of the product A B over cycle k, and
  M = mean_k D_k.
- Consistency rho = ||M||^2 / mean_k ||D_k||^2. Its corrected form is rho~ = (rho - 1/3)/(1 - 1/3), clipped to [0, 1]:
  0 means the cycles wrote unrelated changes, 1 means they wrote the same change whatever the content.
- P_out = the projector on the top-8 right (output-side) singular vectors of M.
- After the night: B <- B (I - rho~ P_out). The rank is preserved and installable, and the only parameter is the brain's own measured
  consistency.
- Content replayed every night (old memories) does not leak into the habit estimate: the cycles of one night see disjoint content.

**Biology.**
- Metaplasticity, BCM sliding threshold (Abraham and Bear 1996): a synapse that is potentiated the same way whatever the input is
  carries no information, and its threshold rises to damp it.
- Successive sleep cycles reactivate different memories, so a change common to all cycles is input-independent.
- Synaptic homeostasis (SHY) acts selectively on that common change rather than uniformly. The uniform version (A10) died on
  transcripts.

**Novelty.**
- Record:
  - A9/A10 cut uniformly.
  - DCR cut by NLL-gradient credit.
  - B6 (voice direction) was read-side and CLASS-CLOSED.
  - No lever estimated a content-independent write subspace from disjoint-content cycles.
- Prior art:
  - Model merging separates shared from task-specific deltas, but it KEEPS the shared part (Twin-Merging 2024, TIES sign consensus).
  - Metaplastic BNNs (Laborieux 2021) PROTECT consistently updated weights, the opposite sign. These references are from memory and
    were not re-read.
  - Unshown: removing the content-independent mode to keep the system's own voice over 30+ nights of free conversation (prior-art
    U2, U4).

**Switch.**
- `Brain(sleep_habit_contract=True)`, default None. Off means: the night code path is unchanged, with no partition and no snapshot.
- Off test: `tools/cpusim.sh` on 0.1B, one night. The SHA of cortex_adapters.pt and episodes.json must equal pins at e5b976f43.
- On test: rho~ = 0 leaves B exactly as the cycles left it.

**Step 0 (at most 40 min GPU, 3090, queue + memcap 16, time guard 40 min; d1 day-40 trunk, disk copies).**
- Part (a), the partition read. Primary; about 25 min.
  1. Three fresh one-night sleeps from ZERO adapters (480 steps, sleep_seed 42, defaults), one per disjoint third of the 202 lived
     episodes (i mod 3 in store order), with the 3 permanent texts in each. This is the F1 code path of probe_collapse with an
     episode subset.
  2. D_k = each night's product A B. Compute rho and rho~ overall (norm^2-weighted) and per layer, and P_out per (layer, proj).
     phi = sum ||W40 P_out||^2 / sum ||W40||^2, the share of the day-40 adapter in the common output subspace.
  3. Variants of W40, each read with r2_ablation's Meter on the same 48 spans and 24 held-out texts (memory credit retained, held-out
     KL, fp mass):
     - X-match: B (I - c P_out), with c solved so that adapter_norm = 0.397 x full;
     - X-nat: c = rho~;
     - X-0: c = 1;
     - U: uniform 0.397, recomputed IN THIS JOB for device parity;
     - full.
  4. Only if PASS: the 50-question probe for X-match and U, hippocampus-off and V1 '?' (R/39, first-person starts/50, words), plus
     "What's your name?".
- Part (b), the nightly operator. Runs only if (a) passes and fits the guard, otherwise as its own job of at most 15 min.
  - From W40, one default night against one XCR night (3 x 160 steps plus the contraction), on the same store.
  - Read credit, KL, fp mass and norm.

**Kill bar (fixed now).**
- Pre-kill 1: rho~ < 0.25 (the cycles write mostly content-specific changes). STOP: "no cross-cycle common mode; XCR has nothing to
  act on".
- Pre-kill 2: phi < 0.30 (the day-40 adapter is not in the common subspace). STOP.
- Part (a) PASS, at matched norm, requires X-match retained credit >= U + 0.10, AND KL(X-match) <= KL(U), AND fp(X-match) <= fp(U).
- Part (a) KILL if either holds:
  - X-match retained < U + 0.05;
  - KL(X-match) > 1.1 x KL(U).
- Anything between is INCONCLUSIVE, then stop.
- Behaviour, if PASS:
  - X-match hippocampus-off R >= U hippocampus-off R;
  - first-person starts <= U - 3;
  - identity answered as Nova.
  - These are descriptive at n=1, but a failure of the identity check is a KILL (A12's self-name failure).
- Part (b) KILL, the operator rather than the partition, if either holds:
  - KL after the XCR night > 0.6 x KL after the default night;
  - credit retained < 0.8 of the default night's.

**Day-14 life prediction (only after both parts pass).**
- Setup: L-dev-04 s42, fixed file. Both arms capped at day 14 with `--night-log`, on the same host. The default arm must be RERUN with
  the flag, because d1b has no per-night read.
- Prediction:
  - at night 14, XCR adapter norm <= 0.6 x default and held-out KL <= 0.5 x default;
  - cp14 hippocampus-off R >= default - 1 (of 8);
  - first-person starts at cp14 <= default - 2 (of 14);
  - intact LL-R >= default - 1;
  - no identity swap.
- KILL at day 14 if either holds:
  - KL ratio > 0.8;
  - intact LL-R < default - 1.

## Order and resources

1. Let r2_retrieval run (line 2 of the queue now). It is independent and gives the class reading.
2. Build SRC with its off test and Step 0. Insert it under flock after the running job, without touching D1b or BH lines.
3. Build XCR with its off test and Step 0 (a), then (b).

Both Step 0s run on the local 3090, with no AWS. A day-14 life goes local, or to AWS only with both arms there, within the $15 cap.
Six seeds are owed before any claim. A PASS here licenses a capped life, not a default.
