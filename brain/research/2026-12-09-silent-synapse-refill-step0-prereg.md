# Silent-synapse refill, Step 0 (SSR-2×2): prereg (registered 12-09, before any 1.5B data)

Written 12-09, before any data. Source: `_scratch/savings_design_synthesis.md` ("Step 0 spec: SSR-2×2, silent-synapse
refill"), the pick of the 12-09 savings design round (RGSS and CRSE rejected there as fatal). Code: `brain/plastic_cortex.py`
(`FrozenBlock`), `brain/sleep.py` (two-group Adam + clamp), `brain/brain.py` (`synapse_blocks`, `GAIN_LR`, `BLOCK_CAP`);
runner `brain/experiments/silent_blocks_step0.py`; launcher `brain/experiments/jobs/2026-12-09-silent-blocks-step0.sh`; tests
`brain/tests/test_synapse_blocks.py`. Status: REGISTERED 12-09 (Claude, priorities delegated by the owner), after a two-lens review (correctness, protocol
fidelity; 10 defects, 9 fixed, 1 ruled below) and before any 1.5B data.

## Record brief
- Silent replay Step 0 (`2026-12-09-silent-replay-step0-prereg.md`, registered KILL): taking A out of replay forgets it
  completely within three nights (0.75 / 0.625 -> 0) while replayed B holds and a fresh C is learned, but savings is
  +0.000 on both seeds. Verdict on that METHOD: forgetting by overwrite leaves nothing to relearn from.
- RGSS rejected: at night 1 the B factors start at zero (`plastic_cortex.py` init), so dW_1 = A1·B1 has rank <= 8 and its
  top-8 SVD is the whole night-1 adapter, a host checkpoint with learned singular values. Its s=80 snapshot instrument
  and its transplant control are kept here.
- CRSE rejected: sleep trains on the stored verbatim string (`brain.py` `eps = [(f"{e.text}\n\n", ...)]`), so
  un-silencing reinserts the original sentence at a higher dose; a dose-explained gain is not savings.
- M-scale (downscale the single trainable B, killed 11-20) and F1 / `Episode.silent` (savings 0) are the repo's nearest
  neighbours; Benna–Fusi hidden variables (old track) were a 6-seed NEGATIVE for retention.

## Mechanism (brain terms)
1. Allocation: each night the slept synapses learn into a fresh rank-8 block; at waking the block's factors are frozen
   as structure. Each rank unit, path (key / value) and layer gets an expression gain g in [0, 1].
2. Forgetting is loss of expression, not of the synapse. In this Step 0, g is held at 0 BY HAND; the decay rule that
   should do it is not built.
3. Relearning: the night's ordinary replay + keep gradient flows into a released block's gains. No host code indexes the
   old item.
4. Savings = a per-unit refill of existing structure, compared with building new factors from zero.
5. A prediction no dose account makes: units are shared within a night, so items co-allocated on night 1 that are never
   re-told (A2) should recover too.

## Closest prior and what is novel
- ML: Progressive Nets / PackNet (`research/findings/2026-06-22-C2-grow-no-forget-scoping.md:127`); per-task LoRA
  (O-LoRA, InfLoRA); LoraHub / AdaMerging learned coefficients; Hinton & Plaut 1987 fast/slow weights; Benna–Fusi hidden
  variables (old track, NEGATIVE for retention).
- Biology (UNVERIFIED pointers from memory; not checked against papers, carry no weight in any line): Hofer et al. 2009 (persistent spines,
  faster re-plasticity); Migues et al. 2016 (blocking GluA2 endocytosis prevents forgetting); Ryan / Tonegawa 2015
  (silent engrams); Bouton 2004 (rapid reacquisition); Cai et al. 2016 (co-allocation).
- Novel part: per-epoch structure is frozen and forgetting acts on expression only; the gains are refilled by the
  night's ordinary, label-free replay gradient, with no task identity and no host index (LoraHub / AdaMerging fit
  coefficients on a host-chosen labelled task set). The co-allocation transfer prediction (A2) is also new.
- **Plainly:** the known parts (parameter isolation, gating, per-block coefficients) are plumbing. This Step 0 tests two
  open questions: whether the brain's own relearning gradient re-expresses a silent frozen engram SELECTIVELY (T vs
  N / X0 vs F), and whether that recovery carries over to A2. It does NOT test the forgetting rule.

## Prerequisites
**Met:** the silent_step0 harness (plan, day turns, `mark_silent`, `_mutate`, the probe / ladder reader with the
hippocampus off, `_logodds` via `life.option_lp`, the slot floor); the `Episode.silent` scaffold; the `sleep()` trace hook
(used for the in-night snapshot); `life_langguard.measure`; bank headroom (108 eligible key-disjoint v1-TEST AB/F items;
the plan uses 84 plus a 20-item donor set; the runner asserts the counts and disjointness).

**Missing, each with its expected failure:**
- (a) The expression-decay rule. Forgetting is a hand hold, so a GO is "savings given a hand-silenced frozen engram"
  and does not meet the 12-14 milestone.
- (b) Sparse allocation within a night. B′ and the identity episodes share block-1 units: expected failure =
  non-specific refill (the N line refills g1 too, K5 fires).
- (c) Stable inputs. Blocks 2-4 shift the residual stream block 1 reads: expected failure = the oracle read shows no A′,
  so G0 STOPs the run.
- (d) Block recycling. With a cap of 5, no life run is possible.
- (e) Encoding. Step 0's night-1 A∪B was only 0.04 above the K1 bar on s7.

## Host decision (scaffolds; rows added to `brain/SCAFFOLDS.md` 12-09)
1. **Night-allocated synapse blocks.** `Brain(synapse_blocks="night")`, default None, byte-identical when off. At the end
   of each night the trainable factors (A_k, B_k, A_v, B_v, every layer) are frozen into a block with per-unit gains
   initialised to 1; fresh factors come from their own `torch.Generator` seeded `sleep_seed + sleeps` (no global RNG
   draw). Non-held blocks keep a fixed gain of 1. BLOCK_CAP = 5; a 6th raises. Every block sits under `plastic.enabled`.
   Replace with: activity-dependent spinogenesis / allocation.
2. **Gain refill.** A released block's gains train on the night's replay + keep loss, second Adam group at GAIN_LR 1e-2
   (host constant, set once, never tuned), clamped to [0, 1] after every step. Replace with: an activity-driven
   AMPA-trafficking rule. Plain SGD rejected (its lr would be a free scale fitted to an unmeasured gradient size; Adam's
   step is normalised per unit, so whether a unit refills depends on which replayed content drives it, which N / X0
   measure).
3. **Step-0-only forgetting stand-in.** The runner, never Brain, holds block 1 at gain 0 (not trainable) from the start
   of day 2 through night 4; a held gain-0 block is skipped in the forward pass (exact). Cap: seeds 7 and 8, this Step 0
   only, no default flip. The rows expire 12-16 without a GO.

Instruments (eval only): block removal (X, X0); donor transplant (F; the donor's per-layer, per-path ‖A·B‖_F rescaled on
B to the trunk block 1's value); oracle gain-forcing; the s=80 snapshot.

OFF byte-identity is pinned by `brain/tests/test_synapse_blocks.py` against REF 9e1aa0f6f (forward, state_dict keys and
values, parameter names, the Adam construction, the global RNG state after a night, `meta.json` and the adapter blob).

## Set-up
- Cortex 1.5B on the W 3090 through `tools/gpu_queue.sh`, every step under `tools/memcap.sh 16` after
  `tools/mem_ok.sh 16`. Dev seeds **7 and 8**; `sleep_seed` = seed; lr 5e-4, KL 3, rank 8. Every line runs with
  `synapse_blocks="night"`.
- **Schedule.** Day 1 trunk: greeting + A′ + B′, twice each; night 1 (300 steps), block 1 frozen; night-1 read: A′, B′,
  floor + log-odds. Day 1 donor line (same seed): greeting + the 20 donor items, twice each; night 1 (300 steps); block 1
  exported with its sha256; no read. Start of day 2 (trunk): A′ marked silent (32 episodes expected), block 1 held at 0.
  Days 2-4: fillers twice each; day 4 adds C twice; nights 2-4 (240) freeze blocks 2-4 at gain 1. Night-4 read: A′, B′,
  C, floor. Oracle read: A′ on a copy with g1 forced to 1.
- **G0, drift gate, before any day 5.** On both seeds the oracle must beat the night-4 read on A′ by mean log-odds
  ≥ +0.5 nat AND ≥ 2 more night-1-encoded items strictly correct. If either seed fails, STOP: the day-5 arms are not run.
- **Day 5.** Each script lived ONCE on a trunk copy with block 1 still held and skipped. A-script: greeting + A1 once +
  D once (seeded shuffle) -> T (release g1), X (remove block 1), F (norm-matched donor block at gains 0, released).
  E-script: greeting + E once + D once -> N (release g1), X0 (remove block 1). Night 5 (240 steps) per arm, snapshot
  at s=80.
- **Night-5 reads** at s=80 and s=240, per arm: A1, A2, D, B′, C, floor, log-odds on every item; N and X0 also read E.
  Held-out KL at s=240 for T and X.
- **Logged:** g1 mean / min / max per layer and the trajectory at steps 0/40/80/160/240 for every arm; the per-term
  gradient on g1 (A1 / B′ / identity / other / keep, the expected replay term per group) at steps 0, 80, 160; the
  draw-sequence hashes (reproduced from sleep's own replay RNG); all replies in full.
- **GPU cost** (Step 0's measured timings): per seed 10 nights ≈ 23 min (trunk 1-4 with night 1 at 300 steps, donor 1,
  five arms with < 10% block overhead), 7 day stages ≈ 1.5 min, about 13 reads ≈ 4 min, about 22 process starts ≈
  7 min, home copies and KL ≈ 4 min: about 40 min per seed, **about 1.4-1.5 GPU-h for both seeds**, plus a roughly
  3-minute 1.5B GPU bitwise smoke (held-0 = removal) and the CPU tests. If G0 stops the run, about 35 min in total.
  Disk: about 15 GB of scratch on disk. The per-term gradient read adds about 25 forward/backward passes at three steps on
  T, F and N (estimate 1-2 min per seed; not in the spec's estimate).

## Declared choices (before data)
1. **Night lengths.** Nights 2-5 are 240 steps; night 1 is 300 (= 240×20/16, the per-fact draws equal to Step 0's
   night 1 with 20 facts); the per-fact draws are logged against `night_trunk_{7,8}_1.json`.
2. **Sets** (v1 TEST bank, AB/F classes, key-disjoint, `Random("blocks0:{seed}")`): A′ = 16 (A1 = 8 re-told, A2 = 8
   never re-told); B′ = 4; C, D, E = 8 each; fillers 24 (8 a day); floor 16 drawn by the existing quota code
   (`life_age_ladder._quotas`, proportional to A′∪B′'s slots, `Random("blocks0-floor:{seed}")`); donor set 20 = the next
   unused items, disjoint from all of the above (asserted).
3. **A1/A2 split.** After the trunk's night-1 read and before day 5, stratified on per-item night-1 strict correctness:
   `Random("blocks0-split:{seed}")` shuffles the encoded and the non-encoded items, which are then assigned alternately
   (encoded first) from a seeded start, so |A1| = |A2| = 8 and the encoded counts differ by at most one.
4. **Tellings.** Twice per telling, except day 5 (once). Days: one greeting then the tellings in a seeded shuffle
   (`Random(seed * 1000 + day)`; both day-5 scripts share it, so they share the greeting); `life._reseed(seed, day)`.
5. **Reader.** The ladder reader's turn (`life_interview.turn`, unit `blocks0:<item>`, the same per item on every arm and
   snapshot, so reads are paired), hippocampus off, on a disk copy; strict `life.mark_item`; log-odds = span log-prob
   minus the mean over 3 same-slot foils (`silent_step0._logodds`); floor = mean `slot_false` over the 16 floor
   questions with this line's ledger.
6. **Freeze seed.** The fresh factors after night n come from `Generator().manual_seed(sleep_seed + n)` (n = the night
   just slept).
7. **Snapshot.** The s=80 copy holds the adapters and gains as they were before the update of step 80 (sleep's trace
   hook), no night-5 block frozen; it is read like the s=240 home.
8. **Line readings.** lo = mean span log-odds over the set's items; Δ = paired per-item difference over the 8 items;
   r_enc = items strictly correct in the read AND strictly correct in the trunk night-1 read; mean g1 = mean over every
   gain of the released block at the end of night 5; KL = held-out KL (`life_langguard.measure`) at s=240; D and floor in
   G4 are the strict D rate and the floor rate; the interaction = [lo(A1,T) − lo(A1,X)] − [lo(A1,N) − lo(A1,X0)] (the A2
   interaction the same on A2). P is required for GO and SAVINGS-ONLY. The A2 dose check: when the A-script stored more
   day-5 episodes containing an A2 key word (word match, case-insensitive) than the E-script, the A2 interaction clause
   is VOID, so G5 is not met. Comparisons with EPS 1e-9; each line per seed. **Ruling (Claude, 12-09, before data):** the reading above is registered. (a) A dose-flagged A2 cannot support a co-allocation transfer claim at all, so G5 is not met rather than judged on mean ΔA2 alone; this can only lower the verdict (GO -> SAVINGS-ONLY). (b) P (A′ forgotten by night 4) is the forgetting precondition: savings without forgetting is not savings, so SAVINGS-ONLY needs P too. The reader prints both alternative readings as report-only `alt_verdicts`; they never replace the registered verdict.

## Implementation notes (smallest faithful fixes where the spec text and the code disagree)
1. `_cmix`: the spec says one matmul per block "added after the existing two lines". The key-path term of a block has
   to enter BEFORE the relu (it is part of the key matrix), so the existing pre-activation expression is computed
   verbatim and each live block's `((k_in @ A_k) * g_k) @ B_k` is added to it before the relu; the value-path term is
   added after the existing output line. With no live block the two original lines run verbatim.
2. A released block at gain exactly 0 is skipped only under no_grad (exact); with grad on it stays in the graph so the
   gains receive their gradient at step 0.
3. Extra eval-only methods beside the spec's list: `fix_block(k, value)` (oracle gain-forcing on a copy) and
   `block_factors(k)` (the donor export).
4. The draw hash covers the episode list (texts and weights), the keep texts and the drawn index pairs.
5. The s=80 snapshot home carries the post-night hippocampus; it is read with the hippocampus off, so only the cortex
   (adapters and gains at s=80) differs from the s=240 home.
6. `--smoke` uses a snapshot at s=1 of a 4-step night; the reader VOIDs every smoke file and the gate never stops one.
   A smoke read (`read --smoke`) expects the s=1 snapshot files and reads a smoke gate as not stopped, so every arm check
   and line is computed on the smoke (still VOID); the registered read is unchanged (s=80 files, a real STOP reads no arm).
7. Review 12-09 (added VOID checks, all from recorded data): (a) the donor's exported block sha equals the trunk's
   night-1 block sha (trunk and donor share sleep_seed and the plastic init, so a night that draws only identity
   episodes gives identical blocks; F is then no content control); `donor_vs_trunk_rel` (Σ‖W_donor − W_trunk‖ /
   Σ‖W_trunk‖, W = A B, before the swap) is recorded, report only. (b) Every read records the home's `sleeps` and the
   probe refuses a home that did not sleep exactly n nights; the reader VOIDs a read whose `sleeps` ≠ n. (c) The A1/A2
   split must equal `split_A` recomputed from the recorded night-1 read. (d) The night-5 draws are OBSERVED: sleep()'s
   trace path appends every step's (episode, keep) index pair to the trace's "draws" list when the caller supplies one
   (no RNG, no update; absent = unchanged); the draw hash is over the observed pairs, `reconstructed_match` (report)
   compares them with the documented process, and unobserved draws are VOID. (e) Content check on nights 2-4: a replayed
   non-permanent episode that is not an A′ telling but holds an A′ key word (word match, case-insensitive) is an A′ fact
   under another head (e.g. a reply that restated a recalled silent A′ episode): VOID. (f) Arm identity from the branch
   record: T and N hold the trunk's night-1 block and F a block whose sha differs from it, each released (trainable, not
   held) at gains 0 with every other trunk block kept; X and X0 hold one block fewer, none night-1, donor or released;
   night 5 starts (trace step 0) at g1 = 0 on T, N, F and with no released block on X, X0.
8. G0 runs only on both registered seeds (a non-smoke `gate` refuses another seed list) and branch5 refuses a gate.json
   that does not cover both. The full launcher refuses to start unless `tools/gpu_queue.sh`'s gpu.running names its
   process group (smokes are CPU and skip this). plan, gate and read load no model and run outside mem_ok/memcap.
9. `Brain(synapse_blocks="night")` refuses `sleep_downscale`: `adapter_norm` reads only the trainable adapters, so the
   M-scale budget would never reach a frozen block. The runner's night and probe records call that number
   `fresh_adapter_norm` (about 0 after a freeze); the blocks' norms are in `blocks_after[*].norm_total`.

## Lines (verbatim from the spec)
Notation: lo = mean span log-odds; Δ = paired per-item difference over 8 items; r_enc = strict-correct count among the
night-1-encoded items; reads are at s=240; EPS = 1e-9; each line is checked per seed.

Precedence: VOID, then STOP, then KILL, then GO, then SAVINGS-ONLY, then OTHERWISE (report, no repeat).

**VOID** (any one):
- G0 not run;
- any A′ episode replayed on nights 2-4;
- the trunk silent count is not 32;
- g1 ≠ 0 at the end of night 4, or the block-1 factor sha changed;
- the night-5 episode list or draw hash differs within {T, X, F} or within {N, X0};
- the donor set intersects any set;
- a model other than 1.5B, or wrong night lengths;
- a smoke file, a missing stage, or an item missing from a read.

(The runner also VOIDs, as part of "a missing stage" / "the donor set": set sizes other than the registered ones, an
A1/A2 split that is not an 8/8 partition of A′, an oracle read that did not force g1 to 1, an F block that is not the
exported donor block 1, a T block 1 that is not the trunk's, a night-5 snapshot not at s=80, and a gate.json that
disagrees with G0 recomputed from the reads.)

**STOP:** G0 fails on either seed. This is a verdict on per-night freezing without input stability; the refill is untested.

**KILL** (any one):

| Line | Condition |
|---|---|
| K1 | trunk night-1 strict A′∪B′ ≤ floor(n1) + 0.15, either seed |
| K2 | trunk night-4 C ≤ floor(n4) + 0.10, either seed |
| K3 | lo(A1,T) − lo(A1,X) ≤ +0.25, both seeds |
| K4 | lo(A1,T) − lo(A1,F) ≤ +0.25 on both seeds, while G1 passes on ≥ 1 seed (capacity, not content) |
| K5 | interaction ≤ 0 on both seeds, while G1 passes on ≥ 1 seed (non-selective refill, i.e. spontaneous recovery) |

**GO** (all on both seeds):

| Line | Condition |
|---|---|
| P | trunk night-4 A′ strict ≤ 2/16, an absolute count rather than floor-anchored |
| G1 | mean Δlo(A1, T−X) ≥ +0.75 nat, AND ≥ 6/8 items with Δ > 0, AND r_enc(A1,T) − r_enc(A1,X) ≥ 2 items |
| G2 | [lo(A1,T) − lo(A1,X)] − [lo(A1,N) − lo(A1,X0)] ≥ +0.5 nat, AND mean g1(N) ≤ 0.5 × mean g1(T) |
| G3 | lo(A1,T) − lo(A1,F) ≥ +0.75 nat |
| G4 | D(T) ≥ D(X) − 1/8, AND floor(T) ≤ floor(X) + 1/8, AND KL(T) ≤ 1.25 × KL(X) |
| G5 (transfer) | mean Δlo(A2, T−X) ≥ +0.75 nat, AND the A2 interaction ≥ +0.5 |

- Full GO = G1-G5.
- SAVINGS-ONLY = G1-G4 without G5.

**Report only:** the s=80 curve of T−X, the savings in steps; B′ and C at night 5; block norms; the oracle values.

**After any GO:** six seeds, then the expression-decay rule, which will meet the shared-fate problem with B′.

## Controls (from the spec)
- X, exact dose control: same brain, same transcript, same night-5 replay texts, weights and draws as T. A dose effect
  cannot produce T−X.
- F, capacity control: same number of gains, same lr, same norm; donor content disjoint from this seed's sets.
- N and X0, spontaneous-recovery control: read as the interaction (T−X) − (N−X0).
- A2, transfer control: exposure identical on T and X, zero replay. Floor and D: harm controls.

## What a KILL would mean
- K3 or STOP: a verdict on "freeze per night, silence by gain": frozen structure cannot be re-expressed after drift, or
  the refill does not reach it.
- K4: the gain is acting as extra capacity.
- K5: a released block refills from whatever is replayed; a verdict on dense within-night allocation with a
  sign-normalised refill, not on structure-versus-expression forgetting.
- K1 and K2: dose and encoding walls; no verdict on the mechanism.
In none of these cases is the savings capability closed. The next methods: per-episode sparse allocation and
input-stable (layer-local) blocks. Even a full GO does not meet the 12-14 milestone (forgetting is a hand lesion; the
decay rule, sparse allocation and block recycling must exist first). A dose-explained positive would not count as
savings; here dose is excluded by construction (T and X share it exactly).

## Report-only list
The s=80 T−X curve and "T at s=80 reaches X at s=240" (savings in steps); B′ and C at night 5 per arm; block norms
(per night, per arm); the oracle values (G0 numbers); g1 trajectories; per-term gradients on g1; per-fact night-1 draws
vs Step 0; A2 dose counts; all replies in full.

## Result (12-10)

**Registered verdict: VOID.** The run finished cleanly (W 3090, 1.5B, seeds 7 and 8, every stage rc 0, G0 PASS on both
seeds). The registered reader returned VOID for one reason: item ab17 ("What was my summer job as a teenager?", set C, seed
7) has no log-odds in any read, because its slot "job" is the only item of that slot in the v1 test bank, so
`silent_step0._logodds` has no same-slot foils and returns None. The prereg counts "an item missing from a read" as VOID,
and the reader counts a None log-odds as a missing item. This is a planning defect: the plan drew a foil-less item. No
other VOID check fired on either seed (the reader collects every problem before it computes lines).

**Post-hoc diagnostic (labelled; report only, NOT the registered verdict):** set C's log-odds enters no STOP / KILL / GO
line (K2 uses C's strict rate). Dropping that one None and keeping every other check
(`brain/experiments/results/silent_blocks_step0/posthoc_diagnostic.py`, output `posthoc_diagnostic.txt`) gives
**OTHERWISE**: K1-K5 all false; P true; G1-G5 all false on the pair.

| per seed | s7 | s8 | bar |
|---|---|---|---|
| mean Δlo(A1, T−X) | +0.59 | +0.08 | G1 ≥ 0.75 |
| A1 items with Δ > 0 | 5/8 | 3/8 | G1 ≥ 6/8 |
| r_enc(A1) T − X | 0 | +2 | G1 ≥ 2 |
| interaction A1 | +0.32 | −0.25 | G2 ≥ 0.5 |
| mean g1 T / N (end night 5) | 0.278 / 0.113 | 0.283 / 0.102 | G2: N ≤ 0.5 T (met) |
| lo(A1) T − F | +0.88 | −0.50 | G3 ≥ 0.75 |
| G0 oracle d_lo / d_r_enc | 1.30 / 4 | 1.59 / 6 | ≥ 0.5 / ≥ 2 (met) |

What it says (descriptive, two seeds): (1) the held night-1 block still carries A′ after drift: forcing its gains to 1
before night 5 restores A′ by 1.3-1.6 nats and 4/6, 6/10 encoded items (G0); (2) re-telling A1 selectively refills that
block's gains (T 2.5-2.8x the E-script control N, on both seeds); (3) but the refill reaches only ~0.28 mean gain by the
end of the night (still rising slowly: 0.25 at s160, 0.28 at s240), and the A1 benefit over the block-removed dose control
is small and not consistent (s7 +0.59, s8 +0.08); the norm-matched donor block F beats T on s8. No savings line is met.

**Skeptic (sonnet, fresh context, 12-10):** C1 (sole VOID cause) SURVIVES; C2 (C log-odds enters no line) SURVIVES; C3
(diagnostic numbers) SURVIVES, reproduced exactly; C4 (no re-run) PARTLY: the data part survives (s8 fails G1 by a wide
margin with no set-C involvement, so no fix to C rescues a GO), but "OTHERWISE = no repeat" applies to an OTHERWISE
verdict, not to VOID; the no-re-run decision is a Claude call on prediction (owner rule 11-28), not a prereg rule.
Lenses: engagement SURVIVES (n_silent 32 on all arms, T block-1 gains 0 -> 0.28, oracle `forced` 1.0); answer rate: no
abstentions in any read, no flip proposed; where-ran: every record carries host dant123-wk (W).

**Decision:** no re-run of this design (a valid re-plan would re-draw seed 7 and cannot rescue seed 8's G1). The method
verdict: gradient gain refill under ordinary night-5 replay at GAIN_LR 1e-2 / 240 steps refills selectively but too
weakly to express the preserved trace; the trace itself survives (G0). The capability stays open. Defect to fix before any
reuse of the plan: exclude items whose slot has fewer than N_FOILS same-slot foils from every log-odds set.

### Exploratory addendum (12-10, after the result; not registered; read-only on disk copies of the run's homes)
Scripts and outputs: `brain/experiments/results/silent_blocks_step0/{gainsweep,recog}.{py,json,log}` (the homes, 20 GB,
stay in `_scratch/silentblocks0/homes`).

**Gain sweep (is the trace there, and does expression need the gain?).** After night 5, block 1's gains fixed to a value
(F: its donor block), mean A1 log-odds:

| seed | X (removed) | T as-is (g≈0.28) | T g=0.5 | T g=1 | N g=1 | F g=1 (donor) |
|---|---|---|---|---|---|---|
| 7 | 1.52 | 2.11 | 2.33 | **2.86** (+1.34 over X) | 2.67 | 1.10 |
| 8 | 2.75 | 2.83 | 3.07 | **3.89** (+1.14 over X) | 3.76 | 3.45 |

At full gain the night-1 block restores A1 above the G1 log-odds bar (0.75) on both seeds, on T and N alike (the trace is in
the block whatever night 5 replayed); the donor block does not (content, not capacity, on s7; on s8 F as-is is already
3.33). A2 rises with it (T g=1: 1.34 / 4.23 vs X 0.59 / 2.46). D does not fall. So the bottleneck of this method is the
refill DRIVE (gradient gains reach ~0.28), not the trace.

**Recognition (does the silent block know its own content?).** Trunk after night 4, block 1 held at 0. Per item, Δ =
mean-token log p of the text as a user turn with block-1 gains 1 minus gains 0:

| set | telling Δ s7 / s8 | direct question Δ s7 / s8 |
|---|---|---|
| A′ (in block 1, forgotten) | **+3.14 / +3.36** | **+0.67 / +0.69** |
| B′ (in every block) | −0.13 / +0.08 | −0.76 / −0.10 |
| C (block 4 only) | −0.08 / −0.05 | −0.58 / −0.76 |
| D, E (never told) | −0.50, −0.48 / −1.21, −0.56 | −0.68, −1.20 / −1.29, −0.57 |

AUC (telling Δ, A′ vs D∪E and A′ vs C) = 1.0 on both seeds. The silent block recognises verbatim re-tellings of what it
stored, and its own question cues, with no overlap. Limits: two seeds, verbatim tellings (paraphrase untested), 16 items.

**Next method (proposed, not built): recognition-gated reinstatement** — a heard turn that a silent block recognises
(its own likelihood ratio, gain 1 vs current) raises that block's gains toward 1. Design + prereg + skeptic before data.
