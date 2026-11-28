# Capability: Sleep consolidation
# Record: brain/research/2026-11-28-local-rule-research-round.md

# Key-value write prereg (2026-11-28, DRAFT): closed-form Hebbian storage with a value chosen forward-only

STATUS: DRAFT. Not registered. No pool, AWS or GPU run has been made. Pre-data review is pending. Engine spec
`tools/engine/specs/kv_write_01b.yaml` is `status: DRAFT` (the engine refuses it without `--allow-draft`). Harness:
`brain/experiments/kv_write.py`. Tests: `brain/tests/test_kv_write.py` (77 pass on CPU with a stub cortex, plus one
opt-in check on the real 0.1B weights; see "Evidence status").
Milestone: ARCHITECTURE section 4, the 2026-12-12 decision gate (a forward-only rule reaches half of gradient recall
on six seeds at 0.1B and 0.4B). This is candidate 2 of `2026-11-28-local-rule-research-round.md` section 2. It is the
sixth method on this defect (v1, SHY, v2, v3, three-factor). It re-opens none of their verdicts.

Five short CPU plumbing probes were run on this workstation while drafting (0.1B, dev seed 7, each under 5 minutes,
under `tools/memcap.sh`). They changed the design. They are listed with their numbers in "Plumbing probes". They are
not dev results and they pick nothing. **Every probe number in this file is UNARCHIVED**: see "Evidence status".

## Evidence status (read this first)
- **No result exists.** No unit json for this harness is in the repo. `tools/where_ran.py` finds no host record.
  Every arm's engagement is UNDEFINED today, not PASS.
- **The probe numbers are unarchived.** They came from throw-away scripts in a session scratchpad. No json, host,
  commit or seed record was kept. Three search probes were cut by a timeout at load average 23-38. Treat every
  probe number below as a design note, not as evidence. None may be cited in a result.
- **What was checked on real weights.** One opt-in test (`KV_REAL_MODEL=<0.1B weights>`, local CPU, memcap 6 GB,
  3 s): the recording and injecting forward equals `PlasticCortex` on the 0.1B model, and the surprise targets come
  out. It proves the read path only. No night has run on real weights.
- **The code is uncommitted.** Harness, tests and specs sit in the `wt-mixday` worktree. A pool node pinned to a
  commit does not have them.

## Before any pool job (blocking list)
1. Commit the harness, tests and both spec files. Add the SCAFFOLDS.md and PREREQUISITES.md rows below in the same
   commit (not "at registration").
2. NEEDS a ruling (Claude, hard-judgment tier, then the owner if it is disputed): does a host-side closed-form solve
   count as the gate's "forward-only, biology-style rule"? See "Does this method fit the gate?". Without a yes, a
   GO-KV is reported as "GO-KV, non-local write" and does not close the gate.
3. Confirm the 0.1B weights are on the pool nodes. The spec's `requires:` path is unverified. Locally the file is in
   `~/models/rwkv7/`; `~/brain-lane/models` was seen to hold only the 1.5B file.
4. Run the real smoke through the engine (gradient and kv on the 0.1B weights). Keep its unit json. Read its
   engagement fields by eye. Set `memory_gb` and the seconds per forward from it. Quote the `where_ran` host line here.
5. Set `SHAM_KEY_DIST_MIN` from the smoke's `sham_key_dist` (see "Arms"). Then freeze this file in a review commit.
6. Queue T0 at 0.4B now, so the 0.4B layer sets exist if they are needed.

## Record brief
- **Knew.** T0 (11-28) confirmed the note's claim. The four local rules put their update nearly at right angles to
  the gradient-sleep update (cosine 0.036 for v1, 0.012 for v3, 0.58 for a reseeded gradient sleep). Recall lives in
  layers 0, 4 and 5 at 0.1B. v3 fitted copy-mode targets at every layer and position and recalled 0-2 of 12.
- **Old track.** Record check hits: the 09-23 D6 Hebbian fact write (NO-GO at seed 42: the write carried recall, but
  a host list leaked a second trace), its 09-29 flip prereg, and the 09-05 delta-rule write. All are on the old
  spiking substrate. None is a closed-form write into a pretrained cortex. Their lesson kept here: the store must be
  the synapses only, with no host list beside it.
- **Literature (the three-factor prereg's full read, 11-28).** MEMIT stores thousands of facts with
  `delta = R K^T (C + K K^T)^-1`. It finds the value by backprop. A forward-only value is new, not a replication.
  No RWKV result exists.
- **New.** The value is not searched in the residual space (768 numbers per fact: too many for a forward-only
  search at this budget). The cortex's own in-context activity proposes at most 12 candidate directions per layer.
  A forward-only search picks the mixture by its effect on the answer's probability. The storage is one closed-form
  outer-product write.

## Method (module `brain/experiments/kv_write.py`; imports `local_rule_v2`, `local_rule_v3`, `three_factor_sleep`; edits none)
Fixtures are the three-factor harness's: the 12 told facts, `sleep_probe.GENERIC` as the keep bank, the same
read-outs, the same gradient reference.

1. **Targets.** The pretrained cortex reads each telling once. Its 3 most surprising heard tokens are the targets.
   "Heard" means inside a "User:" turn, by the K-P-U turn rule already in SCAFFOLDS.md. The loss of a telling is the
   mean of -log p over its targets. No answer label is used. The label only measures agreement (below).
2. **Keys.** At carrier layer L, the hidden channel-mix activity h at the position that predicts each target, plus
   the `window - 1` positions before it. h is the input side of the value synapses. It is read in one free reading,
   with the writes made so far switched on.
3. **Candidate values.** The pretrained cortex also reads the telling twice. On the second reading the fact is in
   context. For each layer l >= L and each position, the residual difference "second reading minus free reading" is
   one candidate. It says how that position looks when the cortex knows the fact.
4. **Value.** The value at the eligible positions is `sum_l alpha_l x candidate_l`. It is added to the residual after
   block L. alpha has one number per candidate layer (12 at layer 0, 8 at layer 4, 7 at layer 5 for 0.1B).
   - Scan: each candidate alone (alpha = 1). The best one starts the search, unless "no value" is better.
   - Recorded per telling and layer: the loss with no value, the best scan loss, the search's start and final loss,
     the number of accepted steps and the final alpha. So a unit shows whether the search did more than the scan.
   - Search: antithetic noise on alpha, one scalar per pair (did the targets get more likely?), then a 3-point line
     search along the estimated direction. A step is kept only if the loss falls. 8 pairs per iteration, sigma 0.1,
     at most 12 iterations per telling and layer.
   - Each value row is capped at 1.0 x the norm of the free top-layer residual at that position.
   - The whole night runs with autograd off. Every forward asserts it. `night_grad_free` records that no key, value
     or write tensor carries a graph. The instrument's backprops are counted apart (`instrument_backwards`).
     No feedback path. No weight transport.
5. **Write (closed form).** K = keys, R = values, C = the mean second moment of the same layer's h on the keep bank.
   Here the keep bank is the three keep texts plus the tellings' own non-eligible positions (their output must stay).
   `Cb = C + eps x tr(C)/hid x I`, eps = 0.1.
   `delta = Cb^-1 K^T (K Cb^-1 K^T + shrink x mean(diag) x I)^-1 R`.
   Each memory is an outer product: decorrelated key times value. `shrink` decides how readily a request at an
   ordinary (non-novel) key is refused.
6. **Rank.** delta is cut to 48 rank units per layer by an SVD and put in the adapter's value path (A_v, B_v). The
   key path stays at zero.
7. **Order.** Layers are written in order. A later layer reads its keys and candidates with the earlier writes on
   (MEMIT's order), so it only asks for what is still missing.

### Value source: the decision and why
Three sources were on the table.
- **A full forward-only search in the residual space (the note's wording).** Rejected. 768 numbers per fact and
  layer. At the 64x budget each fact and layer gets about 420 antithetic pairs. That is 0.55 gradient-steps' worth
  of information (pairs / dimensions). MEMIT needs about 25 true gradient steps.
- **The in-context activity alone, no search (copy-mode).** Rejected as the method, kept as a report cell. The note
  warned it "collapses into v3 at one position". The probe agrees: the plain patch (candidate l = L) moves the target
  loss from 6.20 to 5.0-6.2 and gets at most 5 of 36 targets to top-1.
- **Chosen: in-context candidates, mixture chosen forward-only by output effect.** The probe shows the span holds a
  strong value. One later-layer candidate alone (layer 9's difference, injected at layer 5) moves the target loss
  from 6.20 to 2.01 and gets 23 of 36 targets to top-1. At layer 4: 2.30 and 21. At layer 0: 2.58 and 19. A search
  over 12 numbers is cheap: 12 iterations x 8 pairs is 8 pairs per dimension.

Why this should put credit where v1-v3 did not. v1, SHY and v2 sent the output error over feedback that never
matched the network. v3 copied each layer's own in-context activity at every position, unweighted. Here the target
is defined in the residual stream that the output reads, by the cortex's own computation, and the mixture is kept
only if the answer becomes more likely. Measured in the probe: the cosine between one candidate value and the true
descent direction of the target loss at that block's output is 0.11-0.15 at layers 4 and 5 (0.02 at layer 0). That
is an activity-space cosine. It is not the same measure as T0's adapter-space 0.036 and 0.012, so the two are not
compared as numbers. The weight-space cosine of the whole write is small (about 0.01), because the write leaves
ordinary directions alone and the gradient does not.

### Layers and rank budget
- **Layers.** Subsets of the T0 carriers. The dev grid has two: {0, 4, 5} and {4, 5}. Reason for the second: at
  layer 0 the keys are close to token identity (mean key novelty 2.1 against 4.2-5.5 at layers 4-5), and the first
  probe with layer 0 and shrink 0.1 drifted badly.
- **Rank.** 48 rank units per carrier layer, value path only. That is 3 x 48 = 144 units against the gradient arm's
  8 x 12 layers x 2 paths = 192. With window 1 a night has 36 memories (12 tellings x 3 targets), so nothing is cut.
  With window 4 the cut loses energy; `rank_energy` is recorded per layer.
- The gradient reference is unchanged: rank 8 on every layer, Adam 5e-4, 240 steps.

## Arms (per model, per seed; 42, 43, 44, 100, 101, 102)
| Arm | What | Role |
|---|---|---|
| no_sleep | adapters untouched | OFF, the floor |
| gradient | `brain.sleep.sleep`, Adam 5e-4, 240 steps | reference; sets the bar and the budget |
| kv | the method | tested |
| kv_shuf_value | SHAM: each telling's keys get another telling's values (a seeded derangement, no fixed point) | control |
| kv_rand_key | SHAM: the true values under keys read from random token sequences of the same lengths | control |
| kv_grad_value | the same keys and write, value found by backprop (ROME's original; 25 Adam steps) | report only; reads a NEGATIVE |

The four kv arms share one configuration. Score refuses mixed units. The backprop arm's unit says `value: grad`.

**The shams must show their effect, not just their label.** Each sham night records:
- `sham_value_dist` = 1 - cosine between the fact's own values and the values actually stored (per layer; the
  smallest is gated). kv_shuf_value needs >= 0.2. If all candidate values collapse onto one shared direction, the
  shuffle changes nothing, the number is near 0, and the verdict is UNDEFINED instead of a false contrast.
- `sham_key_dist` = 1 - cosine between the fact's own keys and the random-token keys. kv_rand_key needs >= 0.05.
  This threshold is a placeholder; it is set from the real smoke before the freeze (hidden activity is non-negative,
  so raw cosines run high).
- `value_pad_rows`: with window 4 a shuffled source can have fewer rows than the receiving fact. The source rows are
  then repeated, so no key is left with an empty request. The count of repeated rows is recorded.
- `key_novelty` and `request_fit` for every kv arm, beside kv's own.

Known limit of kv_rand_key: random-token keys are more novel than real keys, so `shrink` treats them differently.
The arm changes more than one thing. Its `key_novelty` is reported next to kv's so the reader can see by how much.

## Run order (cheapest informative step first)
1. **Real smoke** (blocking list, item 4).
2. **Form gate: `ref` + `gv_l045_w1` + `gv_l45_w1` only** (3 jobs). `kv_write formgate` reads them:
   - **PROCEED**: a backprop value at these keys reaches the recall bar on at least one layer set. Run the grid.
   - **FORM-LIMIT-DEV**: it does not, on either layer set. The 12 cells are not run. Reading: a write at the telling's
     own positions gives no recall at the question, whatever finds the value. The wall is the cue form. This is the
     outcome the odds below favour, and it costs 3 jobs, not 16.
   - **UNDEFINED-DEV**: non-finite ref, dev gradient recall < 2, or a backprop-value night that did not engage.
   The backprop value has no keep term, so its drift is not judged here. Only its recall is.
3. **The 12 cells and `ctx_l45_w1`**, then `pick`.
4. **Six seeds on held-out facts** ("Seeds").

The engine spec runs the whole dev grid as one stage. So it is run only after a PROCEED (step 2 is run by hand
through the same harness, or by a 3-job spec written at review).

## Dev (seed 7, per model, frozen before that model's six seeds)
- **Grid.** `ref` (no_sleep, gradient) plus 12 kv cells: layers {0,4,5 ; 4,5} x window {1, 4} x shrink {0.1, 1, 10}.
- **Report jobs (gate nothing).** `ctx_l45_w1`: the copy-mode value. `gv_l045_w1`, `gv_l45_w1`: the backprop value.
- **`dev_pick` order.**
  1. **UNDEFINED-DEV**: a non-finite ref, or dev gradient recall < 2.
  2. **KILL-DEV**: every cell is killed.
  3. **NEGATIVE-DEV**: no cell qualifies.
  4. **PICKED**: the qualifying cell with the most recall. Ties go to higher answer log-probability, then lower
     held-out KL, lower generic KL, fewer layers, smaller window, larger shrink.
- **Qualify.** All of: alive; finite; recall >= the bar; generic and held-out (dev half) KL each <= 1.25 x gradient's
  and <= 1; engaged (norm > 0, target loss falls, forwards within the budget, no backward pass, no graph in the
  night, the search beat its own start in at least one telling-layer, own keys, true pairing, target agreement
  >= 0.8).
- **Dev facts.** Dev runs on the fixed 12 facts. `pick` refuses a dev unit on drawn facts.
- **Weak spot, stated.** "Target loss falls" is easy: a teacher-forced fit on the told text meets it. The kill line
  (half of the targets top-1) is the strength check. Dev recall is an integer out of 12 picked as the best of 12
  cells, so a dev pick is optimistic (winner's curse). That is why the verdict runs on facts the grid never saw.
- **Kill rule.** A night is killed if, after the write, under half of its targets are the cortex's top prediction on
  their own telling. The write then does not store even the told text.
- **Ladder.** FORM-LIMIT-DEV, KILL-DEV and NEGATIVE-DEV: no six seeds, no 0.4B. UNDEFINED-DEV holds the chain. The
  spec chains nothing on GO-KV: `kv_write_04b.yaml` does not exist. 0.4B needs T0 at 0.4B and an amendment here that
  names its layer sets (`pick --dev-layers`).

## Budget
The cap is the three-factor one: 64 x the gradient arm's forwards = 30720 per night. Every forward is counted; a
double reading counts 2. The search stops at 12 iterations, so a night uses about 8800 forwards (19 x the gradient's
480). kv_grad_value also uses backward passes; it is report only and can never count as kv (`backwards == 0` and
`night_grad_free` are engagement gates). The six-seed job runs it too (one backprop-value night per seed), because
the registered reading of a NEGATIVE needs it on the same facts.

## Measures (hippocampus off, per seed, per arm; one atomic json unit each, resumed by skip)
- recall /12, paraphrase, false recall, generic KL (`sleep_probe.evaluate`).
- Held-out KL on the pinned prompts, split as in v2/v3: dev half on seed 7, verdict half never on seed 7.
- Graded read-out: answer log-probability and rank at the question (reported; dev tie-break only).
- Engagement, per night: targets and their tokens; target agreement with the labelled answer (any of the 3, and the
  first); target loss and top-1 count at the start and end; fixed-order replay CE at the start and end; forwards used;
  per layer: the loss under injection, the loss after the write, rank energy, key novelty, request fit, norms.
- Instrument (backprop as a measuring tool only): the gradient of the target loss and of the replay CE with respect to
  each carrier block's output and whole value matrix, at the pretrained point. Reported cosines: `cos_value` (value
  rows against the descent direction at the eligible positions), `cos_out_*` (the change the write makes to the block
  output at every telling position), `cos_grad_*` (weight space). None gates.
- Provenance: host, commit, device, precision. The guard requires POOL_NODE=1 or BRAIN_ALLOW_W3090=1.

## Registered rule (`verdict()` in the module; tested with each clause and each gate failing alone)
bar = max(0.5 x gradient mean recall, no_sleep mean + 2). Drift caps = 1.25 x gradient's generic and held-out KL.
These are the three-factor prereg's bar and caps.
1. **UNDEFINED** if a gated value is non-finite; or mean gradient recall < 2; or a core engagement gate fails
   (no_sleep norm 0; gradient norm > 0 and replay CE falls; kv norm > 0, target loss falls, forwards <= 64 x the
   gradient's, no backward pass, no graph in the night, the search beat its start in >= 1 telling-layer, own keys,
   true pairing, target agreement >= 0.8).
2. **KILL** if the mean kv top-1 fraction on the told text is under 0.5.
3. **NEGATIVE** if a core clause fails: (a) kv recall >= bar; (c) generic and held-out KL each <= cap, no night
   above KL 1; (e) false recall <= gradient + 1. The reading comes from kv_grad_value. If it passes (a) and (c):
   **search-limit** (the forward-only value is the limit). If it fails too: **form-limit** (these keys and this
   write do not give recall at the question even with a backprop value).
4. **UNDEFINED** if a control gate fails (each sham: norm > 0 and >= 0.5 x kv's, within the budget, no backward
   pass; kv_shuf_value deranged with no fixed point and `sham_value_dist` >= 0.2; kv_rand_key on random-token keys
   with `sham_key_dist` >= the frozen threshold).
5. **NEGATIVE** unless (b): kv beats kv_shuf_value and kv_rand_key, each on >= 5 of 6 seeds, and each sham's mean
   recall is <= no_sleep + 1.
6. **GO-KV** otherwise, if the six seeds ran on held-out drawn facts (`--facts bank`). If they ran on the fixed dev
   facts the word is **GO-KV-SAMEFACTS**. It does not count toward the gate and `combine` reads it as UNDEFINED.

Two scales (`combine`): GO-KV at both gives **GO-KV**. Exactly one gives **GO-KV-PARTIAL**. Any UNDEFINED, ERROR, HOLD
or STOP gives **UNDEFINED**. Anything else gives **NEGATIVE**.

## Does this method fit the gate? (open, needs a ruling)
The 12-12 gate asks for a forward-only, biology-style rule; a reward-gated global scalar is allowed.
- **Forward-only: yes.** Asserted in code and tested.
- **Biology-style: disputed.** The write is a host-side closed-form solve (a key Gram inverse, a keep-covariance
  solve, an SVD). The second reading and the targets are arranged by the host. It is not synapse-local.
- So a GO-KV could be challenged afterwards as a non-local rule. The ruling is asked for before any pool job
  (blocking list, item 2). If the ruling is no, this experiment still answers the form question, but it cannot
  close the gate, and it should then be cut to the form gate alone.

## Can this reach the gate by 12-12? (stated plainly)
Unlikely. The chain is: commit and smoke, form gate, dev grid, six seeds at 0.1B, T0 at 0.4B, a 0.4B spec and
amendment, then 0.4B form gate, dev and six seeds. All of it is CPU-bound and none of the timings is measured. The
0.4B six-seed gradient mean was 2.33, close to the UNDEFINED line of 2, and drawn facts may move it. With the
author's odds (about 5% for both scales) the realistic product by 12-12 is the form-gate answer at 0.1B, not a GO.

## Decision table
| 0.1B outcome | Next |
|---|---|
| GO-KV (held-out facts) | 0.4B, after T0 at 0.4B and an amendment naming its layer sets; it closes the gate only with the gate-fit ruling |
| FORM-LIMIT-DEV | as "NEGATIVE, form-limit" below, reached after 3 jobs |
| GO-KV-SAMEFACTS | not a pass. Re-run the six seeds with `--facts bank` |
| KILL / KILL-DEV | the mixture of in-context candidates does not store the told text through this write. Read `inj_nll` against `fit_nll`: a good injection with a bad fit is the write (rank, shrink); a bad injection is the value. One registered amendment may fix the side that failed |
| NEGATIVE, search-limit | the value is the limit. One amendment: add the heard word's own representation as candidates, or raise the iteration cap inside the 64x budget |
| NEGATIVE, form-limit | stored, but not recalled at the question. This is the missing replay-cue prerequisite. Not another storage rule: build brain-sourced cues first |
| NEGATIVE by (c) only | drift. One amendment: the covariance from the K-P keep bank (512 own-sampled texts) instead of three texts |
| UNDEFINED by target agreement | the surprise rule misses the answers. Amend the target rule here, re-run 0.1B |
| UNDEFINED / HOLD-DEV / ERROR | diagnose, amend here, re-run 0.1B. 0.4B does not run |

## Seeds: each verdict seed draws its own held-out facts (registered)
The problem. The write is closed-form. On the fixed 12 facts, six seeds would repeat one night; only the search
noise and the sham shuffles would differ. The dev pick is the best of 12 cells on those same facts, and the probe
constants (cap 1.0, own-position keep, 3 targets, layer sets) were tuned on them after recall was printed. A pass on
those facts would show the grid fits 12 facts. It would not be six-seed evidence.

The rule.
- Each verdict seed draws 12 facts from `brain/experiments/facts_bank.py` `FACTS48`, rows 13-48 only. Rows 1-12 are
  the dev facts and are never drawn. The draw is seeded by the seed (`draw_facts`), so every arm of a seed, the
  gradient reference included, gets the same 12 facts, tellings, questions and read-outs.
- Recall uses the row's same-words question, paraphrase its light rewording, false recall the bank's 12 never-told
  questions. Generic KL and held-out KL are unchanged.
- The switch is `--facts bank` (default `fixed`, so nothing changes unless it is set). The engine delegate sets it
  for the six-seed stage. Units record `facts` and `fact_keys`. Score refuses mixed units.
- A six-seed pass on the fixed facts is named GO-KV-SAMEFACTS and does not count.
- Dev stays on the fixed 12 facts. So the kv configuration is tuned on facts the verdict never uses.

What is still not independent. Six draws of 12 from 36 rows overlap (each fact appears in about two draws). Rows
13-24 are confusables of the dev facts (same sentence frame, another person or attribute). The gradient reference
has not been measured on drawn facts; if its mean recall falls under 2 the verdict is UNDEFINED.

## Plumbing probes already run (0.1B, seed 7 tellings, this workstation's CPU, memcap 6 GB, each under 5 minutes)
UNARCHIVED: no json, host record or script is in the repo ("Evidence status"). Design notes only. Their main numbers
are re-measured by the real smoke and the form gate, which are recorded.
They read mechanics on the told text. Recall was printed and is given here so nothing is hidden. No dev pick was made.
1. Copy-mode value, layers 0,4,5, window 4, single most surprising token anywhere: the target was " remember" (the
   acknowledgement) on 5 tellings; target agreement 5/12. **Change:** targets are heard tokens only, 3 per telling.
   Agreement became 11/12 (any of the 3) and 7/12 (the first). The miss is "March".
2. Copy-mode value after that change: target loss 6.20 -> 5.47, 4/36 top-1, recall 0/12. **Change:** copy-mode is a
   report cell, not the method.
3. One candidate at a time, no write (numbers in "Value source"). MEMIT's clamp of 0.75 x the layer's own norm cost
   most of the effect (best 3.41 instead of 2.01). **Change:** the cap is 1.0 x the top-layer residual norm.
4. Short search (4 iterations, 2 pairs), layers 0,4,5, window 1, shrink 0.1, keep bank = the three texts only:
   target loss 6.20 -> 1.37, 24/36 top-1, but replay CE 2.61 -> 7.04, generic KL 1.47, recall 0/12, false recall 1.
   **Change:** the tellings' other positions join the keep covariance; shrink and the layer set go on the dev grid.
5. Scan only (no search), after those changes, window 1:
   - layers 0,4,5, shrink 0.1: target loss -> 2.41, 14/36, replay CE 2.89, generic KL 2.31, recall 0/12.
   - layers 4,5, shrink 1: target loss -> 3.13, 11/36, replay CE 2.05, generic KL 0.016, recall 0/12.
   - layers 4,5, shrink 10: target loss -> 4.34, 6/36, replay CE 2.31, generic KL 0.0004, recall 1/12.
   Reading: storage and drift trade against each other through shrink and layer 0. No recall transfer has been seen.

## Expected outcome (written before any dev run)
Estimates, not measurements.
- A dev cell survives the kill at 0.1B: 55%. The short search reached 24/36 only where drift was large.
- A dev cell qualifies at 0.1B: 15%.
- GO-KV at 0.1B on six seeds: 10%. Both scales: about 5%.
- The most likely single outcome is NEGATIVE-DEV with a form-limit reading: the told text is stored, and the question
  does not retrieve it. The probes point that way (recall 0-1 of 12).
- Why it is still worth a run: kv_grad_value answers a question the next method needs: does ANY write at the
  telling's own positions give recall at the question? If not, the wall is the cue form, not the learning rule.
  That answer needs only the 3-job form gate, so the form gate runs first and the grid only after a PROCEED.

Risks.
1. **Transfer.** Only the telling is replayed. Recall needs the keys to recur at the question or in the reply.
2. **Junk targets.** " My" is among the 3 most surprising heard tokens on 7 tellings and the turn-end newline on 3.
   Their keys are ordinary; shrink should refuse them. If it does not, drift rises.
3. **Covariance from little text.** 93 keep tokens plus about 220 telling tokens against 3072 hidden dimensions.
4. **Capacity.** 48 rank units hold 36 memories per layer per night. More facts or a second night are not tested.
5. **One target token per name.** "Marguerite", "Biscuit", "Tomasz", "Crumb", "Volvo", "cello" start with a
   sub-word; only that first piece is a target.
6. **0.4B.** The six-seed gradient mean there was 2.33, so UNDEFINED by gradient < 2 is possible. Its carrier layers
   are not known.

## Missing prerequisites (PREREQUISITES.md style)
- **Replay cue form.** Have: the stored telling text. Missing: the question, or a brain-made cue. Host-templated cues
  are forbidden. A form-limit NEGATIVE is the expected failure of this missing piece. Readiness: NOT-READY.
- **Credit map at 0.4B.** Have: T0 at 0.1B (layers 0, 4, 5). Missing: T0 at 0.4B. `kv_write_04b.yaml` is not written
  until it exists. The harness has `--layers`. Readiness for 0.4B: NOT-READY (one pool-day with the existing harness).
- **Decorrelated keys.** Code-substitute: a matrix inverse of the keep covariance and of the key Gram matrix.
  Missing: an online anti-Hebbian lateral circuit. Same stand-in as v2's row.
- **Surprise signal and third factor.** `modulators.py` is not built. The host computes surprisal and the search's
  "did it get better" scalar.
- **Reinstated context.** The second reading is arranged by the host. Missing: hippocampal reinstatement of the
  episode during replay as the source of the in-context state.
- **Ordinary-activity statistics.** Have: three keep texts. Missing in this fixture: the K-P keep bank.
- **Independent samples.** See "Seeds". Have: a seeded held-out draw per verdict seed. Missing: a bank large enough
  for six disjoint draws (36 held-out rows give overlapping draws).
- **Many nights.** A second night's write on top of the first is not defined here (the write starts from zero).
- **1.5B reference.** As in the note: no six-seed gradient reference or forward cost at 1.5B.

## Scaffold rows to add to SCAFFOLDS.md before the pool run (blocking list, item 1; not yet added)
| Scaffold | Where | Replace with | Added |
|---|---|---|---|
| KV write targets = the 3 most surprising heard tokens of each replayed telling, picked by the host from the pretrained cortex's surprisal (heard = the K-P-U turn rule) | `experiments/kv_write.py` `surprise_targets`, `heard_tokens`, `N_TARGETS` | a surprise / novelty signal from `modulators.py` that opens plasticity (a plateau trigger) | with the harness commit |
| KV write eligibility window: keys are the positions up to `window` before each target (host constant from the dev grid) | `kv_write.py` `window_rows` | a synaptic eligibility trace with its own time constant | with the harness commit |
| KV write candidate values from a host-arranged second reading of the telling by the pretrained cortex | `kv_write.py` `kv_night` (res_c) | the episode reinstated by the hippocampus during replay | with the harness commit |
| KV write value search: a host loop (scan, antithetic noise on at most 24 gains, line search) with a host-computed scalar "did the targets get more likely"; the value is injected into the residual by the host while searching | `kv_write.py` `scan_start`, `zo_search`, `_inj` | gain units modulated by a neuromodulator from `modulators.py` | with the harness commit |
| KV write closed-form solve: inverses of the keep covariance and of the key Gram matrix; eps 0.1 and the cap 1.0 are host constants, shrink is from the dev grid; the rank cut is an SVD | `kv_write.py` `kv_solve` | an anti-Hebbian lateral circuit that decorrelates keys online; rank units allocated by competition | with the harness commit |
| KV write layers from the T0 credit map (a backprop diagnostic), 48 rank units per layer | `kv_write.py` `CARRIER_01B`, `DEV_LAYERS`, `RANK` | layers chosen forward-only by the scan's own loss drop | with the harness commit |
| Text replay and the keep bank as in `brain/sleep.py` | `sleep.py` | unchanged (already declared) | - |
| Verdict facts drawn by the host from the teacher-written bank (`facts_bank.py`, already declared) | `kv_write.py` `draw_facts` | facts from the brain's own lived days | with the harness commit |

Biology, stated plainly: this is one-shot Hebbian storage gated by surprise, with an instructive signal on the
post-synaptic side (BTSP-like), a global outcome scalar for the value search (three-factor), and a host-computed
decorrelation. It is forward-only. It is not synapse-local.

## Compute
- CPU fp32 on the pool, through the engine. No GPU, no AWS.
- **Every time below is an unmeasured estimate.** The 0.2 s per forward is a guess from a loaded workstation (load
  average 17-38). The real smoke measures seconds per forward on the target node; the estimates are redone then.
- 0.1B, at about 0.2 s per forward: a kv night is about 8800 forwards, about 30 minutes, plus the instrument. Dev is
  16 jobs, about 8 CPU-hours. A six-seed job (3 kv nights, the backprop-value night, one gradient night) is about
  2 hours per seed.
- 0.4B at about 4 x: dev about 32 CPU-hours, six seeds about 48. Total over both scales: about 100 CPU-hours.
- The real smoke sets the memcap (`memory_gb: 6` to start: the cap the local probes ran under; peak unmeasured). The solve builds one hid x hid matrix in
  float64 (72 MB at 0.1B, 128 MB at 0.4B).
- Freeze the repo and its COMMIT from a model's dev through its score.

## Review items: decided in this draft (frozen with the review commit)
1. **Kill line.** Stays at half of the targets top-1. It is the three-factor line; moving it after the probes would
   be tuning.
2. **Targets.** Stay at the 3 most surprising heard tokens. No word list and no novelty gate: " My" and the turn-end
   newline are left to `shrink`. A word list would be an English template; a novelty gate would be a new knob tuned
   on the dev facts. `target_tokens` and per-layer `key_novelty` are recorded so the cost is visible.
3. **Layer 0.** Stays on the grid as one of the two layer sets. It is a T0 carrier; the drift caps decide.
4. **eps.** Fixed at 0.1. The grid stays layers x window x shrink (12 cells). No cell is added.
5. **Facts.** Decided: the six seeds draw held-out facts now ("Seeds").
6. **kv_grad_value keep term.** None. It is a report arm and an upper reading of storage. Its drift is still judged
   by clause (c) when it reads a NEGATIVE.
7. **Probe constants.** Cap 1.0, own-position keep and 3 targets were set on the dev facts. They stay, and the
   verdict runs on facts they never saw.
8. **Tie-break order.** It was written after the probes. It can only choose among cells with equal recall.
9. **Ladder.** Removed from the spec until `kv_write_04b.yaml` exists.

## Still open
1. The gate-fit ruling (blocking list, item 2).
2. `SHAM_KEY_DIST_MIN` (placeholder 0.05), set from the real smoke.
3. kv_rand_key changes key novelty as well as key identity. A novelty-matched key sham is not built.
4. The harness reports recall, false recall and answer log-probability. It does not report the abstention rate.
   Nothing here flips a default. If a GO ever leads to a flip, `tools/answer_rate.py` in paired mode on the packet's
   own probes is required first; writes at "User:" positions could raise "I don't know" answers.
5. Seconds per forward, peak memory and the gradient reference's recall on drawn facts: all unmeasured.

## Decision (2026-11-28 14:00 UTC): CLOSED at 0.1B before the grid; not registered
- **Form gate (engine, pool41/42, commit 879e112dd, dev seed 7, fixed facts):** PROCEED at the bar exactly. no_sleep recall 0,
  gradient 3, bar max(1.5, 0 + 2) = 2; both backprop-value units recall 2 of 12 (the same two items, rows 10 and 11), false
  recall 0 and 1, generic KL about 0.01, answer NLL 6.20 -> 1.50, told-text top-1 23/36. Files:
  `_scratch/wt-eng-kv_formgate/brain/experiments/results/kv_write_formgate_01b/` (hosts node-dl4g243 and node-dl5d243 from
  each unit's `host` field; `tools/where_ran.py` reads none).
- **Registration review (fresh sonnet): REJECT as it stands.** The write form's own ceiling (a perfect, backprop-found value)
  sits at the bar, the forward-only arm must match it on 5 of 6 bank-fact seeds (reviewer: GO about 3%), the kv arm never
  ran on a pool node, and the gate-fit question was open.
- **Gate-fit ruling (Claude, delegated):** a closed-form ridge solve over the night's keys is not a synapse-local,
  biology-style rule, so a GO-KV would not meet the 12-12 decision gate (`brain/ARCHITECTURE.md` section 4) by itself; it
  would show only that the write form can store, and the solve would still need a local replacement.
- **So:** the 12-cell grid and six seeds are not run. Banked: at 0.1B a rank-limited residual write at the telling's own
  positions reaches recall 2 of 12 even with a perfect value; the told text is stored (NLL 6.20 -> 1.50) but the question
  barely retrieves it. That is the form limit the prereg predicted (replay cue form: questions are not stored;
  PREREQUISITES 'Sleep consolidation', NOT-READY). A verdict on this write form at this scale, not on key-value memory.
- **Next for the gate:** the method list goes to the Fable rescope of the 12-12 gate (after the three-factor T2 result).
