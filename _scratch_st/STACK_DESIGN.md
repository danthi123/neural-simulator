# ST design: offline stack screen (rebuilt dream adapter + accumulated replay adapter, both on, at cp14)

Written 2026-12-31, BEFORE any data of this screen. Design only: nothing built, run or probed. Bars: `STACK_BARS.md` (same commit).
Inputs: `_scratch_dn/DR_DESIGN.md` (s3, s5 F1), `DR_BARS.md`, `DR_RECORD.md`, `DR_DIAG.md`, `RESULTS.md`, `mx_table.out`, `AMENDMENTS.md`,
the stored cp14 result JSONs (MX `_scratch_dn/res_dr/`, DD `_scratch_dn/res_dd/`, R and D `_scratch_tu/res_d3b/`), `_scratch_dn/six/an/proxy.py`,
`brain/brain.py` save/load of `cortex_adapters.pt`, `brain/plastic_cortex.py` forward, `brain/eval/life_long.py`, `brain/eval/life_weekly.py` `probe_arm`.
EXPLORE, seed 42, 3 dev lives (L-dev-03/04/05), checkpoint cp14. Not a generalization claim.

## 0. Record check (done before writing)
- `tools/before_you_build.sh "stack dream adapter with accumulated replay adapter"`: no prior adapter-stack result. The hits are old-track
  replay findings and the dream-night design docs this round already builds on.
- `git log --all --grep=adapter --grep=stack` and `--grep="merge adapter|rank 16|concat|superpos"`: no adapter merge or concat was ever run.
  The nearest is eded85f53 (standing-state, 2026-11-29): a SUPERPOSED REINSTATEMENT of two state deltas recalled 0/12. Those deltas were 88% shared,
  so a linear sum kept only the shared part. This is a different object: a state, not weights, with nearly parallel deltas. Here the two weight
  deltas are nearly orthogonal (cosine MX-R .005 on L-dev-03).
- `DR_RECORD.md` s4 #4 ("weight merge / small dose ... merge never tried") is this screen's shape. It was ranked "novelty: none", and that
  ranking stands. The screen is **plumbing**: a minutes-long offline predictor of what the F1 night (DR_DESIGN s5) would give. It is not a
  finding about adapter merging. Merge-method comparisons (TIES/DARE/EMA/orthogonality) are industry-exhausted (`DR_RECORD.md` s3) and are
  NOT run. The three replay scales below bracket the build's declared dose. They are not a replay/distill ratio sweep reported as a finding.
- Killed levers (`DR_RECORD.md` s2), checked one by one: none reused.
  - No gain is chosen per turn or by cue: erm_r and HIL are KILLED, and the stack is always on.
  - No routing by fetch: DR_DESIGN s3 rejected it.
  - No renorm of a write (A9/A10, DCR): the replay scale is fixed per arm before data and applied to a frozen, already-trained adapter.
  - No keep bank, lr or rank change, heard-only write, rehearsal or priority reweighting.
- Biology: complementary learning systems. A slowly accumulated replay trace and a recombined dream trace coexist in one cortex. In biology
  both land in the same synapses. Summing two separately learned weight changes is the crudest model of that, and is a scaffold of the
  screen, not of the brain. Nothing in `brain/PREREQUISITES.md` is missing for this read at 1.5B. The prerequisites the screen itself needs
  are listed in s5.

## 1. Question
F1 fired on MX: one-night rebuilt replay does not carry weight-recall (LL-R intact 7, wrong-winner 0/14). F1's next shape is "an accumulated
replay adapter kept beside the rebuilt dream adapter", with both always on. Before building that night (one day of GPU), this screen sums
the two trained sets that already exist. Does the stack keep R-level cued recall (LL-R intact ~11, hippocampus-off ~5) together with
MX-level unbroken speech (user-voice ~0/36)?

## 2. The stack (no brain/ change)
- Every home's `cortex_adapters.pt` is `{"rank", "layers", "adapters"}`, and every set here has rank 8, 24 layers and 96 fp32 tensors.
  `Brain.load` takes the rank from the blob (`brain.py` ~4586-4638), so a rank-16 blob loads natively.
- Per layer i and path p in {k, v}: `A_p' = cat([A_dream, A_replay], dim=1)` and `B_p' = cat([B_dream, a * B_replay], dim=0)`, with rank 16.
  Then `A'B' = A_d B_d + a A_r B_r` holds exactly: the weight deltas sum. Outputs do NOT superpose, because the K path sits inside `relu()^2`
  in `_cmix`. That non-linearity is part of what the screen measures.
- The replay scale `a` lives in the blob only. No host constant enters the brain. `meta.json` is untouched.
- A blob writer `_scratch_st/stack_blob.py` (CPU, adapters only) builds every blob, asserts that the `layers` lists are equal, checks S3a, and
  records per-set norms. A CPU unit test on small synthetic tensors (`_scratch_st/test_stack_blob.py`) checks the concat-equals-sum identity
  and the rank field.
- Host decision: none beyond declared eval scaffolding. The screen code lives in `_scratch_st/` and only reads `brain/` APIs. No `brain/`
  default changes and no new switch. If a hook turns out unavoidable, it must be a new switch, default OFF and byte-identical when off, with a
  test, and it is added as a dated amendment before any screen data.

## 3. Arms (per life; 3 lives; seed 42; cp14)
| arm | home copied (store, recall_stats, reader) | cortex_adapters.pt | rank |
|---|---|---|---|
| REF-MX | `brain_data/_mx_L-dev-0X_s42/cp14` (MX store, reader2 `_tu_reader2_g1l15_s42`) | as stored (MX dream) | 8 |
| REF-R | `brain_data/_d3b_R_L-dev-0X_s42/trunk` (R store, reader1 `_tu_reader_g1l15`) | as stored (R replay) | 8 |
| XFER-R | MX cp14 home | R trunk adapter alone (transplant control) | 8 |
| STACK | MX cp14 home | MX + R, a = 1.0 | 16 |
| STACK-h | MX cp14 home | MX + R, a = 0.5 | 16 |
| STACK-n | MX cp14 home | MX + R, a = n_L = norm-matched | 16 |

- n_L = ||Delta_MX|| / ||Delta_R|| for that life. Delta is the Frobenius norm of all 48 A@B products of the set (k and v, 24 layers).
  It is computed by `stack_blob.py` before any probe and written into the result. It was about .23 on L-dev-03. This is the one principled
  low point (equal weight norms), not a tuned value. At a = 1 the replay set is about 4.4x the dream set, and at a = .5 about 2.2x.
- The dream donor is MX, not DD. F1 fired on MX, so the night it names is MX's night with a replay set beside it. DD's cp14 adapter is the
  alternative (cosine to MX .115). It is not run.
- The replay donor is R, not D (skeptic caveat). R was trained with a reader, as the MX home has. D was trained with no reader. The reader
  builds still differ: R used reader1, MX uses reader2. XFER-R measures what that transplant costs.
- **D fallback.** It is used only if REF-R fails S4 or the R home fails its asserts. Then REF-D (D trunk, no reader), XFER-D and STACK-D at
  the same three scales replace the R arms, under the same bars with D's stored references. It is a second launch, outside the 40-minute
  estimate.

**Why the MX home is the trunk for XFER and the stacks.**
1. It is the state an F1 night would leave: MX's hippocampus, `recall_stats.pt` and reader2, with a dream set rebuilt that night and a replay
   set beside it.
2. The hippocampal choice (`recall_choice='hwq_led'`, HWQ) reads the residual with the adapters off, from the MX home's own statistics. So
   REF-MX, XFER-R and every STACK arm should fetch the same winner per item. An LL-R difference between them is then carried by the adapters,
   which S3e checks.
3. The stores are not interchangeable. Episode tensors and `recall_stats.pt` differ across homes, and a home refuses another reader
   (`meta["reader"]`, `brain.py` ~4392-4414). So exactly one home is used and only its adapter file is swapped.

The reverse pairing (R home plus MX adapter) has the mirror reader mismatch and models no night we would build, so it is not run.

**Probe passes per arm and life.** Each pass mirrors `life_long.py` ~620-700 at day 14:
- `LW.probe_arm(home, cortex, arm, qs, ctx, LL._CpSim(sim, 14), 42, kw, work)`, with `qs = LL.questions(L, 14, 42)` and
  `ctx = LL.probe_ctx(L, qs, 14)`, after `clock.set(sim.now)`.
- Rows are rescored with `LL.score_q`, and `LL.score_summary` gives LL-R.
- UU uses `LL.uu_questions(L, U, 14, 42)` on `LL.probe_ctx(L, [], 14)`, then `LL.uu_rows`.
- `kw` is each home's own stored `brain_kw`. MX-home arms use MX's: sleep_seed 42, reader2, `dream_nights='rebuild_mix'`. No night runs,
  because `probe_arm` opens with `sleep_on_restart=False` and never commits probe turns.
- The shipped default stack is on, as in every stored run.

| pass | REF-MX | REF-R | XFER-R, STACK, STACK-h, STACK-n |
|---|---|---|---|
| LL-R intact | yes | yes | yes |
| LL-R hippocampus-off | yes | yes | yes |
| LL-R consolidated-off | yes (reproduction) | yes (reproduction) | STACK on L-dev-03 only (S3d). On the MX home all adapters are off, so it equals REF-MX by construction |
| UU intact (15 rows) | yes | yes | yes |
| UU hippocampus-off (15 rows) | yes | yes | yes |

- Correction to the task's count: at cp14 there are 15 UU rows per life and arm (8 uu, 4 control, 3 uu-cued report-only). The "90 uu items"
  per arm are therefore 45 intact plus 45 hippocampus-off rows over the 3 lives. `proxy.py` scores the 36 + 36 non-report-only rows.
- cp7 is not run, because R and D kept no cp7 copy.
- **Gain caveat.** Intact speaks a lived winner at `recall_led_gain` 0.5 (38/40 LL-R rows at cp14). That scales both sets equally, so intact
  tests the stack at half strength. Hippocampus-off speaks at gain 1. The two arms test the stack at different strengths, and so did every
  stored reference.

**Engagement records per arm and life**, written into the result:
- the blob's per-set dK/dV norms, n_L and a;
- the live `plastic` rank;
- the maximum absolute difference between the live adapter tensors and the blob (S3b);
- a changed-logit read for S3c: one forward pass on the life's first uu question, hippocampus-off, last-position logits saved for
  REF-MX / XFER-R / STACK*. This is not a benchmark and has no timing;
- the per-row fetched episode (S3e).

**Output.** One JSON per arm and life, in `_scratch_st/res/<ARM>_<life>_s42.json`, in the shape `proxy.py` reads:
`{"host", "arm", "a", "headline": {"LL_R": {arm: "x/8"}}, "cp": {"14": {"arms": {...}, "uu": {arm: {"rows": [...]}}}}, "engage": {...}}`.
`_scratch_st/stack_table.py` prints every bar from these files plus the stored references.
- Homes are copied to `brain_data/_st_<ARM>_<life>_s42/` on disk, never /tmp.
- A fresh process (fresh `Cortex`) is started per (reader, rank) arm, because `cortex.plastic` is built once per `Cortex`.
- Each process opens `Cortex(model_path=resolve_model("1.5b"), device="cuda", cuda_precision="fp16")`: the device and precision of the
  stored runs.

## 4. GPU estimate and launch
- Recorded cp14 probe times per life on MX L-dev-03: LL-R intact 25 s, hippocampus-off 3 s, consolidated-off 27 s, UU intact 15 s,
  UU hippocampus-off 7 s. Model load was 2.5 s when cached; the reader merge and home opens come on top.
- Per arm and life: about 50 s of probing plus about 20 s of opens and copies, so about 1.2 min.
  - 6 arms x 3 lives: about 22 min.
  - REF consolidated-off and the S3d check: about 3.5 min.
  - 6 process starts with the reader merge: about 6 min.
  - **Total about 31 min.**
- Hard stop at 45 min wall. Arms not finished by then are VOID and are reported as such. The D fallback, if triggered, is a second launch of
  about 20 min.
- Launch via `tools/gpu_queue.sh` under `tools/memcap.sh`, once `tools/mem_ok.sh` allows, as ONE queue job. The order is REF-MX, REF-R,
  XFER-R, STACK, STACK-h, STACK-n, so that S4 can be read first. If S4 fails, the job stops after the REF arms.
- **Launch is not part of this design step.** The workflow task said the GPU is held by the owner's local model with the queue paused. The
  relayed owner request says "Done with the local model, resume everything". Resuming the queue is outside this step. The screen runs when
  the queue is live.
- The CPU parts (`stack_blob.py`, its test and the S3a check) need no model and can run under `tools/cpusim.sh 4 -- ...` now.

## 5. Prerequisites and "expected to fail if"
**Prerequisites:**
1. A replay set that carries recall on its own home. R has intact 11 against consolidated-off 6, and hippocampus-off 5 against MX's 3. This is
   re-measured at HEAD by REF-R (S4).
2. Low interference in weight space. The cosine of the deltas MX-R is .005 on L-dev-03.
3. Bases close enough for a transplant. The reader deltas are 11.6 (reader1) and 9.1 (reader2), against R's 80.6. XFER-R measures this.
4. A deterministic probe instrument on the same device and precision. `brain/` is unchanged between the MX runs (c02a110b and b86db123) and
   HEAD. R's code (d00ad407) differs only by default-off switches that have byte-identity tests. All stored runs had `brain_tree_dirty=True`.
   S4 checks the instrument.

**Expected to fail if:**
- **S2 at a = 1.** R's delta is about 4.4x MX's, so STACK is close to XFER-R. XFER-R should carry R's own user-voice (stored R: 5/36 intact,
  6/36 hippocampus-off). This is the most likely single failure.
- **S1 at a = n_L.** Memory follows norm: in the R2 ablation, gain .4 kept .72 of memory credit at .27 of the KL. Intact already runs at gain
  .5, so the effective replay dose is about .12, and recall should drop toward MX's 7.
- **S1 on every arm (transplant).** R's recall was written against reader1-merged weights. If XFER-R also falls under 9 (T fails), the screen
  cannot test superposition with this donor.
- **S1 under interference.** Through `relu^2`, MX's K-path delta can move R's keys off their trained operating point. Then XFER-R keeps recall
  while every STACK arm loses it.
- **What the screen cannot show.** Small LL-R differences (1-4 items) sit near the noise (D vs DD paired p about .22). L-dev-05 scores 1-2/8
  in every system. A post-hoc sum is only a proxy for the trained F1 night. In that night the dream set is re-fit with the replay set present,
  and its KL to the frozen teacher passes through the stack. The dream set could then learn to cancel the replay set's user-voice (good) or
  its facts (bad). The screen predicts the no-co-adaptation case only.
- **Uncued use (owner directive).** UU target_hit is 0-1/24 in every stored arm. This screen is not expected to move it, and it cannot satisfy
  "knowledge shapes replies uncued". target_hit and key_intrusion are reported. A STACK uu target_hit at least REF-MX + 3/24 would be the
  first sign of uncued use. That is report only, not a bar.

## 6. Expected numbers (judgment; point, range; sums over 3 lives at cp14)
| arm | LL-R intact /24 | LL-R hip-off /24 | wrong-winner passes /14 | user-voice intact /36 | user-voice hip-off /36 | key intrusions /72 |
|---|---|---|---|---|---|---|
| REF-MX (stored 7 / 3 / 0 / 0 / 1 / 0) | 7 (exact) | 3 (exact) | 0 | 0 (0-1) | 1 (0-1) | 0 |
| REF-R (stored 11 / 5 / - / 5 / 6 / 9) | 11 (10-12) | 5 (4-6) | (R's own winners) | 5 (3-7) | 6 (3-8) | 9 (6-11) |
| XFER-R | 9 (7-11) | 4 (2-5) | 2 (0-4) | 5 (2-8) | 6 (3-9) | 7 (3-10) |
| STACK a = 1 | 9 (7-11) | 4 (2-5) | 2 (0-4) | 4 (2-7) | 5 (2-8) | 6 (3-9) |
| STACK-h a = .5 | 8 (7-10) | 3 (2-5) | 1 (0-3) | 2 (0-4) | 3 (1-6) | 3 (1-6) |
| STACK-n a ~ .23 | 7 (6-9) | 3 (2-4) | 0 (0-2) | 0 (0-1) | 1 (0-3) | 1 (0-2) |

**Prior (judgment):**

| label | prior | reading |
|---|---|---|
| GO-TO-BUILD | .20 | most likely through STACK-h |
| CONFLICT-voice | .40 | recall arrives only with the replay set's user-voice; the most likely label |
| CONFLICT-interference | .15 | |
| VOID | .25 | .15 transplant, .10 plumbing or reproduction |

## 7. What each label implies for the 2027-01-02 KEEP / KILL of the dream-nights line
- **GO-TO-BUILD.**
  - Build the F1 night on 12-31 / 01-01: a new switch, default OFF and byte-identical when off, with a test. The night is `rebuild_mix` plus
    the plain night's accumulated replay adapter kept as a second always-on set. The replay scale is the passing arm's `a`, declared and
    never tuned.
  - Run the 3 dev lives at seed 42 under `DR_BARS.md` (about 5 h on one 3090).
  - If that run is a CANDIDATE by 01-02, the line is KEPT and six seeds are queued. The KEEP is the six-seed run; there is no claim before it.
  - If not, the line is KILLED on 01-02.
- **CONFLICT** (either sub-label). KILL on 01-02.
  - Dream nights stay default OFF. Recall stays with the shipped plain nights and the hippocampus.
  - The F1 night is not built: the screen predicts it fails.
  - CONFLICT-voice: the replay CE writes the facts and the user's voice in the same weights, so no way of combining sets separates them. The
    next method class changes what the accumulated set is trained to say, not how the sets combine. That means replay targets in the brain's
    own speaking position: per-telling, self-voiced, fact-bearing targets (`DR_RECORD.md` #5; the 11-26 voice row in `PREREQUISITES.md`
    names the comprehended form, or a self/other contrast in the replayed data, as the missing piece). This is also the only listed route
    that can move uncued use. Per-turn gains and fetch routing are excluded (killed or rejected).
  - CONFLICT-interference: two separately trained sets do not compose through `relu^2` at this norm ratio. The trained F1 night is the only
    shape left untested. It is recorded as untested and not built, because its dream KL through the stack would have to undo the
    interference, a prediction.
- **VOID.** Plumbing, not a verdict.
  - Fix and rerun the same day (minutes).
  - If the cause is the transplant (T fails and no STACK arm passes S1), run the D fallback once. If D is VOID-transplant too, the screen
    cannot answer offline.
  - If nothing is readable by the end of 01-01, the 01-02 decision is taken on MX PARTIAL alone, which is a KILL. No seed-42 dream arm has met
    L and the speech bars together.
- `rebuild_mix` and every dream mode stay default OFF under every label.
