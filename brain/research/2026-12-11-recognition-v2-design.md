# Recognition v2: recollection-and-familiarity gate (RFG) for block re-expression: design (12-11)

Status: DESIGN, not registered, not built. Judge's synthesis of a 3-designer round (biology: per-token recollection
count; calibration: SCAR self-calibrated alone score; minimal: PBX provenance-gated expression), each with a fresh
critique (REFUTED, PARTLY_REFUTED, PARTLY_REFUTED). Parent: UGE-CR Step 0 (`2026-12-11-uge-cr-step0-prereg.md`, STOP on
F2) and its exploratory addendum. The research gate is met: this round is the design round the addendum asked for
("scoring lever count 2 -> design round before a third").

Record check (`tools/before_you_build.sh "content-selective recognition familiarity novelty block"`): one relevant hit,
`research/findings/2026-05-22-attractor-cleanup-...-abstention-is-a-separate-familiarity-signal-not-a-basin-property.md`:
familiarity is a separate signal from the recall machinery. That supports reading two signals and requiring both. Nothing
in the record has tried this rule.

## 1. What failed and why

UGE-CR has three steps at sleep onset: retirement, un-silence on fetch, and block expression. Retirement works: 32/32 A'
episodes were retired at the night-2 onset, and FULL night-4 A' was 0/16 against 5/16 on H0. The expression step does
not work. Block 1 (A', B') scored the new day-2 telling "Damson is my favourite jam." at u = 2.07 nat, above θ = 1. It
shares the frame "X is my favourite Y." with A' f05. So block 1 did not decay on night 2, was raised again on night 4
(1.38), and ended night 4 at gain 0.556 (bar ≤ 0.15). The retirement-only probe showed that savings need unused blocks
taken off line (R 1 / X 2 / FR 3 of 8), so the expression half is on the critical path.

Why, from the screens (`results/decay_blocks_step0/screen/`):
1. The mean-token likelihood ratio is not content-selective. With the block scored alone, block 1 has own-min 2.06
   against other-max 2.07 on seed 11. Frame-sharing tellings are the top "others" in every block.
2. A cortical score is selective only after per-block scaling. Base-surprisal-weighted lift (S1) divided by the block's
   own median gives other-max 0.47 / 0.26 / 0.42 / 0.38 and donor 0.57 on seed 11. On RGR seeds 9 and 10 the 10
   block-homes give other-max 0.24-0.49. Across 15 block-homes the false scores reach 0.4-0.57, and every one of them
   is a frame-sharing telling. A single cortical read has no safe margin when the max is taken over about 20 used
   tellings per night. The SCAR critique found that SCAR fails its own bar (a) on donor_11 (0.57 > 0.50).
3. The hippocampal fetch is not content-selective on its own either. This is new here and refutes PBX's central claim. On
   the retirement-only day 5 (`ro_probe/branch5_all_11_5.json`, scripts A and E), the D telling "Woodsmoke is my
   favourite smell." fetched the episode "Damson is my favourite jam." That is a frame-sharing false fetch. Under PBX
   it would raise Damson's block (block 2) and keep an unused block on. The fetch is otherwise clean:
   - On trunk days 2-4 (76 tellings) there were 0 cross-item fetches of non-permanent episodes. The 9 "hub" fetches went
     to "My friend keeps a zorbit…", which is a permanent identity episode (indices 0-2) and is already excluded from use.
   - A1 verbatim re-tellings fetched their own A' episode 8/8.
4. The two reads fail on different things. Woodsmoke, the false fetch, scores rho = 0.10 under block 2, where the cortex
   read rejects it. Damson, the false cortical score (0.32 relative, 2.07 nat on mean-token), fetched only its own
   day-2 episode, which belongs to no frozen block, so the fetch read rejects it.

Diagnosis: each brain read alone confuses the frame with the content. They confuse different items, so requiring both
to agree is the method.

## 2. The rule, exactly

Switch: `Brain(block_decay="use", block_gate="rf")`. `block_gate` defaults to None. With None, the registered UGE-CR
runs byte-identically: no index, no cue record and no m_k is written. `block_gate="rf"` needs `block_decay="use"`. It is
persisted in meta.json, and a home lives under one condition.

Steps 1 (consolidation retirement, c_e ≥ θ = 1 nat mean-token on unused non-permanent episodes) and 2 (a fetch
un-silences its episode) are unchanged. Step 3 (block expression) is replaced by the following.

**(a) Provenance index (hippocampal index of the synapse set).** When night n freezes block k (`freeze_block`), each
NON-permanent episode in that night's replay list (`night_eps`, after retirement) gets k appended to a new episode field
`blocks` (a list of block positions). Blocks are never deleted or recycled (BLOCK_CAP), so the positions are stable. An
episode replayed on several nights carries several blocks. The field is saved with the episode scalars.

**(b) Freeze-time self-scale.** At the same freeze, the brain reads each of those episode texts with block k ALONE (k
at gain 1, every other frozen block at 0, live adapter as at the end of the night, reset) and again with all frozen
blocks at 0. It computes ell_k(x) = Σ_t s_t L_t / Σ_t s_t, where L_t = log p(block k alone) − log p(all blocks 0) and
s_t = −log p_birth(x_t), from the cached `_base_token_lps`. It stores m_k = the median of ell_k over the night's
non-permanent replayed episodes. If m_k < θ (1 nat, the existing constant), block k is marked unrecognisable: it only
decays. On every screened block m_k is 3.9-6.6, so the guard is inert there.

**(c) Cue record.** On a fetch under the switch, the hippocampus fetch returns a non-permanent episode e. The hear path
then appends the heard text, in the stored-episode format `User: …`, to e.cues. Permanent episodes are not recorded.
`cues` is cleared after step 3 at each onset. Reads with `FREEZE_USE` record nothing.

**(d) Expression at sleep onset.** For each non-held block k, form its pairs:
P_k = {(c, e) : e non-permanent, e.last_used > last_sleep, c ∈ e.cues, k ∈ e.blocks}.
- If P_k is empty or the block is unrecognisable, the block decays: g ← g · 0.5^(dt / GAIN_HALF_LIFE_DAYS) and the
  block is fixed. This is the registered decay.
- Otherwise compute rho_k(c) = ell_k(c) / m_k for each pair. This takes one alone pass per (cue, indexed block) and one
  all-blocks-0 pass per cue, shared across blocks.
- If max rho_k ≥ ρ* = 0.5, the block is recognised: g ← 1 (a binary raise, no κ), and the block is released if it was
  below 1.
- If max rho_k < 0.5, the block decays.

**Constants.** ρ* = 0.5 is the one new constant. It is the midpoint of the block's own scale between the null (0) and
its own median (1). It was not set from any lure's value. Declared honestly: the seed-9/10/11 data are compatible with
it (frame-sharers 0.24-0.57, block-1 own-min 0.63 / 0.64 on seeds 10 / 11), and those data were seen before it was chosen.
θ is reused for the m_k guard. GAIN_HALF_LIFE_DAYS = 1.0 is unchanged. Nothing is fitted per block. The scale m_k is
read by the brain from the block's own night.

**Brain-native.** Every input is a brain read: the hippocampal fetch already in `_compete`, the night's own replay list,
and the cortex's own log-probs. There are no host keys, no item labels and no English templates. The index, cues and
m_k are new state and need a `brain/SCAFFOLDS.md` row ("RFG provenance index + cue record + freeze-time self-scale").
Their caps: written only under the switch, never edited by a runner, never read by a scorer.

**What it does to the failure** (offline replay of the seed-11 trunk records):
- Night 2: the used episodes are the day-2 U and V episodes. They have no index, so block 1 decays.
- Night 3: the used episodes are day-3 F, which also have no index. Blocks 1 and 2 decay.
- Night 4: the day-4 U re-telling fetches day-2 U episodes with index [2]. rho_2(U verbatim) is high, so block 2 is
  raised. Block 1 has no pairs.
- So block 1 goes 1 → 0.5 → 0.25 → 0.125, which meets F2 (≤ 0.15).
- Day 5: A1 re-tellings fetch A' episodes with index [1], and A' under block 1 has rho ≥ 0.64, so block 1 is raised to 1.
- The Woodsmoke → Damson false fetch would pair with block 2 at rho 0.10, which is below the bar. Block 2 is not raised.

## 3. Closest priors and what is new

**Closest priors.**
- Hippocampal indexing theory (Teyler & DiScenna 1986): the hippocampus stores an index to the neocortical synapse set.
- Dual-process recognition (Yonelinas 2002): recollection by hippocampal pattern completion; familiarity is a separate
  perirhinal/cortical signal (Bogacz & Brown 2003). Our own finding is that abstention is a separate familiarity signal
  (05-22).
- Retrieval-dependent reconsolidation (Nader 2000) and engram reactivation (Josselyn & Tonegawa 2020).
- Score normalisation in speaker verification (Z-norm), which is the m_k scaling.
- Expert Gate and adapter routing: one learned router per input.
- In-repo: RGR (mean-token raise), UGE-CR, SCAR, PBX, `Cortex.cue_response`.

**What is new (unverified).** Re-expression of a silenced synapse block is gated by the AND of two independent brain
reads:
- the hippocampus must pattern-complete the heard input to an episode whose index points at that block, and
- that block alone must find the heard input familiar on its own freeze-time scale.

The decay of everything else follows from the same index. A known technique (routing, score normalisation) is only
plumbing here. The mechanism claim is that recollection and familiarity, which each confuse frame with content, confuse
different items, so their conjunction is content-selective where neither read is. Honest novelty: a combination of known
parts, not a new primitive. The test is whether it closes F2 and S1-S3 with one constant that was not fitted per block.

## 4. Offline screen (before any build or GPU run of the rule)

Copies only. Never modify a home. GPU via `tools/gpu_queue.sh` under `tools/memcap.sh` once `tools/mem_ok.sh` allows.
Estimated ≤ 20 min in total. The script is a copy of `screen/recog_screen_all.py` extended with a read-only fetch:
`Hippocampus.FREEZE_USE = True`, `last_fetch` logged, and `uses`, `last_used`, `silent` asserted unchanged.

**Homes.**
- Development, already scored, so the bars must hold but they are not evidence:
  - `wt-decay/_scratch/decay0full/homes/full_11` (blocks 1-4) and `donor_11`
  - `wt-mixday/_scratch/recog0full/homes/trunk_9`, `trunk_10`, `donor_9`, `donor_10`
- Hold-out, never alone-scored, never fetch-screened: `wt-mixday/_scratch/silentblocks0/homes/trunk_7`, `trunk_8`
  (blocks 1-4), `donor_7`, `donor_8` (SSR, 1.5B).
- On the hold-out homes the bars below are the evidence. On the development homes they are a consistency check.

**Index.** Reconstructed per home from its plan: block k = the non-permanent tellings replayed on night k, as in the
screens' `own` sets. Permanent episodes are never indexed. On full_11 it is additionally cross-checked against the
night records (`silent_before`, `retire`).

**Cue sets.** A teacher (sonnet) writes the files once. They are test data only, never shown to the brain as templates.
Their sha256 is committed before the run.
- OWN: every block's own tellings, verbatim.
- PARA: one paraphrase of each bank telling (107). The content words are kept and the frame is changed, e.g.
  "I'm really fond of leek and potato soup."
- LURE-F: one frame-sharing content swap per bank telling (107). Same frame, different slot and filler, in the
  Damson/Woodsmoke style.
- LURE-U: one same-slot update per bank telling (107). Same frame and slot, new filler, e.g. "Tomato is my favourite
  soup." Report only, because an update to the same fact is a legitimate reconsolidation cue.
- OTHER: every bank telling in no block of that home.

**Decision per (cue, home).** raised(cue) = {k : fetch(cue) = e, k ∈ index(e), m_k ≥ 1, rho_k(cue) ≥ 0.5}. For the
donor homes, the donor block is scored alone in slot 1 with its own m_donor against the slot-1 index of the paired
trunk. This is the FR construction.

**Pass bars, written now; all must hold.**
- **R1, no false raise (the costly side).** No raised block k for any LURE-F or OTHER cue whose source item is not own
  to k. Bar: **0 pooled over all 5 trunk homes** (about 750 cues). One false raise anywhere fails R1.
- **R2, verbatim recognition (block 1, the savings block).** On each trunk home (s7, s8, s9, s10, s11), ≥ 14/16 A'
  verbatim cues raise block 1. Pooled over blocks 2-4, ≥ 80% of own cues raise their block, excluding items an earlier
  block also holds and raises. Per-block recall is reported.
- **R3, the donor content control.** With each donor (s7, s8, s9, s10, s11) placed in slot 1, 0 A'/B' verbatim cues
  have rho_donor ≥ 0.5. Development data: A'/B' max under donor is 0.20 / 0.30 / 0.27 on s11 / s9 / s10. If R3 fails,
  K6 would fire on FR.
- **R4, the trunk replay on full_11 records.** Re-run the rule's onset decisions on nights 2-4, using the recorded day
  fetch pairs and the alone rho. Predicted block-1 gain at the end of night 4 ≤ 0.15, and block 2 recognised at the
  night-4 onset.

**Report only.**
- False raises of each read alone: fetch-only and rho-only at 0.5. The prediction is fetch-only > 0 (Woodsmoke-type)
  and rho-only > 0 (donor 0.57), so the AND is doing the work. If either alone is already at 0 on every home, say so:
  the other read is then redundant on this data.
- The PARA raise rate for A', split into the fetch rate and the rho pass rate.
- LURE-U raises.
- m_k per block.

**Consequences, fixed now.**
- R1 fails: both reads confuse the same frame-sharers, and the method is dead. Next method: the unit-level tag, i.e. the
  gradient of log p(cue) with respect to the block's gains matched to the block's own freeze-time prototype. It needs a
  new screen.
- R2 fails on the fetch half: verbatim re-tellings do not reach the spontaneous bar. The next change is a
  reactivation-strength change in recall, not a retuned ρ*.
- R2 fails on the rho half: stop. Do not lower ρ*.
- R3 fails: the FR control cannot be read. Stop and redesign the control before any GPU run.
- A' PARA raise rate < 50%: not a fail. Any later claim is scoped to verbatim re-telling, and paraphrase becomes Step 1.
- No bar is changed after the data.

## 5. Step-0 test sketch (only after R1-R4 pass)

This is the UGE-CR Step 0 registered design with step 3 swapped for RFG. It needs a new prereg with a new code stamp
and the same VOID, file and code-stamp rules. It runs on the 1.5B model with the SSR settings (lr 5e-4, KL 3, rank 8,
nights 300 / 240 steps), FOIL_MIN = 3 and hippocampus-off strict reads, via `tools/gpu_queue.sh` under memcap 16G.
There is a real smoke first (0.1B CPU) and an early stop after night 1.

**Seeds.** 13, then 14 only if seed 13 is neither STOP, KILL nor VOID. Neither seed has ever been run or read: they were
UGE-CR's VOID pool and were never used. The night-1 A' VOID replacement pool is 15 and 16. Seeds 7-11 are development
seeds for this rule and are excluded.

**Arms.**
- Trunk: FULL (RFG), H0, and NU (F4 secondary, as registered).
- Day 5, from FULL after night 4, with shared night-5 retirement per day-5 home, as registered:
  - **R**: A-script, rule on.
  - **X**: block 1 removed.
  - **T**: raise off.
  - **FR**: a norm-matched donor block in slot 1. It inherits slot 1's index and brings its own m_donor, so its fetch
    half is identical to R and only the cortical half differs.
  - **NR**: E-script.
  - **L** (new): greeting + 8 LURE-F tellings of the A1 frames, taken from the hashed lure file, + D once. Night 5 with
    the rule. It has its own day-5 home and its own shared retirement.
  - **P** (new, report only): greeting + the PARA re-tellings of A1 + D once. Rule on, with its own X_P control.

**Lines.**
- F1, F2, F3, S1, S2, S3, S5 and F4: unchanged from the UGE-CR prereg.
- S4: block-1 target on R = 1.
- KILL: K6 is a target ≥ 0.5 on NR or FR. **K8 (new)** is block 1 raised on L. KF and KS are as registered.
- K7 (block 1 raised on a FULL trunk night 2-4) stays report only, because it makes F2 false (STOP).

**New VOID lines.**
- An index entry that disagrees with that night's replay list.
- A permanent episode indexed or cue-recorded.
- A pair scored on a block outside its episode's index.
- A missing m_k.
- A fetch with no cue record.
- A runner write to `blocks`, `cues` or m_k.

**Report.**
- Every pair (cue, fetched episode, k, rho) per night.
- The fetch-only and rho-only counterfactual decisions per night.
- Un-silences caused by false fetches, and their items.
- P-arm A1 at s=80 against X_P, and the paraphrase raise rate.
- The RGR lessons lines: floor growth, first-person strict hits.

**Verdict order.** VOID → STOP → KILL → GO (F1-F3, S1-S5 on both seeds) → OTHERWISE. A two-seed GO is followed by six
seeds (42/43/44/100/101/102), with the flag-off arm byte-identical, before any generalisation claim. The claim stays
block-level (B' shares A''s block; prerequisite (b) is still missing).

**Cost.** About 65 min per seed plus about 15 min for L and P, so about 2.7 GPU-h for two seeds.

## 6. Rejected alternatives and why

- **Biology: a per-token high-threshold recollection count** (c = hits / (n + 2), hit = L_t ≥ 0.5·s_t). Rejected:
  - It is untested on any data, because only scalars exist.
  - Its own P2 bar probably fails on weak blocks: block 2's own S1 median is 3.9.
  - Frame-sharing lures carry their lift on the content tokens it counts (Damson about 18-20 nat over about 9 tokens),
    so counting quantises category lift; it does not remove it.
  - Its gain map (u − 0.5)/0.3 contradicts its P2 bar, and its P3 compares incomparable units.
  - Its novelty is thin. A per-token dump may be added to the screen as report only; it is not a lever.
- **SCAR alone: a self-calibrated alone score at 0.6.** Rejected as a stand-alone gate:
  - It fails its own bar (a) on donor_11 (0.57 > 0.50), and the 0.6 bar is the observed 0.57 plus 0.03.
  - A single cortical read leaves frame-sharers at 0.4-0.57 on 4 of 15 block-homes, with a max over about 20 used
    tellings per night.
  - Its rho is adopted here as the familiarity half, where a frame-sharer must also false-fetch an indexed episode to do
    harm.
- **PBX alone: provenance-gated expression.** Rejected as a stand-alone gate:
  - Its key claim, that fetch is already content-selective, is refuted by Woodsmoke → Damson on day 5.
  - Its certificate scores the fetched episode's own text. That is in-sample, so it cannot veto a false fetch.
  - Its graded raise brings back per-block scale.
  - Its FR construction (the donor never indexed) confounds S3 and makes K6 unreachable.
  - Its index is adopted here, with a binary raise and with FR inheriting the slot index.
  - The critique's hub worry is moot: the zorbit hub is a permanent episode.
- **Retuning θ on the mean-token score, or z-scores against a null.** Rejected. Mean-token alone has a margin of −0.01 on
  block 1. No null-only bar is safe: resampled P(any false positive) is 0.14-0.72 (SCAR analysis). This would be the
  UGE-CR STOP again.
- **Unit-level gain-gradient tag.** Not chosen now: untested and costlier. It is the named next method if R1 fails.

## 7. Open risks

1. **Correlated failure.** A lure that both false-fetches an indexed episode and scores ≥ 0.5 on that block defeats the
   AND. The likeliest case is a same-slot update ("Tomato is my favourite soup"). LURE-U measures it, as report only,
   because updating a fact may legitimately reactivate its trace. LURE-F and the L arm measure the frame-only case.
2. **Paraphrase.** A paraphrase must both fetch the old episode at the spontaneous bar (0.45) and score ≥ 0.5 relative.
   Both are likely weaker than for verbatim re-telling, and m_k is in-sample, so verbatim scores about 1 by
   construction. A miss costs savings on that item only. Any claim is scoped by the PARA rate.
3. **Un-silence before the gate.** A false fetch still un-silences its episode during the day (step 2 is unchanged), so
   that one item is replayed into the next night's block. This is a small re-expression leak that the gate does not
   cover. It is reported, and gating un-silence on the same AND is a candidate Step-1 change (a second lever, not
   added now).
4. **ρ* was seen near the data.** It sits between the observed lures (≤ 0.57) and own (≥ 0.63) on seeds 9-11. The
   hold-out homes (s7, s8) and fresh seeds 13/14 are the test, and no refit is allowed.
5. **Hold-out homes differ.** The s7/s8 SSR trunks had a runner hold and runner-set silent flags, so their fetch
   competition (which episodes exist, and their strengths) differs from a UGE-CR life. R1/R2 there are evidence about
   the reads, not about a UGE-CR day.
6. **The alone assay is not the live context.** The decision is made with the other blocks at 0, which makes it
   context-free by design. The raise then acts in a context where the other blocks sit at their decayed gains. The
   effect of the raise (S1) is what the GPU test measures.
7. **Block-level selectivity only.** B' rides with A' in block 1, and an index entry raises the whole block
   (prerequisite (b)).
8. **The index is new state.** A wrong or stale index (an episode replayed into a block, then edited) raises the wrong
   block. The VOID lines check the index against every night's replay list.
9. **One model size (1.5B).** The fetch selectivity depends on the hippocampal key space at this scale.

## Screen result (12-10, 1.5B, workstation; `brain/experiments/results/rfg_screen/rfg_full.json`, cues sha 56af0db1…) — **FAIL on R2**
Primary index (design 2a: a block's index = its night's replay list), all 10 homes, 1236 trunk cues:
- **R1 PASS:** 0 false raises of 1236 LURE-F / OTHER cues on all 5 trunk homes, hold-outs s7/s8 included. The AND is
  doing the work: the fetch read alone would have made 9 false raises, the cortex read alone 56.
- **R2 FAIL:** block 1 raised by 16/16 A′ verbatim cues on every home (PASS part); blocks 2-4 pooled 84/180 = 0.47 <
  0.80. Per block (raised / own): full_11 12/12, 8/8, 16/16; trunks s7-s10 block 2 8/8, but blocks 3-4 0/8-0/24 on
  s7 and s9 (and block 4 on s8, s10). Cause (from the record, not a half of the rule): on the SSR/RGR trunks nothing
  retires, so blocks 3-4 replay mostly B′ and earlier fillers that earlier blocks already absorbed; their replay-list
  median m_k is 0.32-1.50 < θ = 1, so the block is "unrecognisable" and never raised. Fetch-half misses 0, rho-half
  misses 11 (all block 4, s7 and s9). The pre-written consequences (fetch half / rho half) do not cover this case.
- **R3 PASS:** no A′/B′ cue reaches rho 0.5 under any donor (max 0.30). **R4 PASS:** block-1 gain 0.125 at night 4,
  block 2 raised at the night-4 onset.
- Report only: own-set index R2 0.96 (157/164); PARA A′ raised 39/80 (fetch 48, rho 46); LURE-U raises are all on own
  source items (legitimate updates).
**Reading (post hoc, labelled):** in the regime the rule runs in (UGE-CR retirement, home full_11) blocks 2-4 recognise
12/12, 8/8, 16/16, but that is one development home; the hold-out evidence for R2 comes from homes in a different
replay regime. The screen is a FAIL as registered; R2 is not relaxed. Next: test recall of blocks 2-4 in the
retirement regime on fresh seeds (the Step-0 trunk), declared as a new step, not as a pass of this screen.
