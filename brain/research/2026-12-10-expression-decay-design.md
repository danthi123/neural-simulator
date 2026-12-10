# Expression decay + consolidation retirement (UGE-CR): design (12-10)

Status: DESIGN, not registered. Panel: 3 designers (sonnet: biology-first ATD, minimal-change UGD, test-first UED) + opus
judge (workflow wf_f88ccc3a-81c; raw `_scratch/decay_design_panel.json`). Build after the RGR seed-9/10 verdict
(`2026-12-10-recognition-gated-reinstatement-step0-prereg.md`); if RGR fails S1-S3, revisit before building.

**Claude rulings on the judge's owner-decision list (12-10, priorities delegated):** (1) half-life 1 day is a Step-0
value only; a spacing-graded half-life comes before any default flip. (2) A block-level GO counts as partial progress
toward 12-14, stated as block-level (B′ shares A′'s fate: prerequisite (b) sparse allocation still missing). (3)
Consolidation retirement accepted. (4) Six seeds follow a Step-0 GO, not before.

---

## Scores (1-10)

| | brain-based | novelty vs prior | fast Step-0 testability | confound risk (10 = low) | fit with code/controls | total |
|---|---|---|---|---|---|---|
| ATD | 7 | 6 | 7 | 5 | 7 | 32 |
| UGD | 7 | 5 | 5 | 3 | 7 | 27 |
| UED | 8 | 7 | 4 | 5 | 5 | 29 |

**ATD wins.** It has the use-protection contrast (U retold, V never retold, V shares U's block), a phased STOP, a gain-independent score, decay that runs on `dt`, and reactivation that un-silences an episode.

Defects I found in the code, which all three designs miss:
1. **Unused episodes leave replay too late.** `freeze_block` resets the live adapters every night, so any night that still replays A′ copies it into that night's block. UGD's 3-day fade and UED's 0.5 floor would replay A′ on nights 1-3, so blocks 2 and 3 would hold it. ATD's one-draw cut is fragile. The SSR gain sweep shows "B′ in every block": what replay keeps, every block learns.
2. **Permanent episodes (the identity texts) are replayed every night.** At the night-2 onset they would probably make block 1 recognise itself and keep it at gain 1 (the UGD and ATD scores). UED's filter to "heard since last sleep" fixes this.
3. **UGD collides with the bank and the block cap,** and it reuses seeds 9/10, which are RGR's registration seeds.

## Synthesised spec: Use-Gated Expression Decay with Consolidation Retirement (UGE-CR)

### Rule
Switch `Brain(block_decay="use")`, default None (no code runs). It needs `synapse_blocks` and `block_recog="onset"`. One new constant: `GAIN_HALF_LIFE_DAYS = 1.0`. The bar is the existing `RECOG_THETA = 1.0` nat/token, with `RECOG_KAPPA = 1.0`.

"Used" means `e.last_used > meta["last_sleep"]`: the episode was heard, or recalled, since the last night. The existing recall in `_compete` already sets this, and so does spontaneous recall at 0.45 when a re-telling arrives. **Amended 12-10 (review ruling):** permanent episodes are excluded from "used" for block expression (identity is replayed into every block, so its recall is not use of one block's content); see the Step-0 prereg.

At sleep onset, in this order:
1. **Consolidation retirement (hippocampus).** This is my addition; none of the three designs has it. Each episode that is non-permanent, not silent and not used gets c_e = mean-token [log p(cortex, blocks at current gains) − log p(base)]. If c_e ≥ θ, then `e.silent = True`. Key and delta stay, so cued recall still works. An episode leaves replay once the cortex holds it and nobody uses it. Night 1 retires nothing because everything is new. A′ should retire at the night-2 onset, so only block 1 holds it.
2. **Reactivation.** Under the switch, a recall fetch in `_compete` (both paths) sets `silent = False`. This is ATD's idea, done with the existing recall machinery.
3. **Block expression (gains only; the factors are never touched or deleted).** For each non-held block k, u_k = max over the night's *used* episodes of mean-token [lp(g_k = 1, others at current gains) − lp(g_k = 0)]. This marginal score does not depend on the block's current gain (UGD's form).
   - If u_k ≥ θ: g ← max(g, clip((u_k − θ)/κ, 0, 1)), and the block is released if it was below 1 (RGR).
   - Otherwise: g ← g · 0.5^(dt/GAIN_HALF_LIFE_DAYS), fixed, with dt = days since `last_sleep` (ATD).
   - No used episodes means every block decays.

Predicted course for block 1, which no one uses after day 1: gain 0.5, then 0.25, then 0.125 by the end of night 4. A re-telling is read at +3 nats, so it raises the block back to 1.

### Closest prior
- Standard consolidation and CLS: the hippocampal trace retires once the cortex holds it (Squire & Alvarez 1995; McClelland et al. 1995).
- Silent synapses (Isaac 1995; Liao 1995) and silent engrams (Ryan 2015).
- ACT-R base-level decay, Expert Gate, Benna-Fusi.
- Our own work: RGR, SSR, silent replay.

What may be new (unverified): one per-token likelihood ratio at one bar decides three things. An episode leaves replay, a block keeps its expression only while freshly used content needs it, and recognition brings the expression back.

### Code
- **`brain/brain.py`:**
  - Switch validation, persisted in meta.
  - `_retire_consolidated(plastic, now)` is called in `sleep()` before `_night_episodes()` (~l.1215). Base log-probs are cached per text. It writes `last_retire_record` (index, c_e, retired).
  - `_recognise_blocks` (~l.1338), under the switch: only used texts are scored, the skip for blocks at gain 1 is removed, scoring is one pass at g = 1 and one at g = 0, then the raise or decay branch runs. The record gains u, target, g before and after, dt, n_scored and "decayed".
- **`brain/hippocampus.py`:** class flag `REACTIVATE_SILENT = False`; the `_compete` fetch clears `silent` when the flag is on.
- **Runner:** `brain/experiments/decay_blocks_step0.py` wraps `recog_blocks_step0.py`. It deletes the `mark_silent` and `hold_block` calls and asserts that no runner ever sets them.
- **Tests:** flag-off byte identity (RGR unchanged); a CPU toy test of the decay arithmetic, retire and un-silence round trip, and meta persistence.
- **`brain/SCAFFOLDS.md` rows:**
  - `GAIN_HALF_LIFE_DAYS`. Caps: set once before any data, never tuned, gains clamped to [0, 1], no deletion.
  - θ reused as the retire bar (amend the RGR row).
  - The used window (state, not a constant).
  - Un-silence on recall.
  - The sim clock (existing).

### Step 0
Seeds 11 first, then 12 only if seed 11 is neither STOP nor KILL (7/8 are dev, 9/10 belong to RGR). 1.5B RWKV-7, the SSR settings (lr 5e-4, KL 3, rank 8, 300/240 steps), `FOIL_MIN` as RGR.

**Trunk:**
- Day 1: greeting + A′ (16) + B′ (4), twice each; night 1.
- Day 2: U (4, the bank's 4 spare items) + V (8, the day-2 fillers), twice each.
- Day 3: fillers.
- Day 4: fillers + C twice + U re-told once.
- Read A′, B′, U, V, C, identity and floor with the hippocampus off, after nights 1 and 4. The runner asserts the bank counts (108 eligible).

**Trunk arms:**
- **FULL:** the rule.
- **H0:** `block_decay` off, no hold. This is the natural no-forgetting baseline.
- **NU:** a branch of FULL at day 4 with U not re-told (day 4 and night 4 only).
- **Ablations,** seed 11 only, report-only, run only if FULL passes F1: retire-only and decay-only.

**Day 5, off FULL, lived once:** A-script (re-tells A1) or E-script; reads at s=80 and s=240.
- **R:** recognition on.
- **X:** block 1 removed. This is the dose-exact control: same transcript, night list and draws as R, asserted.
- **T:** raise branch off (decay plus gradient refill only).
- **FR:** norm-matched donor block at block 1's decayed gain.
- **NR:** E-script.

**Cost:** about 65 min per seed, so about 2.2 GPU-h for both seeds, plus 0.5 GPU-h if the ablations run. Run via `gpu_queue` under `memcap 16G`.

### Registered lines (per seed, strict counts)
**VOID:**
- Any runner-set silent flag or hold.
- A permanent episode retired.
- dt ≠ 1.00 ± 0.01 days.
- Night-1 strict A′ < 10/16.
- Any read changes `uses`, `last_used` or `silent`.
- The night list or draw hash differs between R, X, T and FR.
- A missing retire or block record on any night.
- H0 night-4 A′ < 6/16.

**STOP (trunk, before day 5):**
- **F1 forgets:** FULL night-4 A′ ≤ 2/16.
- **F2 the rule did it:** at least 28/32 A′ episodes retired at the night-2 onset, AND block-1 gain at the end of night 4 ≤ 0.15.
- **F3 not global:** C(FULL) ≥ C(H0) − 1/8; identity within 1 item of H0; floor(FULL) ≤ floor(H0) + 1/8.

**GO lines:**
- **F4 use protects:** V(FULL) − V(NU) ≥ 3/8, AND the block-2 target at the night-4 onset is ≥ 0.5 on FULL and < 0.5 on NU.
- **S1:** A1(R@80) − A1(X@80) ≥ 3, AND r_enc ≥ 2.
- **S2:** R − T ≥ 3.
- **S3:** R − FR ≥ 3.
- **S4:** block-1 target on R ≥ 0.5.
- **S5:** C, D and U at s=240: R ≥ X − 1/8, floor(R) ≤ floor(X) + 1/8.
- **T1 (A2 transfer):** report-only, so GO+T as in RGR.

**KILL:**
- **K6:** target ≥ 0.5 on NR or FR.
- **K7:** block-1 target ≥ 0.5 on any FULL trunk night 2-4.
- **KF:** F1 false while F2 is true.
- **KS:** S1 ≤ 1 on both seeds while F1 holds.

**Verdict order:** VOID → STOP → KILL → GO (F1-F4, S1-S5, on both seeds) → OTHERWISE.

### Predictions (not bars)
- F1 and F2 hold, with A′ at about 0-2/16.
- B′ is forgotten along with A′. This is report-only: prerequisite (b), sparse allocation, is missing.
- F4 holds by shared fate: V is never re-told but survives because U's re-telling raises block 2.
- S1, S2 and S4 reproduce the RGR dev read (about 5/8 against 0), because recognition raises block 1 to 1.
- The risk is S3 on a seed where the donor block is strong (the seed-8 pattern).

### What a KILL would mean
Each is a verdict on this method, not on the capability.
- **KF:** A′ is still expressed outside block 1, through copies or generalisation. Next: a per-block Δ read on A′.
- **KS:** with the other blocks decayed, a reinstated block no longer gives savings. Check prerequisite (c), stable inputs.
- **K6 or K7:** scoring only used episodes is not content-selective. Next: per-episode novelty normalisation.

### Owner decisions
1. **Half-life of 1 day.** Anything not re-heard fades in about 3 days. This is fine for Step 0, but a life default needs a slower or use-graded half-life (for example, doubling with each recognition, a spacing rule). Decide before any default flip.
2. **Block-level selectivity only.** B′ shares A′'s fate. Can a block-level GO count toward 12-14?
3. **Consolidation retirement is a judge addition.** None of the three designs proposed it. It cuts the replay diet to the current day plus permanent and recalled episodes.
4. **Timing.** Six seeds (42/43/44/100/101/102) add about 6 GPU-h, so 12-14 is at risk.