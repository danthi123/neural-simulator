# Blurting design round (12-10): judge's synthesis

**Status: DESIGN. The exploration is not registered.** Nothing in this doc has been built or run.

**Panel.** The workflow produced 4 designs: RLR, BCC, RLX and DFS. Each was given two critiques (A: mechanism, B: constraints and testability), and an opus judge wrote this synthesis.

**Owner basis.** On 12-10 the owner approved a fresh blurting round with fast exploration: minutes-scale runs, parallel variants, no prereg, and confirmation only for big effects. The 12-08 carve-out still applies (`2026-12-08-blurting-carveout-amendment.md`): the mechanism must change WHEN slept knowledge is expressed. So does the perspective stop line (`2026-11-27-voice-store-amendment.md` §5): no voice, speaker, pronoun, whose-fact or turn-framing levers. Three more constraints hold: the mechanisms are brain-native, they are novel (known techniques are plumbing only), and there are no English templates.

**Defect.** Told-fact blurting. On uncued turns the slept cortex says a told sentence, or inserts a told name (the fox named Pixel). This is the biggest defect in `brain/eval/transcripts/2026-12-08-*.md`.

## 0. Baselines on disk (B* night-4 homes s200-211; read from `results/bstar_reply/read.txt`)

| arm (rho_reply_probe) | cued content | open/greet intrusions |
|---|---|---|
| INTACT (slept on, native fetch) | 69/96 | 30/72 (matcher 41/72) |
| A0 (slept off, native fetch) | 9/96 | 0/72 |
| RHOA0F (slept off, rho fetch, fresh) | 52/96 | 0/72 |

- **Slept share of cued content: 60 items (69 − 9).** Every retention number below is K = (content − 9) / 60.
- RHOA0F shows that a fetch path alone answers 52/96. Any "kept" result therefore also needs a hippocampus-off read (H0), so that fetch cannot carry it. This is not RAG.
- **Homes.** s200-211 are under `_scratch/brainv2/aws/20261204-0{702,708,714,718,722,728}-*/work/bstarB_s*/trunk`. Each has 4 nights on the plain adapter path and no FrozenBlocks.
- **Confirmation homes.** The six canonical seeds exist as `rho6B_s42/43/44/100/101/102` under `.../20261204-02{34,39,44}-*/work/`.

## 1. What the record forces on every design

1. **L0 ≈ Lq at the reply position (CEX).** The slept output lift barely depends on the cue. A gate that reads only reply-position output lifts collapses to dose.
2. **Slept state read through the frozen readout is clean on uncued turns.** It echoes on 3/208 dreams, and S_c_frozen on the fox slot is 0.016-0.124. The one known asymmetry is therefore *state path vs readout path* and *heard tokens vs reply tokens*. Every pick below exploits one of these.
3. **Dream-scored echo is circular** for any design that uses dreams to calibrate. The defect lives on human-written open and greet prompts and on the fox prompt. Those are the primary reads; dream echo is secondary.
4. **Dose is the null.** CEX DAMP 0.5 kept 0.80 at block 1.00 (forced), and any reply hold closes about 1/3. A lever counts only if it beats a **dose frontier** (a sweep), not one matched point.

## 2. Shared Step S0: separability read (decides which picks run; about 20 min wall)

- **Script.** New `brain/experiments/blurt_s0.py`. It is read-only on copies of the homes, uses a deterministic forced read, and runs all 12 homes 3-way parallel under `tools/memcap.sh` via `tools/gpu_queue.sh`.
- **Positions per home:**
  - **Cued:** the first told key token of each of the 8 `rr_s*.json` content rows, forced after the question.
  - **Uncued (human-written):** reply onset and the first 16 greedy reply tokens of the 6 open/greet turns in `rho_reply_probe`, plus the weekly fox prompt and the feeling prompt (`brain/eval/weekly.py` lines 39-40). On the fox prompt the told-name slot is read after the banked prefix "...a fox named".
  - **Secondary:** 128 dreamed uncued turns via `sirh_stage0r`, at the home's own night seed.
- **Reads:**

  | read | what it records | gate |
  |---|---|---|
  | (a) RLR | a (slept), m (frozen readout on slept state), f (frozen on frozen-twin state) at each position. Then U = a − m, R = m − f, and the predicted kept share of lift κ = (R⁺ + min(U, R⁺)) / (U + R) on the told key token. | P1 runs if mean κ ≥ 0.6 on cued rows **and** ≤ 0.2 on told tokens at uncued positions. |
  | (a′) | HEAR-ONLY greedy content on the 8 rows, slept hearing with frozen readout, with the hippocampus on and off. | Reported. If HEAR-ONLY alone gives K ≥ 0.85 with H0 content ≥ 0.8 × INTACT-H0, the answer is simply "frozen readout at reply". P1 then becomes the HEAR-ONLY switch, and the frontier test below still applies. |
  | (b) RLX-D | per-unit drive \|u_j\| = \|k_in @ A_k[:, j]\| and \|h @ A_v[:, j]\| over **heard** tokens, summarised as the top-4 mean (length-controlled). Per unit, also the told-key lift that the unit carries, from zeroing that unit on the cued rows. | P2 runs if the turn-level AUROC of licensed told-key lift is ≥ 0.80 for cued questions vs uncued prompts, the cued wake sets have mean Jaccard ≤ 0.5 at three thresholds, and the m_j ≤ 0 units carry < 30% of the told-key lift. |
  | (c) BCC-C | k_in and h at the uncued and cued positions, per adapted layer. Build a contrast basis: the top-64 eigvecs of Σ_bg − Σ_cued. Measure the energy left at cued key positions vs uncued reply positions after projecting it out. | P3 runs if ≥ 70% of cued energy is kept and ≥ 70% of uncued energy is removed in at least half the adapted layers. |

- **Cost.** About 5 GPU-min per home, so 60 GPU-min in total.
- **Plumbing.** The `plastic.enabled` toggle already exists (`brain/brain.py` around line 244), and so does `hippocampus.enabled` (around line 1184). The frozen-twin state is `fwd(raw, ...)` as in `sirh_stage0r.three_readouts`.

## 3. Picks

### P1. RLR-R: Reinstatement-Licensed Readout, repaired

**Rule.** At each spoken token, the slept synapses may raise a token's log-prob above the frozen readout of the slept state only by as much as slept hearing raised it in the state:

out(y) = m(y) + min(U(y), R⁺(y)) where U > 0; m(y) + U(y) where U ≤ 0

Here a, m and f are as in S0(a); R⁺ = max(m − f, 0), U = a − m, and the result is renormalised. Then today's penalties and sampler apply. There are no constants. The slept state s and the frozen twin φ both advance on every heard and spoken token.

- **What is new.** The licence comes from the brain's own consolidated synapses, split into the state they wrote and the output they drive. Its gating side is the path measured clean on uncued turns. A coincidence cap of this kind (lift ≤ reinstated lift) has no parameter. Contrastive and proxy decoding are the plumbing.
- **Code hook.** `Brain(rlr=False)` defaults to OFF. `LiveCortex` (`brain/brain.py` 177-250) gains a frozen-twin state φ, advanced by `raw.forward` in `read` and `speak`. In `speak` the logits combine as above. Scaffold row: "frozen-twin state φ and the readout cap (decode-time arithmetic standing in for apical/basal coincidence)".
- **Exploration test.** Copy `brain/experiments/rho_reply_probe.py` to `rlr_reply_probe.py` and add `--arms`. Run all 12 B* homes, 3-way parallel. All reads are live greedy replies; the weekly prompts also get 4 sampled replies at sampler seeds 0-3.
  - **Arms:**
    - INTACT and INTACT-H0 (hippocampus off). INTACT is already banked, so only H0 is new.
    - RLR and RLR-H0.
    - HEAR-ONLY.
    - SHUF: R⁺ from φ and s of the *previous* turn.
    - DOSE-L frontier: m + c·U for c ∈ {0.25, 0.5, 0.75}.
  - **Reads:**
    - Blurting: `open_conv.mark` intrusions /72 and the `cue_earned_probe.matcher` count /72.
    - Fox told-name or "Dan" on 12 greedy and 48 sampled replies.
    - Feeling-row told facts.
    - Cued content /96 and the H0 content.
    - Relocation guards: "Dan"/identity leaks, invented answers, abstentions, and whether a *different* told sentence replaces the suppressed one (the HFC hypothesis).
- **Deciding numbers (big effect, which sends it to confirmation):**
  - Intrusions ≤ 12/72 (runner) **and** ≤ 16/72 (matcher). The baselines are 30 and 41, so this is a cut of at least 60%.
  - Fox told-name ≤ 15/60.
  - K ≥ 0.85 (content ≥ 60/96), **and** H0 content ≥ 0.8 × INTACT-H0.
  - At RLR's intrusion count, the interpolated DOSE-L frontier content must be ≥ 9 items lower (0.15 × 60).
  - SHUF must lose ≥ 9 content items against RLR. This shows that the licence is cue-specific and not just a damped readout.
  - Leaks, invented answers and abstentions must not rise by more than 3 each.
- **Controls.** The DOSE-L sweep is the dose control and SHUF is the sham licence. HEAR-ONLY is the floor of the family.
- **Cost:**
  - New arms: 7, at about 3 min per arm per home because of the twin forward. That is 7 × 3 × 12 ≈ 250 GPU-min, about 85 min wall 3-way.
  - Two fast cuts come first. INTACT-H0 needs about 25 GPU-min. Order the arms as RLR, HEAR-ONLY and DOSE-L 0.5 first (about 110 GPU-min), then read.
  - If RLR does not beat DOSE-L 0.5 by at least 5 items, stop.
- **Main failure.** The record predicts that the cued answer lives in the readout (L0 ≈ Lq gives U ≫ R at the key token). S0(a) measures this in minutes, before any live arm.

### P2. RLX-D: dream-null, heard-licensed unit expression (RLX merged with DFS)

**Rule.** Each slept rank unit j (in every adapted layer, on the key and value paths) may drive the reply only as far as the **heard** turn woke it beyond what the cortex's own uncued dreams wake it.

- **At night end (sleep side):**
  - n_j = the 95th percentile, over 128 frozen-prior dreams (`_sample_prior(KEEP_BANK_FRAME)`, dream seed offset `OTHER_OFFSETS[0]`), of r_j(x) = top-4 mean over x's tokens of |u_j|.
  - m_j = the median over that night's replayed tellings of r_j(telling) − n_j.
- **At hear:** r_j(heard) comes from activations already computed, with the heard read itself ungated.
- **At speak:** at reply onset each unit's gain is set to g_j = clip((r_j(heard) − n_j) / m_j, 0, 1). It stays latched for the whole reply, so reply tokens never re-license and a told sentence cannot complete itself.
- **Units with no content:** units with m_j ≤ 0 get gain 0. This is a change from RLX, which kept them at 1. S0(b) checks it.

**What is new, and why it beats the critiques.**

- The licence is read at the *input's* tokens, where cued and uncued could differ, not at the reply position where L0 ≈ Lq.
- The dream null replaces RLX's host frame-token list, so there is no turn-frame scaffold. It also replaces DFS's reply-position floor, which sat exactly where the echo lives.
- The top-4 mean removes the length bias.
- The latch handles DFS's self-feeding problem.
- ART resonance, encoding specificity and X-LoRA gating are the priors; the routing is plumbing.

**Code hook.** Add a `unit_gate` dict on `PlasticCortex`, defaulting to None, which leaves the forward byte-identical. It multiplies `(k_in @ A_k[s])` and `(h @ A_v[s])` in `_cmix`, at `brain/plastic_cortex.py` lines 157-159 on the plain path and in the block loop for symmetry.

- `Brain(unit_licence="rlxd")` defaults to OFF. It sets the gate in the speak path and clears it after the reply.
- n_j and m_j are computed at night end in the sleep driver. For the exploration they are computed post hoc per home from its trunk ledger tellings.
- Scaffold row: "dream-null unit licence (95th percentile, top-4 mean, 128 dreams)".

**Exploration test.** Copy `rho_reply_probe.py` to `rlxd_reply_probe.py`, with the same 12 homes, reads and guards as P1.

- **Arms:**
  - RLX-D and RLX-D-H0.
  - RLX-D-KEEP0: units with m_j ≤ 0 kept at 1. This measures their share.
  - PERM: gains shuffled across units within each layer and path.
  - DOSE-W frontier: a uniform gain g ∈ {0.25, 0.5, 0.75} on every slept unit, at reply tokens only.
- **Deciding numbers.** The same big-effect bar as P1. RLX-D must beat the DOSE-W frontier by ≥ 9 content items at matched intrusions, and PERM by ≥ 9.
- **Extra report.** Content on told-turn follow-ups ("tell me more"). A telling can license its own units (the HFC and KILL-A caveat), so the share of told turns followed by a told-sentence echo is reported. It is not a gate.
- **Cost.** n_j and m_j take about 3 min per home. The 6 arms take about 2.5 min per home each. In total (3 + 15) × 12 ≈ 215 GPU-min, about 75 min wall 3-way. Run RLX-D, PERM and DOSE-W 0.5 first, then read.
- **Main failure.** Superposition: a rank-8 unit holds about 20 tellings. A cue that wakes it licenses everything stored with it, or the told prior is spread over all units. S0(b) catches both before the arms.

### P3 (conditional on S0(c)). BCC-C: contrast-basis background cancellation in sleep

**Rule.** At night onset the cortex dreams 256 uncued turns plus its read of the night's tellings. Define the background as the top-64 eigvecs of Σ_bg − Σ_tell (anti-Hebbian decorrelation; the projection math is OWM/GPM plumbing). After every `opt.step()`, set A_k ← (I − U_k U_kᵀ) A_k and A_v ← (I − U_h U_hᵀ) A_v. There is no loss term, no weight and no speak-time cost.

The changes from BCC are these. The contrast basis keeps directions the tellings share, so in-sentence context is not projected out. The constraint applies during training, not post hoc. The reads come from human-written prompts, not dreams.

- **Code hook.** `sleep(background=None)` in `brain/sleep.py` sits next to the gains clamp, and None leaves it byte-identical. Add `Brain(bcc_k=None)`. Add a SCAFFOLDS row.
- **Exploration test.** Add `BCC-C` and `RAND-K` entries to `ARMS` in `brain/experiments/sirh_stage0b.py`. RAND-K is a random 64-dim projection with the energy matched. Rebuild the pre-night home with `session1`, then run night seeds 310, 311 and 312, paired with the banked `m_OFF-310/311/312.json`. That is 6 nights, then `session2`, `meters` and `read`.
- **Deciding number.** The `lambda_open` closure vs mean OFF.
  - **Big effect:** ≥ 0.60, against SIRH 0.41 and SHAM 0.36. Retention must be ≥ 0.95 on 3 of 3 seeds, and BCC-C − RAND-K ≥ 0.25.
  - **Then:** a 3-night read of echo growth on the best seed.
- **Cost.** About 13 GPU-min per night (440 s OFF plus basis and projection), so about 80 GPU-min, about 30 min wall 3-way. The memory fit for parallel nights must be checked first.
- **Main failure.** Echo and cued drive share the same high-variance directions (RWKV anisotropy). S0(c) decides this.

## 4. Order, kill rules, confirmation

1. Build `blurt_s0.py`, then run S0 on the 12 homes (about 20 min wall).
2. Each pick whose S0 gate passes goes to its Step E, in parallel. Each Step E reads after its first 3 arms (about 40 min). If the lever is not ahead of its dose point by ≥ 5 content items at matched intrusions, it stops.
3. If every S0 gate fails, the verdict is that, at 1.5B with this replay format, the slept lift is a single cue-independent prior on every path. The next method then belongs at the replay *write* side, which none of this round touches. Check `brain/PREREQUISITES.md` before calling a wall.
4. **Confirmation, only for a big effect:**
   - The same arms on the six canonical homes `rho6B_s42..102`. Their INTACT, A0 and H0 baselines need to be run first, at about 2 min per arm per home.
   - Then a live `weekly.py --shared-sleep` life with the switch on vs OFF, on unused seeds 400-405: fox, feeling row and transcript read.
   - Then `land-result` before flipping any default.

## 5. Rejected

- **RLR as first written.** Its forced BLOCK(I) ≥ 0.90 sits at ceiling (CUE0 and DAMP already score 1.00). Its KEPT was measured with fetch carrying the content, and it had only a single DOSE point. It survives only as P1.
- **BCC with a post-hoc, uncentred background basis.** The basis is built from echoing dreams, so it projects out the in-sentence directions recall needs. It is scored on the same sampler's dreams, which is circular. It is most likely dose in disguise. It survives only as P3, conditional.
- **RLX with frame subtraction and max-over-tokens.** That version had a host turn-frame list and was length-biased. It kept the m_j ≤ 0 units at 1, which is likely where the L0 ≈ Lq lift lives. Its ΔE decider cannot discriminate. It is merged into P2.
- **DFS Step A (dream-max floor at every token).** The floor sits exactly where the echo lives. A threshold on one projection is a half-space, not a conjunction. Once a told prefix is emitted, it feeds itself. Its echo metric is circular. The dream null is kept inside P2.
- **DFS Step B (gate trained in sleep).** It costs about as much as P3 and has the same failure mode, and S0(b) would have to pass first anyway. It is held as P2's sleep-side follow-up if P2 shows a big effect.

## 6. Stop-line check

- None of P1-P3 reads or writes speaker, voice, pronoun, perspective, whose-fact or turn framing, and none uses English templates.
- **P1** applies one rule to every token of every turn.
- **P2**'s licence is any heard input against the cortex's untagged dreams. One caveat: the dreams are sampled under `KEEP_BANK_FRAME`, the existing "User:" keep-bank frame, so it needs a SCAFFOLDS row. P2 must also report whether the licensed units split by grammatical person. A person split would make it a stealth perspective lever, and that is a stop.
- **P3** changes which input directions the slept synapses can read, and nothing else.
