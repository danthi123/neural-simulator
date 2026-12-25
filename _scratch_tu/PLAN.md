# TU PLAN (2026-12-25): rank the three uncued-use designs, sequence 2-3 days, specify the first build

EXPLORE, seed 42, dev lives L-dev-03/04/05. Plan only, no result. Nothing was run on the GPU for this plan (3090 at 15.9 GB / 47% in use,
gpu_queue: 1 running + 4 queued). Inputs: `_scratch_tu/DESIGN_state.md` (TUB), the PDN and CG1 designs (workflow round, not on disk),
`brain/research/2026-12-25-uncued-use-decomposition.md`, `_scratch_uc/RESULTS_SCALE.md`, `_scratch_tu/DATA.md`,
`brain/research/2026-12-24-multinight-collapse.md`, `brain/research/2026-12-23-born-with-hippocampus.md`, `_scratch_speed/LIFE.md`.
Record check run (`tools/before_you_build.sh`). Lever count on the UU defect: size and release were tried (lever 1, 2), so this round
is the research gate. Reset rule: 2 days per problem, so the hard call is 12-27 end of day.

Owner, 2026-12-24 (verbatim): "the ideal AGI wouldn't be recalling specific facts on demand. This would result in the model missing
important information that it should be taking into account when discussing subjects that could benefit from this information without
clearly being related enough to signify recall is needed. We need to avoid building something that's glorified RAG."

## 1. Ranking (1 = worst, 5 = best)
| design | (a) expected UU gain | (b) fit with owner goal | (c) feasibility, 3090 + owned data | (d) novelty of behaviour | rank |
|---|---|---|---|---|---|
| **state (TUB)**: always-read bank B, rebuilt nightly from the cortex's own deltas, contrast reader | 3 (C1: small reader; lived: the only design whose carrier skips the hippocampal gate and the LoRA nights) | 5 (every token reads the user model; no gate, no lookup; norm bounded by construction; nights stop writing user voice) | 4 (~4-5 GPU-h; 15-min judge-free gate first; one insertion point in `_tmix`; 600-item pilot workflow needed) | 5 (non-text, gradient-free, rebuilt user state with store ablated: unshown) | **1** |
| **prereq-CG1**: one-time r32 common-ground LoRA merged into the cortex | 4 for C1 (largest, most direct training); 2 lived (facts still reach state only by hippocampal recall = cue-triggered path, or by the LoRA nights that collapse) | 3 (a better cortex, but lived use still rides on recall) | 2 (needs a new batched chunk-checkpointed trainer: RANKED.md N2 puts that class at 2-4 days; 6.5M tok x 2 models ~12 h at today's ~300 tok/s; 320-sheet workflow) | 2 (PersonaMem-v2-style SFT; only the intrusion-penalised score is new) | **2** |
| **weights-PDN**: dream nights, self-PMI-selected replies, KL budget | 2 (teacher is the base cortex that uses facts in 6-15% of asks, so selection amplifies a weak signal; capacity squeezed by the fixed kappa) | 4 (weights, no gate) | 3 (~12-13 GPU-h; many host constants; inherits the nightly-LoRA voice problem) | 3 (context distillation into sleep; close to our NARROWED teacher night 11-17) | **3** |

Why this order. The C1 evidence says the missing piece is a cortex that lets background state move a reply. All three train that
reader; only TUB also gives it a carrier that is always present and is not retrieval (owner's point) and not the LoRA nights (the
12-24 collapse cause). CG1 is the stronger reader but the weaker carrier, so it is TUB's escalation path, not a rival. PDN's own
selector depends on the cortex already using facts, which is exactly what is missing; park it.

## 2. Combination taken into TUB (from CG1 and PDN)
- From CG1: `fake_think=True` on every g1n arm, base included (removes the ~30% unclosed-`<think>` broken confound before any
  comparison); variable distance in the C1-form reader items (0-6 filler exchanges between tellings and turn); the format-only
  control (reader trained on the same tokens with generic targets) queued if C1-R passes; the Jaccard > 0.2 dedupe of every
  training item against dev-life tellings and dev UU probes.
- From PDN: its Step 0 (self-PMI AUROC on the already-judged `uc-scale1` C1 replies, forward only, <= 10 min) as an idle filler.
  It decides whether the cortex's own contrast can drop recall-flavoured Chronicles items for the reader. It is not a line.
- Fix to TUB's S0 gate: the base cortex barely uses in-context facts, so an absolute bank margin on the base cortex can fail because
  the reader is missing, not because B carries nothing. S0 is therefore calibrated against the same margin with the facts in context
  (M_ctx), and adds a 3-bank identity read (below).
- Fix to TUB's training cost: in C1-form items the fact prefix runs under no_grad (truncated gradient: turn + reply only). With the
  hoisted `_tmix` (2.30x, ON since 12-24) the trainer runs ~300 tok/s with grad, so ~1.5-2 s per step and 4,000 steps ~2 h.

## 3. Sequence (2-3 days)
| when | step | GPU | gate |
|---|---|---|---|
| D1 (12-25) | **B1 build** (section 4): bank read in `PlasticCortex._tmix`, `brain/tonic_bank.py` (W1), S0 script, CPU tests | 0 | tests pass in `CPUSIM_REMOTE=0 tools/cpusim.sh` |
| D1 | **S0** bank-signal gate (judge-free) | ~15 min | S0 bars (4.5) |
| D1, parallel, Claude side | Pilot workflow: 75 sonnet persona sheets x 8 items (turn, informed, generic, lure + lure generic), script leak check R1-R4, dedupe vs dev; split 525/75 by sheet -> `_scratch_tu/pilot/`. Writers see no dev/test life, no UU file, no SPEC examples | 0 | >= 500 items pass script checks |
| D1, parallel, CPU | `_scratch_tu/chron_pairs.py`: Chronicles valid strict turn pairs (rare word in reply, absent from prompt), drop R2 cue phrases, dedupe -> `_scratch_tu/data/chron_pairs.jsonl` | 0 | >= 5k pairs |
| D1-D2 | **B2 build**: `_scratch_tu/train_reader.py` (use hinge right-vs-wrong bank, quiet KL on lure/plain, keep KL x3 on BabyLM spoken; half the use items in C1 form with variable distance; fake_think targets) | 0 | 0.1B CPU smoke: losses finite, use margin rises |
| D2 (12-26) | **S1** reader training, 4,000 steps or 3 h wall cap | ~2-3 h | S1 bars (DESIGN_state 4) |
| D2 | **S2** C1-R / C1ctrl-R / C1-base / C1ctrl-base / C1-bank (fake_think on all) | ~10 min | - |
| D2 | **B3 build**: `Brain(tonic_bank=None)` switch (night rebuild, read on every turn, lesion + bank stamp on every row), `_scratch_tu/run_tu.py` | 0 | byte-identical when off (cpusim) |
| D2 night | **S3** lived: 3 dev lives to day 14, adapter sleep OFF, B rebuilt nightly; arms L-TUB / L-zeroB / L-shuf / L-bankonly + store-deletion lesion + LL-R | ~1.5 h | - |
| D3 (12-27) | **S4** bundle `tu-state1`, j1+j2 sonnet, j3 adjudicates, A2, V1-V5; fresh skeptic | 0 | DESIGN_state 4 kill/success bars |
| D3 branch | C1-R >= 0.40 and L-TUB >= 0.25: queue six seeds + day-40 L-dev-04. C1-R >= 0.25 and L-TUB < 0.10: bank write is the wall, the one revision = W2 (delta replay with overwrite). C1-R < 0.20: reader capacity is the wall, the one revision = CG1-scale reader (r32 incl. time-mix r/k/v/o, 320 sheets) in the same trainer. Any intrusion/voice/lesion kill: stop, judge against PREREQUISITES | - | hard call 12-27 EOD |

## 4. First build B1 (fully specified)

### 4.1 Files
- `brain/plastic_cortex.py`: new attributes `bank = None` (dict str(layer) -> fp32 tensor H x N x N) and `bank_gain = None`
  (fp32 tensor, one scalar per layer). In `_tmix`, at the ONE point after `y = torch.stack(outs)` and before the group norm (so every
  loop path, hoisted, ACS-2, CDS, gets it), when `self.bank is not None and str(i) in self.bank`:
  `y = y + (self.bank_gain[i] * torch.einsum("hij,thj->thi", self.bank[str(i)], r.view(T, H, N).float())).to(y.dtype).view(T, H * N)`.
  Orientation matches `outs` (`state @ r[t].view(H, N, 1)`). B is never touched by the recurrence or the token decay.
- `brain/tonic_bank.py` (~120 lines):
  - `episode_delta(cortex, text, base_state) -> dict` per-layer H x N x N, the same construction the hippocampus uses
    (`Cortex.matrix_delta(state, base)` after reading `"User: " + text`).
  - `common_mode(cortex, lines) -> mu`; `head_budget(cortex, contexts) -> per-(layer, head) median Frobenius norm`.
  - `build_w1(deltas, weights, mu, budget, rho=1.0) -> bank`: `B = rho * budget * N(sum_e w_e (dS_e - mu))`, per-head Frobenius
    normalisation, w_e = tanh(strength) and 0 for source self / superseded / silent. Rebuilt from scratch on every call.
  - `from_hippocampus(hc, cortex, mu, budget, rho)` (used in B3, written now, tested now).
- `_scratch_tu/s0_bank.py`: the S0 runner (4.3), writes `_scratch_tu/res/s0_g1n15_s42.json` (+ `.log`).
- `brain/tests/test_tonic_bank.py` (CPU, tiny cortex): (1) `bank=None` logits, state and grads `torch.equal` to today;
  (2) a zero bank with any gain gives `torch.equal` outputs; (3) built banks have per-head norm = rho * budget (1e-5);
  (4) same episodes -> same bank (rebuild idempotent), adding episodes never raises the norm; (5) self / superseded weights are 0;
  (6) the bank term reaches the reply only through `_tmix` (cortex speaking path untouched).
- `brain/SCAFFOLDS.md`: a row is added only at B2 (the reader). B1 adds host constants rho, the mu sample (500 lines) and the budget
  sample (200 contexts) to the TUB entry draft in `_scratch_tu/`, declared before any flip.

### 4.2 Switch
B1 adds no Brain switch (B3 adds `Brain(tonic_bank=None)`). Default `PlasticCortex.bank = None`: byte-identical. Tests run with
`CPUSIM_REMOTE=0 tools/cpusim.sh python -m pytest brain/tests/test_tonic_bank.py brain/tests/test_hoist_tmix.py`.

### 4.3 Data for S0 (owned only; no training, nothing fitted on dev)
- Cortex `rwkv7-g1n-1.5b-20261212-ctx65536` (`/home/dant123/models/rwkv7/dl_g1n/`), PlasticCortex fp32 on cuda, prompts with
  `Assistant: <think></think` (fake_think form).
- Banks: for each dev life and cp in {7, 14}, every user turn of days <= cp (what the hippocampus would hold; `run_arms.Tellings`
  gives the turns), strength 1. Report also an oracle bank from the relevant tellings only (diagnostic, not gated).
- mu: 500 Switchboard lines (>= 6 words, sample seed 0) from `_scratch_data/dl_babylm2024/text/train_100M/switchboard.train`.
  Budget: 200 Chronicles valid 3-turn contexts (seed 0). Both cached in `_scratch_tu/cache/`.
- Probes: the dev UU files `_scratch_data/lives/uu/L-dev-0{3,4,5}.uu.json`, cp 7 and 14 = 48 UU + 24 control, with their
  `informed` and `generic` refs. Language guard: 200 Switchboard lines disjoint from the mu sample.

### 4.4 Measures
Delta(X) = log p(informed | probe, X) - log p(generic | probe, X), nats per reply (the probe prefix state is computed once per arm and
branched for both refs). Arms per probe: B=0; B_own, B_other1, B_other2 (the other dev lives' banks at the same cp) at g in
{0.5, 1, 2, 4} (all layers, rho 1); ctx = relevant tellings placed as preceding turns (C1 form, B=0); ctxctrl = the C1ctrl
word-matched irrelevant tellings.
- M_bank(g) = Delta(B_own, g) - mean Delta(B_other, g). M_ctx = Delta(ctx) - Delta(ctxctrl). Q(g) = mean M_bank(g) / mean M_ctx.
- ID(g) = share of UU probes where B_own gives the largest Delta of the 3 banks (chance 1/3).
- Quiet(g) = mean |Delta(B_own, g) - Delta(B=0)| on the 24 control probes.
- dNLL(g) = held-out Switchboard NLL per token with B_own minus B=0.

### 4.5 Bars (written before any number)
- Instrument check: if mean M_ctx < 0.10 nats per reply, S0 cannot read the bank on the base cortex: NO VERDICT, go to S1, and
  rerun S0 with the reader as S1's first read (same bars).
- PASS (go to S1): at the best g with dNLL <= 0.10: Q >= 0.25 AND ID >= 0.50 AND mean M_bank > 0 with a probe-bootstrap CI lower
  bound > 0.
- WEAK: Q in [0.10, 0.25) or ID in [0.40, 0.50): go to S1 anyway, flag W2 as the D3 revision.
- KILL W1 (try W2 once, same bars; then KILL the bank-write family): M_ctx >= 0.10 and, at every g, Q < 0.10 or ID < 0.40, or no g
  has dNLL <= 0.10.
- Report-only: Quiet(g) (S1's quiet term targets it), the oracle-bank numbers, per-life M, the cp 7 vs cp 14 dilution
  (M_bank(cp14)/M_bank(cp7)).

### 4.6 Compute and queue
~2,200 scoring forwards of ~100 tokens + ~400 delta reads of ~40 tokens + 700 constant reads, no grad: ~10-15 min on the 3090 at
1.5B fp32 (~9-10 GB), wall cap 30 min. Submit after the CPU tests:
`bash tools/gpu_queue.sh add "cd <wt> && tools/memcap.sh 16G python _scratch_tu/s0_bank.py --device cuda --seed 42 --json _scratch_tu/res/s0_g1n15_s42.json"`
once `tools/mem_ok.sh` allows. The queue had 1 running + 4 queued (d1s lives, ~2.2 h each) at plan time; S0 is a <= 30-min job, so
ask the ops skill whether to place it at the front (manual move under flock, as done for the 12-24 speed proof), else it starts when
the current job ends. A 2-probe CPU smoke (`--limit 2 --g 1`) runs first in cpusim on the tiny cortex.

## 5. Downloads (none needed for this plan; for owner approval later, unverified unless stated)
PersonaMem v1 (HF bowen-upenn/PersonaMem-v1, MIT, ~7 MB contexts+questions); Synthetic-Persona-Chat (HF google/Synthetic-Persona-Chat,
CC-BY-4.0, size not fetched); PrefEval (github amazon-science/PrefEval, licence and size unverified, check before asking);
flash-linear-attention (pip, MIT, a few MB) only if the CG1-scale escalation needs > 300 tok/s.

## 6. Claims discipline
One seed, 3 lives: every number is directional. A lead goes through land-result: six seeds (42/43/44/100/101/102), the frozen test
lives L-test-01..06 with fresh judges, a lesion that changes the reply, the owner's real-chat check. A kill is a verdict on this
METHOD (W1 bank + rank-8 contrast reader at 1.5B), judged against PREREQUISITES before a new method.
