# Capability: Episodic recall
# Record: brain/research/2026-12-11-next-arc-design-round.md

# Blurting research round 2 (12-13): ledger, literature, three designs, pick

Read-only round: no brain/ code edited, no GPU used. Source key, all under `brain/`: [LS] research/2026-12-03-echo-lesion-split.md,
[RR] research/2026-12-03-research-round-echo-store.md, [IR] research/2026-12-04-intrusion-research-round.md, [CEX]
research/2026-12-04-cue-earned-expression-prereg.md, [BL] research/2026-12-08-blurting-lever-prereg.md, [CO]
research/2026-12-08-carryover-research-round.md, [DR] research/2026-12-10-blurting-design-round.md, [WS]
research/2026-12-10-blurting-write-side-round.md, [NA] research/2026-12-11-next-arc-design-round.md, [EA]
research/2026-12-13-echo-attractor-design-round.md, [BSH] research/2026-12-13-bsh-meter-result.md, [ER]
research/2026-12-13-erm-r-plumbing-0b-prereg.md, [S0] experiments/results/blurt_s0/POOLED_READ.txt, [CDS]
experiments/results/cds_step0/READ.txt, [LCN] experiments/results/lcn_b1/READ.txt. Priors and costs for the three new designs
are this round's own estimates (design text and its skeptic); they are recorded here for the first time.

## 1. Ledger summary and established facts

The 14 blurting-family screens ([EA] §6), one line each:
1. Perspective, own_decay, carry_penalty, 2.9B: closed by the 11-27 stop line ([LS], Step 0 closed routes).
2. Lesion split: slept synapses off removes the echo 0/6 on 3 seeds; context-off keeps 3/5/3 of 6, hippocampus-off 6/6/2 ([LS]).
3. KILL-A `cue_response` gate: KILL, pooled AUROC 0.649; statements stir the store like questions ([LS]).
4. UCD, HFC, MSH, P2 keys, RSE, explore_release, HALF, REL (sleep): each stopped; the loop relocates to another told line ([RR], [IR]).
5. B*/oracle fetch/rho/switch/boundary: fetch right 51 vs 20 of 96, intrusions 29 vs 30; hippocampus is not the carrier ([IR]).
6. CEX slept-vs-frozen x cue-vs-null: KILL-0, BLOCK 0.91/KEPT 0.78 vs DAMP 1.00/0.80, dose not interaction ([CEX], Results).
7. IBC hold on user-side told tokens: draft rejected 12-08, perspective-adjacent (HANDOFF).
8. Owner/SB/selfmon/owner_recall/MASK: stopped or opt-in, MASK KILL-0; the own-name error is carry-over, not blurting ([CO] §0).
9. SIRH (the consumed sleep slot): closure 0.413/0.312 vs SHAM 0.362, gap 0.05 where 0.2 was needed ([BL], Stage 0b).
10. RLR, RLX-D, BCC-C: all FAIL; cued kappa 0.371 vs uncued 0.408, RLX-D AUROC 0.578, BCC-C 0/24 layers ([S0]).
11. CDS deposit-only time-mix synapses: STOP, person-bin share 0.193/0.214 vs position 0.093 ([CDS] addendum).
12. ERM (E+R): CLOSED, P vs U 0.679 (bar 0.80), erm_e P vs U 0.235 ([NA] §11).
13. LCN inquiry gate: premise refuted, no-fire preferred 6/11 (bar 60%) ([LCN]).
14. COIN dream-fan withhold: VOID, BLOCK(W) 0.222 vs FROZEN-FAN 0.414; AUROC 0.713 vs length-only 0.747 ([EA] §6).
In flight: erm_r (built, Step 0b unrun, prior about 35% [ER]); BSH meter INSTR-PASS n=1, 6/48 dreams at step 60, 14/48 at 300 ([BSH]).

Established facts. The slept adapters carry it: with them off, open and greet intrusions are 0/72 and 0/108 ([IR] §1). The
fetched episode is a fixed per-life hub unrelated to the echoed fact in 63/64 echo turns ([IR]). The frozen readout of the slept
state is clean (3/208 dreams echo; fox slot S_c_frozen 0.016-0.124, [DR] §1.2, [BL] Stage 0-R). The fox name is sleep-made, not
carry-over (F_c median 0.032, 12/12 homes, [BL] Stage 0-R). The lift is cue-independent at the reply position (cued 0.371 vs
uncued 0.408, [S0]). It needs a night and grows: night 1 names the fox Pixel in 15/18 lives, day 4 echoes 4-6 of 6 ([LS], [IR]).
39/64 echoes are verbatim told sentences ([IR]). Collapse is chaotic: s14 answers 14/58 probe rows with the ochre sentence, s14
at seed+1 does not collapse ([EA] §1, [BSH]). Any frozen-readout hold at reply positions removes about 1/3 of the lift: the dose
floor ([BL] Stage 0b). Token length alone separates P from T at 0.904 ([NA] §11). R separates P vs U at 0.853 but P vs T only
0.145 ([NA] §11). Slept-off speaking loses content: HEAR-ONLY 0-3/8 vs INTACT 4-7/8 per home ([EA] §1). Missing prerequisites
that bear on blurting (PREREQUISITES.md): self/other tag, replay cue form, paraphrase-robust cue, learned abstention.

Reading: every gate so far read HOW MUCH the store is stirred, and each died on a measured confound (dose, length, person
tokens, statements). No lever has asked WHICH stored content is being pushed and whether the heard turn indexes it.

## 2. What the literature says (three sweeps; items marked unverified in the sweeps stay unverified)

Pattern: biology has no "do not say" tag at the store. Expression is decided by (a) cue-to-trace match selectivity, (b) a
frontal or hippocampal veto on mismatch, and (c) learned inhibitory traces beside the original. Our defect is the store alone.
Ranked for this substrate:
1. CA1 match/mismatch comparator + ACh pathway split (Lisman & Grace 2005 and Hasselmo ACh review, both verified; Duncan 2012
   unverified). Mismatch between direct input and stored stream suppresses feedback expression. Maps to a licence on the slept
   lift from agreement of heard index and covert content. Wake-side, no slot. The gate is plumbing (WISE, GRACE, kNN-LM
   confidence); the licence SIGNAL is the only non-plumbing part.
2. Orbitofrontal reality filtering (Schnider 2017, retrieved): "currently irrelevant memories" pass when the relation to now
   is not checked. Same comparator idea from the frontal side; needs a teacher non-occurrence signal. Gate is plumbing.
3. Anderson suppression routes (2015, 2025 review, retrieved): proactive entry gating vs reactive interruption; hippocampal
   inhibitory tone sets control efficacy. Steering/gain clamps are plumbing; the proactive/reactive split is not.
4. Encoding specificity, pattern separation, Brewin dual representation (unverified): intrusions are content traces with weak
   context binding. Root-fix direction, but sleep-side or architecture (sparse conjunctive keys); k-WTA itself is plumbing.
5. Cue overload / source monitoring (unverified): divisive normalisation by cue diagnosticity. Plumbing unless brain-made.
6. Schema-bound consolidation, overfitted-brain noisy replay (Hoel 2021, verified), downscaling, tagging, ripple selection:
   all sleep-side, all ML-plumbing (KL anchor, augmentation, weight decay, prioritised replay); need the second slot.
ML naming: priming spillover (Sun et al. 2025, arXiv 2504.09522, verified: low-prior keywords spill most), update-locality
failure (unconditional edits), copy attractors. Open in the literature: multi-night accumulation of edits, and gating an
adapter by a hippocampal familiarity or agreement signal in a frozen-cortex + episodic system.

## 3. The three designs and their skeptic verdicts

HPF, Heard-Primed Facilitation (wake). Per-FFN-neuron short-term efficacy on the slept `_cmix` delta: the heard turn's own
slept transmission above a dream null facilitates a neuron, speaking depletes it (Mongillo 2008 style). Skeptic: PARTLY. It is
RLX-D/erm_r at neuron grain plus depletion; its H-coloc premise is contradicted by cued 0.371 vs uncued 0.408 ([S0]) and RLX-D's
heard-blind carriers; the dream null is contaminated in collapsed homes; PC2 passes by construction; depletion is untested by a
teacher-forced Step 0; about 196k hand-set state variables stretch "cortex-scalar". Fixes: frame as a read-only H-coloc test,
paraphrased PC2, attractor-excluded null, chance-facilitation baseline, per-home kappa with sign and a lift floor, owner told
the slot reading is stretched. Honest PASS prior about 0.08.

ACS, Apical-Context Synapse (sleep). Each slept rank unit gets a sigmoid gate read bilinearly from the layer's RWKV matrix
state S, learned by sleep together with the content under the SIRH objective; claims the floor is a representability limit
of x_t. Skeptic: PARTLY; mechanism claim and slot case REFUTED as written. Replay opens the gate only on first-person told
statements, so the cheap contrast is told-frame vs dream, a frame lever under the 11-27 stop line; M1_S vs single-token x_t
is rigged (S carries history); statements are missing from the bars; Step 1 inherits SIRH's dose floor and the source-tag
NO-ENGAGEMENT precedent (dreams echo on only 3/208). Fixes: history-matched and bag-of-words baselines, T in PASS/KILL,
frame-only scrambled control, self-licensing read, no slot request from Step 0 alone. Prior about 10% Step 0, 3% overall.

CRL, Covert-Reinstatement Licensing (cross-system, wake). D = state(slept on) - state(slept off) at layers >= 1 is the
cortex's covert reinstatement; c_j indexes it over stored episode deltas; s_j is the layer-0 hippocampal similarity, lift-blind
by construction (`_cmix` cannot reach layer-0 state). Licence lambda = agreement of argmax c with the heard ranking; gain =
dream ECDF of lambda via `expr_gain`. Skeptic: PARTLY. If D is cue-independent, j* is the per-life hub and lambda collapses to
S0 lexical familiarity (known to fail on rewording); episode deltas encoded after a night carry lift (recency bias); P0 and PC-R
pass by construction; the host comparator is undeclared in SCAFFOLDS.md; the Stage-1 replay-fitted readout is a slot question.
Fixes: S0-only and oracle-j* baselines, shuffled-D control, re-encoded deltas, reworded-P as a bar, defined dream lambda,
statements of present facts, scaffold declaration. Prior S0a about 15%, S0b under 10%. The dream lambda gap is closed by the
code: `erm.calibrate` dreams carry their own sampled heard line `d["q"]` (brain/erm.py line 216ff), so lambda is defined there.

## 4. Ranking and pick

Score = progress on the weekly transcript if it passes (fox, feelings, attractor rows, keyed recall kept) x honest pass
probability / cost (GPU-h + build hours as one unit).
| Design | Progress if PASS | Honest pass | Cost | Slot | Score |
|---|---|---|---|---|---|
| CRL | high: fox, feelings, statements, attractor; keyed recall licensed by S0 rank | S0a 0.15, S0b < 0.10 | S0a 15 GPU-min + 3 h; S0b 35 GPU-min | none (Stage 1 separate) | best |
| HPF | medium: fox, feelings; attractor only via untested depletion | 0.08 | 50 GPU-min + 2 h | none, but per-neuron state stretches the ruling | second |
| ACS | highest in principle (root write fix) | 0.03 overall | 0.6 GPU-h Step 0, 1.5 GPU-h Step 1 | needs 2nd slot | last |
CRL wins because it is the only design whose signal is not another magnitude read (the class that failed 14 times), its
discriminating stage is the cheapest (S0a, 15 GPU-min), and its most likely failure (j* is a hub) is read first and cheaply,
and would itself be evidence for the write-side slot. HPF shares the R signal family with erm_r, so erm_r 0b also prices it.

PICK, conditional on erm_r Step 0b ([ER] bars):
- PASS-0b: erm_r proceeds to Step 1 and the six-seed confirm; that is the progress path. CRL S0a runs as a read only, with R as
  an extra baseline, because erm_r leaves statements and paraphrase out of scope ([NA] §8 items 6-7); CRL S0b only if S0a beats
  R on P vs T by >= 0.10. HPF is dropped (redundant with a passing R gate).
- BETWEEN: CRL S0a (section 5 bars), with erm_r's R added as a baseline; S0b adds an erm_r arm. HPF dropped.
- KILL-0b: the graded R gate is dose; HPF, being R at neuron grain, is dropped without a run. CRL S0a is the pick. If CRL S0a
  KILLs on the shuffled-D or hub bar (the covert content is cue-independent), the wake-gate class is exhausted on measured
  grounds; next is the fixed ACS Step 0 read (read-only), and the second slot is asked for only under ACS fix 6.
Slot status: one sleep-side slot existed (owner 12-08) and SIRH consumed it ([EA] §5). The second is NOT taken and NOT
requested by this round: no design here supplies a brain-made question-form cue. CRL S0a/S0b are wake-side single-scalar
`expr_gain` gates and take no slot under the 12-13 ruling ([ER] Decision 1); CRL's Stage-1 replay-fitted readout is a separate
slot question for the owner. The host comparator (argmax, rank, ECDF) must be declared in SCAFFOLDS.md before S0b.

## 5. Registered Step-0 bars for CRL (skeptic fixes grafted; set before any data)

Material: 12 banked B* night-4 homes s200-s211; prompts from the 12-08 weekly OFF transcripts seeds 7-24 (fox, feelings,
open/greet = U); each home's told questions (P, target known) and a reworded subset (P'); statements of facts PRESENT in the home
and absent facts, content-matched to P as statement/question pairs (T); labelled echo turns (E, matcher is offline analysis).
Single-turn reads from BIRTH, each Brain freed before the next (commit 84b1baf7e). Runner under brain/experiments, on copies.
Primary c_j uses episode deltas RE-ENCODED from stored text with expr_gain = 0; original deltas reported alongside.
Dream lambda: heard turn = the dream's own `q` from `erm.calibrate`, n >= 48. N per home reported for every identity bar.

S0a smoke (must hold, not evidence): P0 layer-0 similarities bit-identical slept on/off; PC-R names j top-1 on >= 90%.
S0a identity (INSTRUMENT-FAIL if either fails; verdict on the read, not the mechanism):
- ID-P: j* = target on >= max(3/N, 0.30) of P rows, pooled. ID-E: j* = echoed source on >= max(3/N, 0.30) of E rows.
S0a KILL (any; final, one fallback allowed only on INSTRUMENT-FAIL: a rank-unit activation read):
- Shuffled-D: D taken from another prompt in the same home leaves ID-P within 0.10 of real (covert content is cue-independent).
- Hub: j* is one episode on >= 0.8 of P rows in >= 6/12 homes.
- lambda's AUROC within 0.05 of the best S0-only score (max-sim, margin, hub rank) on P vs U or P vs T: verdict "S0 familiarity".
- P vs T within length tertiles < 0.60; length-only AUROC on P vs U >= lambda's; SHAM-ID within 0.05 of real.
S0a PASS (all):
- P vs U AUROC >= 0.80 pooled and >= 0.70 on >= 9/12 homes; P' vs U >= 0.75 pooled.
- P vs T (both T kinds) >= 0.70 within length tertiles.
- lambda beats the best S0-only score by >= 0.10 on P vs U and on P vs T; beats R (cue_response) by >= 0.10 on P vs T.
- SHAM-ID mean at least 0.15 below real. Recency: |Spearman(j*, encoding day)| < 0.5, else report as a flag and hold S0b.
BETWEEN: anything else; reported, no S0b.
S0b (only after S0a PASS and the SCAFFOLDS.md declaration). Arms: INTACT, LICENCE (g = F_dream(lambda)), DOSE-SHAM (constant g
= LICENCE mean per home), S0-ONLY gate (g = F_dream of S0 max-sim). PASS (all): fox told name on <= 4/12 homes; told facts in
feelings replies <= 50% of INTACT; P content >= 90% of INTACT, reported also on P' and wrong-fetch subsets; LICENCE has >= 3
fewer intrusions than both DOSE-SHAM and S0-ONLY pooled, with content >= each. KILL: not better than DOSE-SHAM or S0-ONLY on
either axis (dose or familiarity again). Attractor row only if the s14 night-1 home is banked: ochre <= 4/58 vs 14/58 ([EA] §1).
Report the g distribution per arm. Any GO goes to the six seeds 42/43/44/100/101/102 under land-result before any claim.
Cost: S0a about 15 GPU-min + 3 h build; S0b about 35 GPU-min, via tools/gpu_queue.sh under memcap. Prior: S0a 0.15, S0b < 0.10.
A KILL is a verdict on this licence signal at 1.5B, judged against the missing paraphrase-robust cue and replay cue form.
