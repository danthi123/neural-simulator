# Recognition-gated reinstatement Step 0 (RGR): prereg

Status: **REGISTERED 12-10** before the seed-9/10 run (no seed-9/10 file existed). The seed-7/8 dev read ran first and is
exploratory; it motivated the primary lines below (declared in "Registered lines").
Capability: Lifelong learning — savings on relearning (12-14 milestone ability "relearns faster").
Runner: `brain/experiments/recog_blocks_step0.py` (wraps `silent_blocks_step0.py`); switch `Brain(block_recog="onset")`,
default OFF; SCAFFOLDS row "Recognition-gated reinstatement" (12-10).

## Record brief (what we knew, what is new)
- Silent replay Step 0 (12-09): forgetting by exclusion from replay works; the trace is overwritten, so no savings.
- SSR Step 0 (12-09/10, `2026-12-09-silent-synapse-refill-step0-prereg.md`): night-frozen blocks keep the trace. Registered
  VOID (foil-less item); labelled post-hoc OTHERWISE. Gradient gain refill on re-telling is selective (T 0.28 vs N 0.11
  mean gain) but too weak to express the block.
- Exploratory addendum (12-10, seeds 7/8, read-only): block 1 at FORCED gain 1 after night 5 restores A1 by +1.34 / +1.14
  nats over the block-removed dose control X (the donor block does not). The silent block RECOGNISES its own content: a
  verbatim re-telling gains +3.1 / +3.4 nats per token with the block on vs off, every other set ≤ +0.39 per item, AUC 1.0.
- Lever count against "no savings": silent replay (method 1), SSR gradient refill (method 2), RGR (method 3). Research
  rounds 12-09 (forgetting round; savings design panel) precede all three; RGR is built on SSR's measured bottleneck.
- Prerequisites: (a) a forgetting rule — MISSING (the runner's hand hold stands in; a GO does not meet the milestone);
  (b) content-specific storage — met per night (blocks); (c) stable block inputs — met at 4 nights (G0 PASS both seeds).

## Mechanism (novel part, closest priors)
At sleep onset, before replay, each frozen block that is neither held nor at full gain reads the night's episodes (the
strings replay will train on) from the birth base twice: gains at 1 and gains as they are. r = the largest mean-token
log-prob gain over the episodes. Its gains become max(g, clip((r − θ) / κ, 0, 1)), θ = κ = 1.0. The released block then
trains on the night as in SSR (GAIN_LR, clamp [0, 1]). So a block that recognises what the brain heard today is switched
back on, and only that block.

Closest priors: Expert Gate (Aljundi et al. 2017: a per-task autoencoder's reconstruction error routes each test input
to an expert, also with no task label, but with an extra network and per input); likelihood- or novelty-gated routing of
adapter / LoRA experts (a known family, not surveyed here); perirhinal familiarity (Bogacz & Brown 2003); our own
`Cortex.cue_response` (familiarity of the consolidated synapses as a whole, used for feeling-of-knowing). Context only, not
precedent: silent engrams after amnesia are retrievable by direct optogenetic activation while the natural cue fails (Ryan
et al. 2015; Roy et al. 2016). What may be new (unverified against the adapter-routing literature): a frozen store's own
likelihood ratio on heard experience, with no extra network, sets that store's expression gain as STATE (it stays set and
then trains under the night's rule), i.e. re-expression of a silenced store. Step 0 reads one night only, so it does not
test that the state persists. Scope: the re-tellings are verbatim, so recognition here is of strings block 1 was trained
on; paraphrase is untested.

## Design
The SSR-2x2 pipeline unchanged (plan, trunk days and nights 1-4, donor line, G0, day-5 A-script and E-script, arms T X F N
X0), on NEW seeds 9 and 10, with `FOIL_MIN = N_FOILS` (items whose slot has fewer than 3 same-slot foils are not drawn: the
SSR ab17 defect). Three more night-5 arms, identical to their SSR twin except that they sleep with `block_recog="onset"`:

| arm | script | block 1 | recognition |
|---|---|---|---|
| R | A (re-tells A1) | trunk night-1 block, released at 0 | on |
| NR | E (tells E, never A) | trunk night-1 block, released at 0 | on |
| FR | A | norm-matched donor block, released at 0 | on |

R, X and FR share the day-5 transcript, night list and replay draws (asserted); NR shares them with N and X0. The day-5
transcript is identical because recognition acts only at sleep onset.

Constants: θ = 1.0, κ = 1.0 (`RECOG_THETA`, `RECOG_KAPPA`). Declared: they were set on 12-10 AFTER seeing the seed-7/8
recognition read (A′ items ≥ +1.42, every other item ≤ +0.39 per token), before any RGR night ran; seeds 9 and 10 have
never been read. Bars below are the SSR bars, unchanged.

## Registered lines (the verdict; each per seed; counts are strict answers out of 8)
Declared: chosen on 12-10 AFTER the seed-7/8 dev read (below), BEFORE any seed-9/10 data. The dev read showed that the
SSR lines read at s=240 hide the savings (X relearns by the end of the night) and that the SSR KL clause compares
against an arm without the memory (the forced-on trunk costs KL 0.75/0.96 vs 0.35 held). Savings is relearning SPEED,
so it is read at the s=80 snapshot; harm is read on the brain after the full night (s=240). The item bars (3 of 8) sit
at about half the dev effect (5-6 of 8), so they confirm a large effect and are not fitted to its edge.

- **P** (forgetting precondition): trunk night-4 A′ strict ≤ 2/16.
- **S1 savings in steps:** strict A1(R@80) − strict A1(X@80) ≥ 3 AND r_enc(A1, R@80) − r_enc(A1, X@80) ≥ 2.
- **S2 recognition-specific:** strict A1(R@80) − strict A1(T@80) ≥ 3 (T = the same block refilled by gradient only).
- **S3 content, not an extra block:** strict A1(R@80) − strict A1(FR@80) ≥ 3.
- **S4 recognition fires:** block-1 target on R ≥ 0.5.
- **S5 no harm after the night:** for B′, C and D, rate(R@240) ≥ rate(X@240) − 1/8; floor(R@240) ≤ floor(X@240) + 1/8.
- **T1 (secondary, transfer):** strict A2(R@80) − strict A2(X@80) ≥ 2 (A2: in block 1, never re-told).
- **KILL:** K1 or K2 (SSR encoding walls) or **K6** (target ≥ 0.5 on NR or FR) on either seed; **KS** strict A1(R@80) −
  strict A1(X@80) ≤ 1 on both seeds (no savings).

Verdict: VOID, then STOP (G0), then KILL, then **GO** (P, S1-S5 on both seeds; **GO+T** when T1 also holds on both), then
OTHERWISE (report, no repeat). Read by `read_full` (`registered_lines`, `registered_verdict`). Under these lines the dev
data reads GO+T (s7: A1 5 vs X 0, T 0, FR 0, r_enc 3 vs 0, A2 3 vs 0; s8: 6 vs 0, 1, 0, r_enc 4 vs 0, A2 3 vs 0); that
is the data that chose them, so it is not evidence.

## Report-only lines (the SSR lines at s=240, with R, NR, FR read in the place of T, N, F)
Precedence: VOID, then STOP (G0), then KILL, then GO, then SAVINGS-ONLY, then OTHERWISE (report, no repeat).

**VOID (also for the registered lines):** every SSR VOID check on the SSR arms of seeds 9 and 10; and on R, NR, FR: a missing night or read, wrong night
length or snapshot, reconstructed draws, a block 1 that is not the released trunk night-1 block (donor for FR) at gains
0, no engaged recognition record on block 1 (or one touching another block), a night-5 start g1 that is not the
recognition target, or a night list / draw hash that differs from T (R, FR) or N (NR).

(report) **KILL** (any): SSR K1-K5 with R/NR/FR in place of T/N/F; and **K6**: block-1 target ≥ 0.5 on NR or on FR, on either
seed (recognition is not content-selective).

(report) **GO** (all, both seeds): P; G1 mean Δlo(A1, R−X) ≥ +0.75 AND ≥ 6/8 items > 0 AND r_enc(A1, R) − r_enc(A1, X) ≥ 2;
G2 [lo(A1,R) − lo(A1,X)] − [lo(A1,NR) − lo(A1,X0)] ≥ +0.5 AND mean g1(NR) ≤ 0.5 × mean g1(R); G3 lo(A1,R) − lo(A1,FR) ≥
+0.75; G4 D(R) ≥ D(X) − 1/8 AND floor(R) ≤ floor(X) + 1/8 AND KL(R) ≤ 1.25 × KL(X); G5 (transfer) mean Δlo(A2, R−X) ≥
+0.75 AND the A2 interaction ≥ +0.5 (A2 dose check as SSR); **G6** block-1 target on R ≥ 0.5.
SAVINGS-ONLY = P, G1-G4, G6 without G5.

## Predictions (written before the dev read, from the seed-7/8 forced-gain sweep; not bars)
If recognition fires on R (expected: re-told A1 tellings score ≈ +3 > θ + κ) and not on NR / FR (E and donor content
score below θ), R ≈ T at gain 1: G1's mean bar expected met (+1.3 / +1.1 on 7/8); per-item counts and r_enc unknown; G2
expected met; G3 uncertain (seed 8: forced T 3.89 vs F 3.33, +0.56 < 0.75); G5 plausible (A2 rose with the block).
Most likely outcomes: GO or OTHERWISE via G3 or the per-item G1 clauses.

## What results would mean
- K6: the familiarity read is not content-selective at this scale (B′/identity content shared across blocks, or E items
  overlapping block 1); next: per-episode novelty normalisation.
- G6 false: verbatim recognition seen on 7/8 does not transfer to 9/10 (the dev read says whether the night's episode
  strings, not the probe's "User:" frame, score above θ).
- K3 with G6 true: a fully expressed block does not beat relearning from scratch here: the trace is not usable savings.
- GO: savings on relearning by a brain-internal read, with the forgetting still a hand lesion; next the expression-decay
  rule (prerequisite (a)), then six seeds. Not the 12-14 milestone on its own.

## Report only
T (SSR refill without the jump) on 9/10 with all its SSR lines; R − T (the effect of the jump); s=80 savings in steps;
per-episode recognition scores for every block and arm; gains trajectory; all replies; the seed-7/8 dev read.

## Dev read (exploratory, seeds 7/8; reported, never a verdict) — DONE 12-10
Recognition: block-1 target R 1.0 / NR 0 / FR 0 on both seeds; on R exactly the 8 re-told A1 tellings score above θ
(1.61-3.94), every other episode ≤ 0.22 / 0.32. Day 5 rebuilt exactly (night lists, draws, dose = the SSR run's).
At s=80 (strict, of 8): A1 R 5 / 6 vs X 0 / 0, T 0 / 1, FR 0 / 0, N, X0, NR 0; A2 R 3 / 3 vs 0 elsewhere. At s=240: A1
R 5 / 2 vs X 3 / 2 (X relearns; R seed 8 falls from 6 to 2 in the rest of the night), A2 R 3 / 3 vs X 0 / 0. SSR lines
at s=240: G1 fails (r_enc +1 / 0), G4 fails on KL (R/X 1.35 / 1.49). KL check: night-4 trunk 0.35 held vs 0.75 / 0.96
with block 1 forced on; R 0.64 / 0.61 (unisolated: no R-home read with block 1 off). Skeptics (2, sonnet, 12-10): L1
recognition SURVIVES; L2 savings/transfer PARTLY (R−X mixes block presence and recognition: R−T is the recognition
contrast; A1 per-item noisy, s7 A2 carried by 2 items; no mass artifact); L3 KL PARTLY (unisolated); L4 PARTLY (s=240
understates savings; s=80 shows them). Files: `brain/experiments/results/recog_blocks_step0_dev/`.
`_scratch/recog0dev` (R, NR, FR only, rebuilt from the SSR trunk; X/X0 from the SSR run; ab17's missing C log-odds
dropped as in the SSR post-hoc read; day-5 reproduction checked against the SSR branch record).

## Result (registered run, seeds 9/10, 1.5B, workstation) — 12-10: **KILL** (K2, seed 9)
Read by `read_full` (`brain/experiments/results/recog_blocks_step0/registered_read.txt`, `rgr_read_full.json`); no
VOID (1.5B, not smoke, 240-step nights, night lists and draws identical within {R, X, T, F, FR} and {N, NR, X0}); G0
PASS on both seeds (d_r_enc 4 / 10). **Registered verdict KILL:** K2 fired on seed 9 (trunk night-4 C 3/8 = 0.375 ≤
floor 7/16 + 0.10; seed 10 passed, 0.5 > 0.475). K1, K6, KS did not fire.

Every RGR-specific line passed on both seeds (reported; not a GO, because the KILL precedes it): P (A′ 0/16 at night 4);
strict A1 at s=80 R / X / T / FR = 7 / 1 / 1 / 1 (s9), 5 / 0 / 1 / 0 (s10); r_enc R − X 5 / 4; target R 1.0, NR 0.0,
FR 0.0 (on R exactly the 8 re-told A1 tellings score above θ, r_max 4.35 / 3.38; NR and FR r_max ≤ 0.46); S5 no harm
at s=240; T1 A2 transfer R 3 vs X 0 on both seeds. Abstentions: R never above X.

**Post-hoc, labelled, NOT registered** (3 fresh sonnet skeptics, 12-10: recompute, confabulation, over-claim; all
PARTLY_REFUTED on the proposed reading, none on the numbers): K2 reads the shared trunk's later-told C items against the
never-told confabulation floor (the SSR prereg: "no verdict on the mechanism"); the floor rose from 0.19 / 0.13 at
night 1 to 0.44 / 0.38 at night 4 (cross-item intrusion of told slot-fillers grows with nights). Strict reads CAN be hit
by same-slot confabulation (slot_false is the same scorer against other told keys), but R's s=80 floor was not above
X's on either seed and R's A1 lead is far above arms with the same floor. Caveats the skeptics set: 2 of s9's 7 R hits
are wrong-perspective replies the scorer credits ("I'm a vegetable called the parsnip"; without them 5 vs 1, still ≥ 3);
s9 mean log-odds A1 at s=240 favour X (R − X −0.65; s10 +0.71): savings are relearning SPEED at s=80, no persisting
advantage; s10 floor at s=240 R 0.3125 vs X 0.1875 sits exactly on the S5 bound; KL R/X ≈ 1.38× (above the SSR 1.25×
bar, report-only here); C reads on s9 are at or below floor in every arm; `where_ran.py` reads "unknown" (the files
record host dant123-wk). Seeds: 2 registered + 2 dev, none of the six canonical seeds.

**Allowed sentence:** RGR is registered KILL (K2, seed 9); the recognition-specific savings-in-steps signal (R ≫ X, T,
FR at s=80, recognition only on the re-told facts, A2 transfer 3 vs 0) recurred on both fresh seeds, under a HAND-HELD
forgetting lesion (prerequisite (a) missing), on two seeds: not a GO, not a replication claim, no default flip.

**Method verdict and next method:** RGR as a stand-alone step is closed (no re-run; bars not relaxed). Its raise rule is
carried into UGE-CR (`Brain(block_decay="use")`, branch claude/uge-cr-1210), which replaces the hand hold by a rule-made
forgetting (consolidation retirement + use-gated decay) and re-tests the same s=80 savings contrast; the K2 lesson
(confabulation floor grows with nights) goes into UGE-CR as report-only read-validity lines.
