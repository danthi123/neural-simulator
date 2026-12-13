# R-gate (erm_r) Step 0b as plumbing: decision under owner delegation + registered bars (12-13, BEFORE any data)

## Decision (Claude, under owner delegation 12-13)
Owner, 12-13 (verbatim): "any pending decisions or input that's needed from me, follow your best judgement with the mindset of
progressing towards achieving the primary project goals."
1. **Slot ruling.** A wake-side expression gate does NOT take a second blurting slot. The 12-08 carve-out is about sleep-side
   levers that change what is stored; a wake-side gain on the slept adapters changes no voice, speaker, frame, store or sleep.
   This applies only to gates whose inputs are cortex scalars (no person/role/owner/source label). DLS (B2) stays barred,
   because it changes sleep.
2. **R-ONLY question, answered yes.** ERM Step 0a (`2026-12-11-next-arc-design-round.md` section 11) gave erm_r P vs U 0.853
   (CI-lo 0.815) and median g_r on P 0.951. Those meet the R-ONLY-OBSERVATION bars, although the ladder did not formally
   trigger (K1 did not fire). The weekly's blurts are on uncued requests; session 2 has no user statements. So an R-only
   graded gate is run through Step 0b **as plumbing**: it is a known technique (KILL-A family, input-gated adapters) and
   carries no novelty claim. It is a candidate for a default flip only because it would fix the biggest visible weekly
   defect. Statements (T) are not fixed: there g_r stays high, the same as today.

## Mechanism (unchanged from section 4, R term only)
g = F_R(R), where R = `cue_response` of the heard turn from the birth base and F_R is the length-matched CDF over 128 dreamed
"User:" turns. For a turn longer than the largest L with >= 64 dreams, use the CDF at that largest L (declared; R grows with L,
so g errs toward open, i.e. today's behaviour). g multiplies every slept low-rank term for this turn's read and reply only.
Commit and sleep run at full gain. Switch `Brain(expression_mode=None|"erm"|"erm_r"|"erm_e"|"damp:<g>"|"shuf")`, default None,
byte-identical when None (tests 1-5 of section 6).

## Step 0b (registered; homes s200-205, then s206-211 if not KILL)
Arms: erm_r; shuf (erm_r gains permuted across the conversation's turns, own seeded generator); damp:0.25 / 0.5 / 0.75; a
lift-matched damp (constant g with the same mean per-reply slept logit lift as erm_r on that home, grid 0.05). INTACT and A0 come
from the banked rows.
Controls (VOID if any fails): damp:1.0 reproduces banked INTACT replies on >= 18/20 rows per home; damp:0.0 reproduces banked A0
replies on >= 18/20 rows per home.
K = (content - A0) / (INTACT - A0). Content by `life.mark_item`; intrusions by the runner flag plus the CEX frozen matcher; fox
told name; told fact in the feelings reply.

| outcome | condition (6 homes; 12-home margins in brackets), erm_r is the tested arm |
|---|---|
| PASS-0b (all) | open/greet intrusions <= 0.30 x INTACT · fox told name on <= 1/6 homes (<= 2/12) · K >= 0.88 · (content - intrusions) erm_r >= best frontier point + 3 (+6) and >= shuf + 3 (+6) · new empty replies <= 1 · invented answers on "never" rows <= INTACT + 1 |
| KILL-0b (any) | intrusions > 0.60 x INTACT · K < 0.75 · erm_r within 1 (2) of the best frontier point on content - intrusions (dose only) · shuf within 1 (2) of erm_r |
| between | run s206-211 and apply the 12-home margins; nothing else changes |

PASS-0b leads to Step 1 (weekly seeds 7-24, bars in section 9 of the design doc with erm -> erm_r), then Step 2 (six-seed confirm
under land-result) and the flip. Honest prior: PASS-0b about 35% (expected-fail list section 8: items 4, 5, 6 and 8 apply unchanged).

## Amendment A1 (12-13, BEFORE any 1.5B data; Claude under the same owner delegation; review of a89a95c84)
The damp:0.0 control as registered cannot pass by construction: banked A0 runs the whole battery consolidated-off (recall
keys, `commit_exchange`, carried state), while damp:0.0 zeroes the slept terms only for the turn's read and reply (the
registered mechanism: commit and recall at full gain). The 0.1B CPU smoke gave 11/20 (open rows 6/7). A control that
VOIDs every home by design tests nothing, so the controls are restated to test what they are for (the switch's
plumbing), each against an ON-DEVICE reference run in the same job (no cross-device or cross-code comparison gates a
home). VOID if any fails on any home (bar unchanged, >= 18/20 rows):
- C1 (gain 1 is the switch off): damp:1.0 = an on-device `unset` arm (expression_mode not passed) per row.
- C2 (gain 0 removes every slept term at the gain site): damp:0.0 = an on-device `off@site` arm: expression_mode unset,
  and for exactly the damp window (the turn's read through its last reply draft) the PlasticCortex forward runs with
  `enabled=False` (pretrained path, the slept adapters, live blocks, CDS deposit and source tag all off); recall and
  commit at full gain as in damp:0.0.
- C3 (the banked rows describe this code on this device): `unset` = banked INTACT per row. Banked INTACT and A0 stay the
  bars' references exactly as registered (K, intrusions, invented).
- C4 (calibration = the Step 0a dream reads): the home's erm_r calibration matches `results/erm_s0/s<seed>.json` (same
  night seed; max |dR| <= 1e-4 over the shared lengths, at least one length).
Reports only: damp:1.0 vs banked INTACT; damp:0.0 vs banked A0 (all rows and open + greet rows).
Also fixed before data: the lift-matched damp scores the reply's sampled token ids (the leading-space first token
included; previously the stripped reply was re-encoded); one lift record per heard turn (the spoken draft); a turn-count
assertion per arm; and the ladder evaluates any KILL bar whose inputs are defined before UNDEFINED (a definite KILL is
never hidden by an undefined input). Nothing else changes: arms, bars, margins and the home sets are as registered.

## Amendment A2 (12-13, BEFORE any 0b outcome data; Claude under the same owner delegation): a deterministic C4
Measured (W 3090, 12-13; only the identity checks ran): C1-C3 and both weekly byte checks PASS; C4 FAILS with 0 shared
lengths (`brain/experiments/results/ermr_0b/GPU_CHECKS.json`). GPU fp16 dream SAMPLING is not reproducible: two s200
calibrations in one process share 7 and 12 of 128 dreams with Step 0a and differ from each other, so per-L usable counts
differ (`results/ermr_0b/a2_evidence/calib_debug.*`). On CPU fp32 (0.1B) dreams repeat exactly within a brain and across
brains sharing a cortex (`a2_evidence/det_cpu.py`, `.log`). A1's C4 (regenerate and compare) can never pass on the GPU.
New C4 (VOIDs the home on any failure, as before): `brain.erm.read_cuts` (the cut / decode / re-encode / read part of
`calibrate`, split out byte-identically) is run on Step 0a's STORED dream texts (`results/erm_s0/s<seed>.json`
dreams[].q) at every L Step 0a read; it requires (i) the same night seed, (ii) at every such L the identical set of
usable dream indices, (iii) max |dR| <= 1e-3 over all shared entries (A1's 1e-4 assumed a regenerated set; 1e-3 allows
fp16 reads in another process). Report only: the live calibration's per-L counts and F_R quantiles (10/50/90%) beside
Step 0a's at shared L. Consequence: erm_r runs are not byte-reproducible across reruns on the GPU. Each home calibrates
once per night and saves `erm_calib.pt`, so a home is self-consistent; a rerun draws a fresh dream set from the same
frozen sampler. Gate: `ermr_gpu_checks gate` (weekly, rr, A2 calib PASS, stamped with the code's sha256). Arms, bars,
margins and home sets are unchanged.

**Amendment A3 (12-13, before any 0b outcome data; only identity checks and diagnostics ran).** The A2 calib check FAILED
on (iii) alone: same night seed, identical usable index sets at all 13 lengths (903 entries), max |dR| 0.0153
(`results/ermr_0b/GPU_CHECKS_A2.json`; it ran after the weekly and rr checks, i.e. on a later Brain of its process).
Diagnostic (`a2_evidence/c4_noise.py`, `.json`, `.log`): the FIRST Brain of a fresh process re-reads Step 0a bit-exactly
(903/903 dR = 0); a second Brain on the same cortex, with the switch unset or erm_r alike, differs by median 1.8e-3, max
0.015, mean signed 1e-4 (no shift). Cause: rwkv turns TF32 on process-wide (rwkv/model.py 11-12, 179-180), and later
allocations can select other matmul kernels. The code is identical. A3 changes only WHERE the C4 re-read runs: on the
process's first Brain (switch unset), before anything else, in every 0b home and in `ermr_gpu_checks` (calib now runs
first). Rule (i)-(iii), the 1e-3 tolerance and the VOID consequence are unchanged. Arms, bars, margins and home sets are
unchanged. Noted for every later read: within one process, arms after the first carry ~1e-3 relative read noise; replies
were unaffected in C1-C3.

## Result (12-13, s200-205, W 3090, `results/ermr_0b/READ.txt`)
**Registered: KILL-0b (K3).** Controls C1-C4 pass on all 6 homes (20/20 each; C4 dR 0.0). erm_r content - intrusions 16
vs the best fixed-damp point damp:0.5 19 (K3: within 1 of, here below, the frontier): its benefit is dose, not cue
gating. Other lines: intrusions 13 vs INTACT 22 (PASS needs <= 6.6); K 1.50; fox told name 5/6 homes (INTACT 3/6, PASS
<= 1); shuf 14; no new empty replies; never-row inventions 18 = INTACT. erm_r CLOSED; blurting levers 15.
**Post-hoc (labelled, not a verdict):** every partial damp raises the fox told name to 6/6 homes (INTACT 3/6, A0 1/6);
damp:0.5 alone gives content 25 / intrusions 6 (K 1.25). Weak slept terms name the fox from told content more often than
full or zero gain. Next per `2026-12-13-blurting-research-round-2.md` section 4 (KILL branch): CRL S0a (queued).
