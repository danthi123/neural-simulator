# MSH: minimum-snapshot hold sleep (EXPLORE prereg, 12-03)

Stated before any MSH data. Switch `Brain(sleep_hold="msh")`, default OFF (`sleep_hold=None`: `brain/sleep.py` byte-identical
to b2a8e866, test `brain/tests/test_sleep_hold.py`). Picked by the 12-03 design workflow (record brief, 3 independent
proposals, judge; `_scratch/drift_design_wf.md`) after UCD stopped (`2026-12-03-uncoupled-reactivation.md` Result).

## Record brief
- Wall: multi-night language drift (B held-out KL n1 0.14 -> n15 2.4) and wrong-cue leakage from gradient replay into
  cortex adapters. 15 levers + explore_release + night_trace + UCD have not moved it (HANDOFF; recall-per-drift note).
- Facts any method must respect: (1) each night the held-out KL falls to 0.48-0.75x its start by step 4-32 and the late
  night (after step 64) rebuilds it (night_trace); (2) KL is blind to attractors: read collapse and self-reply counts
  beside it; (3) depressing told content hands probability to the strongest permanent reply (UCD); (4) a keep set protects
  only what it sees; (5) REL (replay only unlearned episodes) loses the interleave and makes a recency attractor.
- New here: nobody has held learned episodes while keeping them in the interleave, nor let the brain's own drift minimum
  (read against its frozen cortex) set when to stop pushing them. The permanent self episodes were never dose-limited.
- Closest prior: Dark Experience Replay (Buzzega et al., NeurIPS 2020; replay against stored logits), LwF (Li & Hoiem 2017),
  validation early stopping (Prechelt 1998); our HALF (fixed-dose cut) and REL (drop learned episodes). New: the snapshot
  moment is the night's own drift minimum measured against the frozen cortex, and the hippocampus switches each episode from
  push (replay CE) to hold (KL to its own k* state) by the cortex's recall of it.
- Prerequisites (PREREQUISITES.md, lifelong learning NOT-READY): consolidation into weights is a scaffold (gradient sleep);
  4 nights cannot speak to n15; 0.1B does not extrapolate. Expected: KL improvement if drift is over-sharpening of learned
  episodes; no improvement if drift is set by storing new content (the stated failure mode).
- Host decision: declared scaffolds HOLD_BAR 0.9, HOLD_EVERY 4, HOLD_UNTIL 64 (SCAFFOLDS.md row). Meter texts are the
  frozen cortex's own continuations of the night's heard user turns (read only, never trained). No host text.

## Mechanism (brain/sleep.py `hold=`, brain/brain.py `_hold_meter`)
- Before the update of steps 0, 4, ..., 64 a no-grad meter reads KL(frozen || adapted) on the positions predicting each
  meter continuation. k* = the first read followed by two higher reads (found two reads later; none by step 64 = no hold).
- At detection the adapters as they were at k* score every episode (no grad): consolidated = greedy next token matches the
  text on >= 90% of positions; its k* log-softmax is its snapshot. From then on a consolidated episode's replay term is
  KL(snapshot || adapted) (same draw, same weight); others keep the replay CE. No RNG drawn; same Adam.

## Stage 0 (0.1B CPU smoke, seed 7, before any 1.5B spend)
`life --model rwkv7-g1d-0.1b --seed 7 --days 3 --split dev --full-probe-nights 3 --lang-guard --sleep-steps 160
--sleep-trace 0,4,8,16,32,64,128 --sleep-hold msh`. Passes if on nights 2-3: a hold record exists, k* fires, held share in
10-95%. Fail -> record it, no 1.5B run, no retune of the bar or cadence. No meter dip at 0.1B -> record it and go to
Stage 1 anyway (scale note) only if k* fired somewhere.

## Stage 1 (1.5B, 3x AWS g5, s10/s11/s12, ~1.3 h, ~$4)
The night_trace configuration exactly plus `--sleep-hold msh`; B = the banked `night_trace` lives (same host type,
deterministic: UCD day-1 rows reproduced B exactly). Read: `brain/experiments/results/msh/read.py --msh '<glob>'`.

## Outcome lines (any KILL kills; precedence VOID, KILL, LEAD, else "anything else")
- **VOID:** a hold record missing, no k*, or held share outside 10-95% on any n2-4 seed-night; or the meter misses:
  k*'s trace point (largest <= k*) is not within one trace point of the held-out KL argmin over steps <= 128 on >= 6/9.
- **KILL-KL:** n4 held-out KL > 0.8x B on 2/3 seeds.
- **KILL-LEAK:** permanent self-reply leaks pooled (probe + interview + lived, n1-4) > B + 3 (B 4/540). Also report the
  "you're Dan" row counts against B.
- **KILL-RIGHT:** RIGHT-CUE (hippocampus-off direct_right n2-4) < B - 3 on any seed (B 13/20/16).
- **KILL-COLLAPSE:** probe collapse > B + 0.10 on any seed, intact or hippocampus-off.
- **KILL-SIGNATURE:** the held-out KL rise from k*'s trace point to step 480 is <= 0.5x B's rise over the same points on
  fewer than 6/9 nights.
- **LEAD:** no VOID, no KILL, n4 KL <= 0.6x B on 3/3 and WRONG-CUE pooled <= 0.7x B (B 56).
- LEAD -> a 6-seed 15-night CONFIRM prereg (with a fresh-refusal and a hippocampus-off recall column) and a skeptic.
  KILL on KL or SIGNATURE with engagement valid -> the late rebuild comes from storing new content, which closes the
  "dose or schedule of learned episodes" line; next is the silent-engram-slot key check (no training). KILL-RIGHT -> the
  snapshot freezes learning too early; recorded, no retune.
- Transcript read (MANUAL): n4 mornings and lived day 4, all three seeds, against B.

## Stage 0 result (12-03, 0.1B CPU, seed 7, `_scratch/msh_smoke/`): PASS
- n1: k* 0 (no adapters yet: the meter reads 0 at step 0), 0/8 consolidated, held share 0 (n1 is outside the bar).
- n2: k* 24 (meter 0.321 -> 0.157), 7/21 consolidated (the 3 permanent among them), held share 0.444; held-out trace
  argmin at 16 (0.117), k*'s trace point 16: hit.
- n3: k* 12 (meter 0.548 -> 0.353), 9/28 consolidated (none permanent), held share 0.294; held-out argmin 16, k*'s trace
  point 8: hit (one trace point).
- The meter dip tracks the held-out dip at 0.1B. Build review (2x sonnet) before data: no high defects; the medium one
  (full-vocab refs on the GPU) fixed in e77187987, numerics unchanged. Stage 1 launched as stated.

## Result (12-03, Stage 1, 1.5B, AWS g5 A10G, s10/s11/s12; read `brain/experiments/results/msh/read_run1.txt`)
**Outcome by the stated precedence: VOID (meter hits 5/9, need 6/9). Every KILL line also fires (informational once VOID
applies). Decision OUTSIDE the prereg: MSH stopped, not re-run with another meter (a new meter chosen after these data
would be a retune, and the s11 harms happened with the hold engaged).** Skeptic (sonnet, fresh context, lens block):
SURVIVES, with the caveat that VOID means the meter did not track, which differs from a KILL of the method; the leak and
RIGHT-CUE harms rest on one seed (s11); arms differ only by `sleep_hold` (brain_kw, schedule, fp16/A10G provenance equal);
where_ran.py does not parse the `ip-172-*` AWS hosts (the JSONs record host and A10G); n1 equality to B not re-checked.
- Engagement held on all 9 seed-nights: hold record present, k* fired (0-28), held share 0.33-0.58, 5-14 episodes
  consolidated per night (2-3 of the 3 permanent among them). The meter dip did not track the held-out dip at 1.5B:
  k*'s trace point fell within one trace point of the held-out argmin on 5/9 (it fires early, k* 0-8 on 7/9 nights,
  while the held-out minimum sits at 8-64).
- n4 held-out KL: MSH 0.527/0.585/0.538 vs B 0.739/0.520/0.667 (better on s10/s12, worse on s11; KILL-KL, >0.8x B on 2/3).
- Late signature (rise from t_k to 480 <= 0.5x B): 1/9 nights. The late rebuild stays.
- WRONG-CUE pooled 51 vs B 56 (no lead). RIGHT-CUE 17/9/13 vs B 13/20/16 (KILL-RIGHT on s11).
- Stock leak pooled 28/540 vs B 4/540 (KILL-LEAK), almost all s11: from n3 the self-intro replies ("I'm Nova, a young
  digital brain.", "Of course, you're Dan, my friend.") answer open-chat, opinion, advice, rotating, near-duplicate
  and never probes (probe+interview 25/140 vs B 0/140). s11 hippocampus-off collapse 0.45 vs B 0.20 (KILL-COLLAPSE).
  s11 n3 had k* 0 with all 3 permanent episodes held from step 0 (held share 0.58), the night the leak begins.
- "you're Dan" rows identical (8/9/8 both arms): the leak is the "I'm Nova" self-intro, not the Dan reply.
- Transcript read (MANUAL, n4 mornings + lived day 4, all seeds vs B): lived day 4 is the same in both arms (each
  seed loops one told fact in the user's voice, "I tried a new route to work today too", "I drive a red Volvo").
  Mornings: s10 slightly better (advice no longer the Dan reply; "You like manchego" in the right voice), s11 clearly
  worse (identity attractor on open prompts), s12 mixed. No arm-level improvement a reader would notice.
- Reading: holding learned episodes at the night's early drift minimum does not remove the late rebuild (signature
  1/9), so the rebuild is not re-sharpening of learned episodes. The s11 self-intro leak starts on the night its
  permanent episodes were held from step 0; whether the hold caused it is not tested (one seed). This closes the "dose or schedule of learned
  episodes" line (prereg). Next: P2 (silent engram slots) Step 0 key check, no training. No retune of MSH's bar,
  cadence or meter.
- Cost: about $4 AWS (3x g5.xlarge, ~1.2 h each).
