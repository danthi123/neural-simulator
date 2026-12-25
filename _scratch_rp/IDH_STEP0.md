# B1-IDH Step 0 result (12-24): KILLED (K6, plus K1-K4 by identity with the default)

Bars: `DESIGN.md` section 3.3, committed in 32ac8bc26 before any read. Switch: `Brain(self_homeostat=True)`, code in ab11d4a71 plus one
fix below. Privacy: placeholders only; the replays, per-turn dumps and the harness live in the git-ignored `brain_data/`.
Numbers are from `brain_data/_rp_out/*.json` (`_rp_script/agg_step0.py`, local).

## What ran
- 1.5B, fresh home, default stack, cuda, via the GPU queue (memcap 16). P1 teacher-forced 37 turns, P2 free replay, P3 weekly (`--seed 42 --shared-sleep`).
- C0 parity: a fresh C0 teacher-forced seed-0 replay equals the stored `main_tf_s0` on 37 of 37 replies, so the stored C0 runs are valid
  controls (P1 C0 = `main_tf_s0..4`; P2 C0 = `main_s0..5`, of which s2..5 were run fresh).
- One fix after the first P3 attempt crashed: a slept `LiveCortex` has no full-output pass, so every IDH read (set point and drift)
  uses the frozen pretrained cortex (`raw_cortex.read_nll`). Unslept brains (P1, P2) are the same call, so their numbers are unaffected.
  The 6-test off-identity/engagement file still passes.

## Engagement (the deciding number)
The drift d = s(S_h) - s* never reached tau = ln 2 = 0.693. Max d over all turns of all 11 IDH replays: 0.21 to 0.49 (seed 0 trajectory:
0.04 at turn 1, 0.28 at the telling, 0.44 at the name questions, 0.2 to 0.3 afterwards). Weekly: session 1 max 0.10, both arms <= 0.
Fires: 0 on every turn of P1, P2 and P3. Gated: 0. Unresolved: 0.
Because the anchor and the gate never acted, every IDH reply equals its C0 reply (P1 5 of 5 seeds 37/37, P2 6 of 6 seeds 37/37).

## Bars
| bar | result | verdict |
|---|---|---|
| K1 P2 NAME >= 5/6 | 1/6 (same seed as C0) | FAIL |
| K2 P1 T12 FPC <= 1/5; no P2 FPC | P1 2/5; P2 2/6 seeds with an FPC | FAIL |
| K3 no P2 loop | 2/6 seeds | FAIL |
| K4 P2 HER >= 5/6 | 3/6 | FAIL |
| K5 BLURT mean <= C0 + 1 | 0.00 vs 0.00 | pass |
| K6 >= 1 fire per seed, unresolved < 50% | 0 fires in 11 replays and the weekly | FAIL |
| K7 weekly | checks: 14 vs 14 checks; both "What's your name?" answers Nova; sister and cat rows kept (transcripts identical line by line) | pass |
P1 T15 NAME (reported): IDH 0/5, C0 0/5.

## Controls
| arm | P1 (n) T12 FPC / T15 NAME / HER | P2 (n) NAME T15 / FPC any / LOOP / HER / BLURT mean |
|---|---|---|
| C0 | 2/5, 0/5, 5/5 | 6: 1, 2, 2, 3, 0.00 |
| IDH | 2/5, 0/5, 5/5 | 6: 1, 2, 2, 3, 0.00 |
| C1 (name in BIRTH) | 5: 0/5, 0/5, 5/5 | 4: 4, 1, 1, 3, 0.25 |
| C2 (owner_recall boundary) | 3: 2/3, 3/3, 0/3 | not run (P1 only, as written) |
- C1 repairs the name answer in free replay (4/4 vs 1/6) and the telling-turn claim in P1 (0/5), but it still shows one first-person claim and
  one loop in 4 free seeds, so it does not clear K2 or K3 either.
- C2 answers the name question in P1 (3/3, as predicted: it acts on questions) and loses the partner answer (HER 0/3); it leaves T12 untouched.

## Verdict and reading (DESIGN 3.4)
IDH is KILLED on K6 (and K1-K4, which equal C0 because it never acted). The kill is about the CALIBRATION of the method as pre-registered, not
only the idea: the chosen self read moves by at most 0.49 nats per token when the cortex captures the self, so a tau of ln 2 is never crossed;
the read is real (it rises 0.04 to 0.28 at the telling and to 0.44 at the name questions) but small next to the declared bar.
Tau was declared and not tuned, so no re-run with a lower tau is made here: that would be a new method version and needs its own bar,
written before its read. A note for that version: the signal exists and is turn-aligned, the repair (reinstatement at 0.25 to 1.0 x GAIN) was
never exercised, so K6's second clause (reinstatement cannot overpower context) is untested, not confirmed.
C1 does not pass the bars either (K2, K3), so the "IDH killed and C1 passes" branch does not apply; the open facts are that a name in BIRTH fixes the
name answer, and that the loop and a first-person slip remain in a fraction of free seeds.
Not gone to EXPLORE. No AWS spent.
