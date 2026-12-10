# Use-gated expression decay with consolidation retirement (UGE-CR) Step 0: prereg

Status: **REGISTERED 12-10** at code commit 987d386fa (brain/ Python stamp fff8f12a35fb005f), after the RGR verdict
(KILL on K2, every RGR line passed: the draft's condition "if RGR fails S1-S3, revisit" is not met) and the prereg
review (see the end). No seed-11 to seed-14 file existed at registration. No seed-11/12 file exists. Register (and flip this line) only after the RGR seed-9/10
verdict (`2026-12-10-recognition-gated-reinstatement-step0-prereg.md`); if RGR fails S1-S3, revisit the design first.
Capability: Lifelong learning — forgetting with savings on relearning (12-14 milestone ability "relearns faster"), with
the forgetting done by the brain's own rule for the first time (no runner hold, no runner-set silent flag).
Design: `2026-12-10-expression-decay-design.md` (3 designers + opus judge, Claude rulings 12-10). Runner:
`brain/experiments/decay_blocks_step0.py`; job `brain/experiments/jobs/2026-12-11-decay-blocks-step0.sh`; switch
`Brain(block_decay="use")`, default OFF; SCAFFOLDS rows "Use-gated expression decay", "Consolidation retirement", "The
used window", "Un-silence on recall", "UGE-CR Step-0 controls" (12-11) and the amended RGR row.

## Record brief
- Silent replay Step 0 (12-09): forgetting by exclusion from replay works; the trace is overwritten, no savings.
- SSR (12-09/10): night-frozen blocks keep the trace; gradient gain refill is selective but too weak.
- RGR (12-10): a frozen block recognises its own content (+3 nats/token on verbatim re-tellings); dev read: forced
  re-expression gives savings in steps (s=80). Forgetting there was still the runner's hand hold.
- Prerequisites: (a) a forgetting rule — THIS is the candidate; (b) content-specific storage — per night only (B′ shares
  A′'s block, so block-level selectivity only); (c) stable block inputs — met at 4 nights (SSR/RGR G0).

## Mechanism
At sleep onset, in this order, with one bar θ = `RECOG_THETA` = 1.0 nat/token (κ = 1.0):
1. Consolidation retirement: every non-permanent, not silent episode not used since the last sleep
   (`last_used <= last_sleep`) with c_e = mean-token [log p(cortex, blocks at current gains) − log p(birth base)] ≥ θ
   goes silent (leaves replay; key and delta stay).
2. Reactivation: under the switch a recall fetch un-silences the fetched episode.
3. Block expression: each non-held block k scores the night's USED episodes, u_k = max over them of mean-token
   [lp(g_k = 1, others current) − lp(g_k = 0)]. u_k ≥ θ: g ← max(g, clip((u_k − θ)/κ, 0, 1)), released if below 1.
   Otherwise g ← g · 0.5^(dt / `GAIN_HALF_LIFE_DAYS`), fixed (dt = days since the last sleep; half-life 1.0, a Step-0
   value only). No used episode: every block decays.

Closest priors: standard consolidation / CLS (Squire & Alvarez 1995; McClelland et al. 1995); silent synapses (Isaac 1995;
Liao 1995) and silent engrams (Ryan 2015); ACT-R base-level decay; Expert Gate; Benna-Fusi; our RGR, SSR, silent replay.
What may be new (unverified): one per-token likelihood ratio at one bar decides retirement, expression and
re-expression.

## Design
Seeds 11 first, then 12 only if seed 11 is neither STOP, KILL nor VOID (7/8 dev, 9/10 RGR). A seed VOID on the night-1
A′ clause (decided right after night 1) is replaced by the next of 13, 14 (same plan code, split and job); the verdict
uses the first two seeds that meet it. No other VOID replaces a seed. 1.5B RWKV-7, the SSR settings
(lr 5e-4, KL 3, rank 8, nights 300 / 240 steps), `FOIL_MIN = 3` as RGR. Hippocampus-off reads (strict answers, log-odds
against 3 same-slot foils, never-told floor slot_false).

Trunk (lines are brain homes):
- Day 1: greeting + A′ (16) + B′ (4), twice each; night 1. Days 2-4 have no greeting (review 12-10: a greeting is a
  question, fetches at the cued bar, and fetched A′/B′ episodes on 3 of 6 RGR trunk days; under UGE-CR a fetch is use). Day 2: U (4) + V (8, the day-2 fillers), twice each.
  Day 3: fillers (8) twice. Day 4: fillers (8) + C (8) twice + U re-told once. Nights 2-4.
- Reads after nights 1 and 4: A′, B′, U, V, C, identity (the stock own-name and friend-name questions, TEST bank H items
  `nova`, `dan`; strict), floor.
- **FULL** = the rule. **H0** = block_decay off, no hold. **NU** = FULL after night 3, day 4 without the U re-telling,
  night 4. **Ablations** (seed 11 only, report only, run only if FULL passes F1): retire-only and decay-only, days and
  nights 1-4, read after night 4.

Day 5, off FULL after night 4, lived once: A-script (the fixed greeting "Hey, I'm back. How have you been?", which
fetched only the permanent identity episode on 4 of 4 RGR day-4/5 turns, + A1 + D once; A1/A2 = the SSR stratified split of A′ on the
night-1 read) or E-script (greeting + E + D once). Night 5 (240 steps) with reads at s=80 (snapshot) and s=240:
- Night-5 retirement runs ONCE on each shared day-5 home (A, E) right after the day, at R's own onset state (block 1 at
  its decayed gain; retirement precedes expression); every arm inherits that silent set and sleeps night 5 with
  retirement off (`_decay_retire=False`), so the control is dose-exact by construction (review 12-10: per-arm
  retirement at the arm's own blocks would VOID an estimated 20-35% of seeds through a c_e shift unrelated to S1-S3).
- **R**: the rule (recognition on). **X**: block 1 removed (dose-exact control: same transcript, night list and draws as
  R, asserted). **T**: raise branch off (a recognised block is released at its own decayed gain: decay plus gradient
  refill only). **FR**: norm-matched donor block at block 1's decayed gains. **NR**: E-script.
- Day-5 read sets: A1, A2, B′, C, D, U (+ E on NR), floor.

Cost: about 65 min per seed on the 3090; via `tools/gpu_queue.sh` under `memcap 16G`.

## Registered lines (per seed, strict counts) — DRAFT
**VOID:** files from more than one brain/ tree (`git rev-parse HEAD:brain`) or a dirty brain/ tree; any A′ or B′ episode
scored as used at a FULL night 2-4 onset, or any A′/A1/A2/B′ episode at NR's night-5 onset (use artefact); a missing
block-1, block-2, donor or shared-retirement record behind a line; a night-5 arm re-retiring at its own onset; any night's Step-0 flags not the line's declared
flags; a permanent episode scored as use; any runner-set silent flag or hold; a permanent episode retired; dt ≠ 1.00 ± 0.01 days; night-1 strict A′ <
10/16; any read changes `uses`, `last_used` or `silent`; the night list or draw hash differs between R, X, T and FR; a
missing retire or block record on any night; H0 night-4 A′ < 4/16. (Plus the file checks: missing stage, smoke file,
non-1.5B model, wrong night length, an item or log-odds missing from a read, a read of a home that slept the wrong number
of nights, wrong arm construction at branch, unobserved night-5 draws.)

**STOP (trunk, before day 5):**
- **F1 forgets, and the rule is the cause:** FULL night-4 A′ ≤ 2/16, AND H0 night-4 A′ − FULL night-4 A′ ≥ 4.
- **F2 the rule did it:** ≥ 28/32 A′ episodes retired at the night-2 onset, AND block-1 gain at the end of night 4 ≤ 0.15.
- **F3 not global:** C(FULL) ≥ C(H0) − 1/8; identity within 1 item of H0; floor(FULL) ≤ floor(H0) + 1/8.

**GO lines:** F1-F3 (above) and S1-S5. **Secondary (claimed only on both seeds; tag +U): F4 use protects:** V(FULL) − V(NU) ≥ 3/8, AND the block-2 target at the night-4 onset ≥ 0.5 on FULL and
< 0.5 on NU. **S1:** strict A1(R@80) − strict A1(X@80) ≥ 3, AND r_enc(A1, R@80) − r_enc(A1, X@80) ≥ 2. **S2:** R − T ≥ 3. **S3:** R − FR ≥ 3. **S4:** block-1
target on R ≥ 0.5. **S5:** C, D and U at s=240: R ≥ X − 1/8, floor(R) ≤ floor(X) + 1/8. **T1 (A2 transfer):** report
only, GO+T as in RGR (A2(R@80) − A2(X@80) ≥ 2).

**KILL:** **K6** target ≥ 0.5 on NR or FR. **KF** FULL night-4 A′ ≥ 3/16 while F2 is true. (**K7**, block-1 target ≥ 0.5 on
a FULL trunk night 2-4, is report only: it raises block 1 and leaves its night-4 gain ≥ 0.25 > 0.15, so F2 is false and
the seed is STOP; review 12-10.) **KS** S1 ≤ 1 on both seeds while F1 holds.

**Verdict order:** VOID → STOP → KILL → GO (F1-F3, S1-S5, on both seeds; GO+U when F4 also holds on both, +T when T1
does) → OTHERWISE. (F4 moved to a secondary line 12-10, before data: the milestone claim is savings after rule-made
forgetting; use protection on 8 V items has an estimated 35-45% count miss per seed.)

## Declared reading choices and deviations from the design (written before any data)
1. **Bank count (deviation).** The design asserts 108 eligible bank items. That is the TEST bank count WITHOUT the foil
   filter; with `FOIL_MIN = 3` (as RGR, required by the design) `ab17` drops and 107 remain. U keeps the 4 spare items the
   design names; the **donor set is 19 items, not 20** (never read; FR's block is norm-matched to block 1 per layer and
   path, so its size does not set its norm). The runner asserts 107.
2. **STOP vs KF.** STOP = F2 false or F3 false. KF (FULL night-4 A′ ≥ 3/16 while F2) is a KILL decided at the trunk; F1
   failing only on the H0 margin (FULL ≤ 2/16) is neither STOP nor KILL and reads OTHERWISE (F1 is a GO line). A trunk
   STOP or KILL (KF, K7) skips day 5 for that seed.
3. **dt** is checked on nights 2-5 (night 1 has no block; its dt is birth to night 1, about 0.58 days).
4. **"Block-1 gain"** (F2) = the block's mean gain at the end of night 4 (gains are uniform under decay; max also
   recorded). **"Block-k target"** = clip((u − θ)/κ, 0, 1) from that night's block record (0 when no used episode).
5. **Runner-set silent / hold** is enforced twice: `mark_silent` and `hold_block` raise in the runner's process, and the
   reader VOIDs any held block in a night record, any day record with a "silenced"/"held" entry, and any night that starts
   with a silent episode no earlier retirement (along that line's lineage) set.
6. **T** is "raise branch off": a recognised block is released (trainable) at its own decayed gain with no jump; an
   unrecognised block decays as on R. This makes R − T the effect of the jump (as RGR's R − T).
7. **FR** keeps the donor block fixed at block 1's decayed gains at branch time; the night-5 rule then treats it as any
   block (raise if recognised, else decay).
8. **Ablations**: separate lines from day 1 (identical to FULL until the rule differs), report only; never a verdict input.
9. **Seed 12 gate**: run only if seed 11's trunk gate is PASS, its file checks pass, and its day 5 shows no K6 (KS needs
   both seeds).

## Report only: RGR lessons (added 12-10 after the RGR registered verdict, BEFORE any seed-11 data)
RGR's registered run was KILLed by K2 (trunk night-4 C at the never-told confabulation floor on seed 9; the floor grows
with nights, 0.19 → 0.44) while every RGR line passed. UGE-CR has no K2 clause and none is added; these are read-validity
reports, never verdict inputs: trunk C − floor at night 4 (FULL, H0) and the FULL floor at nights 1 and 4; the floor of
every arm at s=80; strict A1 hits at s=80 whose reply is first-person (`wrong_person_A1_s80`: the scorer credits "I'm a
vegetable called the parsnip") and the count without them (`strict_A1_s80_listener`). A GO whose S1-S3 margins vanish
on the listener count is reported as such.

## Predictions (not bars)
F1 and F2 hold, A′ about 0-2/16; B′ forgotten with A′ (report; prerequisite (b) missing); F4 holds by shared fate (U's
re-telling raises block 2, V survives); S1, S2, S4 reproduce the RGR dev read (about 5/8 vs 0); the risk is S3 on a seed
with a strong donor block (the seed-8 pattern). Floor bars (F3, S5) stay at 1/8 although RGR seed 10 sat exactly on S5's bound: a one-item miss there is expected noise,
not news (review 12-10 proposed 3/16; rejected, no weakening of a mechanism bar).

## What a KILL would mean
Each is a verdict on this method, not on the capability. KF: A′ still expressed outside block 1 (copies or
generalisation); next a per-block Δ read on A′. KS: with the other blocks decayed, a reinstated block gives no savings;
check prerequisite (c). K6 or K7: scoring only used episodes is not content-selective; next per-episode novelty
normalisation.

## Smoke (12-10, 0.1B CPU, seed 11, 6/4-step nights; VOID by design, plumbing only)
`SMOKE=1 SEEDS=11 bash brain/experiments/jobs/2026-12-11-decay-blocks-step0.sh` (dir `_scratch/decay0full/smoke`): 60 stages,
all rc 0 (trunk full / h0 / nu, donor, gate, both ablations, branch5, all five arms with s=1 snapshots); the reader
computes every line and reads VOID (smoke files, 0.1B, smoke sizes, night-1 A′ and H0 A′ floors). Mechanics seen: dt =
1.000 on nights 2-5; block-1 gain 1 → 0.5 → 0.25 → 0.125 by night 4 (no recognition at 6 steps); retirement fires on
consolidated items (B′ at the night-2 onset); the night-5 list and draw hashes are equal on R, X, T, FR (6 retired on each).
**Design risk seen in the smoke, RULED before registration (12-10):** a PERMANENT identity exchange recalled during a
day counted as "used" (nights 3-5 each scored one); on FR the donor block, which replayed the identity episodes on its own
night 1, scored it at u = 1.64 ≥ θ, i.e. K6 fired on an identity recall, not on A′ content (K7 could fire the same way).
**Ruling:** "used" = a non-permanent episode with last_used > last_sleep. Identity is replayed into every block every
night, so its recall carries no block-specific signal; permanent knowledge is kept by permanence, not by block gain.
`n_recalled_permanent` is recorded report-only; `n_scored_permanent` must be 0 (VOID otherwise). The smoke above predates
the ruling. **Post-ruling smoke** (6c7efbc09, `_scratch/decay0full/smoke2`): 60/60 stages rc 0; n_scored_permanent = 0
on every night (n_recalled_permanent 1 on nights 3-5, report-only); FR's donor block now decays (u = 0.60, was raised at
1.64); every file stamped 6c7efbc09, clean tree; the reader reads VOID only for the smoke reasons (smoke files, 0.1B,
sizes, A′ floors).

## Pre-registration review (12-10, 2 fresh sonnet lenses: logic, traps; before any seed-11 data)
Applied: greeting-fetch use artefact (blocker: days 2-4 ungreeted, fixed day-5 greeting, VOID on residual A′/B′ use;
a real-life hazard for Step 1: a reactivation-strength bar for "use", closest prior non-monotonic plasticity, Newman &
Norman 2010); K7 unreachable as a KILL (report only); dose-exact night-5 control by construction (shared retirement);
S1 wording; missing records VOID (not silent pass/fail); brain/ tree stamp (a docs commit no longer VOIDs a live run);
replacement seeds 13/14 for the night-1 encoding VOID only (prior 1.5B night-1 A′ 6, 10, 12, 13 of 16) with an early
stop after night 1; H0 VOID 6 → 4/16 with an attribution margin on F1 (H0 − FULL ≥ 4, stricter) and KF on the absolute
count; report-only V log-odds FULL − NU and per-night used composition; seed_status runs the VOID checks. Rejected:
widening the F3 / S5 floor margins to 3/16 (would weaken a mechanism bar). Estimated residual risks (reviewers): F2
spurious ≈ 5%, F3 ≈ 10-15%, F4 count miss ≈ 35-45% (a GO line: OTHERWISE, not STOP).

**Post-review smoke** (987d386fa's code, `_scratch/decay0full/smoke3`, 0.1B CPU, VOID by design): 60/60 stages rc 0; days
2-4 ungreeted; the fixed day-5 greeting fetched only the identity episode; the shared night-5 retirement ran on both
day-5 homes (A, E: 5 retired each), no arm re-retired; every night's flags match its line; no A′/B′ episode scored as use
on FULL nights 2-4 nor on NR; one code stamp, clean.

## Result (registered run, seed 11, 1.5B, workstation dant123-wk) — 12-10: **STOP** (F2), seed 12 not run
Read: `brain/experiments/results/decay_blocks_step0/read.txt` (`decay_read.json`, gate_11.json); no VOID (one brain/
Python stamp fff8f12a35fb005f, clean; flags, dt 1.000, used_onset A′/B′ 0 on FULL nights 2-4, no permanent retired or
scored). **F1 holds** (FULL night-4 A′ 0/16 vs H0 5/16, margin 5), **F3 holds** (C 3/8 vs 2/8, identity 2 = 2, floor
0.375 vs 0.25: exactly on the bound), **F2 fails**: 32/32 A′ episodes retired at the night-2 onset, but block-1 gain
at the end of night 4 is 0.556 (> 0.15). STOP skips day 5; the savings lines S1-S5 were not reached.

Cause, as recorded (2 fresh sonnet skeptics, 12-10: recompute, diagnosis; both PARTLY_REFUTED my first wording): at
the night-2 onset block 1 (A′, B′) scored the NEW day-2 U telling "Damson is my favourite jam." at u = 2.07 ≥ θ (the
other 22 used tellings ≤ 0.72), so block 1, still at gain 1, took the raise branch and did not decay (a no-op on the
gain, not a raise); night 3 decayed it to 0.5; night 4 scored Damson again at 1.38 (target 0.38) and released block 1,
which ended night 4 at 0.556 (max 0.929). K7 (report only) fired. Damson was never in block 1; it shares the frame "X is
my favourite Y." with A′ item f05 ("Leek and potato is my favourite soup."). "The score matches the frame, not the
content" is a hypothesis consistent with the data (no frame/content control was run). Ablations (report only): the
forgetting is retirement's (retire-only A′ 2/16, decay-only 5/16 = H0); decay adds the rest. Abstentions 0 in every
read; `where_ran.py` reads "unknown" (the files record host dant123-wk).

**Verdict on the method:** use-gated expression with the RGR mean-token likelihood-ratio score at θ = 1 is not
content-selective when a block is scored at the night-2 onset; consolidation retirement works as designed (32/32 at
the first onset, the forgetting is its). The capability stays open.

### Exploratory addendum (12-10, after the verdict; not registered)
`results/decay_blocks_step0/screen/` (`recog_screen.py`, 3 homes: UGE s11 FULL after night 4, RGR trunks s9/s10):
block 1 scored on its own tellings (A′, B′) vs every telling never in it, with the other blocks at gain 0 ("alone" =
the night-2 onset, block 1 is frozen after night 1) or at their saved gains ("current"). Mean-token (the rule): alone
margins own-min − other-max −0.01 / +0.32 / +0.08, with other-max 2.07 / 1.76 / 1.45 (θ = 1 sits far below; the top
others are "… is my favourite …" / "My X is called …" tellings). Base-surprisal-weighted lift (Σ s_t L_t / Σ s_t,
s_t = −log p_birth): alone margins +1.03 / +1.03 / +0.87 (own-min 3.91 / 3.93 / 3.76, other-max 2.89 / 2.91 / 2.89).
But no fixed bar fits both contexts (UGE s11 surprisal-weighted: alone needs (2.89, 3.91), current (2.50, 2.71)): the
score's scale depends on what the other blocks express. RGR "current" reads are confounded (B′ was replayed into
blocks 2-4). **Next method (not built):** a context-normalised, surprise-weighted recognition score (e.g. relative to
the block's own score distribution over the night's texts), screened offline on these homes before any build.

**Retirement-only savings probe (exploratory, seed 11, 1 seed; `results/decay_blocks_step0/ro_probe/`):** day 5 and
night 5 branched off the retire-only home (block gains never touched: block 1 at gain 1 on nights 2-5), arms R (block 1
kept), X (removed), FR (donor), identical night-5 draws. Strict A1 at s=80 R 1 / X 2 / FR 3 of 8 (s=240 1 / 2 / 3); no
savings. A retired trace that stays expressed while later blocks train on top of it is not reinstated by re-telling:
taking unused blocks OFF line (SSR/RGR's hold, here the gain decay) is the necessary half, so content-selective
recognition is the critical path.

**All-blocks screen (exploratory, seed 11; `screen/recog_screen_all.*`):** every block scored ALONE (other blocks at 0)
vs the birth base, own = its night's tellings. Base-surprisal-weighted lift separates own from other in each block
(margins block 1-3 +1.03 / +1.11 / +1.49, donor +0.74; block 4 +1.96 once U, absorbed by block 2 before night 4, is
excluded) but the scale differs per block (block 2 own-min 2.12 < block 1 other-max 2.89). Self-calibrated (score /
median own score at freeze): own-min 0.64 / 0.55 / 0.69 / 0.68 / 0.70, other-max 0.47 / 0.26 / 0.42 / 0.32 / 0.57: a
common relative bar near 0.6 has no false recognition on one seed, thin on the donor (0.57). Mean-token alone fails on
blocks 1 and 4. A lead from one seed, post hoc; scoring lever count 2 -> design round before a third.
