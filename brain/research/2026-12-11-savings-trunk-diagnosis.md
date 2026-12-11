# Savings arc: why the RFG trunk failed, and one sturdier-trunk test (12-11)
Status: DESIGN + pre-stated EXPLORE (not run, nothing built). Inputs: RFG exploration s13-16 (AWS g5), two diagnoses
with fresh-context skeptics (both PARTLY). Every number is re-read from the file cited. Paths:
`R` = `_scratch/rfg_explore_1210_raw`, `A` = `_scratch/brainv2/aws`, results `brain/experiments/results/rfg_explore_1210/`.
Context: HANDOFF "12-10..11" closed the savings timebox; reopen "only with a sturdier trunk".
## 1. What failed, per seed
| seed | night-1 strict A′ /16 | verdict | failing line |
|---|---|---|---|
| 13 | 10 (`R/rfg_s13_files/probe_full_13_1.json:629` 0.625) | STOP | F3 (`READ.txt:8`); day 5 S1, S2 (`READ_s13f_with_s15.txt:5`) |
| 14 | 5 (`probe_full_14_1.json:629` 0.3125) | VOID | night-1 floor 10/16 (`READ.txt:25-26`) |
| 15 | 14 (`probe_full_15_1.json:629` 0.875) | GO+U+T | none (`READ.txt:27-44`; strict A1@80 R 7 X 2, `:44`) |
| 16 | 4 (`probe_full_16_1.json:629` 0.25) | VOID | night-1 floor (`READ.txt:96-97`) |
VOID line: `N1_AP_MIN = 10` (`brain/experiments/decay_blocks_step0.py:1045`), early stop at :1949-1953.

**s14 / s16: answer collapse after night 1.** Exact-reply groups (lower-cased, my recount over all 58 rows of
`probe_full_1?_1.json`, keyed by item id): s14 "I'm crocheting a blanket in ochre" (f08's telling) on 12 rows, none of
them f08's own question (f08 answers "...is a puffin."); "My local library is in Hackney" (ab39's telling) on 11 rows,
1 of them ab39's own question (a perspective echo, not an attractor). s16 "I'm (called) Nova, a young digital brain" on
14 rows, "You're Dan, my friend" on 3 more (the identity rows themselves are answered correctly, 2/2, with other
wording). Rows in a group of >= 3 identical replies: s13 3, s14 23, s15 4, s16 20; largest group 3 / 12 / 4 / 7.
Ap misses that are first-person user-voice replies: s13 3/6, s14 9/11, s15 0/2, s16 7/12. Exact-attractor rows among
Ap misses: s14 3 (ab24, ab37, f11), s16 3 (ab33, ab05, ab40). So the collapse alone does not explain the VOIDs (removing
it gives at most 8 and 7), and perspective-blind scoring gives s14 8, s16 9 (skeptic recount): still < 10. The defect is
the cortex's reply after sleep being drawn to verbatim tellings and identity text, in the user's voice.
Only like-for-like read: s11 on the 3090 (`_scratch/decay0full/probe_full_11_1.json`), largest group 2 (36-row s7-s10
reads also 2, `wt-mixday/.../probe_trunk_{7..10}_1.json`); s7 scored 6/16 with no collapse.

**Dose is identical** on all four seeds: 300 steps, 43 episodes replayed, sleep_cfg {240, 5e-4, kl 3.0}
(`night_full_1?_1.json` steps / n_replayed / sleep_cfg); the same dose on s7-s11 (e.g. `night_full_11_1.json`).
Night 1 took 425-436 s on the A10G (`night_full_1?_1.json:1395/1397`) vs 157.7 s on the 3090 (`night_full_11_1.json:631`).

**s13: F3 is a two-item miss on 8 items against a 1-item bar.** C FULL 0.5 vs H0 0.875, identity 2 = 2, floor 0.25 vs
0.1875 (`A/20261211-0246-780262/rfg_s13f_files/gate_13.json:22-33`; probes `rfg_s13f.log:26,29,32`). Rule
`decay_blocks_step0.py:1280-1281`, F3_M 1/8 at :1045, C = 8 items at :76. Of H0-right/FULL-wrong items, f34 is real wrong
content (borrows sibling ab12's "cello"); ab12 and f30 are the right content in the first person. The s13 trunk is
deterministic (12-10 and 12-11 runs identical: `READ_s13f_with_s15.txt:2`), so F3 has an effective n of 1.

**s13 savings margin = headroom, not forgetting depth.** FULL night-4 A′ is 0 on both s13 and s15 (`READ.txt:12,34`).
A1 encoded on night 1: s13 5, s15 7 (`split_13.json:35`, `A/20261210-2356-190107/rfg_s15_files/split_15.json:39`).
X (block 1 removed) relearns A1 to 0.625 = 5/8 on s13 (`rfg_s13f.log:42`), leaving one headroom item; R 0.750 = 6/8
(`:39`). On s15, R − X = 5 is 4 encoded items plus 1 unencoded (skeptic recount), so encoding is not the only driver.

## 2. Causes that survived the skeptics
1. **Trunk: post-sleep reply collapse onto told / identity sentences** (s14, s16 only). Strong as a description; its
   origin is open: plan vs sleep RNG cannot be separated (both from the seed; h0 night 1 = full night 1), and late
   over-replay is weak (s14 Hackney captor ab39 17 draws, but f40 17, ab05 18, ochre captor f08 12:
   `night_full_14_1.json` draws.per_item).
2. **Trunk: perspective echo** (right fact, user voice). Adds to (1); does not explain the VOIDs alone.
3. **Instrument: the floor sits near the seed median.** Nine 1.5B night-1 reads: 6, 10, 12, 13, 12, 10, 5, 14, 4
   (prereg `2026-12-11-uge-cr-step0-prereg.md:161` for s7-10; files above), 6/9 pass. Not a fix: no bar moves.
4. **F3 on s13 = small-set noise plus first-person flips**, n = 1 trunk. Not damage to older memories (C is the newest
   set). Re-scoring person-blind or adding a log-odds clause is post-hoc and is NOT adopted (skeptic).
5. **Savings margin = per-seed headroom** (A1 items encoded but not relearned by X). Report-only below; no design change.
Rejected: weak encoding at this dose; hard item draws / missing foils (plans `plan_1?.json` foil_min 3, n_used 107).
Not covered by either diagnosis, checked here: host. Collapse is 0/5 on the 3090 (s7-s11) vs 2/4 on AWS, but AWS g5
reproduces 3090 lives exactly on another config (`2026-12-03-echo-lesion-split.md:52`). Weak; closed for ~5 GPU-min (A0).

## 3. Record: what already failed against this attractor (no rebuild)
REL (`replay_release`) made recency attractors ("Nova." to everything, `2026-12-02-explore-release.md:68-70`); HFC: "the
loop moves to another told sentence" (HANDOFF.md:9); UCD: freed probability went to the strongest permanent reply, "you're
Dan" 29/23/14 vs B 10/10/9 (`2026-12-03-uncoupled-reactivation.md:239-248`); MSH: its drift meter did not track (VOID,
`2026-12-03-min-snapshot-hold.md:69-73`). Lesson: every lever that changes the loss or the replay set on EVERY seed moves
the attractor. Blurting lever count 13, latest CDS STOP (wt-mixday HANDOFF). A new lever must leave non-collapsing
nights untouched.

## 4. Proposed change: capture-stopped night (CSN), switch `Brain(sleep_capture_stop=None)`, default OFF
Mechanism (brain-read, no new loss term, no replay-set change). At checkpoints k = 60, 120, 180, 240 (before the update
of step k; the existing `sleep(trace=)` hook: read-only, no grad, no RNG drawn) the adapted cortex gives a greedy
32-token reply, in its own speaking frame, to each of tonight's heard "User:" turns (the brain's own stored tellings, no
probe or test text). A reply is CAPTURED when >= 60% of its tokens reproduce ANOTHER stored episode's body (a telling or
a permanent identity text). CAP(k) = the largest number of turns captured by one source episode. If CAP(k) >= 6, the
night ends and the adapters are restored to checkpoint k − 60 (k = 60: to the night's start state). Otherwise the
night runs exactly as now. Applies to every night of every line and arm when ON.
- **Byte-identical where it does not fire**: a night whose meter never reaches 6 has the same adapters, draws and loss
  as OFF (test: OFF vs ON-not-firing on the 0.1B fixture, adapters equal bit for bit). This is the property REL, HFC
  and UCD lacked: s13 and s15 should not change at all if the meter is quiet on them.
- **Biology**: reactivation of one assembly is self-limiting (short-term depression in CA3 recurrents is one modelled
  account); CSN stops a night that strengthens one assembly until it answers every cue. The rule is a scaffold.
- **Declared scaffold rows** (`brain/SCAFFOLDS.md` when built): 60-step checkpoints, 32 tokens, 60% overlap, CAP >= 6
  (probe groups 3-4 on passing seeds, 7-12 on failing), restore-to-previous; fixed now, never tuned. Closest prior: MSH
  (meter + hold); CSN's meter is the failure itself (capture, not drift KL) and its action is stop + restore.
- No bar relaxed: N1_AP_MIN 10, F1-F4, S1-S5, K-lines, sizes, scorer all as in the RFG runner.

## 5. Pre-stated EXPLORE (seeds 17-20; dev seeds 13-16 first). Exploration tier, never a default
**A0 (3090 via `tools/gpu_queue.sh`, ~5 GPU-min):** s14 day 1 + night 1 + probe, OFF. Largest group >= 6: not
AWS-specific (expected). <= 2: stop, a host/numerics fault comes first.
**A (dev, AWS g5, s13-16, night 1 only, OFF re-run with the meter read-only, then ON):**
- INSTRUMENT (else VOID-instrument, stop, no re-tune): OFF meter reaches CAP >= 6 by step 240 on s14 AND s16, and
  stays < 6 at every checkpoint on s13 AND s15. OFF probes reproduce the banked rows (else UNDEFINED).
- Report-only, same OFF runs: probe snapshots at s = 120, 240; one OFF night 1 on s14, s16 with sleep seed + 1.
- PASS-A: ON strict A′ >= 10 on s14 OR s16, largest probe group <= 4 on both, and s13, s15 byte-identical to OFF.
  KILL-A: ON < 10 on both, or a quiet seed changes. Either KILL closes CSN.
**B (test, AWS g5, s17-20, only after PASS-A):** full RFG lives with day 5, CSN ON on every line and arm, h0 as
registered; plus an OFF night-1-only life per seed (paired control, report only).
- Bars, all unchanged: VOID → STOP → KILL → GO precedence of the RFG reader; GO = F1-F3 and S1-S5 on every non-VOID
  seed, >= 2 non-VOID seeds. Added CSN lines: STURDY = ON non-VOID on >= 3/4 (s13-16 OFF: 2/4; 3090 history 4/5);
  ENGAGE = the meter fires on every seed whose paired OFF probe collapses (largest group >= 6).
- Report-only (stated now): headroom per seed = A1 items encoded on night 1 that X@80 misses, next to R − X.
- **Reopens the savings arc**: STURDY and pooled GO → prereg a six-seed CONFIRM (42/43/44/100/101/102) with CSN ON and
  a skeptic, before any claim. **Closes it for good at 1.5B on this trunk**: (a) A0 / A fail or KILL-A (no lever left
  that does not move the attractor; reopening then needs the blurting / perspective defect solved first), or (b) STURDY
  holds but S1 fails on >= half the non-VOID seeds (the saving itself is seed-dependent, not trunk-limited).
  Anything else: report only, no rerun, arc stays closed.

## 6. Cost (A10G g5.xlarge, about $1/GPU-h; measured stage times)
Day 1 47.8-49.5 s (`day_full_1?_1.json:752-763`), night 1 425-436 s, probe 59-62 s (`probe_full_1?_1.json:659`); an
early-stopped life 8.9-9.1 min (`rfg_s14.json:9`, `rfg_s16.json:9`); a full day-5 life 146.6 min (`rfg_s15.json:3460`),
152.1 min wall for s13f (`rfg_s13f.log`, last line). Meter: 4 reads x 43 turns x 32 greedy tokens, est. +2 min/night.
A0 ~5 GPU-min on the 3090. A: 4 OFF+meter+2 snapshots (~15 min each) + 2 sleep-seed OFF (~9) + 2 ON firing (~10;
quiet seeds need no ON run, they are byte-identical by test) ≈ 1.6 GPU-h, ~$2. B: 4 x ~150 min + 4 x 9 min ≈ 10.6
GPU-h, ~$11. Build: `sleep.py` kwarg + `Brain` switch + runner flag, sonnet tier, ~2-3 h with tests. Under $50/day.

## 7. Honest prediction
- A0: collapse reproduces on the 3090 (~85%). A INSTRUMENT ~45%: the meter reads replies to tellings, not questions,
  and whether those collapse with the probe is unknown.
- PASS-A given the meter tracks: ~30%. s14 / s16 recall at an earlier checkpoint must already be >= 10 strict with
  the user-voice echo still present (9/11 and 7/12 of their Ap misses are first-person); that echo is the 13-lever
  blurting defect CSN does not touch.
- B reopening the arc: ~10% overall. **Most likely outcome: KILL-A or VOID-instrument in ~2 GPU-h, and the savings
  arc closes at 1.5B on this trunk**, with the gate (RFG recognition 2/2) banked as is.

## Result (12-11)
A0 DONE (commit bb088c053, `results/rfg_explore_1210/A0_s14_3090.txt`): NOT AWS-specific. On the 3090, s14 night 1 collapses
the same way: largest group 14 vs 12 on AWS, "I'm crocheting a blanket in ochre.", strict A' 5/16 on both hosts, 44/58 rows
identical (recount by a second reader matches). **Decision: Step A is NOT run** (owner rule 11-28: stop runs predicted to
fail). This doc's own count shows that removing every attractor row lifts s14 only to 8 and s16 to 7, below PASS-A's 10, so
CSN cannot pass by construction. **SAVINGS ARC CLOSED at 1.5B on this trunk** (close-condition (a)). It reopens only after the
told-fact echo / blurting defect is fixed. The RFG gate stays banked (`Brain(block_gate="rf")`, default OFF).
