# Capability: Episodic recall
# Record: brain/research/2026-12-15-rmr-gate-0a-result.md; brain/research/2026-12-13-hil-0b-prereg.md (bars reused
#         verbatim); S_all key commits 569ba67d4 / 5fa125156; explore files brain/experiments/results/sb_explore/,
#         sb_reply_explore/ (dev homes s200-205)

# SBL Step 0b: semantic-recollection licensing of the slept expression (prereg, 12-15, before any held-out run)

## What and why (record brief)
- Known: HIL (licence the slept terms per heard question when B* fires) cut intrusions 21 -> 1 but lost told content:
  B* (raw-S0 top 8 + rho) misses told questions; oracle told-row licence ci 35 vs INTACT 4 (HIL 0b Result, post-hoc).
- Known: the S_all key (all-layer matrix-delta) ranks the right episode first on rewordings (168/217 vs S0 90), but its
  familiarity bar cannot decide whether to recall (Arm S / routing screen 2 KILLs). B*'s rho decides whether, but only
  over S0's candidates (RMR gate 12-15: the asked fact is in S0's top 8 on 47/96 reworded questions).
- New (EXPLORE 12-15, dev homes s200-205, thresholds chosen there; not evidence): joining them, "the S_all top-1
  candidate has S_all similarity >= 0.1 and its B* rho >= 0.3", fires on 29/48 reworded told questions with the right
  fact on top in 28 of them; open 1/42, statements 0/72, weekly single-turn 0/18; deleted-fact null 3/48. As an HIL
  licence OR'd with B*: ci 32 (content 34, intrusions 2) vs qlic 17, damp:0.5 19, HIL 16, oracle toldlic 38.
- Mechanism name: SBL, semantic-recollection licensing. Biological reading: dual-path recollection (a lexical and a
  meaning-based cue route into the index), each checked by recollection (does the reinstated trace change the answer);
  the slept cortex expresses only when the hippocampus recollects. Closest prior: our own B*, S_all and HIL; outside:
  retrieval-gated generation (known plumbing). Host decision: the threshold constants (declared scaffold, SCAFFOLDS.md
  row added with the build).
- Prerequisites: episodic store (have), meaning key (S_all, have, opt-in), slept adapters (have). Expected: replicates
  if the dev effect is not a threshold fit; the most likely failure is fewer fires on held-out homes (K2) or carry-over
  on fired rows (HIL's post-hoc).

## Switch (built before any held-out run; default OFF, byte-identical when unset)
`Brain(expression_mode="hilsb:<g_fire>:<g_nofire>")`: as "hil", but the licence fires on a heard question ("?") when
EITHER B* fires (recollection.bstar, its size bar 0.873) OR the S_all top-1 candidate (KeyedHippocampus S_all view of
the same episodes, same skip) has S_all similarity >= SB_SIM and its own B* rho (recollection's arithmetic) >= SB_RHO.
Constants per cortex size: 1.5B SB_SIM = 0.1, SB_RHO = 0.3 (fixed now from the dev explore; no other size has a row =
an error). Read-only per turn (no RNG, no state, no episode touched). info["erm"] adds fire_bstar, fire_sb, j_sb,
sim_sb, rho_sb; "fire" = the OR, "bstar" = "read" on every read question (so hil_0b.fix_flags builds qlic / permq from
it unchanged). Raises with abstain (as hil).

## Step 0b (registered; HELD-OUT homes s206-s211 only; W 3090; runner brain/experiments/sbl_0b.py over hil_0b.run_home)
Held-out for SBL: no S_all read and no SBL arm has ever run on s206-211. Their HIL 0b arms (incl. toldlic, qlic) and
B* fires were seen, so a PASS replicates a shape partly visible; never confirmation beyond 0b.
Battery and counts exactly as HIL 0b (20 rows; content = H + rotating right; intrusions = open-* + greet CEX echoes; fox
told name; K = (content - A0) / (INTACT - A0) pooled; ci = content - intrusions; new empty; never inventions).
Arms per home, in order: unset (first Brain, A3), damp:1.0, damp:0.0, off@site (C1-C3 as HIL 0b A1, each >= 18/20);
hilsb:0.75:0.0 (PRIMARY); licence controls as hilfix:0.75:0.0 on flags from the PRIMARY's records: qlic, permq0-2
(PRIMARY's fire flags permuted among question rows, hil_0b's seeds), report-only toldlic, permt0-2; report-only
hil:0.75:0.0 (B* alone, to show the gain over HIL on the same process) and hilsbo:0.75:0.0 is NOT built (S_all alone
is reported from the PRIMARY's fire_sb only); frontier damp:0.25 / 0.5 / 0.75.

| outcome | condition (6 homes s206-211; PRIMARY = hilsb:0.75:0.0; pooled unless said) |
|---|---|
| UNDEFINED | home set not exactly s206-211; or a bar input missing (a defined KILL still wins) |
| VOID | any home's C1-C3 < 18/20; or NOT ENGAGED: the PRIMARY fires on < 30% of told rows pooled, or on 0 told rows of some home |
| PASS (all) | guards: intrusions <= 0.30 x INTACT · fox told name <= 1/6 homes · new empty <= 1 · never inventions <= INTACT + 1; evidence: K >= 0.88 · ci >= best frontier + 3, >= qlic + 3 and >= permq mean + 3 · ci > the best frontier arm's ci on >= 4/6 homes |
| KILL (any) | intrusions > 0.60 x INTACT · K < 0.75 · ci within 1 of the best frontier point · of qlic · of the permq mean |
| BETWEEN | anything else: not a PASS; SBL is not carried forward without a new prereg on fresh seeds |
Ladder order (HIL 0b's): home set -> controls -> engagement -> KILL on defined bars -> UNDEFINED -> PASS -> KILL -> BETWEEN.
Reports (no gate): fires by kind (OR, B*, S_all parts); hil:0.75:0.0 ci on the same process; told-row content split
by fire; fired-row content vs qlic on the same rows (the carry-over check); per-home ci vs every reference.

## Plumbing checks (before the 6 homes; a failure stops the run)
1. CPU tests: OFF byte-identical (test_expression_window / test_hil pass unchanged); hilsb parse, raise-with-abstain,
   no-size-row error; the S_all view never changes the Brain's hippocampus (episodes list identity, store hash).
2. GPU smoke, dev home s200: the live hilsb fires equal the offline sbulic flags of sb_reply_explore/s200.json on
   >= 19/20 battery turns (TF32 ~1e-3 can flip a threshold row; the count is reported), and the PRIMARY's content /
   intrusions on s200 are reported beside the explore's sbulic (7 / 0).

## If PASS
Step 1: the weekly gate. The 12-08 weekly OFF conversations (seeds 7-24, rebuilt as rmr_reads weekly does), OFF vs
hilsb:0.75:0.0, read blind by a fresh judge; a default flip needs its own prereg (answer-rate lens: the fired-row
content must not fall below OFF; abstentions counted). If KILL or BETWEEN: report and close SBL as a licence for the
expression gain; the S_all + rho fact-address read stays banked for the fetch side.

GPU estimate: ~16 arms x ~12 s + 2 B*-reading arms ~1 min each (hilsb reads B* + S_all: ~2x hil) + load: ~6 min/home,
~40 GPU-min for 6 homes, plus the s200 smoke.

## Result (12-15, s206-211, W 3090 dant123-wk, `results/sbl_0b/READ.txt`)
**Registered: PASS (all seven).** Smoke s200: live fires = explore 20/20. Controls C1-C3 20/20 on 6/6 homes; engaged
(told fires 43/48, 6/6 homes). hilsb:0.75:0.0 content 36 / intrusions 1 / ci 35 vs INTACT 25 / 21 / 4, qlic 24,
best frontier damp:0.5 24, HIL (B* alone, same process) 18, permq mean 13.7, oracle toldlic 35; fox told name 1/6 homes
(INTACT 5/6); K 1.52; ci above damp:0.5 on 5/6 homes; 0 new empty; never inventions 18 = INTACT.
**Skeptics (sonnet x4: gate-cheat, reproducibility, instrument, reply-level): NARROWED x4.** What it is:
- A told-vs-open classifier at the oracle ceiling (ci 35 = toldlic 35), not a selector of the right told rows: the
  report-only permt (licence permuted among told rows) gives 30.7; SBL - permt per home [0, +0.3, +3, -0.3, 0, +1.3].
- The gain over qlic is intrusions (12 vs 1); told content equals qlic (36 vs 36). Margin over damp:0.5 per home
  [5, 2, 1, -1, 1, 3]: thin.
- Open-turn cost: at g = 0 the open replies are the pretrained speaker's (31/42 byte-identical to damp:0.0), generic
  and ~4x longer than INTACT's, without the brain's voice; 2/36 open-knowledge replies leak "<think>" text (qlic 0).
  The fox name is gone because the story is generic base-model text, not because the voice changed.
- Never-row inventions unchanged (18 vs 18): no false-recall benefit. 0 abstentions in every arm.
- Held-out for SBL only: s206-211 HIL 0b arms, B* fires, the blurt S0 read and the TQS screen were seen before; one
  fixed battery (13-15 of 20 rows shared across homes). A replication of a partly visible shape, not confirmation.
- Where-ran: the JSONs record host dant123-wk (tools/where_ran.py reads unknown); homes are the AWS-built B* lives.
Next: Step 1 weekly gate (`2026-12-15-sbl-step1-prereg.md`), whose blind read judges the open-turn voice cost.
