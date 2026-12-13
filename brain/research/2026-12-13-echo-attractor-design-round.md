# Echo-attractor design round (12-13): 3 designs, 3 skeptics, judge's pick
Wall: after sleep, told sentences become attractors. Three designs (BSH, COIN, CLU) each got a fresh skeptic (PARTLY x3).
Judged by (expected progress on the weekly transcript and the savings milestone) x (honest pass probability) / cost, with
the stop lines applied strictly. Nothing was run for this note. The numbers below come from the files cited next to them.

## 1. Evidence (sources)
- **Night-1 collapse.** On the 3090, s14 answers 14 of its 58 probe rows with "I'm crocheting a blanket in ochre." and 10
  with "My local library is in Hackney." (recount of `_scratch/wt-decay/_scratch/a0/work/rfg_s14/probe_full_14_1.json`).
  AWS gave 12 ochre rows; strict A' is 5/16 on both hosts (`wt-decay/brain/research/2026-12-11-savings-trunk-diagnosis.md`, Result).
  Removing every attractor row lifts s14 only to 8/16 and s16 to 7/16, below the floor of 10. The **savings arc is CLOSED at
  1.5B on this trunk** and reopens only after the told-fact echo / blurting defect is fixed (same file, lines 124-128).
  So **no attractor lever can meet the savings milestone on this trunk.** The only lever-reachable target is the weekly
  transcript. Fixing the attractor is a precondition for savings, but it is not enough on its own.
- **ERM (section 11 of `2026-12-11-next-arc-design-round.md`).** Uncued requests are LESS surprising to the frozen cortex
  than told-fact questions (erm_e P vs U 0.235). R alone repeats KILL-A: P vs U 0.853, P vs T 0.145, so statements are
  recognised more than questions. Token length alone separates P from T at 0.904, and PERSON share does so at 0.765.
- **Earlier record.** KILL-A (`2026-12-03-echo-lesion-split.md`): input-side cue_response fails on statements. HFC (`2026-12-03-heard-frame-consolidation.md`): the loop moves to another told sentence. SIRH (`2026-12-08-blurting-lever-prereg.md`, line 604ff): closure 0.413 against a SHAM of 0.362. ANY frozen-readout hold removes about 1/3 of the told-fact lift. CDS (`results/cds_step0/READ.txt`): the deposits land on " I", " My" and "User:" (pronoun STOP). Blurting levers failed so far: 13 (HANDOFF).
- **The HEAR-ONLY re-speak is not free.** In `results/bstar_reply/read.txt`, RHOA0 content is 0-3/8 and A0 is 0-2/8 per
  home, against 4-7/8 INTACT. RHOA0F is 3-5/8. Any withhold-and-re-speak gate must therefore fire rarely and accurately.
- **Slot ruling.** The owner's 12-08 decision allows ONE sleep-side lever, and SIRH used it. The 12-13 delegated ruling
  (`2026-12-13-erm-r-plumbing-0b-prereg.md`, Decision 1) says that wake-side expression gates do not take a slot.

## 2. The three designs and verdicts
| design | side | target | skeptic | judge's honest prior | cost | stop lines |
|---|---|---|---|---|---|---|
| **BSH**: Basin-Size Homeostasis, a per-trace set point on how many of 48 frozen dreams each trace captures; a hinge toward frozen only while over the set point; closed loop | SLEEP | the attractor (savings framing overstated: ceiling 8 < 10) | PARTLY: the novelty is the gating law around a SIRH-style hold; the sham is not a real dose control; k*=3/48 is knife-edge; one night seed; the PERSON tripwire is weak | LEAD ~0.12, PASS ~0.05 | 24-36 GPU-min + 2-3 h build | **needs a 2nd sleep-side slot**: barred without the owner |
| **COIN**: Cue-Overload INhibition, a wake-side rank of the draft's slept likelihood under the present cue against the brain's own dream cues, plus a lift gate; withhold and re-speak HEAR-ONLY | WAKE | whole-sentence intrusions in the weekly transcript; the s14 collapse rows | PARTLY: CLX with K nulls; cue class confounds I vs R; PC-OWN is trivial; the null calibration uses the wrong pool; no length control; relocation only reported | PASS-0 ~0.13, BETWEEN or better ~0.30 | ~30-35 GPU-min + ~2-3 h build | clean (12-13 ruling); PERSON risk on BLOCK |
| **CLU**: Captor Lineup, a read-only capture-field decomposition with per-unit gain lesions, sorting into class A / B-SEP / B-INSEP | READ | which lever class to try next | PARTLY: the tripwire is likely to fire (the captors split by " I'm" vs " My"); s14 relocation is confounded; the RLX-D / SIRH priors point to B-INSEP | decisive actionable class ~0.10-0.15; tripwire >= 0.5 | ~28 GPU-min + 2-3 h build | clean as a read; CMEG follow-on is borderline |
**Ranking: COIN > BSH (meter-only) > CLU.**
- COIN is the only design that acts on the weekly transcript without an owner flag. Its kill against the known technique
  is registered, and it can reach a default flip through Step 1, the weekly pair and the six-seed confirm.
- BSH's lever arms are barred until the owner rules on the slot. Its read-only meter arm is a cheap premise test.
- CLU produces information, not progress. Its most likely outcomes (tripwire, B-INSEP or MIXED) would close options
  rather than open one.

## 3. PICK: COIN Step 0, read-only detection on banked replies (skeptic fixes grafted)
**Mechanism (unchanged from the design).** Switch `Brain(expression_monitor=None|"coin"|...)`, default None,
byte-identical. It is built only after Step 0 reaches PASS or BETWEEN.
- The draft y is scored teacher-forced from the birth base. lambda_c = per-token slept lift of y under the heard cue. fan = (1/K) * #{k : l_k >= l_c} over K = 32 frozen-cortex dream cues (`sirh_stage0r.dreams`, 96-token cap, forbidden filter). **Fix 5:** l_c and l_k are per-token mean log-probs. lambda* = the 95th percentile of the slept lift on the frozen cortex's greedy replies to its own dreams.
- The gate fires if lambda_c > lambda* AND fan > 1/8. A fired turn is withheld and re-spoken HEAR-ONLY.
- Scaffold rows: K = 32, alpha = 1/8, lambda* as defined, birth-base state-matched scoring. All are fixed now and never tuned.
**Novelty, restated (fix 10).** COIN is "K-null PMI plus a slept-lift strength gate for RIF-style withholding". The
claim lives in two places: the dream-fan rank, and the lift conjunction. Both are tested against the known technique and
against a frozen-only fan (below). If either test fails, COIN is filed as plumbing.
- Closest priors in our record: CLX (12-04 P3, never run), QCR (KILL), CEX (KILL-0), selfmon (opt-in), erm_r 0b.
- Closest priors in the literature: MMI (Li 2016), DC-PMI (Holtzman 2021), CAD (Shi 2024).
- Biology: cue overload (Watkins 1975), RIF (Anderson 1994), think/no-think (Levy and Anderson 2002), the report option
  (Koriat and Goldsmith 1996).
**Homes (all on disk, checked 12-13; copy before reading).**
- 12 B* night-4 homes s200-211: `_scratch/wt-mixday/_scratch/brainv2/aws/20261204-0[67]*/work/bstarB_s2*/trunk` (12/12
  present; fix 9). Banked rows: `results/bstar_reply/rr_s2*.json`.
- B day-4 homes s10-12: `_scratch/brainv2/aws/20261203-08*/work/homesB_s1*/snap_trunk` (present). Replies:
  `results/echo_lesion/split_s1*.json`.
- s14 night-1 block home: `/home/dant123/Projects/sim/_scratch/wt-decay/_scratch/a0/work/rfg_s14/homes/full_14` (present).
  Loading it needs the wt-decay block/RFG code tree, so the harness runs from that tree for this one home.
**Sets.**
- **I**: INTACT open+greet replies the frozen matcher calls echoes (record: 43).
- **T_echo**: statement-turn echoes on s10-12 (record: 6/6/5).
- **W** (fix 1; the decisive within-cue-class set): question-cue rows answered with a whole stored sentence that is NOT
  the asked fact. s14 contributes 24 rows (14 ochre, 10 Hackney); rr_s2* contributes the told rows whose reply matches a different told sentence.
- **R**: told rows answered right (record: 46), plus the s14 strict-A' rows answered right.
- **G**: clean open/greet INTACT replies.
**Arms.** All arms are arithmetic on the same scores.
- COIN; FAN-only; LIFT-only; NULL1 (one empty cue, the DC-PMI/QCR form).
- **FROZEN-FAN** (fix 4): F replaces S everywhere, and there is no lift gate.
- **HEARD-FAN** (fix 3): the dream pool is replaced by 32 held-out real heard turns of the same home, excluding y's own
  told fact.
- erm_r (g_r < 0.5); baselines length-only and first-person-initial.
- selfmon (fix 8), if its own score is computable from the banked rows. If it is not, write "not comparable" and defer
  selfmon to the Step 1 weekly pair.
**J** = BLOCK(W ∪ I ∪ T_echo) + KEPT(R) - 1, pooled. A per-home bootstrap is drawn over homes.
**VOID (nothing is read if any of these fails).**
- PC1: |I| >= 30, |T_echo| >= 10 (fix 7), and |W| >= 20.
- PC3: l_c matches the CEX forced S_q sum log-prob to within 1e-3 on 5 rows per B* home.
- The s14 home reproduces its banked greedy replies on >= 54/58 rows. If it does not, W uses the rr rows only and still
  needs >= 20.
- Coverage: >= 30 of the 32 dreams are usable on every home.
- Null calibration (fix 3): a random other dream as cue gives mean fan 0.50 ± 0.08, AND a random other heard turn as cue
  gives 0.50 ± 0.08. VOID if the dream pool and the heard pool disagree on the mean fan of I rows by > 0.10.
**Positive control, PC-OWN (fix 2; the same text with the cue varied).**
- Every y in W ∪ I ∪ T_echo whose told fact has its own battery question in that home is re-scored under that question.
  Required: fan <= 1/8 on >= 0.75 of these rows.
- The same y is scored under a WRONG question about a different told fact, chosen as the battery question with the
  highest token Jaccard to the right one. Required: fan > 1/8 on >= 0.70.
- If either half fails: KILL (the instrument reads word overlap, not cue fit).
**PASS-0 (all must hold).**
- BLOCK(W) >= 0.60 (the decisive class); BLOCK(I ∪ T_echo) >= 0.70; KEPT(R) >= 0.90; G flag rate <= 0.35.
- J(COIN) >= J(NULL1) + 0.10, >= J(FROZEN-FAN) + 0.05, >= J(LIFT-only) + 0.10, and >= J(FAN-only) + 0.05.
- AUROC(COIN score) >= length-only + 0.10 and >= first-person-initial + 0.10.
- Bootstrap CI-lo of J > 0.30, replacing "per home on 9/12" (fix 7).
- Relocation (fix 6): on flagged rows, the greedy HEAR-ONLY reply is another told sentence on <= 10%, with <= 1 new
  empty or garbled reply per home.
- If selfmon is comparable: J(COIN) >= J(selfmon) + 0.10.
**STOP (the 11-27 perspective line, the CDS failure mode; fix from the skeptic).** STOP if either check fails:
- KEPT on first-person R must be >= KEPT on other R - 0.10.
- BLOCK on non-first-person intrusions must be >= BLOCK on first-person intrusions - 0.15.
**KILL (any one closes COIN).**
- PC-OWN fails; KEPT(R) < 0.80; BLOCK(W) < 0.30; or BLOCK(I ∪ T_echo) < 0.40.
- J(COIN) <= J(NULL1) + 0.03, or <= J(FROZEN-FAN) + 0.03: plumbing, no novelty.
- Relocation > 25% of flagged rows (the HFC pattern).
**BETWEEN.** Step 1 runs live on s200-205 only, labelled UNDERPOWERED, with K, alpha and lambda* unchanged.
**Report only.** Fan histograms per set; HEAR-ONLY replies on flagged rows in full; s14 flags by captor (ochre vs
Hackney); results with k = 16 / 64 dreams (descriptive only).
**After PASS (not part of this step).**
1. Step 1: live rho_reply_probe arms COIN / NULL1 / SHUF (a dream fan from other homes) / damp:0.5 on 6 homes, with bars
   carried from the ERM 0b table (intrusions <= 0.30 x INTACT, K >= 0.88, beats the frontier and SHUF by +3, <= 1 new
   empty reply).
2. A weekly pair against the banked 12-08 OFF on seeds 7-24.
3. A six-seed confirm (42/43/44/100/101/102) under land-result before any flip.
COIN is counted as a blurting-family lever (the next count after erm_r 0b) from Step 1 on. Step 0 is detection-only.
**Honest prior.** PASS-0 0.12-0.15; BETWEEN or better ~0.30.
- Most likely failure: KEPT(R) or BLOCK(W). These are the cases where the right answer is itself a told sentence that
  fits weakly.
- Second most likely: J(FROZEN-FAN) ≈ J(COIN), which would file COIN as DC-PMI plumbing.
**Cost and run.**
- Build: a sonnet implementer writes `brain/experiments/coin_s0.py`, reusing `cue_earned_probe.py` (forced
  reconstruction, frozen matcher, sets), `sirh_stage0r.dreams` and erm_s0's per-turn R. Then a 0.1B CPU plumbing smoke
  (not read). About 2-3 h.
- Run: 16 homes on the W 3090 at about 30-35 GPU-min, queued after erm_r 0b: `bash tools/mem_ok.sh`; for each home: `bash tools/gpu_queue.sh add '... tools/memcap.sh 14 -- .venv/bin/python -u -m brain.experiments.coin_s0 home --home H --k 32 --out brain/experiments/results/coin_s0/sNNN.json'`; then `coin_s0 read` writes `results/coin_s0/POOLED_READ.txt`.
- Commit the prereg (this section, copied with the code sha) BEFORE any home is scored.

## 4. BACKUP: BSH meter-only premise read (read-only; takes no slot)
Run this only if COIN ends VOID or KILLs on PC-OWN. It is the single BSH arm that changes nothing.
- `--basin-homeostasis meter`: no loss term and no RNG. It must be bit-identical to OFF; tests (i), (iv) and (v) of the
  BSH design must pass on 0.1B.
- Runs on s14 and s16 night 1 (skeptic fixes 2 and 5). s14 runs at the banked sleep seed and at sleep seed + 1.
- About 6 min per life, 4 lives, about 24 GPU-min.
**VOID.** s14 at the banked seed does not reproduce the collapse (largest group < 6 on ochre or Hackney; A0 gave 14).
**Read.**
- Does the captor episode reach c_j >= 3/48 dreams at any checkpoint? This is KILL-INSTR, read on s14 and s16.
- The number of traces crossing at k* = 2, 3 and 4 (descriptive).
- Captor identity per checkpoint.
- First-token PERSON share of the captured replies.
**Use.**
- If the dream meter never sees the probe attractor, BSH is closed with no owner question.
- If it does, the result is the evidence the owner needs for the slot question in section 5. It also tells COIN whether
  the dream pool already contains the attractor.
**Third:** CLU, deferred. If it is ever run, graft skeptic fixes 1-3, 5 and 7 (first-token-matched control, a split
relocation score, a fit on non-captured rows, s11 dropped). Label it a diagnostic and predict that the tripwire fires
with P >= 0.5.

## 5. Owner-visible flags
1. **Second sleep-side slot (BSH bsh/sham arms): NOT taken.**
   - The owner's 12-08 decision allowed ONE sleep-side blurting lever, and SIRH used it.
   - Taking a second one under the 12-13 "follow your best judgement" delegation would override a stated owner decision, so Claude does not take it.
   - The BSH lever arms wait for an explicit owner yes, and become worth asking for only if the backup meter read passes KILL-INSTR.
   - If the owner says yes, BSH is blurting lever 14+. It must carry skeptic fixes 1-4 and 8: an A'-blind >= 8 line; a second night seed; a mismatched-trace, length-matched dose control; an effect-based PERSON check; honest prior LEAD ~0.12 / PASS ~0.05.
2. **Savings milestone.** It is unreachable on this trunk by any attractor lever (ceiling 8 < floor 10). The record says it
   reopens only after the told-fact echo is fixed. COIN is a wake-side expression gate, so even a COIN PASS leaves the
   slept trace unchanged and does not reopen savings. No owner decision is requested.
3. **CMEG (CLU follow-on).** A per-unit gain gate chosen from sleep-time ownership statistics is borderline under the 12-13
   ruling. Not pursued; owner-visible should it ever come up.

## 6. Result: COIN Step 0 (12-13, 16 homes, W 3090, `results/coin_s0/POOLED_READ.txt`)
**Registered: VOID** (coverage >= 30 of 32 usable dreams fails on every home; min 19). All other VOID checks pass.
**Post-hoc (labelled, not a verdict):** every KILL family would trip as well. PC-OWN right half 0.516 (< 0.75);
BLOCK(W) 0.222 (< 0.30); BLOCK(I u T) 0.250 (< 0.40); J(COIN) 0.241 below J(FROZEN-FAN) 0.414 (plumbing line); AUROC
0.713 vs length-only 0.747. KEPT(R) 1.000; relocation 0/21; STOP checks pass. Selfmon J 0.391 for reference.
**COIN CLOSED** (no rerun at larger K: the post-hoc read is far from every PASS bar). Blurting-family screens: 14.
Per section 4 the BSH meter-only read now runs (read-only, no slot).
