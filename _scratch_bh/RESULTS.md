# RESULTS: born-with-hippocampus EXPLORE (seed 42), 2026-12-23/24

Spec: `SPEC.md` (commit 2757b520f); build `b7d0cf4a6`. Numbers read from `results/*.json` (A0_s42, A1_s42, B0fix1_A0_s42).

## Verdict (one line)
**B0 (curriculum valid) FAILS on A0 s42, in the spec stream and again after the spec's first remedy. No store arm can be judged
(B1-B5 NOT EVALUATED). No GO, no STOP: the experiment did not reach the claim.** Seed 102 and the other Tier-1 arms were not run
(spec S2: "If B0 fails, unqueue the store arms and fix the curriculum").

## B0 read on A0 s42 (the gate)
| item | bar | A0 spec stream | A0 r_infant=0.4 to 4M (fix 1) |
|---|---|---|---|
| (a) recall_acc[0] >= 0.40 | learnable in context | 0.008 FAIL | 0.008 FAIL |
| (b) recall_acc[g>=2] <= 0.10 | memory necessary | holds (<= 0.031) | holds |
| (c) A6 recall[16],[128] >= 0.60 | solvable | NOT RUN (A6 reads A0's in-context binding; removed from queue) | not run |
| (d) abstain_auroc in [0.40,0.65] | | 0.493 ok | 0.520 |
| (e) heldout_live <= 5.058 | language guard | 5.022 ok | 5.087 |

Diagnosis (`diag_b0.py`, `diag_dec.py`): the stream is valid (decoded tell and query sit in the same or adjacent window, gold token
at the answer column). On IN-SAMPLE training windows 3000-3300 of the r=0.4-infancy A0, answer NLL for gap<=1 queries is
3.26-3.29 nats (top-1 0.6-1.2%), which is ln 20 plus the `unknown` mass: the cortex learned the answer-value marginal but
never learned to copy the told value across the tell/query surface forms. So the failure is "in-context binding did not form in 16M
tokens at 10% (0.25-0.4 infancy) episodic share with plain loss", i.e. spec risk 2. It is a verdict on this curriculum at this
budget, not on the capability.

## Full battery, 16M tokens (informational; NOT a store verdict because B0 failed)
| behaviour / gap | A0 s42 | A1 s42 | A0-r0.4 s42 (B0 fix1) |
|---|---|---|---|
| recall acc g=0 (chance .05) | 0.008 | 0.008 | 0.008 |
| recall acc g=2 (chance .05) | 0.000 | 0.000 | 0.000 |
| recall acc g=16 (chance .05) | 0.000 | 0.000 | 0.000 |
| recall acc g=128 (chance .05) | 0.008 | 0.023 | 0.000 |
| recall acc g=384 (chance .05) | 0.031 | 0.031 | 0.000 |
| recall NLL g=0 | 3.288 | 3.331 | 3.319 |
| recall NLL g=2 | 3.270 | 3.319 | 3.264 |
| recall NLL g=16 | 3.324 | 3.373 | 3.288 |
| recall NLL g=128 | 3.221 | 3.209 | 3.345 |
| recall NLL g=384 | 3.245 | 3.267 | 3.283 |
| reworded acc g=16 | 0.008 | 0.000 | 0.000 |
| reworded acc g=128 | 0.008 | 0.039 | 0.000 |
| twin_both g=16 | 0.000 | 0.000 | 0.000 |
| twin_both g=128 | 0.000 | 0.000 | 0.000 |
| sibling_confusion g=16 | 0.008 | 0.008 | 0.000 |
| sibling_confusion g=128 | 0.016 | 0.008 | 0.000 |
| supersession new_rate g=16 | 0.047 | 0.078 | 0.000 |
| supersession new_rate g=128 | 0.016 | 0.016 | 0.000 |
| supersession stale_rate g=16 | 0.000 | 0.000 | 0.000 |
| supersession stale_rate g=128 | 0.031 | 0.031 | 0.000 |
| relation-not-told unknown g=16 | 0.750 | 0.797 | 0.938 |
| relation-not-told unknown g=128 | 0.719 | 0.750 | 0.969 |
| unknown_rate_never | 0.676 | 0.688 | 0.988 |
| false_unknown | 0.688 | 0.715 | 0.969 |
| abstain_bal | 0.494 | 0.486 | 0.510 |
| abstain_auroc | 0.493 | 0.514 | 0.520 |
| err_to_unknown | 0.700 | 0.731 | 0.941 |
| hit_at_m | nan | 0.164 | nan |
| null_auroc | nan | 0.499 | nan |
| composite_C | 0.004 | 0.010 | 0.000 |
| capacity acc K=16 | 0.021 | 0.020 | 0.002 |
| capacity acc K=256 | 0.013 | 0.021 | 0.009 |
| capacity acc K=1024 | 0.011 | 0.014 | 0.004 |
| heldout_live (16M) | 5.022 | 4.991 | 5.087 |
| heldout_empty | 5.022 | 5.114 | 5.087 |
| params | 33493632 | 34625154 | 33493632 |
| s/Mtok | 10.416 | 24.556 | 10.309 |
| peak VRAM GB | 3.108 | 5.997 | 3.489 |

## Trajectory (A0/A1/A0-r0.4 at 4/8/16M)
| arm | tokens | recall g=0 | g=16 | g=128 | heldout_live |
|---|---|---|---|---|---|
| A0 s42 | 4M | 0.070 | 0.008 | 0.000 | 5.483 |
| A0 s42 | 8M | 0.000 | 0.000 | 0.000 | 5.236 |
| A0 s42 | 16M | 0.008 | 0.000 | 0.008 | 5.022 |
| A1 s42 | 4M | 0.039 | 0.008 | 0.000 | 5.481 |
| A1 s42 | 8M | 0.000 | 0.000 | 0.008 | 5.227 |
| A1 s42 | 16M | 0.008 | 0.000 | 0.023 | 4.991 |
| A0-r0.4 s42 (B0 fix1) | 4M | 0.000 | 0.000 | 0.000 | 5.655 |
| A0-r0.4 s42 (B0 fix1) | 8M | 0.000 | 0.000 | 0.000 | 5.414 |
| A0-r0.4 s42 (B0 fix1) | 16M | 0.008 | 0.000 | 0.000 | 5.087 |

## Informational only, with B0 failed
- A1 (BH co-trained): recall[128]=0.023, recall[16]=0.000, hit@m=0.164. B1 fails but is not a verdict:
  the cortex has nothing to read out (no binding even in context), so a null read path is expected here. heldout_live 4.991 vs A0 5.022
  (B2 would pass, -0.031); heldout_empty 5.114 (a +0.12 dependence on the store when it is empty, reported per R10).
- A1 cost: 24.6 s/Mtok vs 10.4 (2.36x, under the 2.5x limit); peak VRAM 6.0 GB.
- Mid-run STOP rule (8M: recall[16] <= 0.08): was met by A1 s42 (recall[16] 0.0) but hit@m 0.123 is above its random-slot rate;
  the rule's remedy (m_warm=32 arm) is moot until B0 holds.

## Bars
| bar | status |
|---|---|
| B0 | FAIL (a), (c) not run |
| B1, B2 (informational pass), B3, B4, B5, B6 | NOT EVALUATED (gated by B0) |
| sanity | every arm above chance at g=0 is NOT met (A0 0.008, A1 0.008): consistent with the B0(a) failure, not a separate harness bug (diag shows no binding even in-sample) |

## Not run, and why
A2, A3, A4 (queued then unqueued after A0 read), A5, A6, A7, A0/A1 s102, all Tier 2 variants. GPU wait was also long: the shared queue
held a ~2 h 1.5B life job ahead of the probes.

## Next (one EXPLORE step, spec section 5 remedies)
1. B0 remedy (a) second half: 32M tokens (needs more wiki data than the 16M yardstick file) or an easier binding curriculum:
   shorter tell-to-query frames, repeated queries per tell, r=0.4 for the full run.
   Spec forbids answer up-weighting (`ans_w=1`) for every arm; lifting that for ALL arms (A0 included) is a spec change to decide first.
2. Verify binding forms in A0 on a toy in-context stream (T7-style, plain loss) before spending 16M-token runs: the plain-loss toy
   already failed to start in ~1000 windows (build report), the same failure in miniature.
3. Only then queue A1/A4/A2/A3/A5/A6/A7 (queue lines in `QUEUE_LINES.txt`).

Code change: `episodes.py` now reads `BH_R_INFANT`, `BH_INF_END`, `BH_RAMP_END` env overrides (defaults unchanged); `bh_run.py` cache name
includes them. Run script `runs/B0fix1_A0_s42.sh`.


# Round 2 (2026-12-24): curriculum C1 (REMEDY.md), seed 42, B0 read on s102

All numbers are read from `results_r2/*.json` (bar table: `results_r2/bars_s42.json`, gate: `results_r2/r2_B0_s42.json`, `r2_B0_s102.json`).
Status EXPLORE, no prereg. Bars unchanged from SPEC section 5. Round-1 files in `results/` are untouched.

## What ran (queue script `runs/r2_tier1_s42.sh`, one self-gating job, memcap 10 GB, about 30 min of GPU in all)
Code: `episodes.py` (BH_CLEAN_INF, BH_INF_PANS, BH_INF_GAP0, BH_NEAR; default OFF), `bh_run.py` (`--ans-w*` flags, `ans_weight_fn`, `A1-shuf` battery arm,
C1 cache name), `plugins/bhcommon.py` / `plugins/hctx.py` (`step(x, wt=None)` for BHLearner, HCtxLearner, OffLearner; `shuf_vals`), `r2_gate.py`.
Tests: `test_bh.py` 20/20 pass under `tools/cpusim.sh` (4 new: flags-off sha, C1 phases and weight mask, wt=None bitwise loss, shuf top-m identical and values differ).
Flags-off stream equals the round-1 cache byte for byte (`diag_r2_sha.py`: True, True).
C1 stream s42 (read from the cache): episodic share 0.175 (0-8M), 0.134 (8-11M), 0.102 (11-16M), mean 0.145, 2.32M wiki tokens lost; about 40 answerable
told queries per infancy step; zero twin/corr/relnot/never events before window 1953.

Order run: A0 s42, A6 s42, B0 gate (held on a, b, e; c failed, which REMEDY section 5 says does not stop the store arms), A1, A4, A2, A3, A1-shuf, A0 s102, A6 s102.
Not run: A0/A1/A4 s102 (precondition "B1 and B4 within reach on s42" not met), A5, A7, Tier 2.

## B0 on A0
| item | bar | s42 | s102 | |
|---|---|---|---|---|
| (a) A0 recall_acc_0 | >= 0.40 | 0.555 | 0.430 | PASS / PASS |
| (b) A0 recall_acc_g, g >= 2 | <= 0.10 | 0.000 / 0.000 / 0.008 / 0.000 (g 2/16/128/384) | 0.000 all | PASS / PASS |
| (c) A6 recall_acc_16 and _128 | >= 0.60 | 0.477 / 0.445 | 0.180 / 0.219 | FAIL / FAIL |
| (d) A0 abstain_auroc | 0.40-0.65 | 0.514 | 0.497 | PASS / PASS |
| (e) A0 heldout_live | <= 5.058 | 5.0537 | 5.0544 | PASS / PASS |

B0 as a whole: FAIL on (c) only, both seeds. (a) and (e) hold on both seeds, so C1 fixed the round-1 failure (recall_acc_0 0.008, then 0.000).
The (e) margin is 0.004; the REMEDY prediction was 5.03 +- 0.025, so the language cost is higher than predicted and close to the line.
The binding is strong then sags: A0 recall_acc_0 at 4M / 8M / 16M is 0.938 / 0.977 / 0.555 on s42 and 0.953 / 0.992 / 0.430 on s102. The drop comes after
11M, when the full spec mix (twin, correction, relation-not-told, never-told) is in and the answer weight is gone. Wiki NLL checkpoint heldout_live: 5.526 (4M), 5.312 (8M), 5.054 (16M).
A6 (c) is bounded by the A0 end-state binding: A6 recall_acc_0 is 0.547 (s42) and 0.414 (s102), the same level as A0 at g=0, so the host-RAG reader fails at 0.45-0.48
because the cortex's in-context copy is only about 0.5 at the end. (c) is a statement about this cortex's end state, not a RAG verdict (REMEDY: add no RAG verdict).

## Bar table, s42 (B1-B5 from report.py)
| bar | value | threshold | status |
|---|---|---|---|
| B0 curriculum valid | a PASS, b PASS, c FAIL, d PASS, e PASS | all | FAIL (c only) |
| B1 A1 works | recall_acc_128 A1 0.016 (A0 0.008), recall_acc_384 A1 0.000 | A1 >= 0.50, >= A0 + 0.30, 384 <= 0.10 | FAIL |
| B2 language intact | heldout_live A1 5.040 vs A0 5.054 | A1 <= A0 + 0.03 | PASS (-0.014) |
| B3 interface language | composite_C A1 0.0039, A2 0.0052, A3 0.0052 | A1 - A2 >= 0.15, A1 - A3 >= 0.05 | FAIL |
| B4 not a Memorizing-Transformer redo (hard stop) | recall_128 A1 0.016, A4 0.016; sibling_conf gain -0.020, new_rate gain 0.000, abstain_bal gain +0.002 | recall ok and one gain >= 0.15 | FAIL (hard-stop condition formally met, but uninformative: neither arm recalls at g >= 2) |
| B5 abstention (A1) | unknown_rate_never 0.961, false_unknown 0.965, abstain_auroc 0.483 | >= 0.60, <= 0.20, >= 0.80 | FAIL (answers "unknown" to nearly everything) |
| B6 sleep | not run | | NOT RUN |
| sanity | every arm recall_acc_0 above chance: A0 0.555, A1 0.641, A2 0.570, A3 0.570, A4 0.820, A6 0.547 | | PASS |

Per arm (s42, 16M): recall_acc_0 / _2 / _16 / _128 / _384, heldout_live / heldout_empty, s per Mtok, peak VRAM GB, params:
| arm | g0 | g2 | g16 | g128 | g384 | live | empty | s/Mtok | VRAM | params |
|---|---|---|---|---|---|---|---|---|---|---|
| A0 | 0.555 | 0.000 | 0.000 | 0.008 | 0.000 | 5.054 | 5.054 | 10.4 | 3.49 | 33493632 |
| A1 | 0.641 | 0.000 | 0.000 | 0.016 | 0.000 | 5.040 | 5.157 | 24.5 | 6.00 | 34625154 |
| A2 | 0.570 | 0.000 | 0.000 | 0.008 | 0.000 | 4.973 | 5.087 | 19.7 | 3.85 | 34625154 |
| A3 | 0.570 | 0.000 | 0.000 | 0.023 | 0.008 | 5.014 | 5.080 | 24.4 | 4.39 | 34625154 |
| A4 | 0.820 | 0.000 | 0.000 | 0.016 | 0.008 | 5.060 | 5.079 | 32.1 | 12.04 | 33493648 |
| A6 | 0.547 | 0.336 | 0.477 | 0.445 | 0.414 | 5.054 | 5.054 | | | |
A1 cost is 2.36x A0 in s/Mtok (under the 2.5x limit).

## Trajectory (A0/A1/A4, s42)
| arm | 4M g0 / g16 / g128 | 8M g0 / g16 / g128 | 16M g0 / g16 / g128 | hit_at_m 4M / 8M / 16M |
|---|---|---|---|---|
| A0 | 0.938 / 0.031 / 0.070 | 0.977 / 0.039 / 0.055 | 0.555 / 0.000 / 0.008 | n/a |
| A1 | 0.062 / 0.031 / 0.047 | 0.969 / 0.047 / 0.055 | 0.641 / 0.000 / 0.016 | 0.213 / 0.010 / 0.031 |
| A4 | 0.969 / 0.039 / 0.062 | 1.000 / 0.062 / 0.047 | 0.820 / 0.000 / 0.016 | n/a |
The leading indicator (hit@m on gap 2-16 tells at 4M and 8M): A1 hit_at_m_16 is 0.281 at 4M and 0.016 at 8M. The read path found the told slot about 28% of the time at 4M,
and that selection collapsed by 8M, with no behavioural readout at either time (recall_acc_16 0.031 and 0.047, the A0 level). A1 learned the in-context copy later than A0 (g0 0.062 vs 0.938 at 4M).

## A1-shuf (shuffled-memory control, A1 end state, store values deranged across rows at read, derangement of the 64 rows seeded with 42 + 1000)
recall_acc_0 0.594, _2 0.000, _16 0.000, _128 0.016, _384 0.000; sibling_confusion 0.105, new_rate 0.000, abstain_bal 0.504, hit_at_m 0.031.
heldout_live: 5.290 shuffled vs 5.040 unshuffled (heldout_empty 5.157).
Reading it by the pre-stated rules: recall_0 is within 0.05 of A1 (0.594 vs 0.641; the margin is 0.047) and recall_16/128 stay under 0.10, so there is no leak
(no route other than the store values produced answers). But A1 itself is at 0.000 / 0.016 at g >= 16, so the control has nothing to remove: it shows the harness does not
leak, not that the store carries facts. The store does carry something for language: shuffling the values costs +0.250 NLL on the held-out stream, and removing the store
(empty) costs +0.117, so the read path is used for wiki text and is not used for the told facts.

## A2/A3 (retrofit from A0 at 14.4M, 1.6M tokens)
Both stay at the A0 level on facts (g >= 16 <= 0.023). Language: A2 4.973 and A3 5.014 vs A0 5.054 (heldout_empty is 5.087 and 5.080, so about 0.11 of the gap to live is the store read).

## Verdict: FAIL (B0 failed on (c) only; B1, B3, B4, B5 fail; B2 passes). Not GO, not NARROW.
- What C1 settled: the round-1 failure was dilution and curriculum. With the clean near infancy plus answer weight, the plain 33.5M cortex binds in context on both seeds
  (A0 recall_acc_0 0.94-0.99 at 4-8M) and the language guard held at 16M (5.054 and 5.054 vs 5.058).
- What it did not give: any hippocampal use beyond context. No arm (A1, A4, A2, A3) recalls a told fact at g >= 2 above 0.03 at any checkpoint, including the memorizing-transformer baseline A4.
  The 15% gap 2-8 infancy items and then the spec mix (80% of queries at gap >= 2) never produced a cross-window read, even though the stream contains them and
  A1's hit@m was 0.28 at 4M. So B1 and B4 are not within reach on s42, and A0/A1/A4 s102 were not run (condition of the task).
- Not a verdict on the method class (CLAUDE.md rule: a negative is about a METHOD at this scale): with A4 also at zero, the cortex-plus-store pair does not learn
  to read at 16M tokens under this curriculum. The binding also sags after infancy (0.98 to 0.55 for A0, 0.99 to 0.43 on s102), which is a second defect to fix before reading any store arm.
- The B4 hard-stop rule formally triggers. It is not informative here (both arms at zero): do not read it as "redo of Memorizing Transformers".
- Pre-stated REMEDY fallbacks: (a) and (e) both held, so the "fallback" (C2a or C2e) is not triggered. The line named in REMEDY for "attach the hippocampus to an A0 that already binds (the P4_clean_near end state)" is the
  natural next step: A0 at 8M has recall_acc_0 0.98 (states are saved only at 14.4M and 16M, when it has sagged to 0.55; an 8M state is not saved), so the next step needs a run that saves the 8M state.
- Open items for the next round (not done, timebox): (1) why A1's in-context copy forms 4M later than A0's; (2) why the cross-window read gets no gradient even with 15% gap 2-8 and 80% gap >= 2 after 11M (hit@m 0.28 at 4M then 0.02: a window of useful selection that the cortex never uses); (3) the sag of the in-context binding after 11M for both seeds.


# Round 3 (2026-12-24): item x context key (F1 `key=conj`) and no-sink reinstatement read (F2 `read=reinst`), s42 only
Design: `R3_DESIGN.md` (committed before any run). SPEC bars unchanged. All numbers below are read from `results_r3/*.json` (Step 0: `step0_A0.json`, `step0_A1_4M.json`,
`step0_A1_8M.json`, gate `step0.json`; arms: `RA0/RA3/RA4/RF1/RF12_s42_12M.json`, `CF1/CF12_s42_16M.json`; bar tables `bars_*.json`).
Code: `plugins/hctx.py` (conj, reinst), `plugins/memtrf.py` (`init`), `bh_run.py` (`--resume`, arms R3-conj*, A1-conj*), `r3_step0.py`, `r3_gate.py`. 29 tests pass under `tools/cpusim.sh`
(9 new; one compares the new hctx.py with the round-2 hctx.py of commit 270f54314: losses, weights, stores bitwise equal with every switch at its default).
Two deviations from the design, both recorded: FamEmb is zero-initialised (not N(0, 0.02)) so step 0 of `reinst` equals the plain cortex; the token-count EMA is bias-corrected.
Chosen variant (dev life, fixed before the main life was read): `conj_l0_hab_homeo` (item trace from the token embedding, repetition suppression, homeostasis); kw `{"key":"conj","l_i":0,"nu":"hab","homeo":1}`; theta (dev) 0.324.

## Step 0 (no training, A0-8M cortex, interface at its random init; 32 rows, GPU) - told-slot rank among about 16k visible slots, chance hit@8 0.0005
| variant | hit@8 g2 / g16 / g128 | hit@1 g16 | rank median g16 | twin margin>0 g16 / g128 | familiarity AUROC |
|---|---|---|---|---|---|
| prev (today's key) | 0.000 / 0.008 / 0.008 | 0.000 | 8832 | 0.34 / 0.32 | 0.476 |
| conj l0 hab | 0.039 / 0.031 / 0.008 | 0.016 | 3762 | 0.60 / 0.51 | 0.476 |
| conj l1 hab | 0.000 / 0.016 / 0.016 | 0.000 | 1672 | 0.55 / 0.47 | 0.467 |
| conj l1 flat | 0.008 / 0.000 / 0.008 | 0.000 | 1773 | 0.52 / 0.45 | 0.471 |
| conj l1 hab homeo | 0.008 / 0.023 / 0.000 | 0.000 | 1106 | 0.34 / 0.38 | 0.474 |
| **conj l0 hab homeo (chosen)** | 0.055 / 0.086 / 0.047 | 0.031 | 811 | 0.45 / 0.52 | 0.470 |
Strict design gate (F1: hit@8 >= 0.50 and hit@1 >= 0.25 at g16 and g128, twin >= 0.70): FAIL by 6-10x on every variant. Task kill rule (>= 3x chance at g >= 16, i.e. hit@8 >= 0.0015):
met by the chosen variant, so the arms were run. F2-S0 (AUROC >= 0.80, mixture probe >= 0.25 vs chance 0.05, s split 0.5 / 0.2): FAIL on every variant (AUROC 0.47-0.51; mixture probe 0.02-0.07;
median s told/never 0.48 / 0.56 for the chosen variant: the familiarity signal does not separate told from never-told). Reference, trained interface (A1 states, same life): A1-4M prev hit@8 0.22 / 0.24 / 0.23,
A1-8M prev 0.016 / 0.008 / 0.000, A1-8M conj l1 hab homeo 0.016 / 0.039 / 0.008 (a trained W_q does not rescue the item half). Told-slot ridge probe 0.27-0.38 (chance 0.05).
Also measured: name pieces occur about 1.3 times per 4096 training tokens (so n0 = 1 gives them nu 0.43, not about 1; the suppression is weak for names), the unit-rate max/mean ratio is 27-53 without homeostasis and 5-7 with it.
CPU Step 0 on 12 rows (`results_r3/cpu/`, run while the GPU was paused) agrees: chosen-variant hit@8 0.083 / 0.104 / 0.021, all strict gates fail, familiarity AUROC 0.50.

**Competitor census (A1-4M, old key, 369 told items, 21405 slots outranking the told slot):** 74.5% are wiki slots, 25.4% are event slots of other entities, 0.04% are slots of the same entity.
The R3_DESIGN hypothesis (same-frame slots of other entities dominate) is not supported as stated: most outranking slots are ordinary text; the share of event slots is far above their share of the store, so
frame-matching exists, but it is the minority. (Event-span labels: tells exactly, queries as the 15 tokens up to the answer.)

## Arms (s42, same C1 stream sha, same answer-weight flags). Retrofit: A0 8M state + 4M tokens, battery at 12M. Co-trained: 16M.
| arm | g0 | g2 | g16 | g128 | g384 | hit@m (g16 / g128) | NULL (1-s) mass told | heldout live / empty | s/Mtok |
|---|---|---|---|---|---|---|---|---|---|
| RA0 (A0 resumed) | 0.602 | 0.000 | 0.000 | 0.000 | 0.000 | | | 5.164 / 5.164 | 9.9 |
| RA3 (BH as is) | 0.625 | 0.000 | 0.000 | 0.000 | 0.000 | 0.047 / 0.008 | 0.965 | 5.110 / 5.203 | 23.9 |
| RA4 (MemTrf attached) | 0.453 | 0.000 | 0.000 | 0.000 | 0.000 | | | 5.163 / 5.168 | 30.9 |
| RF1 (conj) | 0.602 | 0.000 | 0.000 | 0.000 | 0.000 | 0.023 / 0.062 | 0.981 | 5.111 / 5.194 | 32.1 |
| RF12 (conj + reinst) | 0.562 | 0.000 | 0.000 | 0.000 | 0.000 | 0.148 / 0.078 | 0.428 | 5.146 / 5.208 | 31.8 |
| A0 (round 2, 16M) | 0.555 | 0.000 | 0.000 | 0.008 | 0.000 | | | 5.054 / 5.054 | 10.4 |
| A1 (round 2, 16M) | 0.641 | 0.000 | 0.000 | 0.016 | 0.000 | 0.047 / 0.023 | 0.987 | 5.040 / 5.157 | 24.5 |
| A4 (round 2, 16M) | 0.820 | 0.000 | 0.000 | 0.016 | 0.008 | | | 5.060 / 5.079 | 32.1 |
| **CF1 (conj, 16M)** | 0.406 | **0.273** | **0.148** | 0.031 | 0.016 | **0.594 / 0.578** | 0.797 | 5.000 / 5.107 | 32.1 |
| CF12 (conj + reinst, 16M) | 0.180 | 0.000 | 0.016 | 0.008 | 0.023 | 0.453 / 0.484 | 0.290 | 5.102 / 5.186 | 31.9 |
CF1 trajectory (g0 / g2 / g16 / g128 / hit@m): 4M 0.938 / 0.055 / 0.023 / 0.070 / 0.191; 8M 0.984 / 0.055 / 0.055 / 0.055 / 0.109; 16M 0.406 / 0.273 / 0.148 / 0.031 / 0.443.
CF12: 4M 0.914 / 0.094 / 0.039 / 0.062; 8M 0.977 / 0.086 / 0.086 / 0.086; 16M 0.180 / 0.000 / 0.016 / 0.008. (g0 at the end is low for both: the in-context copy sags at 16M in A0 too, 0.555.)

## Bar table (report.py; s42; A0 / A4 / A6 are the matched baselines: round-2 files for co-trained, RA0 / RA4 for retrofit; B3 needs A2/A3 from the 14.4M state, not evaluable)
| bar | CF1 | CF12 | RF1 | RF12 | RA3 (control) |
|---|---|---|---|---|---|
| B0 (A0 side, unchanged inputs) | FAIL (c: A6 0.477 / 0.445) | FAIL (c) | FAIL (c; e is a 16M guard, A0 here is 12M: 5.164) | FAIL | FAIL |
| B1 recall_128 >= 0.50, >= A0 + 0.30, 384 <= 0.10 | **FAIL** (0.031 vs A0 0.008; 384 0.016) | FAIL (0.008) | FAIL (0.000) | FAIL (0.000) | FAIL (0.000) |
| B2 heldout_live <= A0 + 0.03 | PASS (4.999 vs 5.054) | FAIL (5.102 vs 5.054) | PASS (5.111 vs 5.164) | PASS (5.146 vs 5.164) | PASS (5.110) |
| B3 interface language | not evaluable | not evaluable | not evaluable | not evaluable | not evaluable |
| B4 hard stop vs MemTrf (recall ok and a gain >= 0.15) | FAIL (sib. -0.090, new +0.031, abstain +0.086) | FAIL (+0.035, 0.000, +0.018) | FAIL (-0.020, 0.000, +0.004) | FAIL (0.000, 0.000, +0.004) | FAIL |
| B5 abstention (never >= 0.60, false_unk <= 0.20, AUROC >= 0.80) | FAIL (0.828, 0.664, 0.601) | FAIL (0.926, 0.898, 0.535) | FAIL (0.988, 0.996, 0.538) | FAIL (0.984, 0.992, 0.532) | FAIL (0.992, 0.988, 0.513) |
EXPLORE_GO: FAIL for every arm.

## Decision rule (R3_DESIGN section 5, stated before the data)
Recall signal = recall_acc_16 >= 0.30 at the arm's last checkpoint with A0 <= 0.10 and the shuffled-values lesion <= 0.10. Best arm CF1: recall_acc_16 0.148 (g2 0.273). Not met by any arm.
s102 not run (precondition recall_128 >= 0.30 not met: 0.031). Lesion on the CF1 end state (information only): g16 0.008 (<= 0.10 holds); the signal bar fails on recall_acc_16 alone.

## Verdict: KILL by the pre-stated rule (BH problem, closes 12-25). Banked + one lead.
What the round shows:
1. Step 0 killed the premise of both fixes as designed: a fixed random item half (token embedding or layer-1 trace, repetition-suppressed) puts the told slot in the top 8 for 3-9% of items (design needs 50%) and twin separation is at chance (0.45-0.6);
   the familiarity signal that F2 was built on has AUROC 0.47-0.51, so reinstatement strength cannot separate told from never-told cues. The census shows the dominant competitors are ordinary text slots (75%), not frame twins.
2. In retrofit (4M tokens from the binding A0 state) nothing recalls across windows (RF1, RF12, RA3 all 0.000 at g >= 2), as A4 does not either.
3. LEAD, not a pass: co-trained `key=conj` (CF1) is the first arm in the whole BH problem with a cross-window read: recall_acc_2 0.273 and recall_acc_16 0.148 (A0 0.000, A1 0.000, A4 0.000 at 16M), hit@m 0.59 (round-2 A1: 0.05),
   NULL mass 0.80 (A1 0.99), heldout_live 5.000 (best of all arms). It is far below the bar (0.30 at g16, 0.50 at g128), g128 is still 0.031, and its in-context copy sagged (g0 0.406). Lesion (`results_r3/CF1-shuf_s42.json`, store values deranged across rows at read, same state): recall_acc_2 0.273 -> 0.008, g16 0.148 -> 0.008, g128 0.000, g0 0.406 -> 0.344, heldout_live 5.000 -> 5.214 (empty 5.107). The cross-window recall is carried by the store values, not by a leak.
   The reinstatement read (F2) hurt: CF12 is worse than CF1 on every cell and fails B2.
New limit, if the owner overrides the KILL: ONE run only, CF1 on s102 (co-trained, 16M, about 11 min of 3090 plus the A0 s102 baseline already in `results_r2/A0_s102.json`; the stream holds 16M tokens, so a 32M continuation is not possible without regenerating it),
success = recall_acc_16 >= 0.30 on s102 with A0 <= 0.10 and lesion <= 0.10 (replication of the lead at the bar); else the method is closed. Not queued.
Banked: the C1 curriculum, the harness and battery, the 16M negatives, the sink/competitor decomposition (and its census correction), Step-0 numbers for both fixes, the `conj`/`reinst`/`init`/`resume` code behind off-by-default switches, states `r3_*_12M.pt` / `r3_CF*_16M.pt`.
Verdict scope: a fixed one-shot store with a learned read at 33.5M / 16M tokens, not the capability. Next method named: the reinstatement read inside the live brain's hippocampus (1.5B cortex already binds); F2 as built here is not evidence for it (its Step 0 failed).
Prior-art search for EM-LLM and TRIME is still owed before any write-up (not done in this round).
