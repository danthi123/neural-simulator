# Multi-night collapse (D1, L-dev-04 s42): finding, diagnosis, two kills (12-24)

Round dir: `_scratch_mn/` (DIAGNOSIS.md, RECORD_AUDIT.md, JUDGE.md, RESULTS.md, JSONs). Branch `claude/gain-refit-1113`.
Scope: one life, one seed (42), R counts of 2 to 8 rows. Directions are solid. Sizes are rough. Six seeds come before any claim.
No life was run this round. No AWS spend. L-dev-03_on was still running (day 30 of its life) and is not used.

## 1. The finding (numbers read from `_scratch_data/lives/runs/d1/L-dev-04_on_s42.json`)

First run past one week: 42 days, 29 nights, 1.5B RWKV-7 cortex, default stack.
- Day 40 intact: LL-R 5/39 (13%). Open-reply mean 7.2 words (31 at day 7, 8 at day 14).
- Replies speak AS THE USER in first person ("I'm a man with a working scooter and an empty fridge").
- Consolidated-off arm speaks about 60 words normally but recalls 0/39. So the damage is in the adapters.
- Recall curve intact R: day 14 0.375, day 25 0.091, day 40 0.128.
- The 11-19 multiweek design note predicted this ("D1 and D2 grow over nights", "collapse on 2-3 of 6 seeds").

## 2. Diagnosis (ranked)

1. **Accumulated adapter norm** causes the speech collapse. Saved norm 979, held-out KL 2.71, NLL 4.48 vs 1.93 pretrained.
   Scaling the saved adapters by 0.5 gives KL 0.97 and first person 16/50 (from 28/50) with recall kept (R 6 vs 4).
   One fresh night over the same 205 episodes is clean (norm 138, KL 0.35, first person 10/50, same as no adapters 9/50).
   At matched norm the 29-night adapters look like fresh ones (H025: norm 245, KL 0.45). No trajectory effect beyond size was found.
2. **The default stack never ran in the checkpoint probes.** 0/133 rows had a recall choice, because the questions lack "?". With "?" appended: R 5 to 8, first person 27 to 14, name-episode wins 20 to 0. The hippocampus then fetches on all 50 and 32 are wrong.
3. **Plain recall is silent.** Score is similarity x tanh(strength) against a fixed bar of 0.12. Unused lived episodes decay to tanh about 0.2, so 27 to 30 of 50 fetch nothing. The seeded name episode keeps tanh 1.0 and wins 20/50.
4. User-voice-only replay (202 of 205 episodes are bare "User:" lines) sets the direction of the drift, not its size.
5. Replay dilution is weak (13.5 falling to 5.5 draws per episode per night).
- Stack OFF life (L-dev-04_off) agrees on every adapter-side number (30/50 first person, R 3/39). The speech collapse does not depend on the stack.
- Onset cannot be dated below night 11: no per-night KL or norm was logged.

## 3. Record audit summary (`_scratch_mn/RECORD_AUDIT.md`)

30 prior levers on drift and 20 or so on voice were checked. D1 is the Stage-1 "B" arm carried to 29 nights.
Closest kills: A9/A10 uniform renorm (numbers pass, transcripts fail; the file names a SELECTIVE cut as next, never built), A12 keep bank (KL cut 5x, identity defects), A17 new-only replay (recency attractor), A28 cortical-write class closed, B1 speaker contrast (oracle lead, live NO-GO). The 12-23 round's five levers all aimed at update rows, not drift.
Bar for a win: land off the uniform-gain frontier in `probe_collapse.json` (H0 979/KL 2.71/R 4/fp 28; H05 490/0.97/6/16; H025 245/0.45/2/12).

## 4. Prior art: taken and unshown (`_scratch_arch/prior_art_multinight_2026-12-24.md`; from search snippets, not paper reads)

Taken, do not redo: orthogonal or merged LoRA (O-LoRA, InfLoRA, SLAO), EWC or KL-to-base, self-rehearsal, retention in editing benchmarks (ENCORE, WISE), model-collapse theory (accumulate real data), "sleep" and CLS as metaphor.
Unshown: free-conversation consolidation for 30+ nights (U1), keeping the system's own voice under it (U2), facts in weights with the store off after many nights (U3), the joint criterion voice + facts + general ability (U4), a recall-vs-nights curve (U5).

## 5. Candidates

| id | idea | decision | why |
|---|---|---|---|
| eng-1 DCR | selective cut: tag components by dream drift vs engram NLL, spare strong ones | PICKED 1 | the A10 "selective" next method, never built |
| bio1_HSW | night writes only through the heard-prefix state; mouth never trained | PICKED 2 | needs no separability |
| bio2_RSD | same mechanism as DCR with weaker credits | rejected | dominated by DCR; its dream-KL set point folded into DCR as a stop rule |
| M1-SIC | activation-covariance subspaces | rejected | taken family (GPM, AlphaEdit, CorDA); near-redo of Local rule v2 (NEGATIVE-DEV); input span heard-only on D1 |
| eng-2 ETR | reset and distill into fresh adapters | rejected | taken parts (Reset & Distill, Rho-1); F1 (R 2/39) predicts the result |
| M2-XCR | cancel the cross-night common mode | reserve | most novel, but record priors say the common mode is the recall carrier (A24, A28) and it would cancel the seeded identity episode |

## 6. Results (Step 0 only; day-40 L-dev-04 s42 trunk; `hsw_step0.json`, `dcr_step0.json`, `dcr_step0b.json`)

| candidate | Step 0 evidence | life | verdict |
|---|---|---|---|
| HSW `sleep_write_stream="heard"` | hip-off R 0/39 vs default 6; words 8.3 vs 17.1; first person 7 vs 10 /50; production KL 0.405 vs 0.946; intact R 1 vs 10. Engaged (grad ratio 0.67, 480/480 steps masked) | not run | KILL |
| DCR `sleep_dream_renorm=kappa` | separability passes (top 20% carry 66%, Spearman 0.08). At norm 593: R 1 vs 5 uniform, first person 16 vs 18, words 10.3 vs 12.5, key gain -1.36 vs +1.33 nats. Registered norms 490 and 245 unreachable (floor 531) | not run | KILL |

Both switches are default OFF. HSW tests pass 6/6. The DCR off-identity test fails against its pinned GOLD hashes; off matches the pre-change tree on re-run, so GOLD must be regenerated.
Held-out KL fell 14 to 18% under DCR at equal norm, but the cut removed the recall carrier.

## 7. Skeptic verdict (quoted)

"Overall verdict: REFUTED as a 'round' claim. The two method-level kills survive, narrowed, and the stated process claims do not."
Accepted corrections:
- The first-person metric was fixed before the HSW and DCR runs, but it was derived from the D1 and probe reads. It was not defined before the data.
- HSW's lower first person (7 vs 10) comes with 8-word generic replies, so it is not a lead. The words < 25 bar fails default too (17.1); only the R rule carries the kill. R 0 vs 6 is one seed and is within sleep-seed noise; the combined pattern (intact 1 vs 10, KL 5.6 with adapters at frozen positions) is what makes it credible.
- DCR's matched-norm bars are UNDEFINED, not failed. The real kill is the recall read. It is a defect of the NLL-gradient recall tag, not of selective renormalisation.
- "B11 reproduced" is an interpretation; the data show only the worse R.
- Result JSONs carry no host stamp (`where_ran` says unknown). They ran on the workstation 3090 and read a local trunk copy.

## 8. Next method

1. Instrument first (cheap, needed by any method): a default-OFF, read-only `life_long` flag logging held-out KL, NLL and adapter norm per night (`life_langguard.night_read`, about 5 s per night). Ask checkpoint questions with "?" as well, so the stack engages. Requeue the default arm with the flag.
2. Selective cut, version 2: score each component by ablation (the loss change when it is removed on the stored-episode answers), not by the NLL gradient at the overshoot point. This is a new method, not built.
3. Fallback read: M2-XCR Step 0 parts 1 to 3 (about 15 min) to learn whether a consistent cross-night component exists.
4. Separate small fix: recall's fixed bar against decaying strength (cause 3) empties plain recall after about 2 weeks.

## 9. Round 2 (12-24; timebox closes 12-26)

Files: `_scratch_mn/R2_RETRIEVAL.md`, `R2_ABLATION.md`, `R2_DESIGN.md`, `R2_SRC.md`, `R2_XCR.md`, `R2_RESULTS.md`. Metrics and kill bars were committed before each read (72fb9d05a, 75bc22bc8, 7713e4b52). All reads on dant123-wk (RTX 3090) except the ablation (AWS A10G, about $3, terminated). One trunk (day-40 L-dev-04 s42), one seed, so every verdict below is on a method, directional only.

### 9.1 Diagnosis A: why the right episode is not fetched (`r2_retrieval.json`)
Parity with probe_collapse V1: 50/50. Of the 32 wrong fetches on the 39 R rows: GOLD_UNRELATED 13, SCORE_OTHER 9, SIBLING 8, TIE_NEWEST 2, HUB 0, PERMANENT 0, NOT_STORED 0. (11 further wrong fetches are never/open rows with no gold.) Gold rank in the 205-episode store: median 6, top1 8, within 3: 14, within 10: 24. Top1 by gold age: d1-7 2/2, d8-20 3/15, d21-40 2/22. Store-size bar: |S7| = 2 < 8, INCONCLUSIVE. Descriptive only: top1 count stays 7 from day 21 as the gold-in-store rows grow 19 to 39.
Reading: the dominant defect is a missing wording link between question and telling (gold shares no content token with the question, 13/32), not siblings (8) or the newest-tie (2). The chooser is not hubbed or captured by identity episodes.

### 9.2 Diagnosis B: is memory separable from damage in the adapters (`r2_ablation_aws.json`)
Memory credit of the full adapters is 588.5 nats (47/48 spans improved). At norm <= 0.40 of full, the rank-1 ratio selection retains 0.49 of credit (bar 0.80, FAIL), memory-only ranking 0.71, singular-value top 0.04, random 0.15 to 0.22, uniform gain 0.397 retains 0.72 at KL 0.73 and beats every selection. Credit is distributed and redundant (384 single credits sum to 47 nats vs 588; 209 of 384 <= 0); Spearman(credit, dKL) 0.07 though both sit in layers 17 to 23. Behaviour stage did not run (disk). Verdict on rank-1 ablation selection as a method.

### 9.3 Picks and rejections (`R2_DESIGN.md`)
Picked A1-SRC (schema-relative contrast, `Brain(recall_schema=True)`) and B2-XCR (cross-cycle habit contraction, `Brain(sleep_habit_contract=True)`), both default OFF with off-identity tests and no new constants. Rejected A2 (token-keyed entity index: D10 EIX redo, host-text risk), A3 (gated newest tie: ceiling about 3 rows, below the +5 bar), B1 (nightly ablation consolidation: its precondition failed in 9.2), B3 (learned subset mask / layer cut: KL-anchored retrain or uniform cut in disguise). Not redone: A9/A10, HSW, DCR, RSD, M1-SIC, ETR.

### 9.4 Step 0 and life results
- SRC: engaged (170/202 lived episodes linked, winner moved on 7/50 d1 and 10/50 d1b), parity 50/50. Top1(R) 7 to 9 on d1 and 7 to 9 on d1b; D7 2 to 2; identity kept (permanent episode under both). Written bar: KILL if d1 gain <= +2, hit at equality. Inside the schema-plus-near set the gold is present on 22 rows, recentring recovers 2 of them. Consistent with 9.1: the gold often lacks any wording link, which contrast within siblings cannot supply.
- XCR: three fresh disjoint-third nights (norms 119/129/121): rho 0.369 vs 0.333 independent, rho~ 0.053 (pre-kill < 0.25), phi 0.021 (pre-kill < 0.30). Both pre-kills fired, STOP; no variant read. Verdict on the fresh-night partition only; the in-night operator (continuing from non-zero adapters) was never measured, and an input-dependent habit would not appear as a common mode.
- No day-14 lives ran (rule: only after a Step-0 PASS); AWS spend for these two $0, GPU queue untouched. Fixed-file default life d1b/L-dev-04_on_s42 finished: intact LL-R 8/39 at day 40.
- Off-identity: golden tests are BLAS-thread sensitive; they pass under `CPUSIM_REMOTE=0 tools/cpusim.sh 6 --`, and fail in a plain pytest run (also at the pinned e5b976f43 baseline for test_dream_renorm), so environmental.

### 9.5 Skeptic (quoted)
"Round 2 verdict: UPHELD in a narrower form. Neither track gets a 'tested and killed' verdict as written. SRC is killed only at the bar's boundary, and XCR was never tested as an operator. Nothing is default-on, so no flip is at stake." Also: the answer-rate arm is UNDEFINED (retrieval-level reads, no reply text); the XCR JSON stamps commit 0e9087820, not the XCR code commit; both verdicts rest on one seed.

### 9.6 Next method
Gold-unrelated rows dominate (13/32): the layer-8 key lacks a link between the question wording and the telling. The next method must create that link at write or sleep time from the brain's own replay (the hippocampus learning which cue words a telling is later asked about), not by re-scoring siblings. Needs a six-seed pre-read of the 13 rows (do they share an entity or relation with a neighbouring episode?) before building. For B, uniform gain 0.397 (0.72 credit, KL 0.73) is the baseline to beat; the open step is a joint-effect selection, but the A12/pruning family is plumbing, so the real candidate is XCR's in-night operator (Step 0 on non-zero adapters). Instrument `life_long --night-log` is built (default OFF, tested) but has not yet run on a life.

### 9.7 Calls at the timebox
- Track A: KILL SRC (boundary kill, method verdict); KEEP the retrieval diagnosis as the track's open lead (wording-link creation).
- Track B: KILL rank-1 ablation selection and the XCR fresh-night partition; KEEP uniform scaling as baseline and `--night-log` as instrument; XCR in-night operator unmeasured (not killed).
