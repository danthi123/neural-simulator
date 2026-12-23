# Anytime cooldown design round (2026-12-23, seed 42 only)

## Plain language
A learner trained at a constant learning rate is about 0.12 / 0.16 / 0.21 nats worse at 4M / 8M / 16M tokens than one whose
learning rate was cooled to end exactly there (the "oracle", which needs a known end). A growing brain has no known end. We asked
for a read-out that is near the oracle at every point and still learns new things fast afterwards.

Result: six new candidates, two pass the gate (r1_math2, r1_bio2). Both are the same idea: keep the raw weights plus a few slow
averages (EMA copies), and mix their predictions with a fixed-share Bayesian mixture that picks raw on new text and the slow copy
on old text. This fixes the one thing plain EMA and schedule-free get wrong, the lag after a topic shift (ts0.5 3.19 vs 4.75 for EMA),
while keeping the EMA held-out gain. But the held-out gain itself comes from the slow EMA members: the mixture is only 0.006 below the
best single EMA (H=1M, 4.767). The honest claim is a context-gated ensemble of EMAs, not a new cooldown mechanism, and it costs
4 forwards and 4 weight copies per read (it does not meet the constant-compute gap).

## Table (seed 42; 16M screen + 2M TinyStories shift; numbers from `_scratch_gs/anytime/res/*.json`, `score.py` re-run)
Const = baselines/tfm_small.json; oracle = res/oracle4M, res/oracle8M, cool/tfm_small_cool16M_s42. Plasticity: rec1x_16, ts0.5, ts2, ret lower better; gain16 higher better.

| arm | h4 | h8 | h16 | CF4 | CF8 | CF16 | rec1x_16 | gain16 | ts0.5 | ts2 | ret | s/Mtok | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| const | 5.432 | 5.199 | 4.998 | 0 | 0 | 0 | 10.303 | 0.301 | 3.181 | 2.748 | 1.937 | 10.5 | reference |
| oracle 4M / 8M / 16M | 5.314 | 5.043 | 4.791 | 1 | 1 | 1 | n/a | n/a | n/a | n/a | n/a | 14.3 (16M) | upper reference (needs known end) |
| EMA H=2M | 5.341 | 5.077 | 4.792 | 0.77 | 0.78 | 1.00 | 10.30* | 0.301* | 4.753 | 3.598 | 0.350 | 11.1 | fails ts |
| schedule-free lr 1e-3 | 5.366 | 5.088 | 4.818 | 0.56 | 0.71 | 0.87 | 9.35 | 0.294 | 4.724 | 3.422 | 0.321 | 11.2 | fails ts, CF4 |
| schedule-free lr 2e-3 | 5.314 | 5.078 | 4.852 | 0.99 | 0.78 | 0.71 | 9.56 | 0.427 | 4.717 | 3.406 | 0.470 | 11.2 | fails ts |
| r1_math2 (fixed-share, raw+3 EMA) | 5.297 | 5.017 | 4.761 | 1.14 | 1.17 | 1.15 | 10.308 | 0.303 | 3.190 | 2.704 | 0.396 | 11.0 | PASS |
| r1_bio2 (fixed-share, raw+2 EMA) | 5.303 | 5.025 | 4.768 | 1.09 | 1.11 | 1.11 | 10.313 | 0.304 | 3.180 | 2.712 | 0.374 | 10.9 | PASS (redundant with math2) |
| r1_dyn2 (grad-cosine gate, re-anchor) | 5.341 | 5.055 | 4.771 | 0.77 | 0.93 | 1.09 | 10.198 | 0.213 | 3.406 | 2.764 | 2.347 | 11.3 | NEAR (fails gain16, ts0.5, ret) |
| r1_bio1 (synaptic tags) | 5.336 | 5.053 | 4.783 | 0.81 | 0.94 | 1.04 | 10.417 | 0.238 | 4.047 | 2.914 | 1.353 | 11.9 | NEAR (CF only; read = EMA H=1M) |
| r1_dyn1 (per-coord variogram) | 5.387 | 5.160 | 4.952 | 0.38 | 0.25 | 0.22 | 10.497 | 0.281 | 3.150 | 2.709 | 1.923 | 11.2 | FAIL |
| r1_math1 (shrinkage gate) | 5.415 | 5.179 | 4.971 | 0.14 | 0.13 | 0.13 | 10.331 | 0.303 | 3.179 | 2.737 | 1.939 | 11.2 | FAIL |

*EMA fact probes use raw weights by design. Gate: CF>=0.6 at 4/8/16M, plasticity within 0.02 of const, 16M beats EMA H=2M (4.792) by 0.02.
Best EMA side half-life: H=1M 5.341/5.040/4.767 (CF 0.77/1.02/1.12); H=0.5M 5.306/5.025/4.782. Margin of r1_math2 over EMA H=2M at 16M: 0.031 (r1_bio2 0.023, dyn2 0.020).

## Confirm (r1_math2, full stream 81.8M, seed 42, `res/r1_math2_full.json`)
| read | const | oracle | EMA | r1_math2 |
|---|---|---|---|---|
| 16M | 4.998 | 4.791 | 4.792 | 4.761 |
| 32M | 4.740 | uncooled | 4.486 | 4.476 |
| 64M | 4.550 | uncooled | 4.254 | 4.251 |
| 81.8M | 4.477 | 4.177 (cooled) | 4.206 | 4.196 |
CF at 81.8M = (4.477 - 4.196)/(4.477 - 4.177) = 0.94 (EMA 0.91). CF at 32M/64M is undefined (oracle uncooled there). Margin over EMA H=2M shrinks to 0.001-0.003 at 32/64M and 0.010 at 81.8M. Still 0.019 above the oracle. Cost ~11.0 s/Mtok, 4.5 GB. No shift on the full run, so plasticity not rechecked there.

## Skeptic verdicts (in substance)
1. r1_math2 passes the 16M gate: SURVIVES (score.py re-run matches).
2. Anti-cheat / eval leaves training identical: SURVIVES (no max_tokens/schedule/checkpoint reads; preq identical to tfm_small; causal mixture; forks deep-copy).
3. 81.8M confirm CF 0.94 vs 0.91: CAVEAT. Oracle ran on AWS A10G, candidate/const/EMA on the local 3090, so CF carries ~3-5% cross-hardware error (checkpoints differ up to 0.010). CF only exists at 16M and 81.8M. The margin over the best EMA (H 0.5-1M) at 81.8M is unmeasured; at 16M it is 0.006. No plasticity check on the full run.
4. "Beyond the EMA family": REFUTED on held-out (members 4.782/4.767/4.792 vs mixture 4.761; posterior near uniform 0.29/0.29/0.32, raw 0.10). CAVEAT on shift: the mixture really engages (raw 0.90 mass at 0.25M of shift; 2M twin 0.94 after). Retention (ret 0.396) is the 2M twin's lag, not stored memory, and will fade on long shifts. Accurate claim: selective context-gated EMA ensemble fixing EMA's shift lag; costs 4 forwards, so the constant-compute gap stays open.
5. r1_bio2 passes: CAVEAT, same mechanism with two twins, no better than EMA 1M, clears the bar by 0.003; redundant, not worth an 81.8M run.
6. dyn2/bio1/dyn1/math1 failing: SURVIVES. dyn2's gate was changed to measure drift against a never-re-anchored EMA (disclosed, not a cheat). dyn1/math1 pass plasticity only because their read stays near raw. bio1's tag fractions were never saved.

## Caveats
Seed 42 only (six seeds needed). Oracle is an upper reference with a different host (AWS) for the 16M and 81.8M denominators. 16M margins are small. where_ran blocks absent from the result files. Single screen per candidate. An earlier archive line (18:30 12-23) attributed the CF 1.14/1.17/1.15 pass to r1_math1; it is r1_math2 (math1 FAILs, CF 0.14/0.13/0.13).

## Banked
- r1_math2 (and r1_bio2) as a valid, plasticity-preserving read: the first read to keep EMA's held-out gain and constant-lr shift speed. Plugin `_scratch_gs/anytime/r1_math2.py`, results in `_scratch_gs/anytime/res/`.
- Negative on single-weight-vector reads: per-coordinate drift-vs-noise tests (variogram, shrinkage, tags) are close to raw or plain EMA at constant lr; re-anchoring buys ts but loses retention and fact gain.
- Prior record check (`tools/before_you_build.sh "anytime learning rate cooldown without known end"`): no relevant hit; only unrelated spiking/continual-learning findings.

## Next step
1. Make the behaviour cheap (one forward): ladder only on last block/unembedding/LN, or weight-space blend chosen from a context posterior; report inference FLOPs next to the gate.
2. Get beyond the EMA family: carry posterior across windows, add members that differ in kind (lag-corrected, EMA-of-EMA), tune alpha/prior; responsibility-gated consolidation (twins update only when responsible).
3. Test long shifts (8M+ TinyStories then return), same-host oracle, best-EMA full-stream baselines, then six seeds 42/43/44/100/101/102 before any claim.
