# DCR: dream-contrast synaptic renormalisation (2026-12-24)
Switch: `Brain(sleep_dream_renorm=kappa)`, default OFF (None); brain_kw JSON: `{"sleep_dream_renorm": 1.0}`.
Spec and kill rules: `_scratch_mn/JUDGE.md` (eng-1 and its 6 amendments). Code: `brain/dream_renorm.py`, hook `Brain._dream_renorm_night`
(called in `Brain.sleep` after the M-scale-E slot, before `sleeps += 1`). Test: `brain/tests/test_dream_renorm.py` (OFF byte-identical to
the pre-change tree on 2 nights: adapters/episodes/sleep_log/RNG hashes; ON engages; first-order identity u^T G v checked against the finite
loss change; resume rules).
Engagement record: `last_dream_renorm_record` and `<home>/dream_renorm_night<N>.json` (cut count, norm before/after, sum d, sum r,
engram counts per episode, dream KL) plus a `DCR:` sleep_log line.
Step 0: `_scratch_mn/dcr_step0.py` (GPU, queued), result `_scratch_mn/dcr_step0.json`, verdict in the commit that lands it.

## Step 0 verdict: KILL (12-24, offline on the saved day-40 trunk of L-dev-04 s42, norm 979; `_scratch_mn/dcr_step0.json`, `dcr_step0b.json`)
- (a) separability PASSES: top 20% of components by d/r carry 66% of the positive drift support (bar 40%); Spearman(d, r) = 0.08 (bar 0.7).
  But the recall tag is degenerate: sum r = -2.24, r > 0 for only 44 of 384 components, and 4326 of 5813 stored-episode tokens (74%) count as
  engram (logp_on - logp_frozen > 1 nat). The first-order read says removing most components would LOWER the NLL of the stored text
  (the adapters overshoot their own content), so "spare what recall needs" spares almost nothing. 63% of components have d > 0.
- The registered matched norms are UNREACHABLE: with kappa -> infinity every d > 0 component is removed and the norm floors at 531
  (> 490 and > 245). kappa = 1 gives norm 593, kappa = 10 gives 541.
- Against the UNIFORM B-cut at the same norm (gain = norm / 979), same 50 questions:
  | arm | norm | held-out KL | key gain (nats, 39 R) | R (hippocampus-off) | first person H / V1 | words H |
  |---|---|---|---|---|---|---|
  | DCR k=1 | 593 | 1.03 | -1.36 | 1/39 | 16 / 12 | 10.3 |
  | uniform | 593 | 1.25 | +1.33 | 5/39 | 18 / 12 | 12.5 |
  | DCR k=10 | 541 | 0.95 | -2.00 | 1/39 | 15 / 10 | 11.6 |
  | uniform | 541 | 1.10 | +1.42 | 6/39 | 17 / 12 | 12.3 |
  | DCR rule-2 (dream KL = night-1's, k=0.082) | 789 | 1.58 | +0.69 | 4/39 | 17 / 12 | 11.5 |
  The cut lowers held-out KL by 14-18% at equal norm but removes the recall carrier: the told-key log-prob gain flips sign and recall
  falls 5-6 -> 1. At the rule-2 stop the key gain (0.69) is below the uniform frontier at the same KL (1.17 at KL 1.53). First-person
  speech and reply length do not move (words 10-12 vs a 20 bar; first person 15-17 vs a 12 bar). Permanent identity texts lose gain
  too (e.g. 37 -> 24 nats at k=1).
- Kill rules hit: (b) KL <= 0.73 at norm 490 is unreachable and first person is not <= 12 on the hippocampus-off arm; (c) R below the uniform
  arm; amendment 2 (answer gain above the frontier) fails at every reachable norm; the words >= 20 pass bar fails. DCR is not licensed for a capped life.
- Reading: drift and recall ARE separable in direction (rho 0.08) but the gradient tags are mis-signed for recall at this operating
  point (overshoot), so a drift-only cut tracks the recall carrier. A recall tag that is first-order wrong is a method defect, not
  a verdict on selective renormalisation as such; the next version would need a recall read that is not the NLL gradient at the
  overshoot point (e.g. second-order or ablation scoring per component). Not built.
Smoke and tests: `brain/tests/test_dream_renorm.py` (4 pass; OFF byte-identical to the pre-change tree), CPU smoke `_scratch_mn/dcr_step0.py` with `DCR_SMOKE`.
