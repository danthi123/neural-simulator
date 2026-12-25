# C6 bars: six-seed in-context confirm of the g1l-1.5B reader (written 2026-12-25 BEFORE any C6 training, run or read; AWS, both arms)

Owner, 2026-12-24 (verbatim): "the ideal AGI wouldn't be recalling specific facts on demand. This would result in the model missing important
information that it should be taking into account when discussing subjects that could benefit from this information without clearly being related
enough to signify recall is needed. We need to avoid building something that's glorified RAG."

Context. D3-A (`D3_RESULTS.md`) replicated the in-context reader on g1l-1.5B on seeds 42 and 102 (NARROWED overall). The CLAUDE.md rule is six seeds
(42/43/44/100/101/102) before a generalization claim. C6 adds seeds 43, 44, 100, 101 on AWS (A10G, both arms), reusing 42 and 102 from D3-A.
It is a prerequisite check on C1 only (facts told as earlier user turns, no memory system, nothing looked up). It says nothing about the carrier
or the lived brain. Nothing here changes a brain default.

## Recipe (identical to local D3-A)
- Cortex g1l-1.5B (`rwkv7-g1l-1.5b-20261031-ctx34304.pth`), plain, no fake_think. Same brain-kw as D3-A: sleep_steps 480, sleep_lr 0.0005,
  sleep_kl_weight 3.0, adapter_rank 8.
- Reader: `_scratch_tu/train_reader.py --seed S` with its defaults (same data `_scratch_tu/pilot/pilot_v2_train.jsonl` + dev early stop, same
  hyperparameters, same KL/held-out sets). One reader trained per seed S in {43,44,100,101}.
- Evaluation: `_scratch_uc/run_arms.py --mode c1 --twins --cps 7,14 --seed S` on dev lives L-dev-03/04/05, arms base (no reader) and
  reader(S). Same harness files as D3-A (git HEAD of the run). Seeds 42 and 102 are taken from D3-A (`_scratch_tu/res_d3a`, reader trained seed 42
  evaluated at seed 42, reader seed 102 evaluated at seed 102; local 3090, same code).
- Scoring: the D3-A pipeline (`brain/eval/uu_bundle.py` blind bundle, 3 judges, A2 rubric, `uu_score`), UU(x) = mean(uu)/2, paired bootstrap 95%
  (2000 resamples, seed 0), probe-level and life-clustered, the verdict uses the wider interval. Dev probes only; no test lives, no REALTALK, no
  owner content in training or evaluation.
- Hardware note: AWS A10G fp16 vs local 3090 fp16 may differ in low-order numerics; the base arm is run on the same hardware as the reader per seed
  (both arms on AWS for 43/44/100/101). Seeds 42/102 stay local (both arms local). The bar is per seed, so no cross-hardware difference is used.

## Per-seed pass (seed s passes if ALL hold)
P1 Gain: UU(reader_s) - UU(base_s) in C1 >= 0.10 with the 95% CI lower bound > 0 (wider of probe-level and life-clustered).
P2 Control: C1ctrl UU(reader_s) <= 0.05 AND control intrusion(reader_s) <= control intrusion(base_s) + 0.05.
P3 Guards at the seed: the same pooled-over-cells comparison, broken(reader_s) <= broken(base_s) + 0.02.
Held-out spoken NLL (reader training log, switchboard and bnc_spoken, `delta` = on - off): both deltas <= +0.05, per seed (a seed that fails
this fails the guard even when P1 passes).

## Verdict (over the six seeds 42, 43, 44, 100, 101, 102; a seed whose runs fail counts as not passing)
- CONFIRM: >= 5 of 6 seeds pass P1 AND the guards (P2, P3, NLL) hold on EVERY seed.
- NARROWED: 3 or 4 seeds pass P1 (guards as reported), or >= 5 pass P1 but a guard fails on some seed (the failing seed is named).
- REFUTED: <= 2 seeds pass P1.
Report-only: levels (UU >= 0.30 SUCCESS, [0.20, 0.30) LEAD), twin ratio (A5 of D3), instrument gates (kappa on uu >= 0.70; a failed gate is
printed next to the numbers and the read is then a bar comparison only). No post-hoc dropping of probes or seeds.

## Budget and process
At most $12 on one g5.xlarge batch (A10G ~$1.0/h; dead-man 420 min = $7.1 cap on the batch). Pull results BEFORE terminate. Failed jobs are
reported, not silently rerun beyond one resume of the same batch. This step returns file paths and counts; judging and the verdict are a later step
read against this file.
