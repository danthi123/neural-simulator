# HSW: heard-stream write (bio1_HSW), 2026-12-24

Switch `Brain(sleep_write_stream=None | "heard", sleep_split="uniform", heard_gain=1.0)`, default None (code path untouched).

Night (brain/sleep.py, `write_stream`): per replay step a split u is drawn (own RNG fork, seed sleep_seed + sleeps + HSW_SEED_OFFSET).
The replay forward runs with `PlasticCortex.expr_gain` = a (T,1) mask, heard_gain on tokens < u, 0 from u on (the existing
`_cmix_expr` path; all-ones == unmasked exactly). Replay CE only on the frozen positions (logits[u:-1] vs ids[u+1:]); keep-KL
and guard terms unchanged (adapters on everywhere). Episodes under 3 tokens add no replay term. Record per night:
`last_write_stream_record` / `<home>/write_stream_night<N>.json` (masked steps, u fraction, grad norm at steps 0, mid, last).

Wake (`Brain._say`): the heard turn is read with the slept terms at heard_gain, the reply frame (`self._asst`) and the reply
are read/spoken with them at 0. `info["hsw"]`, `Brain.hsw_wake["replies"]`. Other generation paths (inner recollection,
re-drafts through `_say` are covered; the recollection frozen speaker already uses a fresh state) are untouched.

Refused with: expression_mode, arousal_gain, sleep_rule, synapse_blocks, sleep_route, reply_hold, sleep_frame_bind, uncoupled,
sleep_hold, sleep_basin_homeostasis, sleep_assembly_replay, slept_gate.

Tests: brain/tests/test_sleep_write_stream.py (off byte-identical incl. adapters + replies, mask exactness, night engagement,
wake mask, zero-prefix gives zero gradient, clashes). Cross-process pin vs HEAD 724d36cd7: cortex_adapters.pt SHA identical
(27f7edb5...); reply text is not cross-process deterministic on HEAD itself, so replies are compared in-process in the test.
Step 0: `_scratch_mn/hsw_step0.py` (result `_scratch_mn/hsw_step0.json`).

## Step 0 RESULT (12-24, 1.5B, day-40 L-dev-04 s42 trunk copy, fresh adapters, 4 carried nights x 480 steps): KILL

Read from `_scratch_mn/hsw_step0.json` (probe questions on the 12-24 "?"-fixed life file; stack-on probe = intact arm).

| arm | adapter norm n4 | hip-off R/39 | words | first person /50 | intact R/39 | production KL (reply positions) | held-out KL (all on) |
|---|---|---|---|---|---|---|---|
| default | 319.4 | 6 | 17.1 | 10 | 10 | 0.946 | 0.913 |
| heard (HSW) | 353.9 | 0 | 8.3 | 7 | 1 | 0.405 (wake mask) | 5.587 (all positions on) |

Engagement was real (gradient through the split 0.67 of the unmasked replay gradient on fresh adapters; 480/480 steps masked, u fraction 0.47).
Kill rules fired: hip-off R 0 <= 2; R 0 < default 6 - 1; words 8.3 < 25. First person did drop (7/50 vs 10/50), production KL dropped (0.41 vs 0.95).
Reading: the adapters trained only through the heard-prefix state did not make the listening pass leave a state from which the frozen
stream predicts the told fact (R 0/39), and replies stay short (8 words) even with a frozen mouth, so the length defect is carried by the state the
adapters write, not by the mouth. Applied at a frozen position the adapters are catastrophic (KL 5.6): they became listening-only. This is B11's failure
(content trained into the full-forward adapters does not transit a frozen speaker), reproduced under a night built to train that transfer. No life run.
