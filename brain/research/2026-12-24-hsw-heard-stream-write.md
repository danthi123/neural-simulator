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
