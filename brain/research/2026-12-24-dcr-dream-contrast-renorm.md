# DCR: dream-contrast synaptic renormalisation (2026-12-24)
Switch: `Brain(sleep_dream_renorm=kappa)`, default OFF (None); brain_kw JSON: `{"sleep_dream_renorm": 1.0}`.
Spec and kill rules: `_scratch_mn/JUDGE.md` (eng-1 and its 6 amendments). Code: `brain/dream_renorm.py`, hook `Brain._dream_renorm_night`
(called in `Brain.sleep` after the M-scale-E slot, before `sleeps += 1`). Test: `brain/tests/test_dream_renorm.py` (OFF byte-identical to
the pre-change tree on 2 nights: adapters/episodes/sleep_log/RNG hashes; ON engages; first-order identity u^T G v checked against the finite
loss change; resume rules).
Engagement record: `last_dream_renorm_record` and `<home>/dream_renorm_night<N>.json` (cut count, norm before/after, sum d, sum r,
engram counts per episode, dream KL) plus a `DCR:` sleep_log line.
Step 0: `_scratch_mn/dcr_step0.py` (GPU, queued), result `_scratch_mn/dcr_step0.json`, verdict in the commit that lands it.
