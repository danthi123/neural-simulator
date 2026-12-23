# BH plugin API (superset of `_scratch_gs/plugins/README.md`)

Plugins: `plugins/hctx.py` (kw `hippo` on | off | retrofit; BH and A0/A2/A3), `plugins/memtrf.py` (A4),
`plugins/knnlm.py` (A5 wrapper, battery only), `plugins/bhcommon.py` (shared base). `build(V, args, device)` as in the
yardstick contract; `args.kw` is the `--plugin-kw` dict. Shared plugin files are NOT edited: tfm.py is loaded by path.

Kept: `build`, `step(x) -> ce` (score-then-learn; the store write happens AFTER the optimiser step, from the PRE-update
forward), `fork()`, `net`, `eval_mat`, `stats`, `info`. `probe` is a stub (R4 off: the reserved ids are name pieces).

Added:
- `new_life(B)`: fresh carried prefix and an EMPTY store for B rows; weights untouched.
- `observe(x, want, learn=False, tell_slot=None) -> logp [n, V]`: x is `[B, 65]`, `want` = `[[row, col]]` TARGET
  positions (col 1..64 of x). Log-probs are computed before any update on this window. Store writes happen as in
  `step`. `learn=True` then takes one optimiser step (score-then-learn); `learn=False` leaves weights byte-identical.
  `tell_slot` (diagnostic only, NEVER fed to the model): ring slot of the fact's tell, for hit@m.
  After a call `last_diag` holds `w_null` (attention mass on NULL at each want position) and `w_hit`.
- `wipe_store()`, `save_state(path)` / `load_state(path)` (model + optimiser), `mem_stats()`.
- `eval_pair(M, skip) -> {heldout_live, heldout_empty}`: live = fresh scratch store with writes ON; empty = empty
  store, read-only. `eval_mat` = live. The learner's own store and weights are untouched.
- `fork(copy_store=True)`; the battery uses `fork(copy_store=False)` + `new_life`.
- `sleep(steps)` (hctx, Tier 2): replay of the most-read slots' 8-token contexts into the weights, re-key of those slots.
- `hit_slot(win, col)` (hctx): ring slot written for the input token at (window, col) of a life.

Store semantics (hctx): per-row FIFO ring of `M` slots; every row writes the same number of slots per window (64; 63 in
the first window of a life, which has no prefix). Slot = (key code of h_w at t-1, value h_w at t, write window).
A slot written in window w is visible from window w+1 only (prefix positions use window w-1).
A4 (memtrf): same convention, slot = per-head (k, v) of layer L-2 at the token itself.

Result JSON per arm/seed (`results/<arm>_s<seed>.json`, `.partial` after each checkpoint): `checkpoints[]` with
`tokens`, `heldout_live`, `heldout_empty`, `control_live`, `battery.main.*` (recall_acc_g, reword_acc_g, twin_both_g,
sibling_confusion_g, new_rate_g, stale_rate_g, unknown_rate_never, false_unknown, abstain_bal, abstain_auroc, hit_at_m,
composite_C, ...), `battery.cap_K.*`, `drift.*`, `sleep.*`; plus `params`, `secs_per_Mtok`, `peak_vram_gb`.
