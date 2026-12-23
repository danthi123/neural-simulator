# Growth-search plugin API

A candidate learner is ONE python file run by the growth yardstick
(`brain/experiments/growth_yardstick.py`, WikiText-103 single pass, V=16k, 64 streams x 64-token windows,
score-then-learn). The runner owns the data, the stream order, every readout (R1 held-out, R2 slope, R3 early-text
memory, R4 fact uptake via forks, R5 TinyStories topic shift) and the timing; the plugin owns only the learner.

```
python -m brain.experiments.growth_yardstick net --arm plugin --plugin _scratch_gs/plugins/<file>.py \
    --plugin-kw '{"n": 1024, "lr": 0.001}' --data _scratch_gy/data.npz --out O.json \
    --max-tokens 16000000 --shift-tokens 2000000 --seed 42 --fork 1
```

## The file must define

`build(V, args, device) -> learner`

- `V` = 16000 (vocab; ids `V-150 .. V-1` are reserved novel names that never occur in any stream).
- `args` = the runner's argparse namespace. `args.kw` = the parsed `--plugin-kw` dict (use it for every
  hyper-parameter); also `args.seed`, `args.K`, `args.tf32`. Ignore `args.lr/wd/n` (they belong to native arms).
- `device` = a `torch.device` (cuda in jobs, cpu in tests).
- Seed everything from `args.seed` inside `build` (the runner does not reseed).

## The learner must provide

| member | contract |
|---|---|
| `step(x) -> ce` | `x`: LongTensor `[64, 65]` on `device` = one window of 64 streams (inputs `x[:, :64]`, targets `x[:, 1:]`). Return the window-mean cross-entropy (0-dim tensor, nats) **computed before learning on this window**, then learn. Consecutive calls are consecutive windows of the same 64 streams (state may carry over). Also called on the 3 fact-injection windows and the 1M re-probe stream of a fork, and on the TinyStories shift stream (same shape). |
| `fork()` | an independent deep copy (weights, optimiser state, carried state). The runner steps the fork through the uptake probe and then drops it; the main learner must be untouched. |
| `net` | an object with `net.sparse = True` and `net.owner = learner` (the runner sets `owner` if it is missing). This routes every evaluation to the two methods below. |
| `eval_mat(M, skip, chunk=64) -> float` | `M`: int64 numpy `[B, L]` (B rows of contiguous text, e.g. 64 x 5886 for held-out). Start from a fresh state for every call, score `M[:, t]` given `M[:, :t]` for every `t >= skip` (skip = 16), return the mean NLL (nats). Must not change the learner. |
| `probe(P, cols, fx) -> dict` | `P`: int64 `[150, 14]` = 8 tokens of neutral text + a fact `[name, of, city, was, a, job]`; `cols = (10, 13)`. Return `{s: {"city": mean NLL of P[fx[s], 10], "job": mean NLL of P[fx[s], 13]} for s in "ABC"}` from a fresh state. |

Optional: `name` (str, the leaderboard key; default = file name), `stats() -> dict` (merged into every
checkpoint record, e.g. norms), `info() -> dict` (stored once as `plugin_info`, e.g. parameter count).

Rules: no peeking (the output must start uniform or near it, nothing fitted on the stream ahead of time), every token
of the main stream is seen once, in order. Put the plugin's own scratch under `_scratch_gs/`.

## Reference plugins (copy one to start)

- `eprop_ref.py`: the native `eprop_kp_E` arm (fixed random recurrence, locally learned input/readout) through
  the API; defaults n1024 lr0.001 wd0.05. Wraps `growth_yardstick.Learner`, so it is exactly the native arm (CPU
  test `brain/tests/test_growth_search.py::test_reference_plugins_reproduce_native_arm`; GPU check at 1M below).
- `bptt_ref.py`: the native `bptt` arm, defaults n1024 lr0.0003 wd0.01.
- `tfm.py`: the transformer baseline (causal pre-LN GPT, tied embeddings, 128-token context = previous window as
  prefix + current window, loss on the current 64, AdamW + warmup + clip, bf16 autocast). `size` small ~33.5M
  learned params (about eprop n1024's 2*V*n), medium ~90.4M. A self-contained example of a plugin that does NOT wrap
  the native code.

GPU check of the reference plugins vs the native arms at 1M tokens: `_scratch_gs/smoke/verify1M.md`.

## Running a candidate (search setting)

One GPU queue job per run (see `_scratch_gs/run_template.sh`), then the leaderboard:

```
python -m brain.experiments.growth_score _scratch_gs/baselines/*.json _scratch_gs/cand/*.json --out _scratch_gs/board.md
```

Baselines are any input whose path contains `baselines`. Breakthrough check = beats every baseline (both
transformers included) at 16M held-out, steeper slope over 4/8/16M than the best transformer, and not worse than that
transformer by more than 0.02 nats on early memory (mem16), uptake (gain16) and shift retention (ret).
