# Anytime-cooldown design round (harness)

Goal: an ANYTIME learner that at every read point N is close to the oracle-cooled number (schedule ending at N) while it keeps
full plasticity afterwards. The oracle (`cool_end=N`, linear cooldown of the last 20%) needs a known end; a continually growing
learner has none. tfm_small constant-lr vs oracle: ~0.12 nats at 4M, 0.16 at 8M, 0.21 at 16M.

## Gate (per candidate, screen = 16M WikiText stream + 2M TinyStories shift, seed 42, `--fork 1`)
CF(N) = (const(N) - x(N)) / (const(N) - oracle(N)), N = 4, 8, 16 M. **PASS** = all of
1. CF >= 0.6 at 4M, 8M and 16M;
2. plasticity not worse than constant-lr tfm_small by more than 0.02: rec1x_16 (lower better), gain16 (higher better), ts0.5, ts2 (lower better), ret (lower better);
3. 16M held-out beats the EMA read baseline's (`res/ema.json`, H = 2M tokens) by >= 0.02.

Scorer: `cd /home/dant123/Projects/sim/_scratch/wt-mixday && PYTHONPATH=. /home/dant123/Projects/sim/.venv/bin/python _scratch_gs/anytime/score.py CAND.json [CAND2.json ...]`
(prints held-out 4/8/16M, CF, plasticity cand|const, s/Mtok, VRAM, GATE PASS/FAIL with reasons; column definitions are
`brain/experiments/growth_score.metrics`, the leaderboard's own). Last run on the baselines: `baseline_scores.json`.

## Numbers (all seed 42, forks on)
Const = `_scratch_gs/baselines/tfm_small.json` (16M + 2M shift screen run: the SAME setting as a new screen, so every column is comparable).
Oracle = `res/oracle4M.json`, `res/oracle8M.json`, `_scratch_gs/cool/tfm_small_cool16M_s42.json` (read at the end of each; no shift, lr is 0 afterwards,
so plasticity columns of oracle runs are NOT meaningful; their 4M/8M checkpoints in the longer runs equal const, as they must).

| arm | h4 | h8 | h16 | CF4 | CF8 | CF16 | rec1x_16 | gain16 | ts0.5 | ts2 | ret | s/Mtok | VRAM |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| const tfm_small | 5.432 | 5.199 | 4.998 | 0 | 0 | 0 | 10.30 | +0.301 | 3.181 | 2.748 | +1.937 | 10.5 | 3.7 |
| oracle (cool_end = N) | 5.314 | 5.043 | 4.791 | 1 | 1 | 1 | - | - | - | - | - | 14.3 (16M) | 3.7 |
| EMA H=2M (read) | 5.341 | 5.077 | 4.792 | 0.77 | 0.78 | 1.00 | 10.30* | +0.301* | 4.753 | 3.598 | +0.350 | 11.1 | 4.2 |
| schedule-free AdamW lr 1e-3 | 5.366 | 5.088 | 4.818 | 0.56 | 0.71 | 0.87 | 9.35 | +0.294 | 4.724 | 3.422 | +0.321 | 11.2 | 4.0 |
| schedule-free AdamW lr 2e-3 | 5.314 | 5.078 | 4.852 | 0.99 | 0.78 | 0.71 | 9.56 | +0.427 | 4.717 | 3.406 | +0.470 | 11.2 | 4.0 |

\* EMA fact-uptake probes use the RAW weights by design (ema.py), so rec/gain equal const by construction; they are not an honest
read of an EMA-deployed model. SF probes are taken at x (the deployed average).

EMA side half-lives (same run, held-out only; CF in brackets): H=0.5M 5.306 / 5.025 / 4.782 (1.07 / 1.11 / 1.04);
H=1M 5.341 / 5.040 / 4.767 (0.77 / 1.02 / 1.12); H=2M 5.341 / 5.077 / 4.792; H=4M 5.341 / 5.077 / 4.840 (0.77 / 0.78 / 0.76).
(The ramp h_eff = min(H, 0.25 * tokens) makes H>=1M identical at 4M.)

Shift read-outs (TinyStories held-out; const over the five shift checkpoints = 5.328 3.438 3.181 2.957 2.748, ts0.5 is the third, ts2 the last):
const ts0.5/ts2 = 3.181/2.748, EMA 4.753/3.598, SF 4.72/3.4: every averaged read LAGS the shift by ~1.5 nats at 0.5M shift tokens and
~0.7-0.85 at 2M, but forgets WikiText far less (ret +0.32..0.47 vs +1.94).

## What a designer must know
- The held-out gap is already closed by EMA: CF >= 1 at 16M and with H 0.5-1M CF 1.0-1.1 at every N (EMA beats the linear-cooldown oracle). Schedule-free
  captures 0.56-0.99 depending on lr (lr 2e-3 is better early, 1e-3 later; neither beats EMA at 16M). So criterion 1 is NOT the hard part; a new
  mechanism must be judged on criteria 2 and 3.
- The hard part is plasticity as the gate defines it: every averaged read-out (EMA, SF) fails ts0.5/ts2 by 0.7-1.6 nats (the read weights lag the new
  topic), while ret improves massively (it is the same lag). The oracle itself would score badly here (lr -> 0 after the read). The gate's ts criterion
  therefore demands a read-out that is cooled on the old topic yet adapts to a new one at constant-lr speed: a switch/gain mechanism, not an average.
- Criterion 3 bar is EMA H=2M (4.792). The best EMA side half-life is 1M (4.767), so a candidate that must beat "the EMA family" needs <= ~4.75.
  `score.py` uses res/ema.json's primary head (H=2M); compare against 4.767 by hand when claiming beyond EMA.
- Prequential (score-then-learn) NLL in the result json (`preq`) is the TRAIN-point forward (y for SF, raw weights for EMA); held-out/control/first1M/shift
  reads are the deployed point (x / EMA).
- Wrapper fork/probe semantics: forks are stepped and probed in the harness; for SF `probe_on` ("x" default, "y") picks the weights probed.
- sf.py: own Adam second moment (beta2 0.95 as tfm_small), no first-moment buffer, same clip/wd/warmup 100; verified against a naive reference
  (`test_sf.py`, CPU) and a CPU harness smoke (`smoke_cpu.sh`).
- Do NOT edit `_scratch_gs/plugins/tfm.py` (shared; a past edit broke a subclass). Subclass or wrap it: `tfm = gy.load_plugin(<abs tfm.py>)`
  then `class X(tfm.TfmLearner)` (see `sf.py`), or wrap any plugin generically like `_scratch_gs/late/ema.py` (kw `inner`, `inner_kw`).
  A candidate plugin needs `build(V, args, device)` returning an object with `.net.sparse=True`, `step`, `fork`, `eval_mat`, `probe`, `stats`, `info`, `.name`
  (the name is the result key and must be unique per candidate).

## Write a candidate, run it
1. Plugin file `anytime/<cand>.py` (subclass/wrap tfm.py; new kw default OFF).
2. CPU check: `cd /home/dant123/Projects/sim/_scratch/wt-mixday && bash tools/cpusim.sh 4 -- <cmd>` (see `smoke_cpu.sh`; tiny model, `--device cpu`, 20k tokens).
3. Runner (stage-0 GPU smoke 100k + 50k shift, then the 16M + 2M-shift screen, then `res/<name>.done` with rc):
   `python anytime/make_runner.py NAME /abs/anytime/<cand>.py '<plugin-kw json>'` -> `anytime/run_NAME.sh`; result `anytime/res/NAME.json` (+ `.log`, `.done`).
   (Oracle at another N: `... --cool-end 4e6` with cool_end/cool_frac in the kw; refuses to overwrite an existing runner.)
4. Queue at the FRONT (run inside /home/dant123/Projects/sim/research/queue):
   `bash -c 'exec 9>/home/dant123/Projects/sim/research/queue/.gpu_queue.lock; flock 9; { echo "cd /home/dant123/Projects/sim/_scratch/wt-mixday && bash tools/memcap.sh 10 -- bash /home/dant123/Projects/sim/_scratch/wt-mixday/_scratch_gs/anytime/run_NAME.sh"; cat gpu.queue; } > gpu.queue.tmp && mv gpu.queue.tmp gpu.queue'`
5. Wait for `res/NAME.done` (a screen run takes ~10-12 min on a free card; the card is shared, so a queued FRONT job still waits for the running one), then
   `PYTHONPATH=. /home/dant123/Projects/sim/.venv/bin/python _scratch_gs/anytime/score.py _scratch_gs/anytime/res/NAME.json`.
