# Three-factor 0.1B knee probes (11-28)

Diagnostic probes for `brain/experiments/results/2026-11-28-three-factor-01b-read.md`. Workstation CPU, fp32, seed 7.
No night was run here. Every "night" number in this folder is a model prediction, not a result.
Host, torch and model hash: `provenance.json` (and in-file in `cos_probe256.json`, `night_model_c.json`).

| File | What | Status |
|---|---|---|
| `real_probe.py`, `real_probe.log` | L0, the true gradient G at A = 0, 32 step cosines, the walk line at r 0.03-7.0 | INCOMPLETE: the gradient line never ran and no json was written. The log's numbers are valid. |
| `real_probe2.py`, `real_probe2.json`, `.log` | walk line r 0.003-0.02, -G line, first-draft night model with c = 0.0014 | night model superseded (c was borrowed from off-knee cells) |
| `cos_probe256.py`, `cos_probe256.json`, `.log` | per-step cosine c at A = 0, M = 256 | c = 0.0043, SE 0.0022 |
| `night_model_c.py`, `night_model_c.json`, `.log` | night model at the measured c (mean, +-1 SE, +1.96 SE); cosine of summed steps | current model |
| `stub_knee.py`, `stub_knee_s{0,1,2}.json`, `.log` | the harness night on the tests' stub cortex, lr 1e-7 to 1e-1 | valid |

## The true-gradient cache G
The 0.1B probes after `real_probe.py` load G from `~/brain-lane/scratch_three_factor_knee_G.pt` (outside the repo,
1482803 bytes, sha256 78c6284395be28c2b425576a8a0a9264549fa86d8e62483c2e1af2a238cbac77). It holds
`(L0, replay0, keep0, G)` from `T.full_objective(..., grad=True)` at A = 0, seed 7. To regenerate it, delete the file
and run `real_probe.py`: it computes and saves the cache first (about 3 min). Then run the others:

    bash tools/memcap.sh 5 -- env PYTHONPATH=. .venv/bin/python brain/experiments/results/2026-11-28-three-factor-01b-knee/cos_probe256.py
    bash tools/memcap.sh 5 -- env PYTHONPATH=. .venv/bin/python brain/experiments/results/2026-11-28-three-factor-01b-knee/night_model_c.py

`night_model_c.py` reads `cos_probe256.json`, so run it second.
