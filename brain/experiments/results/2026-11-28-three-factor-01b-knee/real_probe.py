# Capability: Sleep consolidation
# Record: brain/research/2026-11-28-local-rule-research-round.md
# Expected-fail: none (diagnostic probe for the 01b read; changes no brain behaviour)
"""Knee probe on the real 0.1B cortex, seed 7, at the start of the night (A = 0). Diagnostic only, CPU, no night run.

STATUS: INCOMPLETE (labelled 11-28 after the skeptic review). The run was stopped after the walk line; the gradient
line never finished and real_probe.json was never written. Its valid outputs are in real_probe.log only: L0, |G|, the
32-sample mean cosine and the walk line at r 0.03-7.0. Its one durable product is the true-gradient cache G (see
README.md). real_probe2.py and cos_probe256.py carry on from that cache.

Measures, with the harness's own pieces (reparam_rank, zo_sample, full_objective):
1. the fixed-order objective L0 and its true gradient G at A = 0 (instrument);
2. M single-step estimates est = s x N on the night's own draws (the same RNG pattern as tf_sleep): per-step cosine to G,
   rho = |G| / rms|est|, and the cosine of the running mean of the estimates to G;
3. the objective along the night's own update directions: the unit sum of the M step directions (a random-walk
   direction) at radii r, and along -G/|G| at radii r.
Writes real_probe.json next to this file.

    bash tools/memcap.sh 5 -- .venv/bin/python brain/experiments/results/2026-11-28-three-factor-01b-knee/real_probe.py
"""
import json
import math
import os
import random
import sys
import time

import torch
import torch.nn.functional as F

torch.set_num_threads(int(os.environ.get("PROBE_THREADS", "4")))
from brain.brain import BIRTH
from brain.cortex import Cortex
from brain.experiments import three_factor_sleep as T
from brain.experiments.sleep_probe import GENERIC, build_arm_episodes
from brain.plastic_cortex import PlasticCortex

SEED, M, SIGMA = 7, int(os.environ.get("PROBE_M", "32")), 0.03
MODEL = os.path.expanduser("~/models/rwkv7/rwkv7-g1d-0.1b-20260129-ctx8192.pth")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "real_probe.json")

t0 = time.time()
c = Cortex(model_path=MODEL, device="cpu")
_, base = c.read(BIRTH, None)
base = [s.float() for s in base]
eps = build_arm_episodes(SEED)["sleep_true"]
torch.manual_seed(SEED)
plastic = PlasticCortex(c)
T.reparam_rank(plastic, SEED)
pc = T.adopt_tf(plastic)
ids_of = pc.cortex.pipe.encode
ep_ids = [ids_of(t) for t, _ in eps]
gen_ids = [ids_of(g if isinstance(g, str) else g[0]) for g in GENERIC]
weights = [max(s, 1e-3) for _, s in eps]
pc.enabled = False
with torch.no_grad():
    keep_ref = [F.log_softmax(pc(g, base)[0], -1) for g in gen_ids]
pc.enabled = True
params = T.a_params(pc)
P = sum(p.numel() for _, p in params)

GCACHE = os.path.join(os.path.expanduser("~/brain-lane"), "scratch_three_factor_knee_G.pt")   # on disk, not /tmp
if os.path.exists(GCACHE):
    L0, rep0, kp0, G = torch.load(GCACHE)
else:
    L0, rep0, kp0, G = T.full_objective(pc, base, ep_ids, gen_ids, keep_ref, 1.0, grad=True)
    os.makedirs(os.path.dirname(GCACHE), exist_ok=True)
    torch.save((L0, rep0, kp0, G), GCACHE)
gn = T._norm(G)
print(f"L0 {L0:.4f} replay {rep0:.4f} |G| {gn:.4f} P {P} ({time.time() - t0:.0f}s)", flush=True)

rng = random.Random(SEED)
gen = torch.Generator().manual_seed(SEED + T.NOISE_SEED_OFFSET)
counter = {"n": 0}
cos_step, norms, svals, acc, unit_sum = [], [], [], None, None
cos_mean_at = {}
for m in range(M):
    j = rng.choices(range(len(eps)), weights=weights)[0]
    g = rng.randrange(len(gen_ids))
    texts = [(ep_ids[j], "replay", None, 1.0), (gen_ids[g], "keep", keep_ref[g], 1.0)]
    nz = [T.draw_noise(pc, len(i), gen) for i, *_ in texts]
    s, N, _, _ = T.zo_sample(pc, texts, base, SIGMA, nz, "antithetic", counter)
    est = {k: s * v for k, v in N.items()}
    n = T._norm(est)
    norms.append(n)
    svals.append(s)
    cos_step.append(T._flat_cos(est, G))
    acc = est if acc is None else {k: acc[k] + est[k] for k in est}
    u = {k: v / n for k, v in est.items()}
    unit_sum = u if unit_sum is None else {k: unit_sum[k] + u[k] for k in u}
    if (m + 1) % 8 == 0:
        print(f"sample {m + 1} ({time.time() - t0:.0f}s)", flush=True)
    if (m + 1) in (4, 16, 64, 256, M):
        cos_mean_at[m + 1] = T._flat_cos(acc, G)
print(f"{M} samples ({time.time() - t0:.0f}s): mean cos {sum(cos_step) / M:.5f}", flush=True)
rms = math.sqrt(sum(x * x for x in norms) / M)
rho = gn / rms
walk = {k: v / T._norm(unit_sum) for k, v in unit_sum.items()}
gdir = {k: -v / gn for k, v in G.items()}


def obj_at(direction, r):
    with torch.no_grad():
        for k, p in params:
            p.copy_(r * direction[k])
    L, rep, kp, _ = T.full_objective(pc, base, ep_ids, gen_ids, keep_ref, 1.0, grad=False)
    with torch.no_grad():
        for _, p in params:
            p.zero_()
    print(f"r {r}: objective {L:.4f} ({time.time() - t0:.0f}s)", flush=True)
    return {"r": r, "objective": L, "replay": rep, "keep": kp}


radii_walk = [0.03, 0.1, 0.3, 1.0, 2.1, 7.0]
radii_grad = [0.01, 0.03, 0.1, 0.3, 1.0]
line_walk = [obj_at(walk, r) for r in radii_walk]
line_grad = [obj_at(gdir, r) for r in radii_grad]
out = {"model": os.path.basename(MODEL), "seed": SEED, "sigma": SIGMA, "M": M, "P": P, "objective_start": L0,
       "replay_start": rep0, "keep_start": kp0, "grad_norm": gn, "est_norm_rms": rms, "rho": rho,
       "cos_step_mean": sum(cos_step) / M, "cos_step_sd": (sum((x - sum(cos_step) / M) ** 2 for x in cos_step) / M) ** 0.5,
       "cos_step": cos_step, "s_abs_mean": sum(abs(x) for x in svals) / M,
       "cos_running_mean": cos_mean_at, "walk_line": line_walk, "grad_line": line_grad,
       "forwards": counter["n"], "wall_s": time.time() - t0}
json.dump(out, open(OUT, "w"), indent=1)
print(json.dumps({k: v for k, v in out.items() if k != "cos_step"}, indent=1))
