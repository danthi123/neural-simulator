# Capability: Sleep consolidation
# Record: brain/research/2026-11-28-local-rule-research-round.md
# Expected-fail: none (diagnostic probe for the 01b read; changes no brain behaviour)
"""Knee probe 2 on the real 0.1B cortex, seed 7, at the start of the night (A = 0). Diagnostic only, CPU, no night run.

Follows real_probe.py (whose gradient line never finished). Reuses its cached true gradient G and rebuilds the same
M = 32 single-step estimates (the same RNG pattern as tf_sleep). Then measures the fixed-order objective:
1. along the unit random-walk direction w (unit sum of the 32 step directions) at small radii;
2. along -G/|G| (the descent line) at radii r;
3. at the predicted end of a registered night for each lr: A = -drift ghat + walk w_perp, with
   drift = lr sqrt(P) T c (c = per-step cosine, the dev cells' cos_step_mean) and
   walk = K lr sqrt(P T) (K = 1.35, the measured |A| / (lr sqrt(P T)) of the 9 dev cells), T = 7680 steps.
Writes real_probe2.json next to this file.

    bash tools/memcap.sh 5 -- .venv/bin/python brain/experiments/results/2026-11-28-three-factor-01b-knee/real_probe2.py
"""
import json
import math
import os
import random
import time

import torch
import torch.nn.functional as F

torch.set_num_threads(int(os.environ.get("PROBE_THREADS", "4")))
from brain.brain import BIRTH
from brain.cortex import Cortex
from brain.experiments import three_factor_sleep as T
from brain.experiments.sleep_probe import GENERIC, build_arm_episodes
from brain.plastic_cortex import PlasticCortex

SEED, M, SIGMA = 7, 32, 0.03
STEPS, C_STEP, K_WALK = 7680, 0.0014, 1.35
MODEL = os.path.expanduser("~/models/rwkv7/rwkv7-g1d-0.1b-20260129-ctx8192.pth")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "real_probe2.json")
GCACHE = os.path.join(os.path.expanduser("~/brain-lane"), "scratch_three_factor_knee_G.pt")   # from real_probe.py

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
L0, rep0, kp0, G = torch.load(GCACHE)
gn = T._norm(G)
print(f"L0 {L0:.4f} |G| {gn:.4f} P {P} ({time.time() - t0:.0f}s)", flush=True)

rng = random.Random(SEED)
gen = torch.Generator().manual_seed(SEED + T.NOISE_SEED_OFFSET)
counter = {"n": 0}
cos_step, unit_sum = [], None
for m in range(M):
    j = rng.choices(range(len(eps)), weights=weights)[0]
    g = rng.randrange(len(gen_ids))
    texts = [(ep_ids[j], "replay", None, 1.0), (gen_ids[g], "keep", keep_ref[g], 1.0)]
    nz = [T.draw_noise(pc, len(i), gen) for i, *_ in texts]
    s, N, _, _ = T.zo_sample(pc, texts, base, SIGMA, nz, "antithetic", counter)
    est = {k: s * v for k, v in N.items()}
    n = T._norm(est)
    cos_step.append(T._flat_cos(est, G))
    u = {k: v / n for k, v in est.items()}
    unit_sum = u if unit_sum is None else {k: unit_sum[k] + u[k] for k in u}
print(f"{M} samples ({time.time() - t0:.0f}s): mean cos {sum(cos_step) / M:.5f}", flush=True)
ghat = {k: v / gn for k, v in G.items()}
walk = {k: v / T._norm(unit_sum) for k, v in unit_sum.items()}
cw = sum(float((walk[k] * ghat[k]).sum()) for k in walk)
wp = {k: walk[k] - cw * ghat[k] for k in walk}
wpn = T._norm(wp)
wperp = {k: v / wpn for k, v in wp.items()}
out = {"model": os.path.basename(MODEL), "seed": SEED, "sigma": SIGMA, "M": M, "P": P, "objective_start": L0,
       "replay_start": rep0, "keep_start": kp0, "grad_norm": gn, "cos_step_mean_probe": sum(cos_step) / M,
       "cos_step_sd_probe": (sum((x - sum(cos_step) / M) ** 2 for x in cos_step) / M) ** 0.5,
       "cos_walk_G": cw, "steps": STEPS, "c_step": C_STEP, "k_walk": K_WALK,
       "walk_line": [], "grad_line": [], "night_pred": []}


def obj_at(vec, tag):
    with torch.no_grad():
        for k, p in params:
            p.copy_(vec[k])
    L, rep, kp, _ = T.full_objective(pc, base, ep_ids, gen_ids, keep_ref, 1.0, grad=False)
    with torch.no_grad():
        for _, p in params:
            p.zero_()
    print(f"{tag}: objective {L:.4f} replay {rep:.4f} keep {kp:.4f} ({time.time() - t0:.0f}s)", flush=True)
    return {"objective": L, "replay": rep, "keep": kp}


def save():
    out["wall_s"] = time.time() - t0
    json.dump(out, open(OUT, "w"), indent=1)


for r in (0.003, 0.01, 0.02):
    out["walk_line"].append({"r": r, **obj_at({k: r * v for k, v in walk.items()}, f"walk r {r}")})
    save()
for r in (0.001, 0.003, 0.01, 0.03, 0.1):
    out["grad_line"].append({"r": r, **obj_at({k: -r * v for k, v in ghat.items()}, f"grad r {r}")})
    save()
for lr in (1e-7, 3e-7, 1e-6, 3e-6, 1e-5):
    drift = lr * math.sqrt(P) * STEPS * C_STEP
    rw = K_WALK * lr * math.sqrt(P * STEPS)
    vec = {k: -drift * ghat[k] + rw * wperp[k] for k in ghat}
    out["night_pred"].append({"lr": lr, "drift": drift, "walk": rw,
                              **obj_at(vec, f"night lr {lr:g} (drift {drift:.4g} walk {rw:.4g})")})
    save()
print(json.dumps({k: v for k, v in out.items()}, indent=1))
