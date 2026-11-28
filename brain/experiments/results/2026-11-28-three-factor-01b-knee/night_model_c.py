# Capability: Sleep consolidation
# Record: brain/research/2026-11-28-local-rule-research-round.md
# Expected-fail: none (diagnostic probe for the 01b read; changes no brain behaviour)
"""Night model with the measured A = 0 per-step cosine, 0.1B cortex, seed 7, sigma 0.03. Diagnostic only, CPU, no night run.

real_probe2.py assumed c = 0.0014 (the off-knee lr 3e-5 cells). cos_probe256.json measured c at A = 0: 0.0043, SE 0.0022.
This script re-draws the same 256 single-step estimates (same RNG pattern, so the per-step cosines repeat
cos_probe256.json) and:
1. measures the cosine to G of the running sum of the raw estimates at n = 32, 64, 128, 256 (tests the window model
   cos(sum of n) = sqrt(n) x c that the read uses for cos_window);
2. evaluates the fixed-order objective at the MODEL end of a night, A = -drift ghat + walk w_perp, with
   drift = lr sqrt(P) T c and walk = K lr sqrt(P T) (K = 1.35 from the dev cells, T = 7680), for c at the measured mean
   and +-1 SE and the upper 95% bound, over lr 1e-7..1e-6. w_perp is the unit sum of the 256 unit step directions,
   made orthogonal to G.
This is a model prediction, not a night. Writes night_model_c.json next to this file.

    bash tools/memcap.sh 5 -- .venv/bin/python brain/experiments/results/2026-11-28-three-factor-01b-knee/night_model_c.py
"""
import hashlib
import json
import math
import os
import random
import socket
import time

import torch
import torch.nn.functional as F

torch.set_num_threads(int(os.environ.get("PROBE_THREADS", "4")))
from brain.brain import BIRTH
from brain.cortex import Cortex
from brain.experiments import three_factor_sleep as T
from brain.experiments.sleep_probe import GENERIC, build_arm_episodes
from brain.plastic_cortex import PlasticCortex

HERE = os.path.dirname(os.path.abspath(__file__))
SEED, M, SIGMA, STEPS, K_WALK = 7, 256, 0.03, 7680, 1.35
MODEL = os.path.expanduser("~/models/rwkv7/rwkv7-g1d-0.1b-20260129-ctx8192.pth")
OUT = os.path.join(HERE, "night_model_c.json")
GCACHE = os.path.join(os.path.expanduser("~/brain-lane"), "scratch_three_factor_knee_G.pt")   # from real_probe.py
CP = json.load(open(os.path.join(HERE, "cos_probe256.json")))
C_MEAN, C_SE = CP["cos_step_mean"], CP["cos_step_se"]
CS = {"mean-1se": C_MEAN - C_SE, "mean": C_MEAN, "mean+1se": C_MEAN + C_SE, "mean+1.96se": C_MEAN + 1.96 * C_SE}
LRS = (1e-7, 2e-7, 3e-7, 5e-7, 1e-6)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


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
out = {"model": os.path.basename(MODEL), "model_sha256": sha256(MODEL), "g_cache_sha256": sha256(GCACHE),
       "host": socket.gethostname(), "torch": torch.__version__, "device": "cpu", "dtype": "fp32",
       "seed": SEED, "sigma": SIGMA, "M": M, "P": P, "steps": STEPS, "k_walk": K_WALK, "c_values": CS,
       "objective_start": L0, "replay_start": rep0, "grad_norm": gn, "sum_cos": [], "night_model": []}

rng = random.Random(SEED)
gen = torch.Generator().manual_seed(SEED + T.NOISE_SEED_OFFSET)
counter = {"n": 0}
raw_sum, unit_sum, cos_step = None, None, []
for m in range(M):
    j = rng.choices(range(len(eps)), weights=weights)[0]
    g = rng.randrange(len(gen_ids))
    texts = [(ep_ids[j], "replay", None, 1.0), (gen_ids[g], "keep", keep_ref[g], 1.0)]
    nz = [T.draw_noise(pc, len(i), gen) for i, *_ in texts]
    s, N, _, _ = T.zo_sample(pc, texts, base, SIGMA, nz, "antithetic", counter)
    est = {k: s * v for k, v in N.items()}
    n = T._norm(est)
    cos_step.append(T._flat_cos(est, G))
    raw_sum = est if raw_sum is None else {k: raw_sum[k] + est[k] for k in est}
    u = {k: v / n for k, v in est.items()}
    unit_sum = u if unit_sum is None else {k: unit_sum[k] + u[k] for k in u}
    if m + 1 in (32, 64, 128, 256):
        cm = sum(cos_step) / len(cos_step)
        row = {"n": m + 1, "cos_raw_sum": T._flat_cos(raw_sum, G), "cos_unit_sum": T._flat_cos(unit_sum, G),
               "cos_step_mean": cm, "sqrt_n_x_c": math.sqrt(m + 1) * cm}
        out["sum_cos"].append(row)
        print(f"n {m + 1}: {row} ({time.time() - t0:.0f}s)", flush=True)
out["cos_step_mean_repeat"] = sum(cos_step) / M
ghat = {k: v / gn for k, v in G.items()}
walk = {k: v / T._norm(unit_sum) for k, v in unit_sum.items()}
cw = sum(float((walk[k] * ghat[k]).sum()) for k in walk)
wp = {k: walk[k] - cw * ghat[k] for k in walk}
wpn = T._norm(wp)
wperp = {k: v / wpn for k, v in wp.items()}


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


save()
for cname, cval in CS.items():
    for lr in LRS:
        drift = lr * math.sqrt(P) * STEPS * cval
        rw = K_WALK * lr * math.sqrt(P * STEPS)
        vec = {k: -drift * ghat[k] + rw * wperp[k] for k in ghat}
        out["night_model"].append({"c_name": cname, "c": cval, "lr": lr, "drift": drift, "walk": rw,
                                   **obj_at(vec, f"c {cname} {cval:.5f} lr {lr:g} (drift {drift:.4g} walk {rw:.4g})")})
        save()
print(json.dumps({k: v for k, v in out.items() if k != "night_model"}, indent=1))
