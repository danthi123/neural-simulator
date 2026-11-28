# Capability: Sleep consolidation
# Record: brain/research/2026-11-28-local-rule-research-round.md
# Expected-fail: none (diagnostic probe for the 01b read; changes no brain behaviour)
"""Per-step cosine at A = 0 on the real 0.1B cortex, seed 7, sigma 0.03, M = 256 single steps. Diagnostic only, CPU.

Answers the skeptic's point that c (the per-step cosine to the true gradient at A = 0) was unmeasured: real_probe2.json
had M = 32 (0.0007, SE about 0.0065). Same RNG pattern as real_probe2.py and tf_sleep, so samples 1-32 repeat
real_probe2's. Uses the cached true gradient G (G_cache.json records its sha256; real_probe.py regenerates it).
Records hostname, torch version and the model's sha256. Writes cos_probe256.json next to this file.

    bash tools/memcap.sh 5 -- .venv/bin/python brain/experiments/results/2026-11-28-three-factor-01b-knee/cos_probe256.py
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

SEED, M, SIGMA = 7, int(os.environ.get("PROBE_M", "256")), 0.03
MODEL = os.path.expanduser("~/models/rwkv7/rwkv7-g1d-0.1b-20260129-ctx8192.pth")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cos_probe256.json")
GCACHE = os.path.join(os.path.expanduser("~/brain-lane"), "scratch_three_factor_knee_G.pt")   # from real_probe.py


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
       "seed": SEED, "sigma": SIGMA, "M": M, "P": P, "objective_start": L0, "grad_norm": gn, "cos_step": []}
print(f"L0 {L0:.4f} |G| {gn:.4f} P {P} ({time.time() - t0:.0f}s)", flush=True)


def save():
    xs = out["cos_step"]
    n = len(xs)
    mu = sum(xs) / n
    sd = (sum((x - mu) ** 2 for x in xs) / max(n - 1, 1)) ** 0.5
    out.update({"n_done": n, "cos_step_mean": mu, "cos_step_sd": sd, "cos_step_se": sd / math.sqrt(n),
                "cos_step_mean_first32": sum(xs[:32]) / min(n, 32), "wall_s": time.time() - t0})
    json.dump(out, open(OUT, "w"), indent=1)


rng = random.Random(SEED)
gen = torch.Generator().manual_seed(SEED + T.NOISE_SEED_OFFSET)
counter = {"n": 0}
for m in range(M):
    j = rng.choices(range(len(eps)), weights=weights)[0]
    g = rng.randrange(len(gen_ids))
    texts = [(ep_ids[j], "replay", None, 1.0), (gen_ids[g], "keep", keep_ref[g], 1.0)]
    nz = [T.draw_noise(pc, len(i), gen) for i, *_ in texts]
    s, N, _, _ = T.zo_sample(pc, texts, base, SIGMA, nz, "antithetic", counter)
    est = {k: s * v for k, v in N.items()}
    out["cos_step"].append(T._flat_cos(est, G))
    if (m + 1) % 16 == 0:
        save()
        print(f"sample {m + 1}: mean {out['cos_step_mean']:.5f} se {out['cos_step_se']:.5f} "
              f"({time.time() - t0:.0f}s)", flush=True)
save()
print(json.dumps({k: v for k, v in out.items() if k != "cos_step"}, indent=1))
