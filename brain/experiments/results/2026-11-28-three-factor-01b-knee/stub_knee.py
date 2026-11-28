# Capability: Sleep consolidation
# Record: brain/research/2026-11-28-local-rule-research-round.md
# Expected-fail: none (diagnostic probe for the 01b read; changes no brain behaviour)
"""Knee sweep on the harness tests' stub cortex (brain/tests/test_three_factor_sleep.py: _Cortex, PlasticCortex rank 2).
The registered night (tf_sleep, antithetic, 1 perturbation, normalised step, 64x budget) over lr 1e-7..1e-1, sigma 0.03,
grad_steps 60 (budget 7680 forwards = 1920 steps). Diagnostic only. Writes stub_knee_s<seeds>.json next to this file (after every row).

    .venv/bin/python brain/experiments/results/2026-11-28-three-factor-01b-knee/stub_knee.py 0   # seeds as arguments (default 0 1 2)
"""
import json
import math
import os
import sys

import torch

torch.set_num_threads(1)
from brain.experiments import three_factor_sleep as T
from brain.plastic_cortex import PlasticCortex
from brain.tests.test_source_tag import _Cortex

EPS = [("User: my cat is Pixel\n\n", 1.0), ("User: my dog is Bolt\n\n", 1.0)]
GEN = ["User: hi\n\nAssistant: yo\n\n"]
LRS = [1e-7, 1e-6, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1]
SEEDS = [int(x) for x in sys.argv[1:]] or [0, 1, 2]
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), f"stub_knee_s{'_'.join(map(str, SEEDS))}.json")

rows = []
for seed in SEEDS:
    for lr in LRS:
        torch.manual_seed(1)
        pc = PlasticCortex(_Cortex(), rank=2)
        st = [s.float() for s in pc.zero_state()]
        info = {}
        T.tf_sleep(pc, st, EPS, GEN, grad_steps=60, lr=lr, sigma=0.03, seed=seed, info=info)
        a = pc.factor_norms()[0]
        rw = lr * math.sqrt(info["n_params"] * info["steps_run"])
        rows.append({"seed": seed, "lr": lr, "objective_start": info["objective_start"],
                     "objective_end": info["objective_end"], "delta": info["objective_end"] - info["objective_start"],
                     "replay_end": info["replay_end"], "cos_window": info["cos_window"], "cos_night": info["cos_night"],
                     "cos_step_mean": info["cos_step_mean"], "A_norm": a, "random_walk_norm": rw,
                     "steps": info["steps_run"], "P": info["n_params"]})
        r = rows[-1]
        print(f"s{seed} lr {lr:g}: obj {r['objective_start']:.4f} -> {r['objective_end']:.4f} ({r['delta']:+.4f}) "
              f"cos_w {r['cos_window']:.3f} |A| {a:.3g} rw {rw:.3g}", flush=True)
        json.dump({"P": rows[0]["P"], "steps": rows[0]["steps"], "sigma": 0.03, "rows": rows}, open(OUT, "w"), indent=1)
