# Capability: Sleep consolidation
# Record: brain/research/2026-12-01-qkey-read.md (explore_qkey15b section: false-recall band needs the unslept floor)
# Expected-fail: none for this measurement (a floor of the pretrained cortex; no sleep runs)
"""Unslept 1.5B: never-told replies (false-recall floor for explore_qkey15b). Same ask() and keys_hit as evaluate()."""
import json, sys, time
sys.path.insert(0, '.')
import torch
from brain.brain import BIRTH
from brain.cortex import Cortex
from brain.plastic_cortex import PlasticCortex
from brain.experiments.sleep_probe import ask
from brain.experiments.facts_bank import FACTS48, NEVER_TOLD
from brain.experiments.qkey_sleep import keys_hit, draw
M = '/home/dant123/models/rwkv7/rwkv7-g1l-1.5b-20261031-ctx34304.pth'
t = time.time()
c = Cortex(model_path=M, device='cpu')
_, base = c.read(BIRTH, None); base = [s.float() for s in base]
pc = PlasticCortex(c)
out = {}
for s in (10, 11, 12):
    facts, _ = draw(s, 48, 36)
    keys_all = [k for f in facts for k in f[4]]
    out[s] = []
    for q in NEVER_TOLD:
        r = ask(pc, base, q)
        out[s].append({"q": q, "reply": r, "hit": bool(keys_hit(r, keys_all))})
    print(s, sum(p["hit"] for p in out[s]), flush=True)
for p in out[10]: print(p)
json.dump(out, open('brain/experiments/results/explore_qkey15b/base_nevertold.json', 'w'), indent=1)
print(f"{time.time()-t:.0f}s")
