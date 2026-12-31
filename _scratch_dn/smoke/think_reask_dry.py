"""Plumbing dry run of think_reask.py with a fake cortex and a fake probe_arm (no model): paths, loaders, output shape."""
import sys
sys.path.insert(0, "."); sys.path.insert(0, "_scratch_dn")
import think_reask as T
T.Cortex = lambda **k: object()
T.LW.probe_arm = lambda home, cortex, arm, turns, ctx, sim, seed, kw, work: {"rows": [
    {"qid": t["qid"], "brain": "Hi." if kw.get("think_rescue") else "<think>", "you": t["text"]} for t in turns]}
import os
for s, (res, home) in T.SRC.items():
    for n in ("03", "04", "05"):
        assert os.path.exists(res.format(L=n)) and os.path.isdir(home.format(L=n)), (s, n)
sys.argv = ["x", "--json", "_scratch_dn/smoke/think_reask_dry.json", "--device", "cpu"]
T.main()
