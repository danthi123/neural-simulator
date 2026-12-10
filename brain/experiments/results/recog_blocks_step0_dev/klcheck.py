# Capability: Lifelong learning
# Record: brain/research/2026-12-10-recognition-gated-reinstatement-step0-prereg.md (dev read)
# Expected-fail: exploratory read-only KL probe; no verdict
"""EXPLORATORY 12-10: held-out KL (life_langguard.measure, the G4 instrument) of block 1 held vs forced to 1 on the
night-4 trunk, and as-is on the night-5 homes R (dev) and X, T (SSR). Is R's extra KL the cost of expressing block 1?"""
import json, os, shutil, sys
sys.path.insert(0, os.getcwd())
from brain.experiments import silent_blocks_step0 as M
from brain.eval.life_langguard import measure
from brain.cortex import Cortex, resolve_model
cortex = Cortex(model_path=resolve_model("1.5b"), device="cuda")
out = {}
for seed in (7, 8):
    for name, src, force in (("trunk4_held", "_scratch/silentblocks0/homes/trunk_%d" % seed, None),
                             ("trunk4_g1", "_scratch/silentblocks0/homes/trunk_%d" % seed, 1.0),
                             ("X5", "_scratch/silentblocks0/homes/X_%d" % seed, None),
                             ("T5", "_scratch/silentblocks0/homes/T_%d" % seed, None),
                             ("R5", "_scratch/recog0dev/homes/R_%d" % seed, None)):
        cp = src + ".klc"
        shutil.rmtree(cp, ignore_errors=True)
        shutil.copytree(src, cp)
        b = M._brain(cp, cortex, seed)
        try:
            if force is not None:
                b.cortex.plastic.fix_block(0, force)
                b.cortex.refresh()
            out[f"{name}_{seed}"] = measure(b.cortex, [s.float() for s in b.base])["kl"]
            print(name, seed, out[f"{name}_{seed}"], flush=True)
        finally:
            b.release()
            shutil.rmtree(cp, ignore_errors=True)
json.dump(out, open("_scratch/recog0dev/klcheck.json", "w"), indent=1)
