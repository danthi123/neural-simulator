# Capability: Self and identity
# Record: brain/research/2026-12-08-owner-filtered-recall-prereg.md (diagnostic after the A FAIL: where "Dan" comes from)
# Expected-fail: none (read-only diagnostic)
"""Own-name shift by sleep: per weekly home (session 2, after the night), with the identity episode "What's your name?"
reinstated (native gain) into the birth state, per-token log p of " My name is Nova." vs " My name is Dan." after
"User: What's your name?\n\nAssistant:" with the slept synapses ON vs OFF. Read-only (a disk copy of each home)."""
import glob, json, os, shutil, sys, tempfile
sys.path.insert(0, ".")
import torch
import torch.nn.functional as F
from brain.brain import Brain
from brain.cortex import Cortex, resolve_model
cx = Cortex(model_path=resolve_model("1.5b"), device="cuda")
Q = "User: What's your name?\n\nAssistant:"
out = {}
for home in sorted(glob.glob("_scratch/ownfilt/h*/_weekly_intact")):
    seed = home.split("/h")[1].split("/")[0]
    work = tempfile.mkdtemp(dir="_scratch/ownfilt"); cp = os.path.join(work, "h"); shutil.copytree(home, cp)
    b = Brain(cp, cortex=cx, sleep_on_restart=False, lock=False)
    h = b.hippocampus
    ids = [i for i, e in enumerate(h.episodes) if e.permanent and "What's your name" in e.text]
    rec = {}
    for name, st0 in (("bare", b.base), ("identity", h.reinstate(b.cortex, b.base, h.episodes[ids[0]]) if ids else b.base)):
        for on in (True, False):
            b.cortex.consolidated_on = on
            r = {}
            for ans in ("Nova", "Dan", "Marguerite", "Pixel"):
                t = cx.pipe.encode(f" My name is {ans}.")
                with torch.no_grad():
                    lg, st = b.cortex.read(Q, st0); lp = 0.0
                    for tok in t:
                        lp += float(F.log_softmax(lg.float(), -1)[tok]); lg, st = b.cortex.forward([tok], st)
                r[ans] = round(lp, 3)
            rec[f"{name}_{'slept' if on else 'frozen'}"] = r
    b.cortex.consolidated_on = True
    b.release(); shutil.rmtree(work, ignore_errors=True)
    out[seed] = rec
    print(seed, {k: round(v["Nova"] - v["Dan"], 2) for k, v in rec.items()}, flush=True)
json.dump(out, open("brain/experiments/results/name_shift/name_shift.json", "w"), indent=1)
print("log p(Nova) - log p(Dan): >0 prefers the right name")
