# Capability: Episodic recall
# Record: brain/research/2026-12-13-erm-r-plumbing-0b-prereg.md (Amendment A2 evidence; header lines added after the run, code below unchanged)
import os, sys, json, shutil, tempfile
sys.path.insert(0, os.getcwd())
from brain.cortex import Cortex, resolve_model
from brain.brain import Brain, KEEP_BANK_FRAME
from brain.experiments import sirh_stage0r as S
from brain import clock
src = sys.argv[1]
cx = Cortex(model_path=resolve_model("0.1b"), device="cpu")
def openb(kw):
    w = tempfile.mkdtemp(dir="_scratch/ermr"); cp = os.path.join(w, "h"); shutil.copytree(src, cp)
    meta = json.load(open(os.path.join(cp, "meta.json"))); clock.set(lambda: meta["last_sleep"])
    b = Brain(cp, cortex=cx, sleep_on_restart=False, lock=False, **kw); clock.set(None); return b, w
b, w = openb({})
s = S.night_seed(b.sleep_seed, b.meta["sleeps"] - 1)
a1 = [d["q"] for d in S.dreams(b, s, 12)]
a2 = [d["q"] for d in S.dreams(b, s, 12)]
print("same brain twice:", sum(x == y for x, y in zip(a1, a2)), "/12")
b.release(); shutil.rmtree(w)
b2, w2 = openb({})
a3 = [d["q"] for d in S.dreams(b2, s, 12)]
print("second brain, same cortex:", sum(x == y for x, y in zip(a1, a3)), "/12")
b2.release(); shutil.rmtree(w2)
b3, w3 = openb({"expression_mode": "damp:1.0"})
a4 = [d["q"] for d in S.dreams(b3, s, 12)]
print("third brain (damp mode):", sum(x == y for x, y in zip(a1, a4)), "/12")
print(a1[:3]); print(a3[:3])
