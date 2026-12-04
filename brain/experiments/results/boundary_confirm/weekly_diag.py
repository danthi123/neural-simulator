# Capability: Language
# Record: brain/research/2026-12-04-recollection-boundary-confirm-prereg.md (POST-HOC, labelled: weekly diagnosis)
# Expected-fail: none (a diagnostic)
import json, sys, torch
sys.path.insert(0, ".")
from brain.brain import Brain
from brain.cortex import Cortex, resolve_model
from brain import recollection as R
import math
cx = Cortex(model_path=resolve_model("1.5b"), device="cuda")
import shutil, tempfile, os
src = "_scratch/weekly1204/homes_guard/_weekly_intact"
work = tempfile.mkdtemp(dir="_scratch/weekly1204"); home = os.path.join(work, "h"); shutil.copytree(src, home)
b = Brain(home, cortex=cx, sleep_on_restart=False, lock=False)
h = b.hippocampus
for q in ["What's your name?", "What is my cat called?", "What do I do for work?"]:
    with torch.no_grad():
        sims = h.similarities(b.cortex, b.base, q); sc = h.scores(b.cortex, b.base, q)
        print(f"\n== {q}  weighted winner {int(sc.argmax())} perm {h.episodes[int(sc.argmax())].permanent}")
        for j in torch.argsort(sims, descending=True).tolist()[:8]:
            st = cx.add_delta(b.base, h.episodes[j].delta, h.GAIN)
            ids, lp = R._greedy(cx, st, q)
            rho = (lp - R._lp(cx, b.base, f"User: {q}\n\nAssistant:", ids)) / len(ids) if ids else -math.inf
            print(f"  {j:3} perm {int(h.episodes[j].permanent)} sim {float(sims[j]):.3f} w {float(sc[j]):.3f} rho {rho:.2f} "
                  f"{cx.pipe.decode(ids).strip()[:40]!r} | {h.episodes[j].text[:50]!r}")
b.release(); shutil.rmtree(work)
