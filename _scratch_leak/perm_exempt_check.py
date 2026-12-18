# CPU check (critique's best change for Method 1): score PERMANENT episodes too with the hwq cell; is a permanent
# episode the argmax on identity rows and NOT on told / never / dup rows? Fixed bar: permanent argmax on >= 90% of
# identity rows and <= 5% of told rows and <= 10% of never+dup rows, on every trunk.
import json, os, sys, torch
sys.path.insert(0, os.getcwd())
from brain.experiments import rbench as RB
D = "brain/experiments/results/rbench"
allok = True
for name in ("s42", "s102", "ss1_s42", "ss1_s102", "s43", "s44", "s100", "s101"):
    lab = json.load(open(f"{D}/{name}.labels.json"))["labels"]
    tb = RB.TB(RB.load_dump(f"{D}/{name}.pt"))
    tb.cue_history = (lambda tb=tb: [(x["you"].strip(), f"lv:{k}", x["n_h"]) for k, x in enumerate(tb.d["lived"]) if x["question"]])
    sp = RB.S1Space(tb, "off", "res", 8, "hf", "none")
    allE = list(range(tb.E)); perm = {i for i, e in enumerate(tb.eps) if e["permanent"]}
    Eh = [sp.Ehat[i] for i in allE]
    c = {"identity": [0, 0], "told": [0, 0], "nd": [0, 0]}
    for n, t in enumerate(tb.qtext):
        Qraw, Qhat = sp.cue_vec(tb.rows("off", "res", 8, f"q:{n}"), t)
        s = RB.pool_scores(Qraw, Qhat, Eh, "sal")[0]
        top = allE[int(torch.argmax(s))]
        k = "identity" if lab[n]["kind"] == "identity" else ("told" if lab[n]["told"] else ("nd" if lab[n]["kind"] in ("never", "dup-untold") else None))
        if k: c[k][0] += top in perm; c[k][1] += 1
    r = {k: (v[0] / v[1] if v[1] else None) for k, v in c.items()}
    ok = r["identity"] >= 0.9 and r["told"] <= 0.05 and r["nd"] <= 0.10
    allok &= ok
    print(name, {k: f"{v[0]}/{v[1]}" for k, v in c.items()}, "OK" if ok else "FAIL")
    del tb
print("PERMANENT-EXEMPTION CHECK:", "PASS" if allok else "FAIL")
