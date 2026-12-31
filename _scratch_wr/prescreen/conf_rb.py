import json, os, sys, collections as C
WT = "/home/dant123/Projects/sim/_scratch/wt-mixday"; sys.path.insert(0, WT)
import torch, torch.nn.functional as F
from brain.experiments import rbench as B
from brain import recall_choice as RC
d = os.path.join(WT, "brain/experiments/results/rbench")
def rz(v, i):
    x = torch.tensor(v); med = float(x.median()); mad = float((x - med).abs().median())
    return (v[i] - med) / (1.4826 * mad + 1e-6)
out = C.defaultdict(list)
for name in B.TRUNKS_DEFAULT:
    tb = B.TB(torch.load(os.path.join(d, f"{name}.pt"), map_location="cpu", weights_only=False, mmap=True))
    L = json.load(open(os.path.join(d, f"{name}.labels.json")))["labels"]
    sp = B.S1Space(tb, "off", "res", RC.LAYER, "hf", "none")
    perm = [bool(e["permanent"]) for e in tb.eps]
    H = []
    for n in range(tb.E):
        h = f"eph:{n}" if f"eph:{n}" in tb.d["offsets"] else f"ep:{n}"
        H.append(F.normalize(sp.phi(tb.rows("off", "res", RC.LAYER, h)) - sp.mE, dim=1))
    def cz(n, r, pool):
        ks = [k for k in range(n) if not perm[k]]
        if r not in ks or len(ks) < 3: return None
        if pool == "uni":
            v = [float((H[n] @ H[k].T).max(1).values.mean()) for k in ks]
        else:   # duplicate fraction at 0.90 (lure-style)
            v = [float(((H[n] @ H[k].T).max(1).values >= 0.90).float().mean()) for k in ks]
        return rz(v, ks.index(r))
    seen = set()
    for l in L:
        pairs = []
        if l["wall"] == "update" and l["old"] is not None:
            pairs.append(("upd", l["src"], l["old"]))
        for s in (l.get("sibs") or []):
            if l["src"] is not None:
                a, b = max(s, l["src"]), min(s, l["src"]); pairs.append(("sib", a, b))
        for kind, n, r in pairs:
            if (kind, n, r) in seen: continue
            seen.add((kind, n, r))
            for pool in ("uni", "dup"):
                z = cz(n, r, pool)
                if z is not None: out[(kind, pool)].append(round(z, 2))
            if kind == "upd": print(name, "UPD", round(cz(n, r, "uni") or -99, 2), "|", tb.eps[r].get("text")[:60], "->", tb.eps[n].get("text")[:60])
    del tb, sp
for k, v in sorted(out.items()):
    print(k, len(v), "pass z>=2:", sum(x >= 2 for x in v), "median", sorted(v)[len(v)//2])
