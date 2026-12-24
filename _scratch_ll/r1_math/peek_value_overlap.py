# Read-only peek (design round r1_math, no brain change): on stored trunk episodes, (1) which predecessor is nearest to
# each update / sibling telling by centred all-layer cosine; (2) the share of a new telling's delta energy that lies in a
# predecessor's top-r VALUE (left-singular) subspace per (layer, head), old telling vs unrelated controls.
import json, sys, torch
home = sys.argv[1]; r = int(sys.argv[2]) if len(sys.argv) > 2 else 8
meta = json.load(open(f"{home}/episodes.json"))
eps = [torch.load(f"{home}/episodes/{m['file']}", weights_only=False) for m in meta]
txt = [m["text"].replace("User: ", "")[:60] for m in meta]
def mats(e):
    d = e["delta"] if isinstance(e, dict) else e.delta
    return [x.float() for i, x in enumerate(d) if x is not None]
D = [mats(e) for e in eps]
H = D[0][0].shape
flat = torch.stack([torch.cat([x.flatten() for x in d]) for d in D])
lived = [i for i, m in enumerate(meta) if not m["permanent"]]
mu = flat[lived].mean(0)
C = torch.nn.functional.normalize(flat - mu, dim=1)
cos = C @ C.T
def vshare(new, old, r):
    num = den = 0.0
    for a, b in zip(D[new], D[old]):           # a, b: (H, N, N), rows = value dims (S = ... + v k^T, o = S r)
        U = torch.linalg.svd(b, full_matrices=False).U[..., :r]   # (H, N, r)
        P = U @ U.transpose(-1, -2)
        num += float(((P @ a) ** 2).sum()); den += float((a ** 2).sum())
    return num / den
print("shape per layer", tuple(H), "layers", len(D[0]), "r", r)
for j in lived:
    pred = [i for i in lived if i < j]
    if not pred: continue
    order = sorted(pred, key=lambda i: -float(cos[j, i]))
    sh = {i: vshare(j, i, r) for i in pred}
    rank_sh = sorted(pred, key=lambda i: -sh[i])
    print(f"[{j:2d}] {txt[j]}")
    print("   cos top3:", [(i, round(float(cos[j, i]), 3), txt[i][:28]) for i in order[:3]])
    print("   vshare top3:", [(i, round(sh[i], 3), txt[i][:28]) for i in rank_sh[:3]], " median", round(sorted(sh.values())[len(sh)//2], 3))
