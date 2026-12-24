# Read-only: survival of each lived episode under creation-ordered projection-writes, per layer band (centred, eps).
import json, sys, torch
home, eps = sys.argv[1], float(sys.argv[2])
meta = json.load(open(f"{home}/episodes.json"))
def load(m):
    e = torch.load(f"{home}/episodes/{m['file']}", weights_only=False)
    return [x for x in (e["delta"] if isinstance(e, dict) else e.delta) if x is not None]
lived = [i for i, m in enumerate(meta) if not m["permanent"]]
D = {i: load(meta[i]) for i in lived}
txt = {i: meta[i]["text"].replace("User: ", "")[:30] for i in lived}
def proj(Dh):
    U, S, Vh = torch.linalg.svd(Dh); e2 = S ** 2
    r = ((e2.cumsum(-1) / e2.sum(-1, keepdim=True).clamp_min(1e-30)) < eps).sum(-1) + 1
    V = Vh.transpose(-1, -2) * (torch.arange(S.shape[-1])[None] < r[:, None]).float()[:, None, :]
    return V @ V.transpose(-1, -2)
bands = {"L0-3": range(0, 4), "L4-11": range(4, 12), "L12-23": range(12, 24)}
res = {}
for bn, ls in bands.items():
    num = {i: 0.0 for i in lived}; den = {i: 0.0 for i in lived}
    for l in ls:
        X = {i: D[i][l].float() for i in lived}; mu = torch.stack(list(X.values())).mean(0)
        Y = {i: X[i] - mu for i in lived}; P = {}; C = torch.zeros_like(mu)
        for i in lived:
            P[i] = proj(Y[i]); C = C - C @ P[i] + Y[i] @ P[i]
        for i in lived:
            a, b = C @ P[i], Y[i] @ P[i]; num[i] += float((a * b).sum()); den[i] += float((b * b).sum())
    res[bn] = {i: num[i] / den[i] for i in lived}
print(f"{'episode':32s} " + " ".join(f"{b:>8s}" for b in bands))
for i in lived:
    print(f"[{i:2d}] {txt[i]:28s} " + " ".join(f"{res[b][i]:+8.3f}" for b in bands))
