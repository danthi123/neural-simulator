# Read-only desk peek for r2_math1/2 (no switch built): creation-ordered projection-write composite of a trunk's lived
# episode deltas (per head, key side = columns, as RWKV-7 reads y = S r). Reports per-episode survival in the composite.
import json, sys, torch
home, eps_ = sys.argv[1], [float(x) for x in sys.argv[2].split(",")]
meta = json.load(open(f"{home}/episodes.json"))
def load(m):
    e = torch.load(f"{home}/episodes/{m['file']}", weights_only=False)
    d = e["delta"] if isinstance(e, dict) else e.delta
    return [x for x in d if x is not None]
lived = [i for i, m in enumerate(meta) if not m["permanent"]]
D = {i: load(meta[i]) for i in lived}
L = len(D[lived[0]]); print("layers", L, "slot shape", tuple(D[lived[0]][0].shape))
txt = {i: meta[i]["text"].replace("User: ", "")[:38] for i in lived}
def proj(Dh, eps):  # Dh (H,N,N): projector onto top right-singular directions holding eps of each head's energy
    U, S, Vh = torch.linalg.svd(Dh)
    e2 = S ** 2; c = e2.cumsum(-1) / e2.sum(-1, keepdim=True).clamp_min(1e-30)
    r = (c < eps).sum(-1) + 1                                  # (H,)
    mask = (torch.arange(S.shape[-1])[None] < r[:, None]).float()
    V = Vh.transpose(-1, -2) * mask[:, None, :]
    return V @ V.transpose(-1, -2), r.float().mean()
for eps in eps_:
    for centred in (True, False):
        num = {i: 0.0 for i in lived}; den = {i: 0.0 for i in lived}; who = {i: {} for i in lived}; rk = []
        for l in range(L):
            X = {i: D[i][l].float() for i in lived}
            mu = torch.stack([X[i] for i in lived]).mean(0)
            Y = {i: (X[i] - mu) if centred else X[i] for i in lived}
            P = {}; C = torch.zeros_like(mu)
            for i in lived:                                   # stored order = creation order
                P[i], r = proj(Y[i], eps); rk.append(float(r))
                C = C - C @ P[i] + Y[i] @ P[i]
            for i in lived:
                a, b = C @ P[i], Y[i] @ P[i]
                num[i] += float((a * b).sum()); den[i] += float((b * b).sum())
                for j in lived:
                    if j > i:
                        who[i][j] = who[i].get(j, 0.0) + float((a * (Y[j] @ P[i])).sum())
        print(f"== eps {eps} centred {centred} mean rank/head {sum(rk)/len(rk):.1f}")
        for i in lived:
            top = sorted(who[i].items(), key=lambda kv: -kv[1])[:1]
            tj = f"top later {top[0][0]:2d} {txt[top[0][0]][:24]}" if top else ""
            print(f"  [{i:2d}] {txt[i]:38s} survival {num[i]/den[i]:+.3f}  {tj}")
