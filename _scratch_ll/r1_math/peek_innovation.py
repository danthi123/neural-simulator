# Read-only peek: innovation write. For each lived telling j, centred delta d_j = D_j - mean(lived), the share of its energy
# explained by least squares on the span of ALL earlier centred lived deltas, per granularity (global / per layer / per
# layer-head block). Also the LS coefficient on each predecessor (global) to see who carries the explained part.
import json, sys, torch
home = sys.argv[1]
meta = json.load(open(f"{home}/episodes.json"))
eps = [torch.load(f"{home}/episodes/{m['file']}", weights_only=False) for m in meta]
txt = [m["text"].replace("User: ", "")[:44] for m in meta]
D = [torch.stack([x.float() for x in (e["delta"] if isinstance(e, dict) else e.delta) if x is not None]) for e in eps]  # (L,H,N,N)
lived = [i for i, m in enumerate(meta) if not m["permanent"]]
mu = torch.stack([D[i] for i in lived]).mean(0)
Dc = {i: D[i] - mu for i in lived}
def explained(j, pred, gran):
    y = Dc[j]; X = torch.stack([Dc[i] for i in pred])       # (P, L, H, N, N)
    if gran == "global": ys, Xs = y.reshape(1, -1), X.reshape(len(pred), 1, -1)
    elif gran == "layer": ys, Xs = y.reshape(y.shape[0], -1), X.reshape(len(pred), y.shape[0], -1)
    else: ys, Xs = y.reshape(y.shape[0] * y.shape[1], -1), X.reshape(len(pred), y.shape[0] * y.shape[1], -1)
    Xb = Xs.permute(1, 2, 0)                                 # (B, F, P)
    a = torch.linalg.lstsq(Xb, ys.unsqueeze(-1)).solution     # (B, P, 1)
    res = ys - (Xb @ a).squeeze(-1)
    return 1 - float((res ** 2).sum() / (ys ** 2).sum()), a
for j in lived:
    pred = [i for i in lived if i < j]
    if len(pred) < 2: continue
    out = {g: explained(j, pred, g)[0] for g in ("global", "layer", "block")}
    _, a = explained(j, pred, "global")
    a = a.squeeze()
    top = sorted(range(len(pred)), key=lambda k: -abs(float(a[k])))[:2]
    print(f"[{j:2d}] {txt[j]:44s} expl g/l/b {out['global']:.3f}/{out['layer']:.3f}/{out['block']:.3f}  "
          f"top coef {[(pred[k], round(float(a[k]), 2), txt[pred[k]][:20]) for k in top]}")
