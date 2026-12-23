import sys, numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, '_scratch_bh'); sys.path.insert(0, '_scratch_bh/plugins')
import test_bh as tb, hctx
tb.NOISE = 20; tb.GAP = 1
mode = sys.argv[1]
torch.manual_seed(0)
keys = list(range(300, 308)); vals = list(range(400, 408))
kw = dict(size="tiny", L=4, H=2, d=48, N_exp=128, k=8, qd=32, m=4, M=128, l_w=1, l_r=2, B=32, lr=3e-3, warmup=20, cortex_freeze=int(mode == "frozen"))
h = tb.build(kw, seed=3)
rng = np.random.default_rng(0); pend = {}
vt = torch.as_tensor(vals)
for w in range(500):
    x, q = tb.toy_batch(rng, 32, w, pend, keys, vals)
    inp = x[:, :-1]; ctx, npre = h._ctx(inp)
    lg, pd = h._fwd(ctx, npre, 64, True, True)
    if q:
        a = torch.stack([lg[r, c - 1].float() for r, c, _ in q]); g = torch.as_tensor([v for _, _, v in q])
        loss = F.cross_entropy(a[:, vt], g)       # restricted answer loss ONLY
        h.opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(h.model.parameters(), 1.0)
        for gr in h.opt.param_groups: gr["lr"] = 3e-3
        h.opt.step()
        if w % 100 == 99: print(w + 1, "restricted answer CE %.3f acc %.2f" % (float(loss), float((a[:, vt].argmax(-1) == g).float().mean())), flush=True)
    h.store.commit(pd, h.win); h.win += 1; h.prev = inp[:, -64:].clone()
