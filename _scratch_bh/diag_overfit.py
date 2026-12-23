import sys, numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, '_scratch_bh'); sys.path.insert(0, '_scratch_bh/plugins')
import test_bh as tb, hctx
tb.NOISE = 20; tb.GAP = 1
torch.manual_seed(0)
keys = list(range(300, 308)); vals = list(range(400, 408))
kw = dict(size="tiny", L=4, H=2, d=48, N_exp=128, k=8, qd=32, m=4, M=128, l_w=1, l_r=2, B=16, lr=3e-3, warmup=20)
h = tb.build(kw, seed=3)
rng = np.random.default_rng(0); pend = {}
# fill the store with tell windows then fix ONE query batch and overfit it
for w in range(6):
    x, q = tb.toy_batch(rng, 16, w, pend, keys, vals)
    if w < 5: h.step(x)
# w=5 is a query window (odd) of tell w=4 (GAP=1)
xq, q = tb.toy_batch(rng, 16, 5, pend, keys, vals)
print("n queries", len(q))
ctx, npre = h._ctx(xq[:, :-1])
tgt = xq[:, 1:]
def run(learn):
    lg, _ = h._fwd(ctx, npre, ctx.shape[1] - 64, True, False)    # store_on False in write; reads happen (store_on arg is both) 
    return lg
for it in range(301):
    lg, pend_ = h._fwd(ctx, npre, 64, True, True)
    loss_all = F.cross_entropy(lg.float().reshape(-1, h.V), tgt.reshape(-1))
    ans = torch.stack([lg[r, c - 1].float() for r, c, _ in q])
    gold = torch.as_tensor([vals[v] for _, _, v in q])
    l_ans = F.cross_entropy(ans, gold)
    h.opt.zero_grad(); loss_all.backward(); h.opt.step()
    if it % 50 == 0:
        acc = (ans[:, vals].argmax(-1) == torch.as_tensor([v for _, _, v in q])).float().mean()
        print(it, "loss_all %.3f loss_ans %.3f acc %.2f" % (float(loss_all), float(l_ans), float(acc)), "null %.2f" % float(h.last["null"][:, 10].mean()))
