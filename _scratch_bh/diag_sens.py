import sys, numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, '_scratch_bh'); sys.path.insert(0, '_scratch_bh/plugins')
import test_bh as tb, hctx
tb.NOISE = 20; tb.GAP = 1
torch.manual_seed(0)
keys = list(range(300, 308)); vals = list(range(400, 408))
kw = dict(size="tiny", L=4, H=2, d=48, N_exp=128, k=8, qd=32, m=1, M=128, l_w=1, l_r=2, B=32, lr=3e-3, warmup=20, beta0=10.0, debug=1)
h = tb.build(kw, seed=3)
rng = np.random.default_rng(0); pend = {}
losses = []
for w in range(150):
    x, q = tb.toy_batch(rng, 32, w, pend, keys, vals)
    inp, tgt = x[:, :-1], x[:, 1:]
    ctx, npre = h._ctx(inp)
    if q and w > 10:
        with torch.no_grad():
            lg, _ = h._fwd(ctx, npre, 64, False, True)
            a = torch.stack([lg[r, c - 1, vals] for r, c, _ in q]); g = torch.as_tensor([v for _, _, v in q])
            losses.append((float(F.cross_entropy(a, g)), float((a.argmax(-1) == g).float().mean())))
    h.step(x)
    if w % 50 == 49:
        l = np.array(losses[-50:]); print(w + 1, "answer CE (8-way restricted) %.3f acc %.2f" % tuple(l.mean(0)), "Or_abs %.3f" % float(h.model.Or.weight.abs().mean()), "null %.2f" % float(h.last['null'].mean()))
# sensitivity
x, q = tb.toy_batch(rng, 32, 150, pend, keys, vals)
inp, tgt = x[:, :-1], x[:, 1:]; ctx, npre = h._ctx(inp)
gold = torch.as_tensor([v for _, _, v in q])
def acc(tag):
    with torch.no_grad():
        lg, _ = h._fwd(ctx, npre, 64, False, True)
        a = torch.stack([lg[r, c - 1, vals] for r, c, _ in q])
        print(tag, "acc %.2f CE %.3f" % (float((a.argmax(-1) == gold).float().mean()), float(F.cross_entropy(a, gold))))
acc("normal")
st = h.store; keep = st.vals.clone()
st.vals = keep[torch.randperm(keep.shape[0])]; acc("values shuffled across rows"); st.vals = keep
w0 = h.model.Or.weight.data.clone(); h.model.Or.weight.data.zero_(); h.model.Or.bias.data.zero_(); acc("Or zeroed"); h.model.Or.weight.data.copy_(w0)

print("norms (residual, HR output):", h.last["norms"])
