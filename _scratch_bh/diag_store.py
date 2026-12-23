import sys, numpy as np, torch
sys.path.insert(0, '_scratch_bh'); sys.path.insert(0, '_scratch_bh/plugins')
import test_bh as tb, hctx
tb.NOISE = 20; tb.GAP = 1
torch.manual_seed(0)
keys = list(range(300, 308)); vals = list(range(400, 408))
kw = dict(size="tiny", L=4, H=2, d=48, N_exp=128, k=8, qd=32, m=1, M=128, l_w=1, l_r=2, B=32, lr=3e-3, warmup=20)
h = tb.build(kw, seed=3)
rng = np.random.default_rng(0); pend = {}
x0, _ = tb.toy_batch(rng, 32, 0, pend, keys, vals)     # tell window (even)
h.step(x0)
st = h.store
told = pend[0]
E_v = h.model.gpt.emb.weight[vals]                      # [8,d]
slot = hctx.slot_of(0, 11, st.cap)
sv = st.vals[:, slot].float()                           # stored value of the tell
cos = torch.nn.functional.normalize(sv, dim=-1) @ torch.nn.functional.normalize(E_v, dim=-1).T
pred = cos.argmax(-1).numpy(); gold = np.array([v for k, v in told])
print("stored value nearest token acc:", (pred == gold).mean())
# the stored KEY code at that slot vs the key code a query would produce
ids = x0[:, :-1]
hw_all, z = h.model.encode(ids)
code_q = z[:, 10].topk(8, -1).indices                   # key at pos 10 (K) as computed now
code_s = st.codes[:, slot].long()
print("stored key code == recomputed code at pos 10 (same forward, before update):", float(((code_q.sort(-1).values == code_s.sort(-1).values).all(-1)).float().mean()), "(updates to W_q after write can change it)")
print("keys at col10", x0[:3, 10].tolist(), "vals col11", x0[:3, 11].tolist(), "slot", slot)
