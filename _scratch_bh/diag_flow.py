import sys, numpy as np, torch
sys.path.insert(0, '_scratch_bh'); sys.path.insert(0, '_scratch_bh/plugins')
import test_bh as tb
tb.NOISE = 20; tb.GAP = 1
torch.manual_seed(0)
keys = list(range(300, 308)); vals = list(range(400, 408))
kw = dict(size="tiny", L=4, H=2, d=48, N_exp=128, k=8, qd=32, m=1, M=128, l_w=1, l_r=2, B=256, lr=3e-3, warmup=20, debug=1)
h = tb.build(kw, seed=3)
rng = np.random.default_rng(0); pend = {}
for w in range(8):
    x, q = tb.toy_batch(rng, 256, w, pend, keys, vals)
    if w == 7: print('queries', len(q))
    if w < 7:
        h.step(x)
    else:
        lg = h.observe(x, [[r, c] for r, c, _ in q])
        d = h.last_diag
        out = d["out"][torch.as_tensor([r for r, c, _ in q]), torch.as_tensor([64 + c - 1 for r, c, _ in q])]
        vv = np.array([v for _, _, v in q])
        o = out.numpy(); n = len(vv)
        Y = np.eye(8)[vv]
        tr, te = slice(0, n // 2), slice(n // 2, n)
        X = np.concatenate([o, np.ones((n, 1))], 1)
        Wt = np.linalg.solve(X[tr].T @ X[tr] + 1e-3 * np.eye(X.shape[1]), X[tr].T @ Y[tr])
        print("ridge probe of HR attention output -> true value, test acc:", (np.argmax(X[te] @ Wt, 1) == vv[te]).mean(), "(chance .125)  n", n)
        print("null", float(d["null"].mean()))
