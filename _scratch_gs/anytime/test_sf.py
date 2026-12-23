"""CPU test of sf.py: (1) matches a naive reference of the schedule-free update on a tiny GPT; (2) eval uses x, fork is
independent, params restored after eval."""
import os, sys, copy
import numpy as np, torch
sys.path.insert(0, "/home/dant123/Projects/sim/_scratch/wt-mixday")
from brain.experiments import growth_yardstick as gy
sf = gy.load_plugin(os.path.join(os.path.dirname(os.path.abspath(__file__)), "sf.py"))
V = 50
kw = {"size": "tiny", "lr": 0.01, "warmup": 5}
L = sf.SFLearner(V, kw, 0, "cpu")
rng = np.random.default_rng(0)
batches = [torch.as_tensor(rng.integers(0, V, (4, 17))) for _ in range(12)]
# naive reference on a deep copy of the initial state
R = copy.deepcopy(L)
ps = list(R.model.parameters())
z = [p.detach().clone() for p in ps]; xx = [p.detach().clone() for p in ps]; v = [torch.zeros_like(p) for p in ps]
wsum, lrmax = 0.0, 0.0
for k, x in enumerate(batches, 1):
    L.step(x)
    inp, tgt = x[:, :-1], x[:, 1:]
    ctx = inp if R.prev is None else torch.cat([R.prev, inp], 1)
    loss = torch.nn.functional.cross_entropy(R._logits(ctx, ctx.shape[1] - inp.shape[1]).reshape(-1, V), tgt.reshape(-1))
    R.model.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(R.model.parameters(), 1.0)
    lr = 0.01 * min(1, k / 5); lrmax = max(lrmax, lr); w = lrmax ** 2; wsum += w; c = w / wsum
    for i, p in enumerate(ps):
        g = p.grad
        v[i] = 0.95 * v[i] + 0.05 * g * g
        d = g / (torch.sqrt(v[i] / (1 - 0.95 ** k)) + 1e-8)
        if p.dim() >= 2:
            d = d + 0.1 * p.detach()
        z[i] = z[i] - lr * d
        xx[i] = (1 - c) * xx[i] + c * z[i]
        p.data = 0.1 * z[i] + 0.9 * xx[i]
    R.prev = inp[:, -R.P:].detach().clone()
err = max(float((a - b).abs().max()) for a, b in zip(L.x, xx))
erry = max(float((a.data - b.data).abs().max()) for a, b in zip(L.params, ps))
print("max |x - x_ref| = %.3e, |y - y_ref| = %.3e" % (err, erry))
assert err < 2e-4 and erry < 2e-4  # Adam-normalised first steps amplify fp32 reorder noise
M = rng.integers(0, V, (4, 130))
y_before = [p.data.clone() for p in L.params]
e_x = L.eval_mat(M, 1)
assert all(torch.equal(a, p.data) for a, p in zip(y_before, L.params)), "params not restored"
old = L._swap(L.x); e_chk = tfm_e = sf.tfm.TfmLearner.eval_mat(L, M, 1); L._restore(old)
assert abs(e_x - e_chk) < 1e-9
e_y = sf.tfm.TfmLearner.eval_mat(L, M, 1)
assert abs(e_x - e_y) > 1e-6, "x == y?"
F = L.fork(); F.step(batches[0])
assert all(torch.equal(a, p.data) for a, p in zip(y_before, L.params)), "fork mutated parent"
P = rng.integers(0, V, (6, 6)); fx = {s: np.arange(2) for s in "ABC"}
print(L.probe(P, [3, 5], fx)); print(L.stats())
print("SF TEST OK")
