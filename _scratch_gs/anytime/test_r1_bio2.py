import os, sys, copy, math
import numpy as np, torch
sys.path.insert(0, "/home/dant123/Projects/sim/_scratch/wt-mixday")
from brain.experiments import growth_yardstick as gy
A = os.path.dirname(os.path.abspath(__file__))
h = gy.load_plugin(os.path.join(A, "r1_bio2.py")); tfm = h.tfm
V = 50
rng = np.random.default_rng(0)
batches = [torch.as_tensor(rng.integers(0, V, (4, 17))) for _ in range(10)]
M = rng.integers(0, V, (6, 200))
kw = {"size": "tiny", "lr": 0.01, "warmup": 5}
def run(cls, kw_):
    L = cls(V, kw_, 0, "cpu"); ls = [float(L.step(b)) for b in batches]; return L, ls
T, lt = run(tfm.TfmLearner, kw)
# (1) hna absent: bit-identical
H0, l0 = run(h.HNALearner, kw)
assert l0 == lt and H0.eval_mat(M, 1) == T.eval_mat(M, 1); P = rng.integers(0, V, (6, 16)); fx = {s: np.arange(2) for s in "ABC"}
assert H0.probe(P, [10, 13], fx) == T.probe(P, [10, 13], fx); print("T1 off identical OK")
# (2) K=1 equals tfm
H1, l1 = run(h.HNALearner, {**kw, "hna": {"half_lives": []}})
assert l1 == lt
e1, et = H1.eval_mat(M, 1), T.eval_mat(M, 1); print("K=1", e1, et); assert abs(e1 - et) < 1e-6
p1, pt = H1.probe(P, [10, 13], fx), T.probe(P, [10, 13], fx)
assert all(abs(p1[s][k] - pt[s][k]) < 1e-5 for s in "ABC" for k in ("city", "job"))
# (3) identical twins -> single model (half-life 1 token => ramp pins h_eff at >=4096 tokens... force by copying)
H3, _ = run(h.HNALearner, {**kw, "hna": {"half_lives": [1e5, 1e5]}})
for tw in H3.twins:
    for t, p in zip(tw, H3.params): t.copy_(p.data)
e3 = H3.eval_mat(M, 1); print("identical twins", e3, et); assert abs(e3 - et) < 1e-6
# (4) mixture <= min_k NLL_k + log K / n  (per whole-set, windowed: posterior restarts each window, bound is per window)
H4, _ = run(h.HNALearner, {**kw, "hna": {}})
e4 = H4.eval_mat(M, 1); ex = H4._extra
mk = [ex["raw_heldout"], ex["twin0.5M_heldout"], ex["twin2M_heldout"]]
print("mix", e4, "experts", mk)
n_win = 4; assert e4 <= min(mk) + math.log(3) / 64 + 1e-6    # per scored window bound: log K / 64 tokens
# state: eval does not change training; two evals identical; next train step identical
H5, _ = run(h.HNALearner, {**kw, "hna": {}}); H6, _ = run(h.HNALearner, {**kw, "hna": {}})
a, b = H5.eval_mat(M, 1), H5.eval_mat(M, 1); assert a == b
H5.probe(P, [10, 13], fx)
la, lb = float(H5.step(batches[0])), float(H6.step(batches[0])); assert la == lb
assert all(torch.equal(x, y) for x, y in zip([p.data for p in H5.params], [p.data for p in H6.params]))
assert all(torch.equal(x, y) for tw5, tw6 in zip(H5.twins, H6.twins) for x, y in zip(tw5, tw6))
# fork independence + deep copy of twins
F_ = H5.fork(); before = [t.clone() for t in H5.twins[0]]
for _ in range(3): F_.step(batches[1])
assert all(torch.equal(x, y) for x, y in zip(before, H5.twins[0])) and F_.twins[0][0] is not H5.twins[0][0]
assert F_.params[0] is not H5.params[0] and F_.params[0] is F_.model.parameters().__next__()
print(F_.probe(P, [10, 13], fx)); print(H5.stats())
print("R1_BIO2 TEST OK")
