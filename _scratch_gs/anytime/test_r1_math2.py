"""CPU test of r1_math2.py on a tiny GPT. Run via: CPUSIM_REMOTE=0 bash tools/cpusim.sh 4 -- python _scratch_gs/anytime/test_r1_math2.py"""
import os, sys, copy, io, contextlib
import numpy as np, torch
sys.path.insert(0, "/home/dant123/Projects/sim/_scratch/wt-mixday")
from brain.experiments import growth_yardstick as gy
A = os.path.dirname(os.path.abspath(__file__))
r1 = gy.load_plugin(A + "/r1_math2.py")
tfm = r1.tfm
V = 50
base = {"size": "tiny", "lr": 0.01, "warmup": 5}
rng = np.random.default_rng(0)
batches = [torch.as_tensor(rng.integers(0, V, (4, 17))) for _ in range(30)]
M = rng.integers(0, V, (5, 200))
H = [2000.0, 4000.0, 8000.0]
quiet = lambda: contextlib.redirect_stdout(io.StringIO())

def mk(**o):
    return r1.LadderPosterior(V, {**base, "half_lives": H, **o}, 0, "cpu")

# (d) training trace identical to tfm
T = tfm.TfmLearner(V, base, 0, "cpu"); L = mk()
for x in batches:
    a, b = T.step(x), L.step(x)
    assert torch.equal(a, b)
assert all(torch.equal(p, q) for p, q in zip(T.model.parameters(), L.model.parameters()))
print("(d) training trace byte-identical")
# (a) one-hot raw, alpha 0 == tfm.eval_mat
with quiet():
    La = mk(prior=[1, 0, 0, 0], share_alpha=0.0)
    La.model.load_state_dict(L.model.state_dict()); La.emas = L.emas; La.tokens = L.tokens
    ea = La.eval_mat(M, 1)
et = T.eval_mat(M, 1)
print("(a)", ea, et); assert abs(ea - et) < 1e-6
# (b) one-hot on EMA k == tfm eval at EMA weights
for k in (1, 2, 3):
    pr = [0.0] * 4; pr[k] = 1.0
    with quiet():
        Lb = mk(prior=pr, share_alpha=0.0)
        Lb.model.load_state_dict(L.model.state_dict()); Lb.emas = L.emas; Lb.tokens = L.tokens
        eb = Lb.eval_mat(M, 1)
    old = T._swap(L.emas[k - 1]) if hasattr(T, "_swap") else None
    saved = [p.data for p in T.model.parameters()]
    for p, e in zip(T.model.parameters(), L.emas[k - 1]): p.data = e
    ee = T.eval_mat(M, 1)
    for p, s in zip(T.model.parameters(), saved): p.data = s
    print("(b) k=%d" % k, eb, ee); assert abs(eb - ee) < 1e-6
# (c) causality: change S[:, t]; mixture lp at positions < t (targets up to t) unchanged
S = torch.as_tensor(M[:, :129])
LP1 = L._ladder_lp(S); m1, _ = L._mix(LP1)
S2 = S.clone(); t = 70; S2[:, t] = (S2[:, t] + 7) % V
LP2 = L._ladder_lp(S2); m2, _ = L._mix(LP2)
# position j predicts S[j+1]; input at position t changes outputs at j >= t; target S[t] affects j = t-1 -> only that onward
assert torch.allclose(m1[:, :t - 1], m2[:, :t - 1], atol=1e-6), "causality violated"
assert not torch.allclose(m1[:, t - 1], m2[:, t - 1])
print("(c) causal ok")
# mixture is a proper distribution per position: sum_v p = 1 at a position (check via full enumeration at one position)
# eval does not alter state: two evals identical, params unchanged, next step identical with/without eval between
with quiet():
    e1 = L.eval_mat(M, 1); e2 = L.eval_mat(M, 1)
assert e1 == e2
L2 = mk(); 
for x in batches: L2.step(x)
with quiet():
    L.eval_mat(M, 1)
x = torch.as_tensor(rng.integers(0, V, (4, 17)))
c1, c2 = L.step(x), L2.step(x)
assert torch.equal(c1, c2) and all(torch.equal(p, q) for p, q in zip(L.model.parameters(), L2.model.parameters()))
assert all(torch.equal(a, b) for ea_, eb_ in zip(L.emas, L2.emas) for a, b in zip(ea_, eb_))
print("eval does not change training state; two evals identical", e1)
# fork deep copy: independent, params alias ok, ladder carried
F_ = L.fork(); p0 = [q.detach().clone() for q in L.model.parameters()]; em0 = [e.clone() for e in L.emas[0]]
assert F_.params[0] is F_.model.parameters().__next__()
for _ in range(3): F_.step(batches[0])
assert all(torch.equal(a, q) for a, q in zip(p0, L.model.parameters())) and all(torch.equal(a, b) for a, b in zip(em0, L.emas[0]))
assert not torch.equal(F_.emas[0][0], L.emas[0][0]) and F_.tokens > L.tokens
Pm = rng.integers(0, V, (6, 8)); fx = {s: np.arange(2) for s in "ABC"}
print(L.probe(Pm, [3, 6], fx)); print(F_.probe(Pm, [3, 6], fx))
L.lad["probe_mix"] = False; print(L.probe(Pm, [3, 6], fx))
print(L.stats()); print(L.name)
