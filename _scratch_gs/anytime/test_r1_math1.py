"""CPU test of r1_math1: (a) lam=1e9 read == m_s == ema.py H=1M; (b) lam=0 read == raw; (c) training trace identical to tfm tiny;
(d) eval idempotent / does not change training; fork independent; groups sane."""
import os, sys, copy
import numpy as np, torch
sys.path.insert(0, "/home/dant123/Projects/sim/_scratch/wt-mixday")
from brain.experiments import growth_yardstick as gy
A = os.path.dirname(os.path.abspath(__file__))
sh = gy.load_plugin(os.path.join(A, "r1_math1.py"))
ema = gy.load_plugin(os.path.join(A, "..", "late", "ema.py"))
V = 50
kw = {"size": "tiny", "lr": 0.01, "warmup": 5}
rng = np.random.default_rng(0)
batches = [torch.as_tensor(rng.integers(0, V, (64, 65))) for _ in range(30)]
M = rng.integers(0, V, (4, 130))
def mk(**o): return sh.ShrinkLearner(V, {**kw, **o}, 0, "cpu")
Lh, L0, Lb = mk(lam=1e9), mk(lam=0.0), sh.tfm.TfmLearner(V, kw, 0, "cpu")
import types
args = types.SimpleNamespace(kw={"inner": os.path.join(A, "..", "plugins", "tfm.py"), "inner_kw": kw, "half_life_tokens": 1e6, "side_half_lives": []}, seed=0)
E = ema.build(V, args, "cpu")
torch.manual_seed(0)
for x in batches:
    lb = Lb.step(x); lh = Lh.step(x); L0.step(x); E.step(x)
    assert torch.equal(lb, lh), "training trace differs"
for p, q in zip(Lb.model.parameters(), Lh.model.parameters()): assert torch.equal(p, q)
emap = {id(q): e for q, e in zip(E.params, E.emas[0])}
rb = Lh._read_bufs()
print("a: max|read - m_s| =", max(float((a - b).abs().max()) for a, b in zip(rb, Lh.m_s)))
assert all(torch.equal(a, b) for a, b in zip(rb, Lh.m_s))
d = max(float((a - b).abs().max()) for a, b in zip(Lh.m_s, [emap[id(q)] for q in E.inner.model.parameters()])); print("a: max|m_s - ema.py| =", d); assert d < 1e-6
r0 = L0._read_bufs(); assert all(torch.allclose(a, p.data, atol=1e-6) for a, p in zip(r0, L0.params)); print("b ok (fp rounding only)")
before = [p.data.clone() for p in Lh.params]
e1 = Lh.eval_mat(M, 1); Lh._calls = 0; e2 = Lh.eval_mat(M, 1)
assert e1 == e2 and all(torch.equal(a, p.data) for a, p in zip(before, Lh.params))
x = batches[0]
La, Lc = copy.deepcopy(Lh), copy.deepcopy(Lh)
Lc.eval_mat(M, 1); Lc.eval_mat(M, 1); Lc.probe(rng.integers(0, V, (6, 6)), [3, 5], {s: np.arange(2) for s in "ABC"})
la, lc = La.step(x), Lc.step(x)
assert torch.equal(la, lc) and all(torch.equal(a, b) for a, b in zip(La.m_s, Lc.m_s)) and all(torch.equal(a, b) for a, b in zip(La.r, Lc.r))
print("d: eval does not change training ok")
Lr = mk(lam=4.0)
for x in batches: Lr.step(x)
F = Lr.fork(); snap = [m.clone() for m in Lr.m_s]; F.step(batches[0])
assert all(torch.equal(a, b) for a, b in zip(snap, Lr.m_s)) and not all(torch.equal(a, b) for a, b in zip(snap, F.m_s)); print("fork independent ok")
print(Lr.eval_mat(M, 1), Lr._extra); s = Lr.stats(); print({k: round(v, 4) if isinstance(v, float) else v for k, v in s.items()})
assert set(Lr.groups) == {"embed", "attn", "mlp", "ln"}
print("R1M1 TEST OK")
