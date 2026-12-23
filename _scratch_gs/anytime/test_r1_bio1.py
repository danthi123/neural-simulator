"""CPU tests of r1_bio1.py (TAC)."""
import os, sys, copy
import numpy as np, torch
sys.path.insert(0, "/home/dant123/Projects/sim/_scratch/wt-mixday")
from brain.experiments import growth_yardstick as gy
A = os.path.dirname(os.path.abspath(__file__))
r1 = gy.load_plugin(os.path.join(A, "r1_bio1.py")); tfm = r1.tfm
V = 50; kw = {"size": "tiny", "lr": 0.01, "warmup": 5}
rng = np.random.default_rng(0)
batches = [torch.as_tensor(rng.integers(0, V, (4, 17))) for _ in range(20)]
# (1) OFF == tfm bit for bit
a, b = tfm.TfmLearner(V, kw, 0, "cpu"), r1.TACLearner(V, kw, 0, "cpu")
for x in batches:
    la, lb = a.step(x), b.step(x); assert torch.equal(la, lb)
assert all(torch.equal(p.data, q.data) for p, q in zip(a.model.parameters(), b.model.parameters()))
M = rng.integers(0, V, (4, 130)); assert a.eval_mat(M, 1) == b.eval_mat(M, 1); print("OFF identical OK")
# (2) kappa=inf, c_cap=0: s == EMA reference; read == s
tac = {"kappa": float("inf"), "c_cap": 0.0, "H_s_tokens": 200.0, "ramp": 0.25}
L = r1.TACLearner(V, kw, 0, "cpu", ) if False else r1.TACLearner(V, {**kw, "tac": tac}, 0, "cpu")
ref = [p.detach().clone() for p in L.model.parameters()]; tok = 0
for x in batches:
    L.step(x); win = 4 * 16; tok += win
    c0 = 1 - 0.5 ** (win / min(200.0, max(win, 0.25 * tok)))
    for r, p in zip(ref, L.model.parameters()):
        r += c0 * (p.detach() - r)    # s <- s + c0 (w - s)
err = max(float((r - s).abs().max()) for r, s in zip(ref, L.s)); print("EMA err", err); assert err < 1e-5
rb = L._read_buf(); assert all(torch.equal(r, s) for r, s in zip(rb, L.s))
print("EMA equivalence OK")
# (3) synthetic step change on one coordinate tags it; stationary noise does not
L = r1.TACLearner(V, {**kw, "tac": {}}, 0, "cpu") if False else None
M3 = r1.TACLearner(V, {**kw, "tac": {"kappa": 4.0}}, 0, "cpu")
w = M3.params[0]; g = np.random.default_rng(1)
with torch.no_grad():
    for k in range(400):
        w.data += 1e-3 * torch.randn_like(w) * (1 if True else 0)
        # manual tac update on tensor 0 only (same code path as step)
        win = 64.0; M3.tokens += 64; t = M3.tac
        ramp_h = max(win, t["ramp"] * M3.tokens)
        b_m = 0.5 ** (1 / t["H_m_windows"]); b_u = 0.5 ** (win / min(t["H_u_tokens"], ramp_h)); c0 = 1 - 0.5 ** (win / min(t["H_s_tokens"], ramp_h))
        if k == 300: w.data.view(-1)[0] += 0.5       # step change on one coordinate
        for i in (0,):
            s, m, u = M3.s[i], M3.m[i], M3.u[i]
            d = w.data - s; m.lerp_(d, 1 - b_m); msq = m * m; gg = M3._g(m, u); u.lerp_(msq, 1 - b_u); s.addcmul_(gg.mul_(t["c_cap"]).add_(c0), d)
            if k == 299: print("pre-change tag_frac %.4f" % float((M3._g(m, u) > 0).float().mean()))
            if k == 301: print("post-change g[0,0]=%.3f frac=%.4f" % (float(M3._g(m, u).view(-1)[0]), float((M3._g(m, u) > 0).float().mean())))
            if k == 301: assert M3._g(m, u).view(-1)[0] > 0.9
# (4) read does not alter training; double eval identical; fork independent
kt = {**kw, "tac": {"kappa": 4.0}}
P1, P2 = r1.TACLearner(V, kt, 0, "cpu"), r1.TACLearner(V, kt, 0, "cpu")
for x in batches[:10]: P1.step(x); P2.step(x)
e1, e2 = P1.eval_mat(M, 1), P1.eval_mat(M, 1); assert e1 == e2, (e1, e2)
Pq = rng.integers(0, V, (6, 6)); fx = {s: np.arange(2) for s in "ABC"}; P1.probe(Pq, [3, 5], fx)
assert P1.stats()["raw_heldout"] is not None
for x in batches[10:]: assert torch.equal(P1.step(x), P2.step(x)); 
assert all(torch.equal(p.data, q.data) for p, q in zip(P1.params, P2.params))
assert all(torch.equal(a_, b_) for a_, b_ in zip(P1.s, P2.s))
F = P1.fork(); before = [s.clone() for s in P1.s]; F.step(batches[0]); F.step(batches[1])
assert all(torch.equal(a_, b_) for a_, b_ in zip(before, P1.s)); assert F.params[0] is not P1.params[0] and F.params[0] is list(F.model.parameters())[0]
print(P1.probe(Pq, [3, 5], fx)); print({k: round(v, 4) if isinstance(v, float) else v for k, v in P1.stats().items()})
print("TAC TEST OK")
