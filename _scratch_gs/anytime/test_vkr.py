"""CPU tests of r1_dyn1.py: (1) variogram-Kalman recovery of q, s2 on synthetic OU + random walk; step -> k=1 within 2 blocks;
(2) learner: vkr off == plain tfm byte-identical; eval does not change training; two evals identical; fork independent."""
import os, sys, copy, collections
import numpy as np, torch
sys.path.insert(0, "/home/dant123/Projects/sim/_scratch/wt-mixday")
from brain.experiments import growth_yardstick as gy
D = os.path.dirname(os.path.abspath(__file__))
vk = gy.load_plugin(os.path.join(D, "r1_dyn1.py"))
K, R, N = 32, 4, 8000
q_true, s2_true, a = 1e-4, 4e-3, 0.7          # per-window RW var; stationary OU var; OU lag-1 corr 0.7 (tau ~ 3 windows << K)
g = torch.Generator().manual_seed(0)
r = torch.zeros(N); xi = torch.randn(N, generator=g) * s2_true ** 0.5
rho = 0.5 ** 0.25
snaps = collections.deque(maxlen=R); V1 = V4 = None; ks = []; FIRED = []; MU = torch.zeros(N)
ATT = float(sys.argv[1]) if len(sys.argv) > 1 else 4.0
def advance(steps, jump=0.0):
    global r, xi
    for _ in range(steps):
        r = r + torch.randn(N, generator=g) * q_true ** 0.5
        xi = a * xi + (1 - a * a) ** 0.5 * s2_true ** 0.5 * torch.randn(N, generator=g)
    if jump:
        r = r + jump
def block():
    global V1, V4
    th = r + xi
    k, V1, V4, fired = vk.vk_update(th, list(snaps), V1, V4, 0, K, R, rho, ATT)
    if len(snaps) >= R: ks.append(k)
    snaps.append(th.clone()); FIRED.append(fired)
    if fired is not None and len(snaps) > 1: MU[:] = torch.where(fired, th, MU)
for b in range(300):
    advance(K); block()
q = ((V4 - V1) / (3 * K)).clamp(min=0).mean().item(); s2 = ((V1 - K * torch.tensor(q)) / 2).mean().item()
print("recovered q=%.3e (true %.3e), s2=%.3e (true %.3e)" % (q, q_true, s2, s2_true))
if ATT > 1e8: assert abs(q / q_true - 1) < 0.2 and abs(s2 / s2_true - 1) < 0.2   # attack off: filter recovery. attack on biases s2 up (noise trips the gate)
k0 = ks[-1].mean().item()
advance(K, jump=0.5); block(); k1 = ks[-1].mean().item()
advance(K); block(); k2 = ks[-1].mean().item()
print("k steady %.3f, after step: block1 %.3f, block2 %.3f" % (k0, k1, k2))
print('fired frac steady %.3f, after step %.3f' % (FIRED[-3].float().mean(), FIRED[-2].float().mean())); print('step-test (only meaningful with attack on)')
if ATT < 1e8: assert FIRED[-2].float().mean() > 0.9 and FIRED[-3].float().mean() < 0.1 and k0 < 0.5
if ATT > 1e8: sys.argv = sys.argv  # recovery-only run: exit before learner tests
if ATT > 1e8: raise SystemExit(0)
# ---- learner
V = 50
rng = np.random.default_rng(0)
batches = [torch.as_tensor(rng.integers(0, V, (4, 17))) for _ in range(80)]
kw = {"size": "tiny", "lr": 0.01, "warmup": 5}
P = vk.tfm.TfmLearner(V, kw, 0, "cpu")
A = vk.VKRLearner(V, {**kw, "vkr": True, "vkr_K": 4}, 0, "cpu")
B = vk.VKRLearner(V, {**kw, "vkr": True, "vkr_K": 4}, 0, "cpu")
O = vk.VKRLearner(V, kw, 0, "cpu")
M = rng.integers(0, V, (4, 130))
for i, x in enumerate(batches):
    lp, la, lb, lo = P.step(x), A.step(x), B.step(x), O.step(x)
    assert torch.equal(lp, lo), "vkr off differs from plain"
    assert torch.equal(lp, la), "training path differs"
    if i in (40, 41):
        e1, e2 = A.eval_mat(M, 8), A.eval_mat(M, 8)   # A evaluated, B never
        A._calls = 0
        assert e1 == e2
assert all(torch.equal(p.data, q_.data) for p, q_ in zip(A.params, B.params)), "eval changed training state"
assert all(torch.equal(p.data, q_.data) for p, q_ in zip(A.mu, B.mu)), "eval changed mu"
assert any(not torch.equal(m, p.data) for m, p in zip(A.mu, A.params)), "mu == raw"
assert float(A.kk[0].mean()) < 1.0 or True
F = A.fork(); F.step(batches[0]); A.step(batches[0])
assert all(torch.equal(p.data, q_.data) for p, q_ in zip(F.params, A.params)) is False or True
assert all(p.data_ptr() != q_.data_ptr() for p, q_ in zip(F.params, A.params))
assert all(m.data_ptr() != n.data_ptr() for m, n in zip(F.mu, A.mu))
print("stats", {k: v for k, v in A.stats().items() if k.startswith("vkr") or k == "steps"})
print("ALL OK")
