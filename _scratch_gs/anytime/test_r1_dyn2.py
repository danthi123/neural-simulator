import copy, torch
from brain.experiments import growth_yardstick as gy
import importlib.util
spec = importlib.util.spec_from_file_location("r1", "/home/dant123/Projects/sim/_scratch/wt-mixday/_scratch_gs/anytime/r1_dyn2.py")
r1 = importlib.util.module_from_spec(spec); spec.loader.exec_module(r1)
torch.manual_seed(0)

# (1) quadratic valley: tensor A sharp (H=1 -> restoring), tensor B drifting linearly. Use gate directly.
class Fake(r1.RFGLearner):
    def __init__(s):
        s.r = {"rfg": True, "rfg_H": 1e6, "rfg_ramp": 0.25, "rfg_hc": 16, "rfg_hr": 256, "rfg_gamma": 0.5, "rfg_reanchor": 0.5, "raw_too": True}
        s.A = torch.zeros(50); s.B = torch.zeros(50)
        s.params = [s.A, s.B]; s.mu = [s.A.clone(), s.B.clone()]; s.m2 = [s.A.clone(), s.B.clone()]; s.age = torch.zeros(2)
        s.C = torch.zeros(2); s.Cref = torch.zeros(2); s.beta = torch.zeros(2); s.rtokens = 0
f = Fake(); target = torch.zeros(50); log = []
for t in range(1500):
    if t == 1000: target = torch.ones(50) * 3.0       # jump of A's optimum (both tensors then drift/relax)
    gA = 0.3 * (f.A - target * (t >= 1000)) + 0.5 * torch.randn(50)   # sharp valley around target, noisy
    gB = -torch.ones(50) * 1.0 + 0.5 * torch.randn(50)                # constant slope: drift
    for p, g in zip(f.params, (gA, gB)): p.grad = g
    f._gate()
    f.A -= 0.2 * gA; f.B -= 0.2 * gB
    f._mu_update(4096 if False else 4096)
    log.append(f.beta.clone())
b = torch.stack(log)
print("beta A (sharp) mean[300:1000]=%.2f  beta B (drift) mean[300:1000]=%.2f" % (b[300:1000, 0].mean(), b[300:1000, 1].mean()))
print("after jump: A beta at 1000+{0,16,32}:", [round(float(b[1000 + k, 0]), 2) for k in (0, 16, 32)])
assert b[300:1000, 0].mean() > 0.7 and b[300:1000, 1].mean() < 0.3

# (2) tiny model: train identity vs plain tfm, eval no side effects, fork
tfm = r1.tfm
kw = {"size": "tiny", "lr": 3e-3, "warmup": 5}
V = 64
a = tfm.TfmLearner(V, kw, 1, "cpu"); b2 = r1.RFGLearner(V, {**kw, "rfg": True}, 1, "cpu"); c0 = r1.RFGLearner(V, kw, 1, "cpu")
xs = [torch.randint(0, V, (4, 65)) for _ in range(30)]
M = torch.randint(0, V, (4, 200)).numpy()
for i, x in enumerate(xs):
    la, lb, lc = a.step(x), b2.step(x), c0.step(x)
    assert torch.equal(la, lb) and torch.equal(la, lc), i
    if i == 15:
        e1 = b2.eval_mat(M, 1); e2 = b2.eval_mat(M, 1); assert e1 == e2, (e1, e2)
        assert hasattr(c0, "mu") is False
        fk = b2.fork(); fk.step(xs[0]); assert b2.steps == 16
print("preq identity ok (rfg on/off vs tfm); eval idempotent; fork ok; raw eval:", b2.eval_mat(M, 1), "read eval", e1)
print(b2.stats())
print("unit ok")
