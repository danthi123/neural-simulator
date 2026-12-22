"""CPU unit tests, tiny sizes, for the faithful-LM same-day experiment (design Amendment A3/A6/A1/A5).

Locality and no autograd in the e-prop update; the reorganised (sparse-input) trace equals a literal per-step dense
trace; KP feedback learns toward W_out^T; both weight matrices change; the random-signal arm is norm-matched and the
flip arm is negated; the trigram feed and the scored-target count; the evaluator's PASS/FAIL/PARTIAL/VOID rules."""
import math
from types import SimpleNamespace

import numpy as np
import torch

from brain.experiments import faithful_lm_eval as fe
from brain.experiments import faithful_lm_sameday as fl

D = torch.float64


def _net(n=6, V=10, seed=3, wout=0.4):
    net = fl.Net(n, V, seed, np.zeros(V), "cpu", D)
    with torch.no_grad():
        net.Wout.normal_(0, wout)
        net.Bkp.normal_(0, 0.3)
    return net


def _x(B=3, T=5, V=10, k=2, seed=0):
    return torch.randint(0, V, (B, k * T + 1), generator=torch.Generator().manual_seed(seed))


def _dense_reference(net, x, T, Bfb):
    """Literal per-step forward e-prop: dense traces e[b,j,i], e_in[b,j,v], e_b[b,j]; dW += L_t e_t every step."""
    B, n, V = x.shape[0], net.n, net.V
    h = torch.zeros(B, n, dtype=D); eR = torch.zeros(B, n, n, dtype=D); eI = torch.zeros(B, n, V, dtype=D)
    eB = torch.zeros(B, n, dtype=D)
    gR, gI, gB = torch.zeros(n, n, dtype=D), torch.zeros(n, V, dtype=D), torch.zeros(n, dtype=D)
    d = net.d[None, :]
    with torch.no_grad():
        for t in range(x.shape[1] - 1):
            hp = h
            h, th = net.step(h, x[:, t])
            psi = net.a * (1 - th * th)
            eR = d[..., None] * eR + psi[:, :, None] * hp[:, None, :]
            eI = d[..., None] * eI + psi[:, :, None] * torch.nn.functional.one_hot(x[:, t], V).to(D)[:, None, :]
            eB = d * eB + psi
            delta = torch.softmax(net.logits(h), -1) - torch.nn.functional.one_hot(x[:, t + 1], V).to(D)
            L = delta @ Bfb.T / (B * T)
            gR += torch.einsum("bj,bji->ji", L, eR); gI += torch.einsum("bj,bjv->jv", L, eI); gB += (L * eB).sum(0)
    return gR, gI.T, gB


def test_k0_unit_test_passes():
    assert fl.unit_test()


def test_sparse_trace_equals_dense_forward_trace():
    net, T = _net(), 5
    x = _x(T=T)
    tr = fl.new_traces(net, x.shape[0])
    g = {"Wrec": 0, "Ein": 0, "b": 0}
    for k in range(2):
        fl.eprop_window(net, "eprop_rf", x[:, k * T:(k + 1) * T + 1], tr)
        for nm in g:
            g[nm] = g[nm] + getattr(net, nm).grad
    gR, gI, gB = _dense_reference(net, x, T, net.B0)
    assert torch.allclose(g["Wrec"], gR, atol=1e-12) and torch.allclose(g["Ein"], gI, atol=1e-12)
    assert torch.allclose(g["b"], gB, atol=1e-12)


def test_eprop_is_gradient_free_and_local():
    net, T = _net(), 5
    x = _x(T=T, k=1)
    _, L = fl.eprop_window(net, "eprop_kp", x, fl.new_traces(net, 3))
    assert L.grad_fn is None and net.Wrec.grad.grad_fn is None and net.Ein.grad.grad_fn is None
    base = {nm: getattr(net, nm).grad.clone() for nm in ("Wrec", "Ein")}
    with torch.no_grad():
        net.Bkp[2].zero_()                                   # unit 2 receives no learning signal
    fl.eprop_window(net, "eprop_kp", x, fl.new_traces(net, 3))
    assert torch.all(net.Wrec.grad[2] == 0) and torch.all(net.Ein.grad[:, 2] == 0)
    keep = [j for j in range(net.n) if j != 2]
    assert torch.allclose(net.Wrec.grad[keep], base["Wrec"][keep]) and torch.allclose(net.Ein.grad[:, keep],
                                                                                       base["Ein"][:, keep])


def test_flip_negates_and_rand_is_norm_matched():
    net, x = _net(), _x(T=5, k=1)
    _, Lkp = fl.eprop_window(net, "eprop_kp", x, fl.new_traces(net, 3))
    _, Lfl = fl.eprop_window(net, "eprop_kp_flip", x, fl.new_traces(net, 3))
    _, Lr = fl.eprop_window(net, "eprop_rand", x, fl.new_traces(net, 3), torch.Generator().manual_seed(1))
    assert torch.allclose(Lfl, -Lkp)
    assert torch.allclose(Lr.norm(dim=-1), Lkp.norm(dim=-1))
    assert abs(fl.cos(Lr, Lkp)) < 0.5


def _args(**kw):
    a = dict(n=8, vocab=10, lr=3e-2, wd=0.5, streams=4, window=8)
    a.update(kw)
    return SimpleNamespace(**a)


def test_kp_feedback_learns_toward_WoutT_and_both_matrices_change():
    rng = np.random.default_rng(0)
    train = np.tile(rng.integers(0, 10, 37), 40)
    args = _args()
    rec = fl.run_arm("eprop_kp", 5, train, {}, np.zeros(10), args, torch.device("cpu"))
    assert rec["cos_Bkp_WoutT"] > 0.5 and rec["dWrec"] > 0 and rec["dEin"] > 0
    fixed = fl.run_arm("fixed", 5, train, {}, np.zeros(10), args, torch.device("cpu"))
    assert fixed["dWrec"] == 0 and fixed["dEin"] == 0


def test_kp_random_part_decays_exactly_by_weight_decay():
    """B_kp - W_out^T shrinks by (1 - lr*wd) per update: identical Adam moments, no weight transport."""
    net, T, lr, wd = _net(wout=0.0), 5, 1e-2, 0.3
    opt = torch.optim.AdamW(net.main(), lr=lr, weight_decay=wd)
    optB = torch.optim.AdamW([net.Bkp], lr=lr, weight_decay=wd)
    D0 = (net.Bkp - net.Wout.T).detach().clone()
    tr = fl.new_traces(net, 3)
    x = _x(T=T, k=6)
    for k in range(6):
        fl.eprop_window(net, "eprop_kp", x[:, k * T:(k + 1) * T + 1], tr)
        opt.step(); optB.step()
    Dk = (net.Bkp - net.Wout.T).detach()
    assert torch.allclose(Dk, D0 * (1 - lr * wd) ** 6, atol=1e-10)


def test_bptt_learns_on_repeating_sequence():
    train = np.tile(np.arange(10), 200)
    rec = fl.run_arm("bptt", 1, train, {"test": np.tile(np.arange(10), 100)}, np.zeros(10), _args(wd=0.0),
                     torch.device("cpu"))
    assert rec["test"] < math.log(10) - 0.5 and not rec["nan"]


def test_trigram_feed_and_scored_count():
    rng = np.random.default_rng(1)
    pat = rng.integers(0, 20, 50)
    train, dev, test = np.tile(pat, 200), np.tile(pat, 10), np.tile(pat, 30)
    tri = fl.trigram_nll(train, dev, test, 20, B=4)
    assert tri["n_scored_test"] == 4 * (len(test) // 4 - fl.SKIP)
    assert tri["test"] < 0.5                                 # a deterministic trigram sequence is near-free
    net = fl.Net(4, 20, 0, np.log(np.full(20, 0.05)), "cpu")   # untrained net: uniform prediction on the same targets
    assert abs(fl.evaluate(net, test, B=4) - math.log(20)) < 1e-4


def _fake(arm, seed, test, curve50=None, n=1024):
    c50 = curve50 or [3.0, 2.9, 2.8, 2.7, 2.6]
    curve = [{"frac": f, "test": test + 0.3 * (4 - i) / 4, "test50k": c50[i]} for i, f in enumerate(fl.CURVE_FRACS)]
    curve[-1]["test"] = test
    return {"arm": arm, "seed": seed, "n": n, "test": test, "curve": curve, "train_tokens_applied": 3_700_000,
            "dWrec": 1.0, "dEin": 1.0, "cos_Bkp_WoutT": 0.9}


def _data(kp, bptt=2.0, ctrl=2.5, seeds=fe.SEEDS, tri=2.4):
    runs = []
    for s in seeds:
        runs += [_fake("bptt", s, bptt), _fake("eprop_kp", s, kp), _fake("eprop_sym", s, kp),
                 _fake("eprop_rf", s, kp)] + [_fake(c, s, ctrl) for c in fe.CONTROLS]
    return [{"trigram": {"test": tri}, "runs": runs}]


def test_evaluator_rules():
    assert fe.score(_data(kp=2.1))["label"] == "PASS"         # F=0.3, G=0.4
    assert fe.score(_data(kp=2.35))["label"] == "FAIL"        # F=0.05 < 0.25*G
    assert fe.score(_data(kp=2.25))["label"] == "PARTIAL"     # F=0.15: between 0.25G and 0.5G
    assert fe.score(_data(kp=2.1, bptt=2.3))["label"] == "VOID"   # G=0.1 < 0.15
    assert fe.score(_data(kp=2.1, ctrl=2.12))["label"] == "PARTIAL"   # controls within 0.05 -> credit not shown
    r = fe.score(_data(kp=2.35, seeds=(42, 43, 44)))
    assert r["label"].startswith("FAIL (PROVISIONAL") and r["verdict"]["status"] == "UNDEFINED"
    assert fe.score(_data(kp=2.1))["verdict"]["status"] == "GO"
