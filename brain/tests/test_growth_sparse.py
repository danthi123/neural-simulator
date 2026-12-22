"""CPU tests for the sparse yardstick arm: e-prop math equals the dense arm when everything is active, only k units
active, untouched blocks untouched, dense arm unchanged vs the committed (HEAD) module."""
import importlib.util
import subprocess

import numpy as np
import torch

from brain.experiments import faithful_lm_sameday as fl
from brain.experiments import growth_yardstick as gy
from brain.experiments import growth_sparse as gs

D = torch.float64


def _dense_equiv(n=8, Vv=11, m=2, seed=3):
    """sparse net with k=n, f=n, wts = dense W_rec^T so that it is exactly the dense net."""
    sl = gs.SparseLearner(n, Vv, n, n, m, 0.01, 0.0, seed, "cpu", dtype=D, logp_uni=np.zeros(Vv))
    net = sl.net
    dn = fl.Net(n, Vv, seed, np.zeros(Vv), "cpu", D)
    with torch.no_grad():
        dn.Wout.normal_(0, 0.4); dn.Bkp.normal_(0, 0.3)
        net.WT.copy_(dn.Wout.T); net.BT.copy_(dn.Bkp); net.Ein.copy_(dn.Ein); net.a.copy_(dn.a); net.d.copy_(dn.d)
        net.tgt.copy_(torch.arange(n, dtype=torch.int32).expand(n, n))
        net.wts.copy_(dn.Wrec.T)
    return sl, dn


def test_sparse_equals_dense_when_everything_is_active():
    Bsz, T = 3, 5
    sl, dn = _dense_equiv()
    x = torch.randint(0, 11, (Bsz, 3 * T + 1), generator=torch.Generator().manual_seed(0))
    sl.reset_batch(Bsz)
    tra = fl.new_traces(dn, Bsz)
    trb = {"h": torch.zeros(Bsz, 8, dtype=D), "b": torch.zeros(Bsz, 8, dtype=D), "ring": []}
    for kw in range(3):
        xa = x[:, kw * T:(kw + 1) * T + 1]
        ca = gy.eprop_E_window(dn, xa, trb, 4)
        sl.capture = {"Wout": torch.zeros(8, 11, dtype=D)}
        cb = sl.step(xa)
        assert torch.allclose(ca, cb), (kw, ca, cb)
        cp = sl.capture
        assert torch.allclose(cp["Wout"].T, dn.Wout.grad, atol=1e-10)
        assert torch.allclose(cp["Ein"], dn.Ein.grad, atol=1e-10)
        assert torch.allclose(cp["b"], dn.b.grad, atol=1e-10)
        assert torch.allclose(cp["c"], dn.c.grad, atol=1e-10)


def test_only_k_units_active_and_untouched_blocks_unchanged():
    torch.manual_seed(0)
    n, Vv, k, m = 64, 30, 16, 4
    sl = gs.SparseLearner(n, Vv, k, 8, m, 0.01, 0.05, 1, "cpu", dtype=D)
    x = torch.randint(0, Vv, (4, 9))
    sl.reset_batch(4)
    ab, vals, th, units = sl.net.forward_steps(x[:, :8], sl.net.new_state(4))
    assert units.shape[-1] == k and all(len(set(u.tolist())) == k for u in units.reshape(-1, k))
    sl.step(x)                                                         # first step: Wout moves
    # a token set that uses few blocks: batch of 1 stream, 1 step -> at most kb blocks touched
    sl.reset_batch(1)
    W0 = sl.net.WT.clone(); B0 = sl.net.BT.clone()
    sl.step(torch.randint(0, Vv, (1, 2)))
    blocks_used = set(sl.net.forward_steps(torch.zeros(1, 1, dtype=torch.long), sl.net.new_state(1))[0].flatten().tolist())
    changed = [j for j in range(sl.net.nb) if not torch.equal(W0[j * m:(j + 1) * m], sl.net.WT[j * m:(j + 1) * m])]
    assert 0 < len(changed) <= sl.net.kb and len(changed) < sl.net.nb
    for j in range(sl.net.nb):
        if j not in changed:
            assert torch.equal(B0[j * m:(j + 1) * m], sl.net.BT[j * m:(j + 1) * m])
    assert not torch.equal(W0, sl.net.WT)


def test_sparse_arm_trains_on_tiny_stream_and_forks():
    torch.manual_seed(0)
    Vv = gy.N_NAMES + 20
    sl = gs.SparseLearner(64, Vv, 16, 8, 4, 0.01, 0.05, 1, "cpu", dtype=torch.float32)
    x = torch.randint(0, 100, (gy.B_STREAMS, 9)) 
    l0 = float(sl.step(x))
    for _ in range(30):
        l = float(sl.step(x))
    assert l < l0
    fk = sl.fork()
    before = sl.net.WT.clone()
    for _ in range(3):
        fk.step(x)
    assert torch.equal(sl.net.WT, before) and not torch.equal(fk.net.WT, before)
    assert sl.dEin() > 0 and np.isfinite(sl.eval_mat(x.numpy(), 2, 4))


def test_dense_arm_unchanged_vs_head():
    src = subprocess.run(["git", "show", "HEAD:brain/experiments/growth_yardstick.py"], capture_output=True, text=True).stdout
    assert src
    import tempfile, os
    f = tempfile.NamedTemporaryFile("w", suffix="_gy_head.py", delete=False, dir=os.path.dirname(gy.__file__)); f.write(src); f.close()
    try:
        spec = importlib.util.spec_from_file_location("gy_head_copy", f.name)
        head = importlib.util.module_from_spec(spec); spec.loader.exec_module(head)
        out = []
        for mod in (head, gy):
            torch.manual_seed(0)
            lr_ = mod.Learner("eprop_kp_E", 8, 0.01, 0.01, 1, "cpu", Vv=mod.N_NAMES + 20, dtype=D)
            x = torch.randint(0, 100, (mod.B_STREAMS, mod.T_WIN + 1), generator=torch.Generator().manual_seed(5))
            ls = [float(lr_.step(x)) for _ in range(4)]
            out.append((ls, lr_.net.Wout.detach().clone(), lr_.net.Ein.detach().clone(), mod.eval_mat(lr_.net, x.numpy(), 2, 8)))
        assert out[0][0] == out[1][0] and torch.equal(out[0][1], out[1][1]) and torch.equal(out[0][2], out[1][2])
        assert out[0][3] == out[1][3]
    finally:
        os.unlink(f.name)


def test_ein_update_is_independent_of_row_chunking():
    torch.manual_seed(0)
    Vv, n = 40, 32
    res = []
    for R in (2, 256):
        sl = gs.SparseLearner(n, Vv, 8, 4, 4, 0.01, 0.05, 1, "cpu", dtype=D)
        x = torch.randint(0, Vv, (4, 7), generator=torch.Generator().manual_seed(1))
        sl.reset_batch(4); orig = sl._ein_update
        sl._ein_update = lambda uw, inv, eu, ev, R=R, orig=orig: orig(uw, inv, eu, ev, R)
        for _ in range(3):
            sl.step(x)
        res.append((sl.net.Ein.clone(), sl.net.WT.clone()))
    assert torch.allclose(res[0][0], res[1][0], atol=1e-12) and torch.allclose(res[0][1], res[1][1], atol=1e-12)


def test_slab_chunking_does_not_change_the_update():
    res = []
    for ch in (1, 3, None):
        torch.manual_seed(0)
        sl = gs.SparseLearner(32, 40, 8, 4, 4, 0.01, 0.05, 1, "cpu", dtype=D)
        sl.reset_batch(4)
        x = torch.randint(0, 40, (4, 7), generator=torch.Generator().manual_seed(1))
        sl.step(x)                      # window 1: the word-factor stand-in is per chunk by design; compare from window 2
        sl.chunk_slabs = ch
        for _ in range(2):
            sl.step(x)
        res.append((sl.net.WT.clone(), sl.net.BT.clone(), sl.net.Ein.clone()))
    for r in res[1:]:
        assert all(torch.allclose(a, b, atol=1e-12) for a, b in zip(res[0], r))
