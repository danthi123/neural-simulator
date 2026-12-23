"""CPU tests for the default-OFF linear lr cooldown (_scratch_gs/cooldown.py) in tfm.py, g4/c4.py, ctrl/tfm_replay.py.
  OFF (kw absent) is byte-identical to the PRE-change code (tfm_pre_cool.py = git HEAD tfm.py before this change;
  c4_pre_cool.py = c4.py before this change, its bytecode verified equal to the 08:33 __pycache__ of the original;
  tfm_replay_pre_cool.py = git HEAD tfm_replay.py): identical per-window CE, every parameter, eval_mat, name, info.
  ON with a cool_end far beyond the run (scale exactly 1): also identical (the hook changes nothing but the lr).
  ON: every lr (transformer AdamW incl. replay steps, e-prop opt + optB, gate Adam) == base * scale(k); the scale at
  the last window before cool_end is ~0 at the real configs (16M, 81.8M); after cool_end every learned parameter is
  frozen (lr 0); through the runner the logged cool_scale at the last checkpoint is ~0.
Run: tools/cpusim.sh 4 -- .venv/bin/python -m pytest -q _scratch_gs/cool/test_cooldown.py"""
import argparse
import importlib.util
import json
import os
import sys

import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "brain", "tests"))
from brain.experiments import growth_yardstick as gy  # noqa: E402

GS = os.path.join(ROOT, "_scratch_gs")
CD = os.path.join(GS, "cool")
TPW = gy.B_STREAMS * gy.T_WIN
_n = [0]


def _load(path):
    _n[0] += 1
    spec = importlib.util.spec_from_file_location("cooltest_%d" % _n[0], path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


cd = _load(os.path.join(GS, "cooldown.py"))


def _wins(n, V, seed=0):
    g = torch.Generator().manual_seed(seed)
    return [torch.randint(0, V, (gy.B_STREAMS, gy.T_WIN + 1), generator=g) for _ in range(n)]


def _M(V, seed=9):
    return torch.randint(0, V, (8, 200), generator=torch.Generator().manual_seed(seed)).numpy()


def test_scale_function():
    assert cd.TOK_PER_WIN == TPW
    assert cd.from_kw({}) is None and cd.from_kw({"cool_end": None}) is None and cd.scale(None, 10 ** 9) == 1.0
    c = cd.from_kw({"cool_end": 20 * TPW, "cool_frac": 0.5})
    assert [cd.scale(c, k) for k in (0, 9, 10, 15, 19, 20, 25)] == [1.0, 1.0, 1.0, 0.5, 0.1, 0.0, 0.0]
    s16 = cd.scale(cd.from_kw({"cool_end": 16_000_000}), 3905)          # last window of the 16M run (cap 3906)
    s82 = cd.scale(cd.from_kw({"cool_end": 81_805_312}), 19971)         # last window of the full stream (cap 19972)
    print("scale at the last window: 16M %.6f, full %.6f" % (s16, s82))
    assert abs(s16 - 5120 / 3.2e6) < 1e-12 and abs(s82 - TPW / (0.2 * 81_805_312)) < 1e-12 and s16 < 2e-3 and s82 < 3e-4
    assert cd.scale(cd.from_kw({"cool_end": 16_000_000}), 3124) == 1.0 and cd.scale(cd.from_kw({"cool_end": 16_000_000}), 3126) < 1.0


# ------------------------------------------------------------------------------------------------ tfm.py
def _tfm(path, V=50, **kw):
    return _load(path).TfmLearner(V, {"size": "tiny", "lr": 3e-3, "warmup": 2, **kw}, 0, "cpu")


def _tfm_trace(L, xs, V=50):
    ce = [L.step(x) for x in xs]
    return ce, [p.detach().clone() for p in L.model.parameters()], L.eval_mat(_M(V), 16)


@pytest.mark.parametrize("on", [{}, {"cool_end": 10 ** 12}])
def test_tfm_off_byte_identical(on):
    xs = _wins(3, 50)
    A = _tfm(os.path.join(CD, "tfm_pre_cool.py"))
    B = _tfm(os.path.join(GS, "plugins", "tfm.py"), **on)
    ca, pa, ea = _tfm_trace(A, xs)
    cb, pb, eb = _tfm_trace(B, xs)
    assert all(torch.equal(a, b) for a, b in zip(ca, cb)) and all(torch.equal(a, b) for a, b in zip(pa, pb)) and ea == eb
    assert A._lr() == B._lr()
    if not on:
        assert A.name == B.name and A.info() == B.info() and A.stats() == B.stats()
        f = B.fork(); f.step(xs[0])                                     # fork still works (deepcopy)


def test_tfm_cooldown_engages_and_freezes():
    V, end = 50, 20 * TPW
    L = _tfm(os.path.join(GS, "plugins", "tfm.py"), V, cool_end=end, cool_frac=0.5)
    assert L.name == "tfm_tiny_cool%gM_f0.5" % (end / 1e6)
    c = cd.from_kw({"cool_end": end, "cool_frac": 0.5})
    xs = _wins(24, V)
    lrs = []
    for k, x in enumerate(xs):
        before = [p.detach().clone() for p in L.model.parameters()]
        L.step(x)
        lrs.append(L.opt.param_groups[0]["lr"])
        assert all(g["lr"] == lrs[-1] for g in L.opt.param_groups)
        want = 3e-3 * min(1.0, (k + 1) / 2) * cd.scale(c, k)
        assert abs(lrs[-1] - want) < 1e-15, (k, lrs[-1], want)
        frozen = all(torch.equal(a, b) for a, b in zip(before, L.model.parameters()))
        assert frozen == (k >= 20), k                                   # lr 0 from window 20 on: no change at all
    assert L.stats()["cool_scale"] == 0.0
    print("tfm lr by window:", ["%.2e" % v for v in lrs])
    L2 = _tfm(os.path.join(GS, "plugins", "tfm.py"), V, cool_end=16_000_000)   # the real 16M config, last window
    L2.steps = 3905
    L2.step(xs[0])
    print("tfm 16M config: lr at the last window %.3e (base 3e-3), logged cool_scale %.6f" % (L2.opt.param_groups[0]["lr"], L2.stats()["cool_scale"]))
    assert abs(L2.opt.param_groups[0]["lr"] - 3e-3 * 0.0016) < 1e-15 and abs(L2.stats()["cool_scale"] - 0.0016) < 1e-12
    f = L2.fork(); f.step(xs[1]); f.step(xs[2])                         # fork windows 3906, 3907 (>= cool_end): lr 0
    assert abs(f.opt.param_groups[0]["lr"]) == 0.0 and L2.steps == 3906 and L2.opt.param_groups[0]["lr"] > 0


# ------------------------------------------------------------------------------------------------ g4/c4.py
def _c4(path, V=300, **kw):
    mod = _load(path)
    a = argparse.Namespace(seed=3, kw={"tsize": "tiny", "n": 16, "hl": 20000, **kw})
    return mod.build(V, a, torch.device("cpu"))


def _c4_state(m):
    T, E = m.nets[0].T, m.nets[1].L
    return ([p.detach().clone() for p in T.model.parameters()] + [p.detach().clone() for p in E.net.main()]
            + [E.net.Bkp.detach().clone()] + [p.detach().clone() for p in m.params])


@pytest.mark.parametrize("on", [{}, {"cool_end": 10 ** 12}])
def test_c4_off_byte_identical(on):
    V = 300
    xs = _wins(3, V)
    A = _c4(os.path.join(CD, "c4_pre_cool.py"), V)
    B = _c4(os.path.join(GS, "g4", "c4.py"), V, **on)
    ca, cb = [A.step(x) for x in xs], [B.step(x) for x in xs]
    assert A.nets[0].nrep == B.nets[0].nrep > 0                         # replay ran
    assert all(torch.equal(a, b) for a, b in zip(ca, cb))
    sa, sb = _c4_state(A), _c4_state(B)
    assert len(sa) == len(sb) and all(torch.equal(a, b) for a, b in zip(sa, sb))
    assert A.eval_mat(_M(V), 16) == B.eval_mat(_M(V), 16)
    if not on:
        assert A.name == B.name and A.info() == B.info() and A.stats() == B.stats() and type(B).__name__ == "Mix"
    print("c4 off=%s: CE %s identical; %d tensors identical" % (bool(on), [round(float(c), 6) for c in cb], len(sb)))


def test_c4_cooldown_engages_every_lr_and_freezes():
    V, end = 300, 12 * TPW
    m = _c4(os.path.join(GS, "g4", "c4.py"), V, cool_end=end, cool_frac=0.5)
    assert type(m).__name__ == "CoolMix" and m.name.endswith("_cool%gM_f0.5" % (end / 1e6))
    c = cd.from_kw({"cool_end": end, "cool_frac": 0.5})
    T, E = m.nets[0].T, m.nets[1].L
    rows = []
    for k, x in enumerate(_wins(15, V)):
        before = _c4_state(m)
        m.step(x)
        s = cd.scale(c, k)
        got = {"tfm": [g["lr"] for g in T.opt.param_groups], "eprop": [g["lr"] for g in E.opt.param_groups],
               "eprop_B": [g["lr"] for g in E.optB.param_groups], "gate": [g["lr"] for g in m.gopt.param_groups]}
        want = {"tfm": 1e-3 * min(1.0, (k + 1) / 100) * s, "eprop": 0.001 * s, "eprop_B": 0.001 * s, "gate": 3e-3 * s}
        for nm in got:
            assert all(abs(v - want[nm]) < 1e-15 for v in got[nm]), (k, nm, got[nm], want[nm])
        frozen = all(torch.equal(a, b) for a, b in zip(before, _c4_state(m)))
        assert frozen == (k >= 12), k                                   # tfm (incl. replay), e-prop, gate all frozen
        rows.append((k, s, got["eprop"][0], got["gate"][0], m.nets[0].nrep))
    st = m.stats()
    assert st["cool_scale"] == 0.0 and st["lr_eprop"] == 0.0 and st["lr_gate"] == 0.0 and st["replay_steps"] == m.nets[0].nrep >= 14
    print("c4 (k, scale, lr_eprop, lr_gate, replay_steps):", rows)
    # the real 16M config at its last window, and a fork past cool_end
    m2 = _c4(os.path.join(GS, "g4", "c4.py"), V, cool_end=16_000_000)
    m2.cool_k, m2.nets[0].T.steps = 3905, 3905
    x = _wins(1, V, 5)[0]
    m2.step(x)
    st = m2.stats()
    print("c4 16M config, last window: cool_scale %.6f lr_eprop %.3e lr_gate %.3e lr_tfm %.3e"
          % (st["cool_scale"], st["lr_eprop"], st["lr_gate"], m2.nets[0].T.opt.param_groups[0]["lr"]))
    assert abs(st["cool_scale"] - 0.0016) < 1e-12 and abs(m2.nets[0].T.opt.param_groups[0]["lr"] - 1e-3 * 0.0016) < 1e-15
    f = m2.fork()
    f.step(x); f.step(x)                                                # fork windows 3906, 3907 (>= cool_end): lr 0
    assert f.stats()["cool_scale"] == 0.0 and f._eprop is f.nets[1] and m2.cool_k == 3906 and f.cool_k == 3908
    assert m2.nets[1].L.opt.param_groups[0]["lr"] > 0                   # the main learner's optimisers untouched


# ------------------------------------------------------------------------------------------------ ctrl/tfm_replay.py
@pytest.mark.parametrize("on", [{}, {"cool_end": 10 ** 12}])
def test_tfm_replay_off_byte_identical(on):
    V = 50
    xs = _wins(3, V)
    a = lambda kw: argparse.Namespace(seed=4, kw={"tsize": "tiny", **kw})
    A = _load(os.path.join(CD, "tfm_replay_pre_cool.py")).build(V, a({}), torch.device("cpu"))
    B = _load(os.path.join(GS, "ctrl", "tfm_replay.py")).build(V, a(on), torch.device("cpu"))
    ca, cb = [A.step(x) for x in xs], [B.step(x) for x in xs]
    assert all(torch.equal(p, q) for p, q in zip(ca, cb)) and A.comp.nrep == B.comp.nrep > 0
    assert all(torch.equal(p, q) for p, q in zip(A.T.model.parameters(), B.T.model.parameters()))
    assert A.eval_mat(_M(V), 16) == B.eval_mat(_M(V), 16)
    if not on:
        assert A.name == B.name and A.info() == B.info() and A.stats() == B.stats()


def test_tfm_replay_cooldown_engages():
    V = 50
    B = _load(os.path.join(GS, "ctrl", "tfm_replay.py")).build(
        V, argparse.Namespace(seed=4, kw={"tsize": "tiny", "cool_end": 4 * TPW, "cool_frac": 0.5}), torch.device("cpu"))
    assert B.name.startswith("ctrl_tfm_tiny_replay1_cool")
    xs = _wins(6, V)
    for x in xs[:4]:
        B.step(x)
    before = [p.detach().clone() for p in B.T.model.parameters()]
    B.step(xs[4]); B.step(xs[5])                                        # windows 4, 5 >= cool_end: lr 0 incl. replay
    assert B.comp.nrep > 4 and B.T.opt.param_groups[0]["lr"] == 0.0
    assert all(torch.equal(p, q) for p, q in zip(before, B.T.model.parameters()))


# ------------------------------------------------------------------------------------------------ through the runner
def test_runner_off_identical_and_logged_scale(tmp_path, monkeypatch):
    import test_growth_search as tgs
    D, fx, _, _ = tgs._D(tmp_path, monkeypatch)
    run = lambda plugin, kw: gy.run_net(D, fx, tgs._args(arm="plugin", lr=None, wd=None, plugin=plugin,
                                                         plugin_kw=json.dumps({"size": "tiny", "lr": 1e-3, **kw})))
    strip = lambda r: {k: v for k, v in tgs._strip(r).items() if k != "plugin"}
    pre = run(os.path.join(CD, "tfm_pre_cool.py"), {})
    off = run(os.path.join(GS, "plugins", "tfm.py"), {})
    assert strip(pre) == strip(off)                                     # whole result json minus timing + path
    cap = D["cap"]
    on = run(os.path.join(GS, "plugins", "tfm.py"), {"cool_end": cap * TPW, "cool_frac": 0.5})
    last = on["checkpoints"][-1]
    print("runner: cap %d windows, logged cool_scale at the last checkpoint %.4f (= 2/cap), lr_now %.2e; checkpoints %s"
          % (cap, last["cool_scale"], last["lr_now"], [(c["window"], round(c["cool_scale"], 4)) for c in on["checkpoints"]]))
    assert abs(last["cool_scale"] - 2.0 / cap) < 1e-12 and last["lr_now"] == 0.0
    assert on["checkpoints"][-1]["heldout"] != off["checkpoints"][-1]["heldout"]   # it engages (lr differs)
    assert on["name"] == "tfm_tiny_cool%gM_f0.5" % (cap * TPW / 1e6) and off["name"] == pre["name"] == "tfm_tiny"
