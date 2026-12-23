"""CPU tests for the default-OFF g4c4 ablation switches "nocounts" / "noeprop" (_scratch_gs/g4/c4.py build()).
  OFF (kw absent) is byte-identical to the PRE-change code (abl/c4_pre_abl.py = git HEAD c4.py before this change):
  per-window CE over 2 windows, every parameter (transformer, e-prop, B, gate), eval_mat, name, info, stats; and the
  whole runner result json (minus timing + path) through gy.run_net. Explicit false: same numbers (info echoes the kw).
  ON: the gate covers exactly the remaining experts (components, E, nf, gate_w length), the run steps / forks / evals.
Run: tools/cpusim.sh 4 -- .venv/bin/python -m pytest -q -s _scratch_gs/abl/test_abl.py"""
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
PRE, NEW = os.path.join(GS, "abl", "c4_pre_abl.py"), os.path.join(GS, "g4", "c4.py")
_n = [0]


def _load(path):
    _n[0] += 1
    spec = importlib.util.spec_from_file_location("abltest_%d" % _n[0], path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


def _wins(n, V, seed=0):
    g = torch.Generator().manual_seed(seed)
    return [torch.randint(0, V, (gy.B_STREAMS, gy.T_WIN + 1), generator=g) for _ in range(n)]


def _M(V, seed=9):
    return torch.randint(0, V, (8, 200), generator=torch.Generator().manual_seed(seed)).numpy()


def _c4(path, V=300, **kw):
    a = argparse.Namespace(seed=3, kw={"tsize": "tiny", "n": 16, "hl": 20000, **kw})
    return _load(path).build(V, a, torch.device("cpu"))


def _state(m):
    out = [p.detach().clone() for c in m.nets for p in (c.T.model.parameters() if hasattr(c, "T") else
                                                         c.L.net.main() + [c.L.net.Bkp])]
    return out + [p.detach().clone() for p in m.params]


@pytest.mark.parametrize("off", [{}, {"nocounts": False, "noeprop": False}])
def test_off_byte_identical_2_windows(off):
    V = 300
    xs = _wins(2, V)
    A, B = _c4(PRE, V), _c4(NEW, V, **off)
    ca, cb = [A.step(x) for x in xs], [B.step(x) for x in xs]
    assert A.nets[0].nrep == B.nets[0].nrep == 2                        # replay ran (credit carried to window 2)
    assert all(torch.equal(a, b) for a, b in zip(ca, cb))
    sa, sb = _state(A), _state(B)
    assert len(sa) == len(sb) and all(torch.equal(a, b) for a, b in zip(sa, sb))
    assert A.eval_mat(_M(V), 16) == B.eval_mat(_M(V), 16)
    assert A.name == B.name and A.stats() == B.stats() and type(B).__name__ == "Mix"
    if not off:
        assert A.info() == B.info()
    else:
        assert {k: v for k, v in B.info().items() if k not in off} == A.info()
    print("off=%s: CE %s identical, %d tensors identical, components %s"
          % (off, [round(float(c), 6) for c in cb], len(sb), B.info()["components"]))


@pytest.mark.parametrize("on,comps", [({"nocounts": True}, ["ReplayTfm", "EpropComp"]),
                                      ({"noeprop": True}, ["ReplayTfm", "SlowCount", "FastCount"]),
                                      ({"nocounts": True, "noeprop": True}, ["ReplayTfm"])])
def test_switch_engages(on, comps):
    V = 300
    xs = _wins(3, V)
    full, m = _c4(NEW, V), _c4(NEW, V, **on)
    info = m.info()
    assert info["components"] == comps and m.E == len(comps) and m.params[0].shape == (m.nf, len(comps))
    nf = 2 * len(m.nets) + sum(e.nf for e in m.experts) + 1
    assert m.nf == nf and full.nf == 2 * 2 + 6 + 3 + 1 and full.E == 4
    cf, cm = [full.step(x) for x in xs], [m.step(x) for x in xs]
    st = m.stats()
    assert len(st["gate_w"]) == len(comps) and abs(sum(st["gate_w"]) - 1) < 1e-3
    assert ("tri_types" in st) == ("SlowCount" in comps) and ("fast_tri" in st) == ("FastCount" in comps)
    assert m.nets[0].nrep == 3 and all(torch.isfinite(c) for c in cm)
    assert not torch.equal(cf[-1], cm[-1])                              # it changes the result
    for tag in ("noeprop", "nocounts"):
        assert (("_" + tag) in m.name) == bool(on.get(tag)) and ("_" + tag) not in full.name
    assert info["learned_params"] < full.info()["learned_params"]                 # smaller gate (and no e-prop)
    e = m.eval_mat(_M(V), 16)
    f = m.fork(); f.step(xs[0])                                         # fork works, main learner untouched
    assert m.eval_mat(_M(V), 16) == e
    print("on=%s: components %s, gate E=%d nf=%d gate_w %s, name %s, CE full %.5f vs abl %.5f"
          % (on, info["components"], m.E, m.nf, st["gate_w"], m.name, float(cf[-1]), float(cm[-1])))


def test_noeprop_cool_refused():
    with pytest.raises(ValueError):
        _c4(NEW, 300, noeprop=True, cool_end=10 ** 9)


def test_runner_off_identical_and_on_engages(tmp_path, monkeypatch):
    import test_growth_search as tgs
    D, fx, _, _ = tgs._D(tmp_path, monkeypatch)
    base = {"tsize": "tiny", "n": 16, "hl": 20000}
    run = lambda plugin, kw: gy.run_net(D, fx, tgs._args(arm="plugin", lr=None, wd=None, plugin=plugin,
                                                         plugin_kw=json.dumps({**base, **kw})))
    strip = lambda r: {k: v for k, v in tgs._strip(r).items() if k != "plugin"}
    pre, off = run(PRE, {}), run(NEW, {})
    assert strip(pre) == strip(off)                                     # whole result json minus timing + path
    for on, comps in (({"nocounts": True}, ["ReplayTfm", "EpropComp"]), ({"noeprop": True}, ["ReplayTfm", "SlowCount", "FastCount"])):
        r = run(NEW, on)
        assert r["plugin_info"]["components"] == comps and len(r["checkpoints"][-1]["gate_w"]) == len(comps)
        assert r["checkpoints"][-1]["heldout"] != off["checkpoints"][-1]["heldout"]
        print("runner on=%s: plugin_info.components %s, last gate_w %s, heldout %.5f (off %.5f)"
              % (on, r["plugin_info"]["components"], r["checkpoints"][-1]["gate_w"], r["checkpoints"][-1]["heldout"],
                 off["checkpoints"][-1]["heldout"]))
    print("runner off: cap %d windows, result json identical to pre-change (%d keys)" % (D["cap"], len(strip(off))))
