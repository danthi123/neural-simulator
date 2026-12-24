# Capability: Lifelong learning (speed only: outputs unchanged)
# Scope: SPEED-EXACT branch claude/speed-exact: X1 hoisted PlasticCortex time loop is bit-identical (logits, state, grads,
#   a real sleep night's losses and adapters) to the original per-token loop; X4 deferred loss sync returns the same
#   losses and adapters as the base-commit sleep.py; X2 --ckpts keeps each retained checkpoint's window and the stream.
# Record: _scratch_speed/RANKED.md (X1, X2, X4)
# Expected-fail: none (CPU only, tiny shapes; the GPU proof is the queued job _scratch_speed/prove_exact_gpu_v2.py)
import importlib.util
import subprocess
import sys

import numpy as np
import pytest
import torch
import torch.nn.functional as F

import brain.sleep as sl
from brain.plastic_cortex import PlasticCortex
from brain.tests.test_aew_s0 import GEN, TEXTS, _base, _same, _state, _tiny
from brain.tests.test_brain_key_switch import ROOT

BASE = "516cdf1cb"   # the head before the speed-exact branch


@pytest.fixture
def hoist(monkeypatch):
    def set_(on):
        monkeypatch.setattr(PlasticCortex, "hoist_tmix", on)
    return set_


def _fwd_bwd(p, T):
    ids = [(7 * i + 3) % 41 for i in range(T)]
    for q in p.parameters():
        q.grad = None
    lg, st = p(ids, _base())
    F.cross_entropy(lg[:-1], torch.tensor(ids[1:])).backward()
    return lg.detach().clone(), [s.detach().clone() for s in st], {n: q.grad.clone() for n, q in p.named_parameters()}


@pytest.mark.parametrize("T", [2, 3, 9, 36])
def test_hoisted_tmix_bit_identical_forward_state_grads(hoist, T):
    p = _tiny()
    hoist(False)
    a = _fwd_bwd(p, T)
    hoist(True)
    b = _fwd_bwd(p, T)
    assert torch.equal(a[0], b[0])
    assert all(torch.equal(x, y) for x, y in zip(a[1], b[1]))
    assert a[2].keys() == b[2].keys() and all(torch.equal(a[2][k], b[2][k]) for k in a[2])


def test_hoisted_default_is_on_and_env_switch():
    # Default ON since 12-24 (GPU proof PASS EXACT); BRAIN_HOIST_TMIX=0 restores the original per-token loop.
    env = {k: v for k, v in __import__("os").environ.items() if k != "BRAIN_HOIST_TMIX"}
    for val, want in ((None, "True"), ("0", "False"), ("1", "True")):
        e = dict(env, **({"BRAIN_HOIST_TMIX": val} if val is not None else {}))
        out = subprocess.run([sys.executable, "-c", "import brain.plastic_cortex as m; print(m.PlasticCortex.hoist_tmix)"],
                             capture_output=True, text=True, cwd=ROOT, env=e)
        assert out.stdout.strip() == want, (val, out.stderr)


def _night(mod, steps=8):
    p = _tiny()
    eps = [(t, 1.0 + 0.3 * k) for k, t in enumerate(TEXTS)]
    return mod.sleep(p, _base(), eps, GEN, steps=steps, lr=1e-2, kl_weight=1.0, seed=1), _state(p)


def _base_sleep(tmp_path):
    src = subprocess.run(["git", "-C", ROOT, "show", f"{BASE}:brain/sleep.py"], capture_output=True, text=True, check=True).stdout
    path = str(tmp_path / "_base_sleep_speed.py")
    open(path, "w").write(src)
    spec = importlib.util.spec_from_file_location("brain._base_sleep_speed", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_sleep_night_identical_old_code_vs_new_code_with_and_without_hoist(hoist, tmp_path):
    hoist(False)
    old = _night(_base_sleep(tmp_path))                  # base-commit sleep.py, original loop
    new = _night(sl)                                     # X4 sleep.py, original loop
    hoist(True)
    new_h = _night(sl)                                   # X4 + X1
    for other in (new, new_h):
        assert old[0] == other[0] and all(isinstance(a, float) and isinstance(b, float) for a, b in other[0])
        assert _same(old[1], other[1])


def test_layout_ckpts_subset_keeps_windows_and_stream(monkeypatch):
    from brain.experiments import growth_yardstick as gy
    monkeypatch.setattr(gy, "CONTROL_TOKENS", 2048)
    monkeypatch.setattr(gy, "CKPTS_M", (1, 2, 4, 8))
    monkeypatch.setattr(gy, "B_STREAMS", 2)
    monkeypatch.setattr(gy, "T_WIN", 8)
    monkeypatch.setattr(gy, "LATER_TOKENS", 64)
    rng = np.random.default_rng(0)
    train = rng.integers(0, 50, 5_000_000).astype(np.int64)
    ho = rng.integers(0, 50, 5000).astype(np.int64)
    i2w = ["w%d" % i for i in range(50)]
    full = gy.layout(train, ho, i2w, B=2, T=8)
    sub = gy.layout(train, ho, i2w, B=2, T=8, ckpts_m={2, 8})
    assert full["cap"] == sub["cap"] and np.array_equal(full["S"], sub["S"])
    fk = dict(full["ckpts"])
    assert len(full["ckpts"]) > len(sub["ckpts"]) >= 2
    assert all(fk[t] == w for t, w in sub["ckpts"] if t in fk)
    assert [t // 1_000_000 for t, _ in sub["ckpts"][:-1]] == [m for m in (2, 8) if m * 1_000_000 in fk]
    assert sub["ckpts"][-1] == full["ckpts"][-1]          # the final cap checkpoint is always kept
    assert gy.layout(train, ho, i2w, B=2, T=8)["ckpts"] == full["ckpts"]   # default unchanged
