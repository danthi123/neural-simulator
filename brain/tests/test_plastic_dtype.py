# Capability: Lifelong learning (memory only: the frozen copy inside PlasticCortex)
# Scope: BRAIN_PLASTIC_DTYPE=bf16 (default OFF): OFF is byte-identical to the parent commit (adapters, losses, replies);
#   ON stores the frozen matrices in bf16 with fp32 adapters/activations, equals the fp32 path on bf16-rounded weights bit
#   for bit, halves those tensors, loses nothing on a bf16-stored checkpoint (0.1B), and writes meta["plastic_dtype"]
#   only then.
# Record: _scratch_sc/FEASIBILITY.md (12-25: the fp32 copy is what does not fit)
# Expected-fail: none (CPU only, tiny shapes and one 0.1B load; VRAM and 1.5B parity are a GPU job)
import importlib.util
import os
import subprocess
import sys

import pytest
import torch

import brain.brain as bb
import brain.plastic_cortex as pcm
import brain.sleep as sl
from brain.cortex import DEFAULT_MODEL, Cortex
from brain.plastic_cortex import BF16_SUFFIXES, PlasticCortex
from brain.tests.test_aew_s0 import GEN, TEXTS, _base, _same, _state, _tiny
from brain.tests.test_brain_key_switch import ROOT
from tests.test_brain_sleep import _brain, _talk, cortex  # noqa: F401  (fixture: the mock-cortex brain)

PARENT = "53890f176"   # the head before the dtype switch


@pytest.fixture(autouse=True)
def _fp32_by_default(monkeypatch):
    monkeypatch.setattr(PlasticCortex, "frozen_dtype", "fp32")


def _parent_module(tmp_path):
    src = subprocess.run(["git", "-C", ROOT, "show", f"{PARENT}:brain/plastic_cortex.py"], capture_output=True,
                         text=True, check=True).stdout
    path = str(tmp_path / "_parent_plastic.py")
    open(path, "w").write(src)
    spec = importlib.util.spec_from_file_location("brain._parent_plastic", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _clone_of(cls, p, z=None):
    """A `cls` PlasticCortex with the same weights (or z) and the same adapters as the tiny stub p."""
    import types
    model = types.SimpleNamespace(z=z or p.cortex.model.z, n_head=p.H, head_size=p.N, n_embd=p.C, n_layer=p.L)
    q = cls(types.SimpleNamespace(model=model, pipe=p.cortex.pipe), rank=p.rank)
    q.load_state_dict(p.state_dict())
    return q


def _night(p, steps=8):
    eps = [(t, 1.0 + 0.3 * k) for k, t in enumerate(TEXTS)]
    losses = sl.sleep(p, _base(), eps, GEN, steps=steps, lr=1e-2, kl_weight=1.0, seed=1)
    return losses, _state(p)


def _logits(p):
    with torch.no_grad():
        return p(p.cortex.pipe.encode("User: What is my cat called?\n\nAssistant:"), _base())[0]


def test_off_night_is_byte_identical_to_the_parent(tmp_path):
    old = _clone_of(_parent_module(tmp_path).PlasticCortex, _tiny())
    new = _clone_of(PlasticCortex, _tiny())
    (la, sa), (lb, sb) = _night(old), _night(new)
    assert la == lb and _same(sa, sb) and torch.equal(_logits(old), _logits(new))


def test_off_brain_replies_are_the_parents_and_write_nothing_new(tmp_path, cortex, monkeypatch):  # noqa: F811
    def run(home, cls):
        monkeypatch.setattr(bb, "PlasticCortex", cls)
        b = _brain(home, cortex, sleep_steps=30, sleep_lr=5e-2)
        b.hear("My cat is called Pixel.")
        losses = b.sleep()
        replies = _talk(b)
        b.save()
        return losses, _state(b.cortex.plastic), replies, set(b.meta)
    parent = _parent_module(tmp_path).PlasticCortex
    a, b = run(tmp_path / "a", parent), run(tmp_path / "b", PlasticCortex)
    assert a[0] == b[0] and _same(a[1], b[1]) and a[2] == b[2] and a[3] == b[3]
    assert "plastic_dtype" not in b[3]


def test_bf16_dtypes_and_no_frozen_grads(monkeypatch):
    p0 = _tiny()
    monkeypatch.setattr(PlasticCortex, "frozen_dtype", "bf16")
    p = _clone_of(PlasticCortex, p0)
    losses, state = _night(p)
    assert all(torch.isfinite(torch.tensor(x)).all() for x in losses)
    for k, v in p.z.items():
        assert v.dtype == (torch.bfloat16 if k.endswith(BF16_SUFFIXES) else torch.float32), k
        assert not v.requires_grad and v.grad is None, k
    assert {v.dtype for v in state.values()} == {torch.float32}
    assert all(q.grad is None or q.grad.dtype == torch.float32 for q in p.parameters())
    assert p.zero_state()[0].dtype == torch.float32 and _logits(p).dtype == torch.float32


def test_bf16_is_the_fp32_path_on_bf16_rounded_weights(monkeypatch):
    """The only numerical change is the rounding of the stored matrices: same logits, losses and adapters, bit for bit."""
    p0 = _tiny()
    rounded = {k: (v.to(torch.bfloat16).float() if k.endswith(BF16_SUFFIXES) else v) for k, v in p0.cortex.model.z.items()}
    ref = _clone_of(PlasticCortex, p0, rounded)
    monkeypatch.setattr(PlasticCortex, "frozen_dtype", "bf16")
    p = _clone_of(PlasticCortex, p0)
    (la, sa), (lb, sb) = _night(ref), _night(p)
    assert la == lb and _same(sa, sb)
    ref.frozen_dtype = "fp32"
    assert torch.equal(_logits(ref), _logits(p))


def test_bf16_vs_fp32_relative_difference(monkeypatch):
    p0 = _tiny()
    a = _clone_of(PlasticCortex, p0)
    la, sa = _night(a, steps=40)
    monkeypatch.setattr(PlasticCortex, "frozen_dtype", "bf16")
    b = _clone_of(PlasticCortex, p0)
    lb, sb = _night(b, steps=40)
    loss_rel = max(abs(x[0] - y[0]) / abs(x[0]) for x, y in zip(la, lb))
    va, vb = (torch.cat([s[k].reshape(-1) for k in sorted(s)]) for s in (sa, sb))
    adapter_rel = float((va - vb).norm() / va.norm())
    print(f"\nbf16 vs fp32 (tiny, 40 steps): max rel replay loss diff {loss_rel:.2e}, adapter rel diff {adapter_rel:.2e}")
    # random fp32 weights, so the rounding is real here (Adam at lr 1e-2 amplifies it in the raw factors); a released
    # checkpoint is stored in bf16, where nothing is rounded (test_released_weights_lose_nothing_in_bf16)
    assert 0 < adapter_rel < 0.5 and loss_rel < 5e-2


@pytest.mark.skipif(not os.path.exists(DEFAULT_MODEL), reason="cortex weights not on this machine")
def test_released_weights_lose_nothing_in_bf16(monkeypatch):
    """The 0.1B checkpoint is stored in bf16: the bf16 copy holds the cortex's own values exactly."""
    c = Cortex(device="cpu")
    monkeypatch.setattr(PlasticCortex, "frozen_dtype", "bf16")
    p = PlasticCortex(c, rank=2)
    n = 0
    for k, v in p.z.items():
        if k.endswith(BF16_SUFFIXES):
            assert v.dtype == torch.bfloat16 and torch.equal(v.float(), c.model.z[k].float()), k
            n += v.numel()
    assert n > 0
    ids = c.pipe.encode("User: My sister's name is Priya.\n\nAssistant:")
    ref, _ = c.model.forward(ids, None)
    ours, _ = p(ids)
    assert float((ref.float() - ours[-1].detach()).abs().max()) < 1e-3


def test_bf16_halves_the_frozen_matrices(monkeypatch):
    p0 = _tiny()
    a = _clone_of(PlasticCortex, p0)
    monkeypatch.setattr(PlasticCortex, "frozen_dtype", "bf16")
    b = _clone_of(PlasticCortex, p0)
    mats = sum(v.numel() for k, v in a.z.items() if k.endswith(BF16_SUFFIXES))
    assert mats > 0 and a.frozen_bytes() - b.frozen_bytes() == 2 * mats


def test_env_switch_and_bad_values(monkeypatch):
    env = {k: v for k, v in os.environ.items() if k != "BRAIN_PLASTIC_DTYPE"}
    for val, want in ((None, "fp32"), ("", "fp32"), ("fp32", "fp32"), ("bf16", "bf16")):
        e = dict(env, **({"BRAIN_PLASTIC_DTYPE": val} if val is not None else {}))
        out = subprocess.run([sys.executable, "-c", "import brain.plastic_cortex as m; print(m.PlasticCortex.frozen_dtype)"],
                             capture_output=True, text=True, cwd=ROOT, env=e)
        assert out.stdout.strip() == want, (val, out.stderr)
    p0 = _tiny()
    monkeypatch.setattr(PlasticCortex, "frozen_dtype", "fp16")
    with pytest.raises(ValueError):
        _clone_of(PlasticCortex, p0)
    monkeypatch.setattr(PlasticCortex, "frozen_dtype", "bf16")
    with pytest.raises(ValueError):
        PlasticCortex(p0.cortex, rank=2, dtype=torch.float16)


def test_brain_records_bf16_only_while_nights_use_it(tmp_path, cortex, monkeypatch):  # noqa: F811
    monkeypatch.setattr(PlasticCortex, "frozen_dtype", "bf16")
    b = _brain(tmp_path, cortex, sleep_steps=30, sleep_lr=5e-2)
    b.hear("My cat is called Pixel.")
    losses = b.sleep()
    assert losses and torch.isfinite(torch.tensor(losses)).all()
    assert b.meta["plastic_dtype"] == "bf16" and b.cortex.plastic.z["head.weight"].dtype == torch.bfloat16
    assert len(_talk(b)) == 3   # waking replies run through the bf16 copy
    b.save()
    monkeypatch.setattr(PlasticCortex, "frozen_dtype", "fp32")
    b2 = _brain(tmp_path, cortex, sleep_on_restart=False)
    assert b2.meta["plastic_dtype"] == "bf16"
    b2.sleep()
    assert "plastic_dtype" not in b2.meta
