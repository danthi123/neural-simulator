# Capability: Lifelong learning
# Record: _scratch_tu/PLAN.md section 4.1 (B1 tests 1-6)
# Expected-fail: none (CPU, real 0.1B cortex; bank OFF byte-identity vs the commit before B1, zero bank, norms, rebuild, weights, reach)
"""Tonic bank (brain/tonic_bank.py + the one insertion in PlasticCortex._tmix). Run: CPUSIM_REMOTE=0 tools/cpusim.sh 4 -- python -m pytest brain/tests/test_tonic_bank.py"""
import importlib.util
import os
import subprocess
import sys
import tempfile

import pytest
import torch

import brain.tonic_bank as TB
from brain.plastic_cortex import PlasticCortex

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
REF = "a51a80a20"   # the last commit without the tonic bank (pinned)


def _ref_plastic_module():
    try:
        src = subprocess.run(["git", "-C", ROOT, "show", f"{REF}:brain/plastic_cortex.py"], capture_output=True, text=True,
                             check=True).stdout
    except Exception:
        pytest.skip(f"{REF} not available")
    with tempfile.TemporaryDirectory(prefix="ref_tb_") as tmp:
        path = os.path.join(tmp, "_ref_plastic_tb_test.py")
        with open(path, "w") as fh:
            fh.write(src)
        spec = importlib.util.spec_from_file_location("brain._ref_plastic_tb_test", path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def cortex01():
    from brain.cortex import Cortex, resolve_model
    try:
        path = resolve_model("0.1b")
    except Exception:
        pytest.skip("no 0.1B cortex")
    if not os.path.exists(path):
        pytest.skip("no 0.1B cortex")
    return Cortex(model_path=path, device="cpu")


def _plastic(cortex, cls=PlasticCortex):
    torch.manual_seed(0)
    return cls(cortex, rank=4)


def _rand_bank(pl, scale=0.05, seed=1):
    g = torch.Generator().manual_seed(seed)
    return {str(i): scale * torch.randn(pl.H, pl.N, pl.N, generator=g) for i in range(pl.L)}


def test_off_is_byte_identical_logits_state_grads(cortex01):
    ref = _ref_plastic_module()
    ids = torch.tensor(cortex01.pipe.encode("User: my cat is called Pixel.\n\nAssistant:"))
    outs = []
    for cls in (ref.PlasticCortex, PlasticCortex):
        pl = _plastic(cortex01, cls)
        for p in pl.B_v.values():   # make the adapters non-trivial so the grads are not all zero
            torch.nn.init.normal_(p, std=0.01)
        assert getattr(pl, "bank", None) is None
        logits, st = pl(ids)
        loss = torch.log_softmax(logits[:-1], -1).gather(1, ids[1:, None]).mean()
        loss.backward()
        outs.append((logits.detach(), [s.detach() for s in st], {k: p.grad.clone() for k, p in pl.B_v.items()}, {k: p.grad.clone() for k, p in pl.A_k.items()}))
    (l0, s0, gb0, ga0), (l1, s1, gb1, ga1) = outs
    assert torch.equal(l0, l1)
    assert all(torch.equal(a, b) for a, b in zip(s0, s1))
    assert all(torch.equal(gb0[k], gb1[k]) for k in gb0) and all(torch.equal(ga0[k], ga1[k]) for k in ga0)


def test_zero_bank_any_gain_is_equal(cortex01):
    pl = _plastic(cortex01)
    ids = torch.tensor(cortex01.pipe.encode("User: I drive a red Volvo.\n\nAssistant:"))
    l0, s0 = pl(ids)
    zero = {str(i): torch.zeros(pl.H, pl.N, pl.N) for i in range(pl.L)}
    for g in (0.5, 3.0):
        TB.install(pl, zero, g)
        l1, s1 = pl(ids)
        assert torch.equal(l0, l1) and all(torch.equal(a, b) for a, b in zip(s0, s1))
    TB.install(pl, None)
    assert pl.bank is None and pl.bank_gain is None
    # a nonzero bank with gain 0 is also exact
    TB.install(pl, _rand_bank(pl), 0.0)
    l2, _ = pl(ids)
    assert torch.equal(l0, l2)


def test_bank_changes_reply_only_through_tmix(cortex01):
    pl = _plastic(cortex01)
    ids = torch.tensor(cortex01.pipe.encode("User: hello there\n\nAssistant:"))
    l0, _ = pl(ids)
    c0, _ = cortex01.read("User: hello there\n\nAssistant:")
    TB.install(pl, _rand_bank(pl), 1.0)
    l1, _ = pl(ids)
    c1, _ = cortex01.read("User: hello there\n\nAssistant:")   # the speaking path (rwkv package) never sees the bank
    assert not torch.equal(l0, l1)
    assert torch.equal(c0, c1)
    assert pl.bank_gain.shape == (pl.L,)
    # the bank is one more read term, not state: per-layer gain 0 on every layer but one changes less than all layers
    g = torch.zeros(pl.L); g[3] = 1.0
    TB.install(pl, _rand_bank(pl), g)
    l2, _ = pl(ids)
    assert not torch.equal(l0, l2)
    assert (l2 - l0).abs().mean() < (l1 - l0).abs().mean()   # one layer's bank moves the logits less than all layers'


def _toy(pl, n_eps=5, seed=0):
    g = torch.Generator().manual_seed(seed)
    deltas = [{str(i): torch.randn(pl.H, pl.N, pl.N, generator=g) for i in range(pl.L)} for _ in range(n_eps)]
    mu = {str(i): 0.1 * torch.randn(pl.H, pl.N, pl.N, generator=g) for i in range(pl.L)}
    budget = {str(i): 1.0 + torch.rand(pl.H, generator=g) for i in range(pl.L)}
    return deltas, mu, budget


def test_built_bank_has_per_head_norm_rho_times_budget(cortex01):
    pl = _plastic(cortex01)
    deltas, mu, budget = _toy(pl)
    for rho in (1.0, 0.5):
        B = TB.build_w1(deltas, [1.0] * 5, mu, budget, rho)
        for k in B:
            assert torch.allclose(B[k].flatten(1).norm(dim=1), rho * budget[k], atol=1e-5)
    # streaming form is the same bank
    s = {k: sum(d[k] for d in deltas) for k in mu}
    B2 = TB.bank_from_sum(s, 5.0, mu, budget, 1.0)
    B1 = TB.build_w1(deltas, [1.0] * 5, mu, budget, 1.0)
    assert all(torch.allclose(B1[k], B2[k], atol=1e-5) for k in B1)


def test_rebuild_idempotent_and_adding_never_raises_norm(cortex01):
    pl = _plastic(cortex01)
    deltas, mu, budget = _toy(pl, 6)
    a = TB.build_w1(deltas[:4], [1.0] * 4, mu, budget)
    b = TB.build_w1(deltas[:4], [1.0] * 4, mu, budget)
    assert all(torch.equal(a[k], b[k]) for k in a)
    c = TB.build_w1(deltas, [1.0] * 6, mu, budget)
    for k in a:
        assert (c[k].flatten(1).norm(dim=1) <= a[k].flatten(1).norm(dim=1) + 1e-5).all()
    # no episodes at all -> an empty (zero) bank, never NaN
    z = TB.build_w1([], [], mu, budget)
    assert all(torch.equal(z[k], torch.zeros_like(z[k])) for k in z)


def test_self_superseded_silent_weights_are_zero(cortex01):
    from brain.hippocampus import Episode
    mk = lambda **kw: Episode(text="User: x", delta=[None], key=torch.zeros(1), **kw)
    eps = [mk(strength=1.0), mk(strength=1.0, source="self"), mk(strength=1.0, silent=True), mk(strength=0.5)]
    w = TB.episode_weights(eps)
    assert w[1] == 0.0 and w[2] == 0.0 and w[0] > 0 and 0 < w[3] < w[0]
    pl = _plastic(cortex01)
    deltas, mu, budget = _toy(pl, 4)
    full = TB.build_w1(deltas, w, mu, budget)
    only = TB.build_w1([deltas[0], deltas[3]], [w[0], w[3]], mu, budget)
    assert all(torch.allclose(full[k], only[k], atol=1e-6) for k in full)


def test_from_hippocampus_and_episode_delta(cortex01):
    from brain.hippocampus import Hippocampus
    pl = _plastic(cortex01)
    hc = Hippocampus()
    base = cortex01.read("User: hello\n\n")[1]
    hc.store(cortex01, base, "My cat is called Pixel.")
    hc.store(cortex01, base, "I drive a red Volvo.")
    hc.episodes[1].source = "self"
    mu = {k: torch.zeros(pl.H, pl.N, pl.N) for k in map(str, range(pl.L))}
    budget = {k: torch.ones(pl.H) for k in mu}
    B = TB.from_hippocampus(hc, cortex01, mu, budget)
    assert all(torch.allclose(B[k].flatten(1).norm(dim=1), torch.ones(pl.H), atol=1e-5) for k in B)
    # episode_delta through the Cortex path equals the stored (fp16) delta
    d = TB.episode_delta(cortex01, "My cat is called Pixel.", base)
    st = TB.delta_from_episode(hc.episodes[0])
    for k in d:
        assert torch.allclose(d[k], st[k], atol=2e-3 * max(1.0, d[k].abs().max().item()))
    # and through the PlasticCortex path (same cortex, adapters zero) it agrees with the Cortex path
    dp = TB.episode_delta(pl, "My cat is called Pixel.", base)
    for k in d:
        assert torch.allclose(d[k], dp[k], atol=1e-2 * max(1.0, d[k].abs().max().item()))


def test_off_is_byte_identical_non_hoisted(cortex01, monkeypatch):
    """Same as the off-identity test, with BRAIN_HOIST_TMIX=0 (the original per-token loop): bank None and kv_tap None change nothing."""
    ref = _ref_plastic_module()
    monkeypatch.setattr(ref.PlasticCortex, "hoist_tmix", False)
    monkeypatch.setattr(PlasticCortex, "hoist_tmix", False)
    ids = torch.tensor(cortex01.pipe.encode("User: my cat is called Pixel.\n\nAssistant:"))
    outs = []
    for cls in (ref.PlasticCortex, PlasticCortex):
        pl = _plastic(cortex01, cls)
        assert getattr(pl, "bank", None) is None and getattr(pl, "kv_tap", None) is None
        for p in pl.B_v.values():
            torch.nn.init.normal_(p, std=0.01)
        logits, st = pl(ids)
        torch.log_softmax(logits[:-1], -1).gather(1, ids[1:, None]).mean().backward()
        outs.append((logits.detach(), [s.detach() for s in st], {k: p.grad.clone() for k, p in pl.B_v.items()}))
    (l0, s0, g0), (l1, s1, g1) = outs
    assert torch.equal(l0, l1) and all(torch.equal(a, b) for a, b in zip(s0, s1)) and all(torch.equal(g0[k], g1[k]) for k in g0)


def test_kv_tap_is_read_only_and_w2_replay(cortex01):
    pl = _plastic(cortex01)
    ids = torch.tensor(cortex01.pipe.encode("User: I drive a red Volvo.\n\n"))
    l0, s0 = pl(ids)
    pl.kv_tap = []
    l1, s1 = pl(ids)
    assert len(pl.kv_tap) == pl.L and torch.equal(l0, l1) and all(torch.equal(a, b) for a, b in zip(s0, s1))   # the tap changes nothing
    pl.kv_tap = None
    # W2: with decay 1 and an empty B the replay of a short text equals the cortex's own matrix state when w is forced to 1 only
    # for the delta rule; here we check the properties the bars rely on: deterministic, input B untouched, order matters (overwrite)
    a = TB.replay_text(pl, "I drive a red Volvo.")
    a2 = TB.replay_text(pl, "I drive a red Volvo.")
    assert all(torch.equal(a[k], a2[k]) for k in a) and pl.kv_tap is None
    B0 = {k: v.clone() for k, v in a.items()}
    b = TB.replay_text(pl, "I moved to Lisbon last spring.", a)
    assert all(torch.equal(a[k], B0[k]) for k in a)                      # input not modified
    assert any(not torch.equal(b[k], a[k]) for k in a)
    c = TB.replay_text(pl, "I moved to Lisbon last spring.")
    ab = TB.replay_text(pl, "I drive a red Volvo.", c)
    assert any(not torch.allclose(b[k], ab[k]) for k in b)               # later telling is not interchangeable with earlier
    assert all(torch.isfinite(v).all() for v in b.values())


def test_w2_bank_norm_and_zero(cortex01):
    pl = _plastic(cortex01)
    raw = TB.replay_text(pl, "My sister runs a bakery.")
    mu = TB.common_mode_w2(pl, ["It was a long day.", "We went out to eat."])
    budget = {str(i): 1.0 + torch.rand(pl.H) for i in range(pl.L)}
    B = TB.bank_w2(raw, mu, budget, 0.5)
    for k in B:
        assert torch.allclose(B[k].flatten(1).norm(dim=1), 0.5 * budget[k], atol=1e-4)
    Z = TB.bank_w2(mu, mu, budget, 1.0)   # raw == mu -> zero bank, any gain exact
    assert all(float(v.abs().max()) == 0.0 for v in Z.values())
