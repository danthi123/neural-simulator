# Capability: Voice and identity (sleep confined to the listening stream)
# Record: brain/research/2026-12-24-hsw-heard-stream-write.md (HSW, bio1_HSW)
# Expected-fail: none (mechanics on the real 0.1B cortex, CPU)
"""Brain(sleep_write_stream=None | "heard") (switch, default None).

(1) None is byte-identical to the switch not passed (adapter tensors, replies, episodes) and builds no record;
(2) the mask path is exact: expr_gain = all-ones tensor == unmasked forward, expr_gain = zeros == adapters off;
(3) "heard" night fires (record: masked steps, grad norm > 0), adapters move, the wake reads the heard turn with the
    slept terms on and the reply with them off (info["hsw"], expr_gain None afterwards);
(4) the frozen-suffix loss has no gradient path except through the heard prefix: with the heard prefix masked to zero
    the replay-loss gradient on the adapters is exactly zero;
(5) clashes are refused.
Run with --basetemp on disk (/tmp is RAM): pytest brain/tests/test_sleep_write_stream.py --basetemp=_scratch_mn/pytest
"""
import os
import random
import shutil

import numpy as np
import pytest
import torch

from brain import clock
from brain.brain import Brain

T0, T1 = 1_800_000_000.0, 1_800_100_000.0
TELL = ["My cat is called Pixel.", "I drive a red Volvo.", "My sister's name is Marguerite."]
CONV = ["What is my cat called?", "Tell me a short story about a fox who gets lost.", "What car do I drive?",
        "How are you feeling today?", "What is my sister's name?"]
KW = dict(sleep_on_restart=False, sleep_steps=6, sleep_seed=7, inquiry=None)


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


@pytest.fixture(autouse=True)
def clk():
    t = iter(range(10 ** 7))
    clock.set(lambda: T0 + next(t) * 1e-3)
    yield
    clock.set(None)


def _life(root, cortex, **kw):
    shutil.rmtree(root, ignore_errors=True)
    b = Brain(str(root), cortex=cortex, **{**KW, **kw})
    for x in TELL:
        b.hear(x)
    b.sleep()
    return b


def _talk(b, turns=CONV):
    clock.set(lambda: T1)   # a fixed wake clock: the two brains are compared turn for turn
    out = []
    for t in turns:
        torch.manual_seed(0); np.random.seed(0); random.seed(0)
        out.append(b.hear(t))
    return out


def _adapters(b):
    return {k: v.detach().clone() for k, v in b._plastic().state_dict().items()}


def test_off_byte_identical(cortex01, tmp_path):
    _talk(_life(tmp_path / "warm", cortex01))   # the first Brain on a loaded cortex replies differently (warm-up), on HEAD too
    clock.set(lambda: T1)
    a = _life(tmp_path / "a", cortex01)
    ra, sa = _talk(a), _adapters(a)
    b = _life(tmp_path / "b", cortex01, sleep_write_stream=None)
    rb, sb = _talk(b), _adapters(b)
    assert sa.keys() == sb.keys() and all(torch.equal(sa[k], sb[k]) for k in sa)
    assert ra == rb
    assert b.last_write_stream_record is None and a.last_write_stream_record is None
    assert [(e.text, e.strength) for e in a.hippocampus.episodes] == [(e.text, e.strength) for e in b.hippocampus.episodes]
    assert not os.path.exists(tmp_path / "b" / "write_stream_night1.json")


def test_mask_path_exact(cortex01, tmp_path):
    b = _life(tmp_path / "m", cortex01)
    p = b._plastic()
    ids = cortex01.pipe.encode("User: My dog is called Rex and he likes long walks.\n\n")
    dt = p.A_k[str(p.layers[0])].dtype
    with torch.no_grad():
        base, _ = p(ids, None)
        p.expr_gain = torch.ones(len(ids), 1, dtype=dt)
        ones, _ = p(ids, None)
        p.expr_gain = torch.zeros(len(ids), 1, dtype=dt)
        zeros, _ = p(ids, None)
        p.expr_gain = None
        p.enabled = False
        off, _ = p(ids, None)
        p.enabled = True
    assert torch.equal(base, ones)
    assert torch.equal(zeros, off)
    assert not torch.equal(base, off)   # the adapters do something (power)


def test_heard_night_and_wake(cortex01, tmp_path):
    b = _life(tmp_path / "h", cortex01, sleep_write_stream="heard")
    r = b.last_write_stream_record
    assert r and r["night"] == 1 and r["masked_steps"] > 0 and r["steps"] == 6
    assert any(v and v > 0 for v in r["grad_norm"].values())
    assert 0 < r["u_frac_mean"] < 1 and 0 < r["frozen_frac_mean"] < 1
    assert os.path.exists(tmp_path / "h" / "write_stream_night1.json")
    assert b._plastic().adapter_norm() > 0
    reps = _talk(b)
    assert all(isinstance(x[0], str) for x in reps)
    assert all("hsw" in x[1] for x in reps)
    assert b.hsw_wake["replies"] == len(CONV)
    assert b._plastic().expr_gain is None


def test_wake_info_and_reply_off(cortex01, tmp_path):
    b = _life(tmp_path / "w", cortex01, sleep_write_stream="heard")
    seen = []
    p = b._plastic()
    orig = p._forward

    def spy(tokens, state=None):
        seen.append((len(tokens), p.expr_gain))
        return orig(tokens, state)
    p._forward = spy
    b.hear("What is my cat called?")
    gains = [g for n, g in seen]
    assert 0.0 in gains          # the reply frame / tokens ran with the slept terms off
    assert gains[0] is None      # the heard turn first, slept terms on


def test_zero_prefix_gives_no_gradient(cortex01, tmp_path):
    """Loss on the frozen suffix with the heard prefix also masked to zero: no path to the adapters."""
    b = _life(tmp_path / "g", cortex01)
    p = b._plastic()
    ids = cortex01.pipe.encode("User: My dog is called Rex.\n\n")
    base = [s.float() for s in b.base]
    dt = p.A_k[str(p.layers[0])].dtype
    u = 4
    grads = {}
    for name, m_prefix in (("heard", 1.0), ("none", 0.0)):
        for q in p.parameters():
            q.grad = None
        m = torch.zeros(len(ids), 1, dtype=dt)
        m[:u] = m_prefix
        p.expr_gain = m
        try:
            lg, _ = p(ids, base)
        finally:
            p.expr_gain = None
        loss = torch.nn.functional.cross_entropy(lg[u:-1], torch.tensor(ids[u + 1:]))
        loss.backward()
        grads[name] = sum(float(q.grad.norm()) for q in p.parameters() if q.grad is not None)
    assert grads["none"] == 0.0
    assert grads["heard"] > 0.0


def test_clashes(cortex01, tmp_path):
    with pytest.raises(ValueError):
        Brain(str(tmp_path / "c1"), cortex=cortex01, **KW, sleep_write_stream="x")
    with pytest.raises(ValueError):
        Brain(str(tmp_path / "c2"), cortex=cortex01, **KW, heard_gain=0.5)
    with pytest.raises(ValueError):
        Brain(str(tmp_path / "c3"), cortex=cortex01, **KW, sleep_write_stream="heard", expression_mode="damp:0.5")
