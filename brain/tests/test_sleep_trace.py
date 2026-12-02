# Capability: Lifelong learning
# Record: brain/research/2026-12-02-night-trace.md (within-night drift measurement)
# Expected-fail: none (mechanics only: the trace is read-only, draws no RNG, records the right steps)
"""sleep(trace=...) and Brain(sleep_trace=...) on the differentiable stub plastic of test_keep_bank."""
import pytest
import torch

from brain.tests.test_keep_bank import SampStub, _brain, small  # noqa: F401  (fixture)


def _run_loop(trace=None, steps=12):
    from brain.sleep import sleep
    from brain.tests.test_keep_bank import DiffPlastic
    from brain.tests.test_use_scale import _fake_plastic
    torch.manual_seed(5)
    p = _fake_plastic(SampStub())
    p.__class__ = DiffPlastic
    eps = [("User: My cat is called Pixel.\n\n", 1.0), ("User: I drive a red Volvo.\n\n", 0.5)]
    losses = sleep(p, [torch.zeros(1)], eps, ["Hello there.\n\n"], steps=steps, lr=1e-2, kl_weight=3.0, seed=1,
                   trace=trace)
    return losses, {k: v.detach().clone() for k, v in p.state_dict().items()}, p


def test_trace_is_read_only_and_records_steps():
    l0, s0, _ = _run_loop()
    out2 = {}
    l1, s1, p = _run_loop(trace=((0, 4, 8), lambda: {"x": 1.0}, out2))
    assert l1 == l0
    assert all(torch.equal(s0[k], s1[k]) for k in s0)
    assert [x["step"] for x in out2["points"]] == [0, 4, 8, 12]
    assert len(out2["upd"]) == 12 and all(u > 0 for u in out2["upd"])
    assert p.enabled


def test_brain_sleep_trace_records_and_off_is_unchanged(tmp_path, small, monkeypatch):
    import brain.eval.life_langguard as lg
    monkeypatch.setattr(lg, "measure", lambda cortex, base, texts=None: {"kl": 0.5 if texts is None else 0.1})
    a = _brain(str(tmp_path / "a"))
    la = a.sleep(steps=10)
    assert a.last_sleep_trace is None
    b = _brain(str(tmp_path / "b"), sleep_trace=(0, 5))
    lb = b.sleep(steps=10)
    assert la == lb
    t = b.last_sleep_trace
    assert t["night"] == 1 and t["steps"] == 10
    assert [x["step"] for x in t["points"]] == [0, 5, 10]
    assert t["points"][0]["heldout_kl"] == 0.5 and t["points"][0]["keep_kl"] == 0.1 and "adapter_norm" in t["points"][0]
    assert len(t["upd"]) == 10


def test_bad_trace_raises(tmp_path, small):
    with pytest.raises(ValueError):
        _brain(str(tmp_path / "a"), sleep_trace=())
    with pytest.raises(ValueError):
        _brain(str(tmp_path / "b"), sleep_trace=(-1,))
