# Capability: Lifelong learning
# Record: brain/research/2026-12-03-min-snapshot-hold.md (MSH pre-stated read)
# Expected-fail: none (mechanics only: off identity, read-only meter, k* rule, hold loss zero at the snapshot, switch wiring;
#   whether holding learned episodes cuts the late-night rebuild is measured on lives, not here)
"""Brain(sleep_hold=) / sleep(hold=) on the differentiable stub plastic of test_keep_bank."""
import random

import numpy as np
import pytest
import torch

import brain.brain as bb
import brain.sleep as sl
from brain import clock
from brain.brain import Brain
from brain.tests.test_keep_bank import SampStub, _adapters, _brain, small  # noqa: F401  (fixture)
from brain.tests.test_uncoupled import EPS2, _run, _same, _base_sleep_module
import brain.tests.test_uncoupled as tu

METER = [("User: My cat is called Pixel.\n\nAssistant:", " That is a lovely name.\n\n"),
         ("User: I drive a red Volvo.\n\nAssistant:", " Nice car.\n\n")]


def test_off_is_byte_identical_to_pre_msh_sleep(tmp_path, monkeypatch):
    monkeypatch.setattr(tu, "BASE", "b2a8e866")   # the head before MSH
    ref = _base_sleep_module(tmp_path)
    l0, s0, _ = _run(EPS2, mod=ref)
    l1, s1, _ = _run(EPS2)
    l2, s2, _ = _run(EPS2, hold=None)
    assert l0 == l1 == l2 and _same(s0, s1) and _same(s0, s2)


def test_meter_with_nothing_consolidated_is_byte_identical_to_off(monkeypatch):
    """The meter, the k* search and the k*-snapshot scoring are read-only and draw no RNG: with a bar no episode can
    reach, a hold night equals an off night exactly, while the meter did read and k* was searched."""
    monkeypatch.setattr(sl, "HOLD_BAR", 2.0)
    l0, s0, _ = _run(EPS2, steps=80)
    out = {}
    l1, s1, _ = _run(EPS2, steps=80, hold=METER, hold_out=out)
    assert l0 == l1 and _same(s0, s1)
    assert out["reads"] and out["reads"][0][0] == 0 and out["consolidated"] == [] and out["held_steps"] == 0
    assert all(k % sl.HOLD_EVERY == 0 and k <= sl.HOLD_UNTIL for k, _ in out["reads"])


def test_kstar_rule():
    r = lambda *v: [(4 * k, x) for k, x in enumerate(v)]
    assert sl._kstar(r(1.0, 0.8, 0.6, 0.7, 0.9)) == 2
    assert sl._kstar(r(0.5, 0.6, 0.7)) == 0            # the night only raises drift: k* is its start
    assert sl._kstar(r(1.0, 0.9, 0.8, 0.7)) is None    # still falling
    assert sl._kstar(r(1.0, 0.8, 0.9, 0.7, 0.75, 0.8)) == 3   # one higher read is not enough
    assert sl._kstar(r(1.0, 0.8, 0.8, 0.9)) is None     # equal is not higher


def test_hold_loss_is_zero_at_the_snapshot_and_counts_held_steps(monkeypatch):
    """k* forced to the first read (step 0) and every episode consolidated: step 0 replays against a snapshot of the
    same adapters, so its replay term is 0; later steps are held (KL >= 0) and logged."""
    monkeypatch.setattr(sl, "HOLD_BAR", -1.0)
    monkeypatch.setattr(sl, "_kstar", lambda reads: 0)
    out = {}
    l1, _, _ = _run(EPS2, steps=10, hold=METER, hold_out=out)
    assert out["kstar"] == 0 and out["hold_from"] == 0 and out["consolidated"] == [0, 1, 2]
    assert abs(l1[0][0]) < 1e-6 and all(x[0] >= -1e-6 for x in l1)
    assert out["held_steps"] == 10 and out["held_share"] == 1.0 and len(out["match"]) == 3


def test_hold_changes_the_night_when_it_engages(monkeypatch):
    monkeypatch.setattr(sl, "HOLD_BAR", -1.0)
    monkeypatch.setattr(sl, "_kstar", lambda reads: 0)
    _, s0, _ = _run(EPS2, steps=10)
    _, s1, _ = _run(EPS2, steps=10, hold=METER, hold_out={})
    assert not _same(s0, s1)


def test_empty_meter_refused():
    with pytest.raises(ValueError, match="meter"):
        _run(EPS2, hold=[])


def test_brain_switch_validates_records_and_keeps_global_rng(tmp_path, small):
    with pytest.raises(ValueError, match="sleep_hold"):
        _brain(str(tmp_path / "x"), sleep_hold="yes")
    b = _brain(str(tmp_path / "h"), sleep_hold="msh")
    torch.manual_seed(11)
    np.random.seed(11)
    random.seed(11)
    t0, n0, r0 = torch.random.get_rng_state(), np.random.get_state()[1].copy(), random.getstate()
    meter = b._hold_meter(b._night_episodes())
    assert torch.equal(t0, torch.random.get_rng_state()) and (n0 == np.random.get_state()[1]).all()
    assert random.getstate() == r0
    assert len(meter) == 3 and all(p.startswith("User: ") and p.endswith(bb.HOLD_METER_FRAME) for p, _ in meter)
    b.sleep(steps=8)
    r = b.last_hold_record
    assert r["mode"] == "msh" and r["night"] == 1 and r["steps"] == 8 and r["n_meter"] == 3
    assert {"reads", "kstar", "consolidated", "match", "held_steps", "held_share", "permanent"} <= set(r)
    b.save()


def test_brain_off_records_nothing_and_on_changes_nothing_when_unconsolidated(tmp_path, small, monkeypatch):
    monkeypatch.setattr(sl, "HOLD_BAR", 2.0)
    homes = {}
    for name, kw in (("off", {}), ("msh", {"sleep_hold": "msh"})):
        clock.set(lambda: 0.0 + 1e9)
        torch.manual_seed(3)
        b = _brain(str(tmp_path / name), **kw)
        for _ in range(2):
            b.sleep(steps=70)
        assert (b.last_hold_record is None) == (name == "off")
        b.save()
        homes[name] = str(tmp_path / name)
    assert _same(_adapters(homes["off"]), _adapters(homes["msh"]))
