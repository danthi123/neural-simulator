# Capability: Episodic recall
# Record: brain/research r1_voice2 (HAB, habit-relative read-out, CA1-comparator mouth), 12-23 _scratch_ll round
# Expected-fail: none (mechanics only: OFF byte-identity vs the previous commit, zero episode delta == OFF, engagement on
# lived-winner question turns, scope, gain restore after an exception, decode cost logged)
"""Brain(habit_mismatch=kappa) (r1_voice2, declared scaffold, default None) on the stub cortex (CPU, no model weights).

OFF (absent / None): replies, info, episodes, saved home, state and RNG equal the previous commit's, with and without the
default-stack parts. ON: lived-winner question turns carry info["habit"]; tellings, permanent winners, abstentions: none. With
the episode's delta zeroed (H1 == H0) the reply is byte-equal to OFF. The streams' gain settings are restored after an
exception.
"""
import time

import pytest
import torch

import brain.brain as bb
import brain.habit_mouth as HM
import brain.recall_choice as RC
from brain.brain import Brain
from brain.tests import test_recall_sup as TS

PREV = "1d121329c"   # the commit before habit_mismatch (pinned: OFF stays a comparison with old code)
NOBLEND = {"recall_choice": "hwq_led", "recall_led_gain": 0.5, "inner_recollection": False}


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    TS.life.use_split("dev")
    monkeypatch.setattr(RC, "LAYER", TS.LAYER)
    yield
    TS.life.use_split("dev")
    TS.clock.set(None)


@pytest.mark.parametrize("kw,new_kw", [
    ({}, {}), ({}, {"habit_mismatch": None}), ({"recall_choice": None}, {"recall_choice": None}),
    (TS.STACK, TS.STACK), (TS.STACK, {**TS.STACK, "habit_mismatch": None}), (NOBLEND, {**NOBLEND, "habit_mismatch": None})])
def test_off_byte_identical_to_prev(tmp_path, monkeypatch, kw, new_kw):
    TS.PREV = PREV
    ref = TS._ref_module("brain/brain.py", "brain")
    ref_rc = TS._ref_module("brain/recall_choice.py", "recall_choice")
    r_ref = TS._live(ref, ref_rc, str(tmp_path / "ref"), monkeypatch, **kw)
    r_new = TS._live(bb, RC, str(tmp_path / "new"), monkeypatch, **new_kw)
    assert r_ref[0] == r_new[0]
    assert all("habit" not in i for _, i in r_new[0])
    assert r_ref[1] == r_new[1]
    assert r_ref[2] == r_new[2]
    assert all(torch.equal(a, b) for a, b in zip(r_ref[3], r_new[3]))
    assert torch.equal(r_ref[4], r_new[4])


def test_check_values():
    assert HM.check(None) is None and HM.check(False) is None
    assert HM.check(True) == 1.0 and HM.check(2) == 2.0 and HM.check(0.5) == 0.5
    for bad in (0, -1.0, "a", {"k": 1}):
        with pytest.raises(ValueError):
            HM.check(bad)


def test_needs_the_led_stack(tmp_path):
    for kw in ({"recall_choice": None, "recall_led_gain": None, "inner_recollection": False},
               {"recall_choice": "hwq_led", "recall_led_gain": None, "inner_recollection": False}):
        with pytest.raises(ValueError):
            Brain(str(tmp_path / "h"), cortex=TS.SampleStub(), **TS.KW, habit_mismatch=1.0, **kw)


def test_full_gain_restores_on_exception():
    class P:
        expr_gain = 0.5

    class C:
        plastic = P()
        consolidated_on = False
    c = C()
    with pytest.raises(RuntimeError):
        with HM.full_gain(c):
            assert c.consolidated_on is True and c.plastic.expr_gain is None
            raise RuntimeError("boom")
    assert c.consolidated_on is False and c.plastic.expr_gain == 0.5


def test_pair_speak_empty_is_plain_loop_and_zero_contrast_is_noop():
    cx = TS.SampleStub()
    lg, st = cx.read("User: hi\n\nAssistant:", None)
    torch.manual_seed(3)
    a = HM.pair_speak(cx, lg, st, [], max_tokens=12)
    torch.manual_seed(3)
    b = cx.speak(lg, st, max_tokens=12)
    assert a[0] == b[0]
    z = (lg, st)
    pair = HM.Pair("habit", 1.0, z, z, cx.forward, cx.forward)
    torch.manual_seed(3)
    c = HM.pair_speak(cx, lg, st, [pair], max_tokens=12)
    assert c[0] == b[0]


def _life(tmp_path, monkeypatch, tag, zero=False, **kw):
    """DAY1 / night / DAY2 on the stub; every hear's wall time and info returned; z0 alternated so lived winners occur."""
    monkeypatch.setattr(bb, "replay_into_cortex", lambda *a, **k: [(1.0, 0.0)] * k["steps"])
    monkeypatch.setattr(bb.Brain, "_plastic", TS._stub_plastic_of)
    TS._ticks()
    torch.manual_seed(0)
    b = Brain(str(tmp_path / tag), cortex=TS.SampleStub(), **TS.KW, reply_monitor=1, **kw)
    if zero:
        monkeypatch.setattr(b.hippocampus, "reinstate", lambda cortex, state, ep: [x.clone() for x in state])
    out = []
    for k, t in enumerate(TS.DAY1 + [None] + TS.DAY2 + ["What car do I drive?", "Who is my sister?"]):
        if t is None:
            b.save()
            b.sleep()
            b.save()
            continue
        if b._rc is not None:
            b._rc.z0 = TS.LO_Z0 if k % 3 else TS.HI_Z0
        t0 = time.perf_counter()
        r, i = b.hear(t)
        out.append((t, r, i, time.perf_counter() - t0))
    return b, out


@pytest.mark.parametrize("stack", [TS.STACK, NOBLEND], ids=["blend", "noblend"])
def test_on_engages_only_on_lived_winner_questions(tmp_path, monkeypatch, stack):
    b, out = _life(tmp_path, monkeypatch, "on", habit_mismatch=1.0, **stack)
    hab = [(t, i) for t, r, i, _ in out if "habit" in i]
    assert hab, "ON never engaged"
    assert len(b.habit_log) == len(hab)
    for t, i in hab:
        assert t.endswith("?")
        assert i["recall_choice"]["took"] == "lived"
        assert i["habit"]["applied"] is True and i["habit"]["kappa"] == 1.0 and i["habit"]["steps"] >= 0
    # outside the scope nothing is recorded: tellings, abstentions, permanent winners
    for t, r, i, _ in out:
        if not t.endswith("?") or i.get("recall_choice", {}).get("took") != "lived":
            assert "habit" not in i
    assert b.cortex.consolidated_on is True and b.cortex.plastic.expr_gain is None
    assert "speak" not in b.cortex.__dict__


@pytest.mark.parametrize("stack", [TS.STACK, NOBLEND], ids=["blend", "noblend"])
def test_zero_delta_reply_equals_off(tmp_path, monkeypatch, stack):
    _, off = _life(tmp_path, monkeypatch, "off", zero=True, **stack)
    _, on = _life(tmp_path, monkeypatch, "on0", zero=True, habit_mismatch=1.0, **stack)
    assert [(t, r) for t, r, _, _ in off] == [(t, r) for t, r, _, _ in on]


def test_on_changes_a_reply_or_flip_record_and_logs_cost(tmp_path, monkeypatch):
    _, off = _life(tmp_path, monkeypatch, "off", **NOBLEND)
    b, on = _life(tmp_path, monkeypatch, "on", habit_mismatch=2.0, **NOBLEND)
    hab = [(r_off, r_on, i, dt_on, dt_off) for (t, r_off, _, dt_off), (_, r_on, i, dt_on) in zip(off, on) if "habit" in i]
    assert hab
    print("habit decode cost (s, on vs off) per engaged turn:", [(round(a, 3), round(b_, 3)) for *_, a, b_ in hab])
    assert any(i["habit"]["flips"] > 0 or ro != rf for rf, ro, i, *_ in hab), "kappa 2 moved neither a reply nor an argmax"
