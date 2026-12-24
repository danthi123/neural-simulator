# Capability: Episodic recall (sibling commitments, never-told questions, update fallbacks)
# Record: _scratch_ll/RECORD_AUDIT.md F1/F2/F3; r2_math1 (SEQ-k) candidate, 12-23
# Expected-fail: none (mechanics only: OFF byte-identical vs the previous commit, k=1 equals the default, ON engages
# and changes the reinstated state / a recorded field, order is by creation, the separator is read by the birth cortex)
"""Brain(recall_seq_k=k) (r2_math1) on the stub cortex + a tiny plastic stand-in (CPU, no model weights)."""
import torch
import pytest

import brain.brain as bb
import brain.recall_choice as RC
import brain.seq_reinstate as SQ
from types import SimpleNamespace
from brain import clock
from brain.brain import Brain
from brain.tests.test_brain_key_switch import KW, StubCortex
from brain.tests.test_inner_recollection import SampleStub
import brain.tests.test_recall_sup as TS
from brain.tests.test_recall_sup import (STACK, _clean, _live, _ref_module, _fake_night, _ticks, DAY1, DAY2)  # noqa: F401

TS.PREV = "1af3c0527"   # the commit before recall_seq_k (pinned: OFF compares with the old code)


def _strip_seq(out):
    res = []
    for r, i in out:
        i = {k: v for k, v in i.items() if k != "seq"}
        if i.get("recall_choice"):
            i["recall_choice"] = {k: v for k, v in i["recall_choice"].items() if k not in ("seq", "seq_ranked")}
        res.append((r, i))
    return res


@pytest.mark.parametrize("kw,new_kw", [
    ({}, {}), ({}, {"recall_seq_k": None}), ({"recall_choice": None}, {"recall_choice": None}),
    ({"recall_choice": None}, {"recall_choice": None, "recall_seq_k": None}),
    (STACK, STACK), (STACK, {**STACK, "recall_seq_k": None})])
def test_off_byte_identical_to_prev(tmp_path, monkeypatch, kw, new_kw):
    ref = _ref_module("brain/brain.py", "brain")
    ref_rc = _ref_module("brain/recall_choice.py", "recall_choice")
    r_ref = _live(ref, ref_rc, str(tmp_path / "ref"), monkeypatch, **kw)
    r_new = _live(bb, RC, str(tmp_path / "new"), monkeypatch, **new_kw)
    assert r_ref[0] == r_new[0]
    assert r_ref[1] == r_new[1]
    assert r_ref[2] == r_new[2]
    assert all(torch.equal(a, b) for a, b in zip(r_ref[3], r_new[3]))
    assert torch.equal(r_ref[4], r_new[4])
    assert not any("seq" in i for _, i in r_new[0])


def test_needs_hwq_led(tmp_path):
    for rc in (None, "hwq"):
        with pytest.raises(ValueError, match="recall_seq_k needs"):
            Brain(str(tmp_path / f"x{rc}"), cortex=StubCortex(), **KW, recall_choice=rc, recall_led_gain=None,
                  inner_recollection=None, recall_seq_k=3)
    with pytest.raises(ValueError, match="recall_seq_k must"):
        Brain(str(tmp_path / "y"), cortex=StubCortex(), **KW, recall_seq_k=0)


def test_k1_equals_default(tmp_path, monkeypatch):
    base = _live(bb, RC, str(tmp_path / "a"), monkeypatch, **STACK)
    one = _live(bb, RC, str(tmp_path / "b"), monkeypatch, **STACK, recall_seq_k=1)
    assert _strip_seq(base[0]) == _strip_seq(one[0])
    assert all(torch.equal(a, b) for a, b in zip(base[3], one[3]))
    assert torch.equal(base[4], one[4])
    seqs = [i["seq"] for _, i in one[0] if "seq" in i]
    assert seqs and all(len(s["members"]) == 1 and s["seps"] == 0 for s in seqs)


def test_on_engages(tmp_path, monkeypatch):
    base = _live(bb, RC, str(tmp_path / "a"), monkeypatch, **STACK)
    on = _live(bb, RC, str(tmp_path / "b"), monkeypatch, **STACK, recall_seq_k=3)
    seqs = [i["seq"] for _, i in on[0] if "seq" in i]
    assert seqs and any(len(s["members"]) == 3 and s["seps"] == 2 for s in seqs)
    for s in seqs:
        assert s["members"] == sorted(s["members"])           # stored order, newest last
    assert any(i["recall_choice"].get("seq_ranked") for _, i in on[0] if i.get("recall_choice"))
    assert not any("seq_ranked" in i["recall_choice"] for _, i in base[0] if i.get("recall_choice"))
    # the reinstated state differs, so a recorded field of the composed turns differs from the single-trace run
    assert _strip_seq(base[0]) != _strip_seq(on[0]) or not all(torch.equal(a, b) for a, b in zip(base[3], on[3]))


def test_members_order_and_permanent():
    eps = [SimpleNamespace(permanent=p) for p in (True, False, False, False, False)]
    assert SQ.members(eps, eps[3], [4, 0, 1, 3, 2], 3) == [1, 3, 4]       # permanent 0 never joins
    assert SQ.members(eps, eps[2], [], 3) == [2]
    assert SQ.members(eps, eps[2], [1, 2, 3], 1) == [2]


def test_compose_separator_by_birth_cortex():
    calls = []

    class Raw:
        def read(self, text, state):
            calls.append(text)
            return None, [s + 1000.0 for s in state]

    class Hip:
        def reinstate(self, cortex, state, ep):
            return [s + ep for s in state]

    out = SQ.compose(Raw(), Hip(), [torch.zeros(1)], [1.0, 2.0, 3.0])
    assert calls == ["\n\n", "\n\n"]
    assert float(out[0]) == 6.0 + 2000.0
    assert float(SQ.compose(Raw(), Hip(), [torch.zeros(1)], [5.0])[0]) == 5.0 and len(calls) == 2   # k=1: no read
    st = [torch.zeros(1)]
    SQ.compose(Raw(), Hip(), st, [1.0, 2.0])
    assert float(st[0]) == 0.0                                            # never mutates the given state
