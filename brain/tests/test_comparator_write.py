# Capability: Episodic recall (update / supersession)
# Record: _scratch_ll/RECORD_AUDIT.md F1 (a write that stores only the prediction error against the reinstated old episode)
# Expected-fail: none (mechanics only: OFF byte-identical vs the previous commit, ON engages and changes only the stored
# change, never the key / routing, encode_over with a zero neighbour equals the plain write)
"""Brain(comparator_write=True) (r2_hip1, the CA1 comparator write) on the stub cortex (CPU, no model weights)."""
import importlib.util
import os
import subprocess
import sys

import pytest
import torch

import brain.brain as bb
import brain.eval.life as life
import brain.recall_choice as RC
from brain import clock
from brain.brain import Brain
from brain.tests.test_brain_key_switch import KW, ROOT, StubCortex
from brain.tests.test_recall_sup import DAY1, DAY2, LAYER, STACK, _brain, _idx, _live, _ticks

PREV = "2e1b66788"   # the commit before comparator_write (pinned: OFF compares with the old code)


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    life.use_split("dev")
    monkeypatch.setattr(RC, "LAYER", LAYER)
    yield
    life.use_split("dev")
    clock.set(None)


def _ref_module(rel, name):
    try:
        src = subprocess.run(["git", "-C", ROOT, "show", f"{PREV}:{rel}"], capture_output=True, text=True,
                             check=True).stdout
    except Exception:
        pytest.skip(f"{PREV} not available")
    path = os.path.join(ROOT, os.path.dirname(rel), f"_ref_{name}_cw_test.py")
    with open(path, "w") as fh:
        fh.write(src)
    try:
        spec = importlib.util.spec_from_file_location(f"brain._ref_{name}_cw_test", path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
    finally:
        os.remove(path)
    return mod


@pytest.mark.parametrize("kw,new_kw", [
    ({}, {}), ({}, {"comparator_write": False}), (STACK, STACK), (STACK, {**STACK, "comparator_write": False}),
    ({"recall_choice": None}, {"recall_choice": None, "comparator_write": False})])
def test_off_byte_identical_to_prev(tmp_path, monkeypatch, kw, new_kw):
    ref = _ref_module("brain/brain.py", "brain")
    ref_rc = _ref_module("brain/recall_choice.py", "recall_choice")
    r_ref = _live(ref, ref_rc, str(tmp_path / "ref"), monkeypatch, **kw)
    r_new = _live(bb, RC, str(tmp_path / "new"), monkeypatch, **new_kw)
    assert r_ref[0] == r_new[0]
    assert r_ref[1] == r_new[1]
    assert dict(r_ref[2]) == dict(r_new[2])
    assert all(torch.equal(a, b) for a, b in zip(r_ref[3], r_new[3]))
    assert torch.equal(r_ref[4], r_new[4])


def test_needs_chooser(tmp_path):
    with pytest.raises(ValueError, match="comparator_write needs recall_choice"):
        Brain(str(tmp_path / "x"), cortex=StubCortex(), **KW, recall_choice=None, recall_led_gain=None,
              inner_recollection=None, comparator_write=True)


def _run(home, monkeypatch, on):
    monkeypatch.setattr(RC, "Z0", -1e9)   # every telling reactivates its best neighbour
    kw = {"comparator_write": True} if on else {}
    b = _brain(home, monkeypatch, **kw)   # DAY1, a night, DAY2[:3]; the Fiat telling is DAY2[0]
    return b


def test_on_engages_and_keeps_routing(tmp_path, monkeypatch):
    b0 = _run(str(tmp_path / "off"), monkeypatch, False)
    e0 = list(b0.hippocampus.episodes)
    b0.release()
    clock.set(None)
    b1 = _run(str(tmp_path / "on"), monkeypatch, True)
    try:
        assert b1.comparator_write and len(b1.comparator_log) >= 1
        recs = [r for r in b1.comparator_log if r["idx"] is not None]
        assert recs and all(r["old_text"] and r["norm_ratio"] is not None for r in recs)
        e1 = b1.hippocampus.episodes
        assert [e.text for e in e0] == [e.text for e in e1] or len(e1) >= len(e0)
        n = min(len(e0), len(e1))
        i = _idx(b1, "green Fiat")
        # the first telling after a night has a neighbour; its stored change differs, its key does not
        changed = [j for j in range(n) if not e0[j].permanent and e0[j].delta is not None and e1[j].text == e0[j].text
                   and any(a is not None and not torch.equal(a, b) for a, b in zip(e0[j].delta, e1[j].delta))]
        assert i in changed or changed, "the comparator write changed no stored delta"
        for j in range(n):
            if e0[j].text == e1[j].text:
                assert torch.equal(e0[j].key, e1[j].key)   # routing unchanged
    finally:
        b1.release()


def test_zero_neighbour_equals_plain_write(tmp_path, monkeypatch):
    _ticks()
    torch.manual_seed(0)
    b = Brain(str(tmp_path / "h"), cortex=StubCortex(), **KW)
    try:
        h, cx = b.hippocampus, b.cortex
        z = [None if d is None else torch.zeros_like(d) for d in cx.matrix_delta(b.base, b.base)]
        p = h.store(cx, b.base, "I drive a red Volvo.", speaker="User")
        q = h.store(cx, b.base, "I drive a red Volvo.", speaker="User", encode_over=(z, h.GAIN))
        for a, c in zip(p.delta, q.delta):
            if a is not None:
                assert torch.allclose(a.float(), c.float(), rtol=1e-3, atol=1e-5)
        assert torch.equal(p.key, q.key)
        assert h.last_encode_over["norm_ratio"] == pytest.approx(1.0, abs=1e-3)
    finally:
        b.release()
