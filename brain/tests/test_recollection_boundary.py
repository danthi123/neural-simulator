"""Brain(recollection_boundary=...) (switch, default None): G1 of brain/research/2026-12-04-recollection-boundary-confirm-prereg.md.

Off is byte-identical to the Brain before the switch (pinned sha); "plain" engages (a fire speaks from the birth state,
slept off, and re-commits the exchange into the carried state); "guard" takes the native path on a permanent winner; a
cortex size with no B* bar is refused. Runs on the deterministic stand-in cortex."""
import importlib.util
import os
import subprocess
import sys

import pytest
import torch

from brain import recollection
from brain.brain import Brain
from brain.tests.test_brain_key_switch import KW, StubCortex

REF = "8227c9432"   # the confirm prereg commit: the last Brain before the switch
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TALK = ["My cat is called Pixel.", "I drive a red Volvo.", "What is my cat called?", "Tell me about your day.",
        "My sister's name is Marguerite.", "What car do I drive?", "Who is my sister?"]


def _ref_brain():
    try:
        src = subprocess.run(["git", "-C", ROOT, "show", f"{REF}:brain/brain.py"], capture_output=True, text=True,
                             check=True).stdout
    except Exception:
        pytest.skip(f"{REF} not available")
    path = os.path.join(ROOT, "brain", "_ref_brain_rb_for_test.py")
    with open(path, "w") as fh:
        fh.write(src)
    try:
        spec = importlib.util.spec_from_file_location("brain._ref_brain_rb_for_test", path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
    finally:
        os.remove(path)
    return mod


def _talk(b):
    torch.manual_seed(0)
    return [b.hear(t) for t in TALK]


@pytest.fixture
def bar(monkeypatch):
    def set_(v):
        monkeypatch.setitem(recollection.BAR_BY_SIZE, None, v)   # the stub has no model name
    return set_


def test_off_is_byte_identical_to_the_pinned_brain(tmp_path):
    c = StubCortex()
    old = _ref_brain().Brain(str(tmp_path / "old"), cortex=c, **KW)
    new = Brain(str(tmp_path / "new"), cortex=c, **KW)
    assert new.recollection_boundary is None
    r_old, r_new = _talk(old), _talk(new)
    assert r_old == r_new
    assert all(torch.equal(x, y) for x, y in zip(old.state, new.state))
    assert new.recollection_log == []


def test_unfitted_size_is_refused(tmp_path):
    with pytest.raises(ValueError):
        Brain(str(tmp_path / "a"), cortex=StubCortex(), recollection_boundary="plain", **KW)
    with pytest.raises(ValueError):
        Brain(str(tmp_path / "b"), cortex=StubCortex(), recollection_boundary="yes", **KW)


def test_never_firing_bar_only_drops_recall_on_questions(tmp_path, bar):
    bar(float("inf"))
    b = Brain(str(tmp_path / "a"), cortex=StubCortex(), recollection_boundary="plain", **KW)
    out = _talk(b)
    qs = [i for i, t in enumerate(TALK) if t.endswith("?")]
    assert [r["path"] for r in b.recollection_log] == ["bstar"] * len(qs)
    assert not any(r["fire"] for r in b.recollection_log)
    assert all(out[i][1]["recalled"] is None and "boundary" not in out[i][1] for i in qs)


def test_fire_speaks_from_birth_and_recommits_into_the_carried_state(tmp_path, bar):
    bar(-float("inf"))
    b = Brain(str(tmp_path / "a"), cortex=StubCortex(), recollection_boundary="plain", **KW)
    torch.manual_seed(0)
    for t in TALK[:2]:
        b.hear(t)
    carried = [x.clone() for x in b.state]
    recent = list(b._recent_replies)
    seen = {}
    o_read = b.cortex.read

    def spy(text, state=None):
        if text == f"User: What is my cat called?\n\n{b._asst}" and "on" not in seen:   # the reply's read
            seen["on"] = b.cortex.consolidated_on
            seen["state"] = [x.clone() for x in state]
        return o_read(text, state)
    b.cortex.read = spy
    reply, info = b.hear("What is my cat called?")
    b.cortex.read = o_read
    assert info.get("boundary") is True and b.recollection_log[-1]["fire"]
    assert seen["on"] is False                       # the boundary reply is spoken with the slept synapses off
    ep = b.hippocampus.episodes[b.recollection_log[-1]["winner"]]
    birth = b.hippocampus.reinstate(b.cortex, [x.clone() for x in b.base], ep)
    assert all(torch.equal(x, y) for x, y in zip(seen["state"], birth))   # from the birth state + the episode
    assert b.cortex.consolidated_on is True          # restored after the turn
    want = b.commit_exchange("What is my cat called?", reply, carried)
    assert all(torch.equal(x, y) for x, y in zip(b.state, want))           # the carried conversation continues
    assert b._recent_replies == recent + [reply]


def test_guard_takes_the_native_path_on_a_permanent_winner(tmp_path, bar, monkeypatch):
    bar(-float("inf"))
    b = Brain(str(tmp_path / "a"), cortex=StubCortex(), recollection_boundary="guard", **KW)
    monkeypatch.setattr(recollection, "weighted_winner_permanent", lambda *a, **k: True)
    calls = []
    o_recall = b.hippocampus.recall
    b.hippocampus.recall = lambda *a, **k: (calls.append(1), o_recall(*a, **k))[1]
    _, info = b.hear("What is my cat called?")
    assert calls and "boundary" not in info and b.recollection_log[-1] == {"q": "What is my cat called?",
                                                                           "path": "native", "guard": True}
