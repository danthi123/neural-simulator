# Capability: Question vs telling (the act read that sets recall or store)
# Record: _scratch_sa/GROUND.md + DESIGN.md (9b23bd2d5): host rule = trailing '?' / _REQUEST prefix (brain.py _is_telling)
# Expected-fail: none (mechanics only: OFF byte-identical vs the previous commit; the helpers equal the old expressions on
# the 43 generic texts; ON follows s* and falls back to the host rule on an abstain; the act-read maths on synthetic probs)
"""Brain(act_read="cae") (brain/act_read.py) on the stub cortex (CPU, no model weights). The real read on the 1.5B cortex
is _scratch_sa/step0_cae.py."""
import importlib.util
import json
import os
import subprocess
import sys

import pytest
import torch

import brain as brain_pkg
import brain.act_read as AR
import brain.brain as bb
import brain.eval.life as life
import brain.recall_choice as RC
from brain import clock
from brain.brain import Brain, _is_telling
from brain.tests.test_brain_key_switch import KW, ROOT
from brain.tests.test_inner_recollection import SampleStub
from brain.tests.test_recall_sup import (BLEND_ALWAYS, HI_Z0, LAYER, LO_Z0, STACK, _fake_night, _strip, _ticks, _tree)

PREV = "9b23bd2d5"   # the commit before act_read (pinned: OFF compares with the old code)
TURNS = ["My cat is called Pixel.", "I drive a red Volvo.", "whats my cat called", "remind me what car I drive",
         "My sister's name is Marguerite.", "which of my sisters is it", "What is my cat called?", None,
         "Now I drive a green Fiat.", "what car do I drive", "tell me something you find interesting",
         "what a week it has been", "I live in Norwich.", "where do I live", "Who is my sister?"]


@pytest.fixture(autouse=True)
def _clean():
    life.use_split("dev")
    yield
    life.use_split("dev")
    clock.set(None)


def _ref_module(rel, name):
    try:
        src = subprocess.run(["git", "-C", ROOT, "show", f"{PREV}:{rel}"], capture_output=True, text=True,
                             check=True).stdout
    except Exception:
        pytest.skip(f"{PREV} not available")
    path = os.path.join(ROOT, os.path.dirname(rel), f"_ref_{name}_ar_test.py")
    with open(path, "w") as fh:
        fh.write(src)
    try:
        spec = importlib.util.spec_from_file_location(f"brain._ref_{name}_ar_test", path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
    finally:
        os.remove(path)
    return mod


def _live(mod, rcmod, home, monkeypatch, drop=(), **kw):
    monkeypatch.setattr(brain_pkg, "recall_choice", rcmod)
    monkeypatch.setitem(sys.modules, "brain.recall_choice", rcmod)
    monkeypatch.setattr(rcmod, "LAYER", LAYER)
    _fake_night(monkeypatch, mod)
    _ticks()
    torch.manual_seed(0)
    b = mod.Brain(home, cortex=SampleStub(), **KW, reply_monitor=1, **kw)
    out = []
    for k, t in enumerate(TURNS):
        if t is None:
            b.save()
            b.sleep()
            b.save()
            continue
        if b._rc is not None:
            b._rc.z0 = LO_Z0 if k % 3 else HI_Z0
        out.append(b.hear(t))
    b.save()
    eps = [(e.text, e.strength, e.uses, e.permanent, e.source, e.silent, e.created, e.last_used)
           for e in b.hippocampus.episodes]
    st = [x.clone() for x in b.state]
    rng = torch.get_rng_state()
    b.release()
    clock.set(None)
    monkeypatch.setattr(brain_pkg, "recall_choice", RC)
    monkeypatch.setitem(sys.modules, "brain.recall_choice", RC)
    return _strip(out, drop), eps, _tree(home), st, rng


@pytest.mark.parametrize("kw,new_kw", [
    ({}, {}), ({}, {"act_read": None}), ({"recall_choice": None}, {"recall_choice": None, "act_read": None}),
    (STACK, STACK), (STACK, {**STACK, "act_read": None})])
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
    assert not any("act" in i for _, i in r_new[0])
    if kw.get("recall_choice") == "hwq_led":
        recs = [i["recall_choice"] for _, i in r_new[0] if i.get("recall_choice")]
        assert recs   # the chooser ran on the typed-'?' and request-word turns only (the OFF host rule)


def test_helpers_equal_old_expressions_when_off(tmp_path):
    p = os.path.join(ROOT, "_scratch_sa", "probes_generic.json")
    if not os.path.exists(p):
        pytest.skip("probes_generic.json not present")
    texts = [x["text"] if isinstance(x, dict) else x[2] for x in json.load(open(p))["probes"]]
    assert len(texts) == 43
    b = Brain(str(tmp_path / "h"), cortex=SampleStub(), **KW)
    try:
        for t in texts:
            assert b._turn_tell(t) is _is_telling(t) and b._turn_q(t) is t.endswith("?")
    finally:
        b.release()


class _Reader:
    """A stub act reader: s by text (default 0.5 = abstain)."""

    def __init__(self, table):
        self.table, self.calls = table, 0

    def read(self, text):
        self.calls += 1
        s = self.table.get(text, 0.5)
        return {"s": s, "pos": 0, "decision": AR.decide(s), "last": s, "prod": s}


def test_on_follows_the_read_and_falls_back_on_abstain(tmp_path, monkeypatch):
    _fake_night(monkeypatch)
    _ticks()
    table = {"whats my cat called": 0.9,            # no '?': ASK -> recall mode, not stored
             "My cat is called Pixel.": 0.1,        # TELL
             "What is my cat called?": 0.2,         # typed '?' but read TELL: stored, not asked
             "what a week it has been": 0.5,        # abstain, host rule: starts with a request word -> not telling
             "I live in Norwich.": 0.5}             # abstain, host rule: telling -> stored
    b = Brain(str(tmp_path / "on"), cortex=SampleStub(), **KW, act_read="cae", recall_choice="hwq_led",
              recall_led_gain=0.5, inner_recollection=BLEND_ALWAYS)
    rd = b._act_reader = _Reader(table)
    try:
        _, i = b.hear("My cat is called Pixel.")
        assert i["stored"] is True and i["act"]["decision"] == "tell" and not i["act"]["fell_back"]
        n = len(b.hippocampus.episodes)
        _, i = b.hear("whats my cat called")
        assert i["act"]["decision"] == "ask" and i["stored"] is False and len(b.hippocampus.episodes) == n
        assert i["recall_choice"] is not None          # HWQ ran for a no-'?' question
        _, i = b.hear("What is my cat called?")
        assert i["stored"] is True and i["act"]["decision"] == "tell"
        n = len(b.hippocampus.episodes)
        _, i = b.hear("what a week it has been")
        assert i["act"]["fell_back"] and i["stored"] is False and len(b.hippocampus.episodes) == n
        _, i = b.hear("I live in Norwich.")
        assert i["act"]["fell_back"] and i["stored"] is True
        assert len(b.act_log) == 5 and rd.calls == 5   # one read per turn, cached for the whole turn
        assert b.hippocampus.recall.__defaults__ is not None
    finally:
        b.release()


def test_default_homes_do_not_write_act_files(tmp_path, monkeypatch):
    _fake_night(monkeypatch)
    b = Brain(str(tmp_path / "x"), cortex=SampleStub(), **KW, act_read="cae")
    b._act_reader = _Reader({})
    try:
        b.hear("I live in Norwich.")
        b.save()
    finally:
        b.release()
    assert not any("act" in f for f in _tree(str(tmp_path / "x")))


def test_bad_switch_value_raises(tmp_path):
    with pytest.raises(ValueError, match="act_read"):
        Brain(str(tmp_path / "y"), cortex=SampleStub(), **KW, act_read="probe")


def _P(rows):
    return torch.tensor(rows, dtype=torch.float32)


def test_read_maths_synthetic():
    # [P_?, P_., P_!, P_nl] per position. Closure bar 0.5; last two positions are always candidates.
    ask = _P([[0.0, 0.0, 0.0, 0.0], [0.7, 0.1, 0.0, 0.1], [0.0, 0.0, 0.0, 0.9]])
    r = AR.read_from_probs(ask)
    assert r["decision"] == "ask" and r["pos"] == 1 and r["s"] == pytest.approx(0.875, abs=1e-3)
    tell = _P([[0.0, 0.0, 0.0, 0.0], [0.05, 0.8, 0.0, 0.1], [0.0, 0.0, 0.0, 0.9]])
    assert AR.read_from_probs(tell)["decision"] == "tell"
    mid = _P([[0.0, 0.0, 0.0, 0.0], [0.4, 0.4, 0.0, 0.1], [0.0, 0.0, 0.0, 0.0]])
    assert AR.read_from_probs(mid)["decision"] == "abstain"
    # max over candidates: a question followed by a statement still asks
    both = _P([[0.0, 0.0, 0.0, 0.0], [0.8, 0.1, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0], [0.0, 0.9, 0.0, 0.05]])
    assert AR.read_from_probs(both)["decision"] == "ask"
    assert AR.decide(0.65) == "ask" and AR.decide(0.35) == "tell" and AR.decide(0.5) == "abstain"


def test_decide2_typed_mark_and_one_threshold():
    assert AR.decide2("what is my cat called?", 0.0) == "ask"          # the typed '?' wins over the read
    assert AR.decide2("whats my cat called", AR.THETA2) == "ask"
    assert AR.decide2("whats my cat called", AR.THETA2 - 1e-4) == "tell"
    assert AR.decide2("I live in Norwich.", 0.01) == "tell"             # never abstains


def test_cae2_follows_threshold_and_typed_mark(tmp_path, monkeypatch):
    _fake_night(monkeypatch)
    _ticks()
    b = Brain(str(tmp_path / "c2"), cortex=SampleStub(), **KW, act_read="cae2", recall_choice="hwq_led",
              recall_led_gain=0.5, inner_recollection=BLEND_ALWAYS)

    class _R2:
        calls = 0

        def read2(self, text):
            _R2.calls += 1
            s = {"whats my cat called": 0.9, "My cat is called Pixel.": 0.05}.get(text, 0.5)
            if text.endswith("?"):
                return {"s": None, "pos": -1, "decision": "ask", "typed": True}
            return {"s": s, "pos": 0, "decision": AR.decide2(text, s), "typed": False}
    b._act_reader = _R2()
    try:
        _, i = b.hear("My cat is called Pixel.")
        assert i["stored"] is True and i["act"]["decision"] == "tell"
        n = len(b.hippocampus.episodes)
        _, i = b.hear("whats my cat called")
        assert i["act"]["decision"] == "ask" and i["stored"] is False and len(b.hippocampus.episodes) == n
        assert i["recall_choice"] is not None
        _, i = b.hear("What is my cat called?")
        assert i["act"]["typed"] and i["stored"] is False and len(b.hippocampus.episodes) == n
        assert len(b.act_log) == 3 and _R2.calls == 3
    finally:
        b.release()


def test_decide3_second_read_only_on_cae2_tell():
    t3 = 0.79
    assert AR.decide3("what is it?", 0.0, 0.0, t3) == "ask"            # typed '?'
    assert AR.decide3("whats my cat", AR.THETA2, None, t3) == "ask"    # stage 1 (cae2) ASK needs no second read
    assert AR.decide3("write me a poem", 0.03, t3, t3) == "ask"        # cae2 TELL, r3 at the threshold -> ASK
    assert AR.decide3("write me a poem", 0.03, t3 - 1e-4, t3) == "tell"
    assert AR.decide3("I live in Norwich.", 0.03, 0.99, None) == "tell"   # theta3 None = second read never asks


def test_ack_set_is_declared_and_capped():
    a = AR.ack()
    assert len(a["ack_ids"]) <= 32 and a["variant"].startswith("ack") and len(a["ack_ids"]) == int(a["variant"][3:])
    p = torch.zeros(65536); p[a["ack_ids"][0]] = 0.6
    assert AR.reply_surprise(p, a["ack_ids"]) == pytest.approx(0.4, abs=1e-6)


def test_cae3_follows_second_read_and_off_for_other_modes(tmp_path, monkeypatch):
    _fake_night(monkeypatch)
    _ticks()
    b = Brain(str(tmp_path / "c3"), cortex=SampleStub(), **KW, act_read="cae3", recall_choice="hwq_led",
              recall_led_gain=0.5, inner_recollection=BLEND_ALWAYS)

    class _R3:
        def read3(self, text):
            if text.endswith("?"):
                return {"s": None, "pos": -1, "decision": "ask", "typed": True, "r3": None}
            s, r3 = {"whats my cat called": (0.9, None), "write me a poem": (0.03, 0.95)}.get(text, (0.03, 0.1))
            return {"s": s, "pos": 0, "decision": AR.decide3(text, s, r3, 0.79), "typed": False, "r3": r3}
    b._act_reader = _R3()
    try:
        _, i = b.hear("My cat is called Pixel.")
        assert i["stored"] is True and i["act"]["decision"] == "tell"
        n = len(b.hippocampus.episodes)
        _, i = b.hear("write me a poem")
        assert i["act"]["decision"] == "ask" and i["stored"] is False and len(b.hippocampus.episodes) == n
    finally:
        b.release()
