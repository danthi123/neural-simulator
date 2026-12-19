# Capability: Episodic recall
# Record: brain/research/2026-12-18-hledg-confirm4-prereg.md (RESULT: PASS; "After a PASS": flip the defaults)
# Expected-fail: none (mechanics only: the 12-18 default-stack flip against the pre-flip commit 34a3f0918)
"""The default-stack flip against the commit before it (PRE_FLIP 34a3f0918), on the sampling stub + a tiny PlasticCortex
(CPU, no model weights), two days around a night:

- explicit OFF (STACK_OFF) today == the pre-flip default, on a cortex named like a 1.5B checkpoint (where today's
  default would be ON) and on a sizeless stub: replies, info, episodes, every saved file, state, RNG.
- the explicit stack today == the explicit stack pre-flip (the flip changed no mechanics of the parts).
- the DEFAULTED stack today == the explicit stack pre-flip at 1.5B, except meta.json, which lacks only the
  inner_recollection key (a defaulted blend is not saved: a reopen resolves the default again).
"""
import importlib.util
import json
import os
import subprocess
import sys

import pytest
import torch

import brain as brain_pkg
import brain.brain as bb
import brain.recall_choice as RC
from brain import clock
from brain.brain import DEFAULT_STACK, STACK_OFF
from brain.tests.test_aew_s0 import _stub_plastic_of
from brain.tests.test_brain_key_switch import KW, ROOT
from brain.tests.test_inner_recollection import SampleStub

PRE_FLIP = "34a3f0918"
SUP_KEYS = ("n_near_lived", "superseded")   # brain/recall_choice.py supersession (record only, 12-19)
T0 = 1_800_000_000.0
DAY1 = ["My cat is called Pixel.", "I drive a red Volvo.", "What is my cat called?", "My sister's name is Marguerite.",
        "What car do I drive?", "Tell me something you find interesting.", "Who is my sister?", "What's your name?"]
DAY2 = ["Now I drive a green Fiat.", "What car do I drive?", "I live in Norwich.", "What is my cat called?",
        "Where do I live?", "Who are you?"]


class Sample15(SampleStub):
    """The sampling stub under a 1.5B checkpoint name (the size the default stack has a row for)."""
    model_name = "rwkv7-stub-1.5b-20261218"


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.setattr(RC, "LAYER", 1)   # the stub has 2 layers (the deployed read is layer 8)
    yield
    clock.set(None)


def _ref_module(rel: str, name: str):
    try:
        src = subprocess.run(["git", "-C", ROOT, "show", f"{PRE_FLIP}:{rel}"], capture_output=True, text=True,
                             check=True).stdout
    except Exception:
        pytest.skip(f"{PRE_FLIP} not available")
    path = os.path.join(ROOT, os.path.dirname(rel), f"_ref_{name}_pf_test.py")
    with open(path, "w") as fh:
        fh.write(src)
    try:
        spec = importlib.util.spec_from_file_location(f"brain._ref_{name}_pf_test", path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
    finally:
        os.remove(path)
    return mod


def _tree(home):
    out = {}
    for root, _, files in os.walk(home):
        for f in files:
            if not f.endswith(".lock"):
                p = os.path.join(root, f)
                out[os.path.relpath(p, home)] = open(p, "rb").read()
    return out


def _live(mod, rcmod, home, cortex_cls, monkeypatch, **kw):
    """Day 1, save + night + save, day 2, save. rcmod: the recall_choice module the Brain imports."""
    monkeypatch.setattr(brain_pkg, "recall_choice", rcmod)
    monkeypatch.setitem(sys.modules, "brain.recall_choice", rcmod)
    monkeypatch.setattr(rcmod, "LAYER", 1)
    monkeypatch.setattr(mod, "replay_into_cortex", lambda *a, **k: [(1.0, 0.0)] * k["steps"])
    monkeypatch.setattr(mod.Brain, "_plastic", _stub_plastic_of)
    t = iter(range(10 ** 7))
    clock.set(lambda: T0 + next(t) * 1e-3)
    torch.manual_seed(0)
    b = mod.Brain(home, cortex=cortex_cls(), **KW, **kw)
    out = []
    try:
        for x in DAY1 + [None] + DAY2:
            if x is None:
                b.save()
                b.sleep()
                b.save()
                continue
            out.append(b.hear(x))
        b.save()
        eps = [(e.text, e.strength, e.uses, e.permanent, e.source, e.silent, e.created, e.last_used)
               for e in b.hippocampus.episodes]
        st = [x.clone() for x in b.state]
        rng = torch.get_rng_state()
    finally:
        b.release()
        clock.set(None)
        monkeypatch.setattr(brain_pkg, "recall_choice", RC)
        monkeypatch.setitem(sys.modules, "brain.recall_choice", RC)
    out = [(r, {k: v for k, v in i.items() if k != "recall_choice_ms"}) for r, i in out]
    if mod is bb:   # 12-19: today's hwq_led record adds the supersession read-out (n_near_lived, superseded); no mechanics
        out = [(r, {**i, "recall_choice": {k: v for k, v in i["recall_choice"].items() if k not in SUP_KEYS}}
                if i.get("recall_choice") else i) for r, i in out]
    return out, eps, _tree(home), st, rng


def _same(a, b, skip_files=()):
    assert a[0] == b[0]                                    # replies and info, turn for turn
    assert a[1] == b[1]                                    # the episode list, field for field
    assert {k: v for k, v in a[2].items() if k not in skip_files} == \
        {k: v for k, v in b[2].items() if k not in skip_files}   # every saved file, byte for byte
    assert all(torch.equal(x, y) for x, y in zip(a[3], b[3]))
    assert torch.equal(a[4], b[4])


@pytest.fixture
def ref():
    return _ref_module("brain/brain.py", "brain"), _ref_module("brain/recall_choice.py", "recall_choice")


@pytest.mark.parametrize("cortex_cls", [Sample15, SampleStub], ids=["1.5b-name", "sizeless"])
def test_explicit_off_is_the_preflip_default(tmp_path, monkeypatch, ref, cortex_cls):
    r_ref = _live(*ref, str(tmp_path / "ref"), cortex_cls, monkeypatch)
    r_new = _live(bb, RC, str(tmp_path / "new"), cortex_cls, monkeypatch, **STACK_OFF)
    _same(r_ref, r_new)
    assert not any("inner_recollection" in i or "recall_choice" in i for _, i in r_new[0])
    assert RC.STATS_FILE not in r_new[2]


def test_explicit_stack_is_the_preflip_explicit_stack(tmp_path, monkeypatch, ref):
    r_ref = _live(*ref, str(tmp_path / "ref"), Sample15, monkeypatch, **DEFAULT_STACK)
    r_new = _live(bb, RC, str(tmp_path / "new"), Sample15, monkeypatch, **DEFAULT_STACK)
    _same(r_ref, r_new)
    assert any(i.get("recall_choice") for _, i in r_new[0]) and all("inner_recollection" in i for _, i in r_new[0])


def test_defaulted_stack_is_the_preflip_explicit_stack_at_15b(tmp_path, monkeypatch, ref):
    r_ref = _live(*ref, str(tmp_path / "ref"), Sample15, monkeypatch, **DEFAULT_STACK)
    r_new = _live(bb, RC, str(tmp_path / "new"), Sample15, monkeypatch)
    _same(r_ref, r_new, skip_files=("meta.json",))
    m_ref, m_new = (json.loads(r[2]["meta.json"]) for r in (r_ref, r_new))
    assert m_ref.pop("inner_recollection") == bb._check_inner_recollection(DEFAULT_STACK["inner_recollection"])
    assert m_ref == m_new and "inner_recollection" not in m_new
