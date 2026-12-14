# Capability: Episodic recall (expression of the slept synapses)
# Record: brain/research/2026-12-13-hil-0b-prereg.md (Result: KILL; on the same B*-fired rows HIL answers fewer told
#   facts than qlic, attributed to carry-over: turns read at g=0 change the carried state). The reply-only window tests
#   that attribution.
# Expected-fail: none (mechanics on the real 0.1B cortex, CPU)
"""Brain(expression_window="turn" | "reply") (switch, default "turn" = the expression gain's window as before).

(1) the default (unset or "turn" given) is byte-identical (replies, carried state, episodes, info) and "reply" needs an
expression_mode; (2) with "reply" the heard turn is read at full gain: expr_gain is None during the read and the read's
state equals the unset Brain's (while the "turn" window's read differs: the test has power); (3) damp:1.0 + "reply" ==
unset; (4) "reply" + hilfix all-zero licence == the unset Brain with the slept terms off only while the reply is spoken.
mode None byte-identity stays tested by brain/tests/test_expression_mode.py (test_a_*), unchanged.
Run with --basetemp on disk (e.g. --basetemp=_scratch/hilw/pytest): /tmp is RAM on the reference host.
"""
import os
import random
import shutil

import numpy as np
import pytest
import torch

from brain import clock
from brain.brain import Brain, LiveCortex
from brain.plastic_cortex import PlasticCortex

T0, T1 = 1_800_000_000.0, 1_800_100_000.0
TELL = ["My cat is called Pixel.", "I drive a red Volvo.", "My sister's name is Marguerite."]
CONV = ["What is my cat called?", "Tell me a short story about a fox who gets lost.", "What car do I drive?",
        "How are you feeling today?", "What is my sister's name?"]
KW = dict(sleep_on_restart=False, sleep_steps=3, sleep_seed=7, inquiry=None)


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


@pytest.fixture(scope="module")
def slept(cortex01, tmp_path_factory):
    """One lived day (three tellings) + one night."""
    root = tmp_path_factory.mktemp("win_home")
    t = iter(range(10 ** 7))
    clock.set(lambda: T0 + next(t) * 1e-3)
    try:
        b = Brain(str(root / "slept"), cortex=cortex01, **KW)
        for x in TELL:
            b.hear(x)
        b.sleep()
        b.save()
        b.release()
        yield str(root / "slept")
    finally:
        clock.set(None)


@pytest.fixture(autouse=True)
def clk():
    clock.set(lambda: T1)
    yield
    clock.set(None)


def _open(src, dst, cortex, **kw):
    shutil.copytree(src, dst)
    return Brain(str(dst), cortex=cortex, **{**KW, **kw})


def _talk(b, turns=CONV):
    torch.manual_seed(0)
    np.random.seed(0)
    random.seed(0)
    return [b.hear(t) for t in turns]


def _same_state(a, b):
    return len(a) == len(b) and all(torch.equal(x, y) for x, y in zip(a, b))


def _eps(b):
    return [(e.text, e.uses, e.strength, e.last_used) for e in b.hippocampus.episodes]


class ReadTap:
    """LiveCortex.read wrapper: each reply-prompt read's (text, gain at the read, returned state); the prompt is
    "User: <heard>\n\n<asst>" for a heard turn in turns (commit reads of the exchange are not recorded)."""

    def __init__(self, asst, turns=CONV):
        self.o, self.reads = LiveCortex.read, []
        prompts = {f"User: {t}\n\n{asst}" for t in turns}
        tap = self

        def read(cx, text, state=None):
            out = tap.o(cx, text, state)
            if text in prompts:
                p = cx.plastic
                tap.reads.append((text, None if p is None else p.expr_gain, [s.clone() for s in out[1]]))
            return out
        LiveCortex.read = read

    def close(self):
        LiveCortex.read = self.o


# ---------------------------------------------------------------- (1) default byte-identical; argument checks
def test_default_turn_is_byte_identical(slept, cortex01, tmp_path):
    with pytest.raises(ValueError, match="expression_window"):
        _open(slept, tmp_path / "bad", cortex01, expression_mode="damp:0.5", expression_window="read")
    with pytest.raises(ValueError, match="needs expression_mode"):
        _open(slept, tmp_path / "nomode", cortex01, expression_window="reply")
    u0, u1 = _open(slept, tmp_path / "u0", cortex01), _open(slept, tmp_path / "u1", cortex01, expression_window="turn")
    r0, r1 = _talk(u0), _talk(u1)
    assert r0 == r1 and _same_state(u0.state, u1.state) and _eps(u0) == _eps(u1)
    assert u0.expression_window == u1.expression_window == "turn"
    d0 = _open(slept, tmp_path / "d0", cortex01, expression_mode="damp:0.5")
    d1 = _open(slept, tmp_path / "d1", cortex01, expression_mode="damp:0.5", expression_window="turn")
    r0, r1 = _talk(d0), _talk(d1)
    assert r0 == r1 and _same_state(d0.state, d1.state) and _eps(d0) == _eps(d1)   # replies AND info (erm records)
    assert all("window" not in info["erm"] for _, info in r0)
    assert d0.cortex.plastic.expr_gain is None and d1.cortex.plastic.expr_gain is None


# ---------------------------------------------------------------- (2) the heard turn is read at full gain
def test_reply_window_reads_heard_turn_at_full_gain(slept, cortex01, tmp_path):
    taps = {}
    for name, kw in (("unset", {}), ("reply", {"expression_mode": "damp:0.0", "expression_window": "reply"}),
                     ("turn", {"expression_mode": "damp:0.0"})):
        b = _open(slept, tmp_path / name, cortex01, **kw)
        tap = ReadTap(b._asst)
        try:
            b.hear(CONV[0])                              # same pre-turn state in all three: the read is the only step
        finally:
            tap.close()
        taps[name] = tap.reads
    assert len(taps["unset"]) == len(taps["reply"]) == len(taps["turn"]) == 1
    (tu, gu, su), (tr, gr, sr), (tt, gt, st) = taps["unset"][0], taps["reply"][0], taps["turn"][0]
    assert tu == tr == tt and gu is None and gr is None and gt == 0.0
    assert _same_state(su, sr)                           # reply window: the read state == the unset Brain's
    assert not _same_state(su, st)                       # turn window at g 0 reads it differently (power)
    # every later turn too: the reply window never reads a heard turn with a gain set
    b = _open(slept, tmp_path / "reply_all", cortex01, expression_mode="damp:0.0", expression_window="reply")
    tap = ReadTap(b._asst)
    try:
        res = _talk(b)
    finally:
        tap.close()
    assert len(tap.reads) == len(CONV) and all(g is None for _, g, _ in tap.reads)
    assert all(info["erm"]["g"] == 0.0 and info["erm"]["window"] == "reply" for _, info in res)
    assert b.cortex.plastic.expr_gain is None and b.cortex.consolidated_on


# ---------------------------------------------------------------- (3) damp:1.0 + reply == unset
def test_damp_one_reply_equals_unset(slept, cortex01, tmp_path):
    u = _open(slept, tmp_path / "u", cortex01)
    d = _open(slept, tmp_path / "d", cortex01, expression_mode="damp:1.0", expression_window="reply")
    ru, rd = _talk(u), _talk(d)
    assert [r for r, _ in ru] == [r for r, _ in rd]
    assert _same_state(u.state, d.state) and _eps(u) == _eps(d)
    assert all(info["erm"]["g"] == 1.0 for _, info in rd)


# ---------------------------------------------------------------- (4) hilfix all-zero + reply == slept terms off at speak
def test_reply_hilfix_zero_equals_speak_offsite(slept, cortex01, tmp_path):
    z = _open(slept, tmp_path / "z", cortex01, expression_mode="hilfix:0.75:0.0", expression_window="reply",
              expression_shuf_from=[0] * len(CONV))
    rz = _talk(z)
    assert all(info["erm"]["g"] == 0.0 and info["erm"]["fire_fix"] is False for _, info in rz)
    # reference: the unset Brain, its PlasticCortex at enabled=False exactly while LiveCortex.speak runs
    o_speak, o_fwd, win = LiveCortex.speak, PlasticCortex.forward, [False]

    def speak(cx, logits, state, **kw):
        win[0] = True
        try:
            return o_speak(cx, logits, state, **kw)
        finally:
            win[0] = False

    def fwd(p, tokens, state=None):
        if not win[0]:
            return o_fwd(p, tokens, state)
        was = p.enabled
        p.enabled = False
        try:
            return o_fwd(p, tokens, state)
        finally:
            p.enabled = was
    LiveCortex.speak, PlasticCortex.forward = speak, fwd
    try:
        off = _open(slept, tmp_path / "off", cortex01)
        ro = _talk(off)
    finally:
        LiveCortex.speak, PlasticCortex.forward = o_speak, o_fwd
    assert [r for r, _ in rz] == [r for r, _ in ro]
    assert _same_state(z.state, off.state) and _eps(z) == _eps(off)
    # and the turn window (the 0b licence control's window) is a different arm on this fixture
    t = _open(slept, tmp_path / "t", cortex01, expression_mode="hilfix:0.75:0.0",
              expression_shuf_from=[0] * len(CONV))
    _talk(t)
    assert not _same_state(t.state, z.state)
