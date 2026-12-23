# Capability: Episodic recall
# Record: brain/research/2026-12-23 r1_hip2 (comparator-driven cholinergic mode switch), _scratch_ll round
# Expected-fail: none (mechanics only: OFF byte-identity vs the previous commit, the contradiction read on a controlled
# surprisal, the veto + re-speak with the slept synapses off, no read without a trace or on a telling or with synapses off)
"""Brain(reply_mismatch) (r1_hip2, declared scaffold, default None) on the stub cortex (CPU, no model weights).

OFF (absent / None): replies, info, episodes, saved home, state and RNG equal the previous commit's, with and without the
default-stack parts. contradiction(): the first word is never scored, a word the trace predicted otherwise is the max rise,
a bare-name reply scores 0. ON: a contradicted question reply is discarded and re-spoken once with the slept synapses
off (info["reply_mismatch"]); an uncontradicted one is kept; tellings, no-trace turns and synapses-off turns read nothing.
"""
import pytest
import torch

import brain.brain as bb
import brain.recall_choice as RC
import brain.reply_mismatch as RM
from brain.brain import Brain, _check_reply_mismatch
from brain.tests import test_recall_sup as TS

PREV = "77c10931d"   # the commit before reply_mismatch (pinned: OFF stays a comparison with old code)


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    TS.life.use_split("dev")
    monkeypatch.setattr(RC, "LAYER", TS.LAYER)
    yield
    TS.life.use_split("dev")
    TS.clock.set(None)


@pytest.mark.parametrize("kw,new_kw", [
    ({}, {}), ({}, {"reply_mismatch": None}), ({"recall_choice": None}, {"recall_choice": None}),
    (TS.STACK, TS.STACK), (TS.STACK, {**TS.STACK, "reply_mismatch": None})])
def test_off_byte_identical_to_prev(tmp_path, monkeypatch, kw, new_kw):
    TS.PREV = PREV
    ref = TS._ref_module("brain/brain.py", "brain")
    ref_rc = TS._ref_module("brain/recall_choice.py", "recall_choice")
    r_ref = TS._live(ref, ref_rc, str(tmp_path / "ref"), monkeypatch, **kw)
    r_new = TS._live(bb, RC, str(tmp_path / "new"), monkeypatch, **new_kw)
    assert r_ref[0] == r_new[0]
    assert all("reply_mismatch" not in i for _, i in r_new[0])
    assert r_ref[1] == r_new[1]
    assert r_ref[2] == r_new[2]
    assert all(torch.equal(a, b) for a, b in zip(r_ref[3], r_new[3]))
    assert torch.equal(r_ref[4], r_new[4])


def test_check_values():
    assert _check_reply_mismatch(None) is None and _check_reply_mismatch(False) is None
    assert _check_reply_mismatch(True) == {"bar": 4.0}
    assert _check_reply_mismatch({"bar": 2}) == {"bar": 2.0}
    for bad in ({"bar": 0}, {"x": 1}, "a"):
        with pytest.raises(ValueError):
            _check_reply_mismatch(bad)


class _Fake:
    """raw cortex stand-in: state is a float 'trace strength'; surprisal of a word is fixed unless the trace predicts it."""
    @staticmethod
    def add_delta(state, delta, gain):
        return state + gain * delta


def _surp(cortex, state, text):
    # words: first, then others; the trace (state > 0) makes 'dog' much more surprising and 'cat' less so
    base = {"My": 1.0, "dog": 2.0, "cat": 2.0, "is": 0.5, "called": 0.5, "Pixel.": 1.0, "Your": 3.0, "Pixel!": 0.1}
    out = []
    for w in text.split():
        n = base.get(w, 1.0)
        if state > 0:
            n += 6.0 if w == "dog" else (-1.5 if w == "cat" else 0.0)
        out.append((w, n))
    return out


def test_contradiction_read():
    k = dict(surprisal=_surp)
    c, w, sup = RM.contradiction(_Fake, 0.0, 1.0, 1.0, "My dog is called Pixel.", **k)
    assert w == "dog" and c == 6.0 and sup == 0.0
    c, w, sup = RM.contradiction(_Fake, 0.0, 1.0, 1.0, "My cat is called Pixel.", **k)
    assert c == 0.0 and sup == 1.5                         # nothing rises; the support is logged only
    c, w, _ = RM.contradiction(_Fake, 0.0, 1.0, 1.0, "Your cat is called Pixel.", **k)
    assert c == 0.0                                        # the first word ('Your' for 'My') is never scored
    assert RM.contradiction(_Fake, 0.0, 1.0, 1.0, "Pixel!", **k) == (0.0, None, 0.0)   # bare name: never vetoed
    assert RM.contradiction(_Fake, 0.0, 1.0, 1.0, "", **k) == (0.0, None, 0.0)


def _brain(tmp_path, monkeypatch, rm):
    monkeypatch.setattr(bb, "replay_into_cortex", lambda *a, **k: [(1.0, 0.0)] * k["steps"])
    monkeypatch.setattr(bb.Brain, "_plastic", TS._stub_plastic_of)
    TS._ticks()
    torch.manual_seed(0)
    return Brain(str(tmp_path / "h"), cortex=TS.SampleStub(), **TS.KW, reply_monitor=1, **TS.STACK, reply_mismatch=rm)


def _run(b, monkeypatch, scores):
    """Play a life; every _say is spied on; RM.contradiction returns scores[call index] (default 0)."""
    calls, reads = [], []
    orig = bb.Brain._say

    def spy(self, text, info, active, on, erm=None):
        calls.append((text, on))
        return orig(self, text, info, active, on, erm)
    monkeypatch.setattr(bb.Brain, "_say", spy)

    def fake(raw, base, delta, gain, reply):
        reads.append(reply)
        return scores(len(reads))
    monkeypatch.setattr(RM, "contradiction", fake)
    out = []
    for k, t in enumerate(TS.DAY1 + [None] + TS.DAY2):
        if t is None:
            b.save(); b.sleep(); b.save()
            continue
        if b._rc is not None:
            b._rc.z0 = TS.LO_Z0 if k % 3 else TS.HI_Z0
        out.append((t, b.hear(t)))
    return out, calls, reads


def test_on_engages_vetoes_and_respeaks_synapses_off(tmp_path, monkeypatch):
    b = _brain(tmp_path, monkeypatch, {"bar": 4.0})
    out, calls, reads = _run(b, monkeypatch, lambda n: (9.0, "dog", 0.0))
    recs = [(t, i["reply_mismatch"]) for t, (r, i) in out if "reply_mismatch" in i]
    assert recs and all(t.endswith("?") for t, _ in recs)          # only question turns are read
    assert len(reads) == len(b.reply_mismatch_log) == len(recs)
    assert all(r["vetoed"] for _, r in recs)
    # every vetoed turn: the draft's _say had the slept synapses on, the re-speak had them off, same text
    hit = 0
    for i, (text, on) in enumerate(calls[:-1]):
        if on and calls[i + 1] == (text, False) and any(text == t for t, _ in recs):
            hit += 1
    assert hit >= 1
    assert all("reply_mismatch" not in i for t, (r, i) in out if not t.endswith("?"))   # tellings: no read


def test_on_keeps_an_uncontradicted_reply(tmp_path, monkeypatch):
    b = _brain(tmp_path, monkeypatch, {"bar": 4.0})
    out, calls, reads = _run(b, monkeypatch, lambda n: (0.5, "cat", 2.0))
    recs = [i["reply_mismatch"] for t, (r, i) in out if "reply_mismatch" in i]
    assert recs and not any(r["vetoed"] for r in recs)
    assert all(rec["first"] == r for t, (r, i) in out if "reply_mismatch" in i for rec in [i["reply_mismatch"]])


def test_no_trace_no_read(tmp_path, monkeypatch):
    b = _brain(tmp_path, monkeypatch, {"bar": 4.0})
    b.hippocampus.enabled = False   # hippocampus off: no reinstated episode, so the comparator never reads
    out, calls, reads = _run(b, monkeypatch, lambda n: (9.0, "dog", 0.0))
    assert reads == [] and all("reply_mismatch" not in i for t, (r, i) in out)
