# Capability: Episodic recall
# Record: _scratch_ro/REPLAY_PREREG.md (placement pre vs onset)
# Expected-fail: none (mechanics only: OFF byte-identical; ON moves the reinstatement after the heard turn on lived takes)
"""Brain(recall_onset) (speech-onset reinstatement) on the stub cortex + a tiny RWKV-7-shaped PlasticCortex (CPU).

OFF (absent / None / False): the same replies, info, episodes, saved home, state and RNG as the Brain with the switch
absent AND as the previous commit's Brain. ON: from one and the same starting point, a turn without a lived take is the
OFF turn; a lived-take turn reads "User: <q>\\n\\n" from the un-reinstated state, adds the episode delta, then reads the
reply frame.
"""
import copy

import pytest
import torch

import brain.brain as bb
import brain.eval.life_weekly as LW
import brain.recall_choice as RC
from brain import clock
from brain.brain import Brain
from brain.tests.test_arousal_gain import NllStub
from brain.tests.test_brain_key_switch import KW
from brain.tests.test_hwq_led import (BLEND_ALWAYS, DAY1, DAY2, LAYER, LO_Z0, _fake_night, _live, _ref_module,
                                      _ticks, _tree)
from brain.tests.test_inner_recollection import SampleStub

PREV = "c56734876"   # the commit before recall_onset
LED = dict(recall_choice="hwq_led", recall_led_gain=0.5)


class NllSample(SampleStub):
    read_nll = NllStub.read_nll       # the per-token surprise the arousal branch reads (the real one needs the model)


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.setattr(RC, "LAYER", LAYER)
    yield
    clock.set(None)


def _same(a, b):
    assert a[0] == b[0]                                              # replies and info, turn for turn
    assert a[1] == b[1]                                              # the episode list, field for field
    assert a[2] == b[2]                                              # every file of the saved home, byte for byte
    assert all(torch.equal(x, y) for x, y in zip(a[3], b[3]))        # the state
    assert torch.equal(a[4], b[4])                                   # the RNG


@pytest.mark.parametrize("extra", [{}, {"inner_recollection": BLEND_ALWAYS}])
def test_off_byte_identical(tmp_path, monkeypatch, extra):
    import brain.tests.test_hwq_led as H
    monkeypatch.setattr(H, "PREV", PREV)
    ref = _ref_module("brain/brain.py", "brain")
    kw = {**LED, **extra}
    r_ref = _live(ref, RC, str(tmp_path / "ref"), monkeypatch, **kw)
    r_absent = _live(bb, RC, str(tmp_path / "absent"), monkeypatch, **kw)
    _same(r_ref, r_absent)
    for i, v in enumerate((None, False)):
        r = _live(bb, RC, str(tmp_path / f"off{i}"), monkeypatch, **kw, recall_onset=v)
        _same(r_absent, r)
        assert all("recall_onset" not in info for _, info in r[0])


def _turn(b, text, onset, rng):
    """One turn with the switch set to `onset` from the present brain, then everything put back. -> (reply, info,
    state after, the reads made while speaking, the logits handed to the speaker)."""
    reads, spoke = [], []
    read, speak = b.cortex.read, b.cortex.speak

    def r(t, state=None):
        out = read(t, state)
        reads.append((t, None if state is None else [x.clone() for x in state]))
        return out

    read_nll = b.cortex.read_nll

    def rn(t, state=None):                                           # the arousal branch's read of the heard turn
        reads.append((t, None if state is None else [x.clone() for x in state]))
        return read_nll(t, state)

    def s(logits, state, **kw):
        spoke.append(logits.clone())
        return speak(logits, state, **kw)
    state0, recent0, noown = [x.clone() for x in b.state], list(b._recent_replies), b.recall_onset
    snap = LW._snapshot(b)
    torch.set_rng_state(rng)
    b.recall_onset = onset
    b.cortex.read, b.cortex.speak, b.cortex.read_nll = r, s, rn
    try:
        reply, info = b.hear(text)
        after = [x.clone() for x in b.state]
    finally:
        b.cortex.__dict__.pop("read", None)
        b.cortex.__dict__.pop("speak", None)
        b.cortex.__dict__.pop("read_nll", None)
        b.recall_onset = noown
        LW._restore(b, snap)
        b.state, b._recent_replies = state0, recent0
    info.pop("recall_choice_ms", None)
    return reply, info, after, reads, spoke


@pytest.mark.parametrize("extra,night", [({}, True), ({"inner_recollection": BLEND_ALWAYS}, True),
                                          ({"sleep_write_stream": "heard"}, True), ({"arousal_gain": 1.0, "arousal_calibration": (4.0, 1.0)}, False)])
def test_on_changes_only_lived_take_turns(tmp_path, monkeypatch, extra, night):
    _fake_night(monkeypatch)
    _ticks()
    torch.manual_seed(0)
    b = Brain(str(tmp_path / "h"), cortex=NllSample() if "arousal_gain" in extra else SampleStub(), **KW,
              **LED, recall_onset=True, **extra)
    b.recall_onset = None
    for t in DAY1:
        b.hear(t)
    if night:
        b.save()
        b.sleep()
    b._rc.z0 = LO_Z0
    lived = other = 0
    for t in DAY2:
        rng = torch.get_rng_state()
        off = _turn(b, t, None, rng)
        on = _turn(b, t, True, rng)
        assert "recall_onset" not in off[1]
        took = on[1]["recall_onset"]
        assert took == ((on[1]["recall_choice"] or {}).get("took") == "lived" and on[1]["recalled"] is not None)
        cue = f"User: {t}\n\n"
        if not took:
            other += 1
            assert on[0] == off[0] and {k: v for k, v in on[1].items() if k != "recall_onset"} == off[1]
            assert all(torch.equal(x, y) for x, y in zip(on[2], off[2]))
            assert [x for x, _ in on[3]] == [x for x, _ in off[3]]
        else:
            lived += 1
            assert ("hsw" in on[1]) == ("sleep_write_stream" in extra)                       # the branch under test ran
            assert "inner_recollection" not in extra or on[1]["inner_recollection"]["fired"]
            assert off[1]["recalled"] == on[1]["recalled"]
            ep = next(e for e in b.hippocampus.episodes if e.text == on[1]["recalled"])
            i = next(k for k, (x, _) in enumerate(on[3][:-1]) if x == cue and on[3][k + 1][0] == b._asst)   # _say's read
            start = on[3][i][1]
            if "arousal_gain" not in extra:
                # the cue is read from the state WITHOUT the episode; the reply frame from cue state + the same delta
                assert all(torch.equal(x, y) for x, y in zip(start, b.state))
                was = b.cortex.consolidated_on
                b.cortex.consolidated_on = bool(on[1]["recall_choice"]["adapters_on"])
                if b.cortex.plastic is not None:
                    b.cortex.plastic.expr_gain = on[1]["recall_choice"].get("led_gain")
                _, su = b.cortex.read(cue, b.state)
                want = b.hippocampus.reinstate(b.cortex, su, ep)
                if b.cortex.plastic is not None:
                    b.cortex.plastic.expr_gain = 0.0 if "sleep_write_stream" in extra \
                        else on[1]["recall_choice"].get("led_gain")
                got = on[3][i + 1][1]
                assert all(torch.allclose(x, y) for x, y in zip(got, want))
                if b.cortex.plastic is not None:
                    b.cortex.plastic.expr_gain = None
                b.cortex.consolidated_on = was
            # OFF reads the episode-first state in one go (or splits it, HSW / arousal), so the placement differs
            j = next(k for k, (x, _) in enumerate(off[3]) if x.startswith(cue))
            assert not all(torch.equal(x, y) for x, y in zip(off[3][j][1], start))
        torch.set_rng_state(rng)
        b.hear(t)                                                    # live the turn (switch off) and go on
    assert lived >= 2 and other >= 1
    b.release()


def test_on_inert_without_hwq_led_and_clashes(tmp_path):
    kw = dict(cortex=SampleStub(), **KW)
    b = Brain(str(tmp_path / "a"), **kw, recall_onset=True)          # stub: the default stack resolves off
    b.hear("My cat is called Pixel.")
    assert b.hear("What is my cat called?")[1]["recall_onset"] is False
    b.release()
    for bad in (dict(recall_seq_k=2, **LED), dict(remind_every_turn="natural", **LED), dict(habit_mismatch=1.0, **LED)):
        with pytest.raises(ValueError):
            Brain(str(tmp_path / "c"), **kw, recall_onset=True, **bad)
    with pytest.raises(ValueError):
        Brain(str(tmp_path / "d"), **kw, recall_onset="yes")
    b = Brain(str(tmp_path / "e"), **kw, recall_onset=True, **LED)   # nothing is saved in the home
    b.save()
    assert b"recall_onset" not in _tree(str(tmp_path / "e"))["meta.json"]
    b.release()
