# Capability: Self and identity (BET-0102 check 3: turn labels)
# Record: brain/SCAFFOLDS.md (turn labels); _scratch_rp/CHAT_DIAG.md
# Expected-fail: none (switch mechanics on the stub cortex; synthetic text only)
"""Brain(turn_labels): default byte-identical, the labels reach every frame the cortex reads, arms D/E/M construct."""
import json
import subprocess
import sys
import types

import pytest
import torch

from brain import sleep as SL
from brain import turn_labels as TL
from brain.brain import Brain
from brain.eval import chat_replay as CR
from brain.tests.test_brain_key_switch import KW, TALK, StubCortex, _talk


class Spy(StubCortex):
    """StubCortex that records every text it tokenises."""

    def __init__(self):
        super().__init__()
        self.seen = []
        enc, seen = self.pipe.encode, self.seen

        def encode(text):
            seen.append(text)
            return enc(text)
        self.pipe.encode = encode


def _meta(b):
    with open(f"{b.home}/meta.json") as fh:
        return json.load(fh)


def test_relabel_and_resolve():
    lab = ("Friend", "Nova")
    assert TL.relabel("User: a User: b\n\nAssistant: c", lab) == "Friend: a User: b\n\nNova: c"
    assert TL.relabel("Assistant:", lab) == "Nova:" and TL.relabel("System: x", lab) == "System: x"
    assert TL.resolve((None, None), "Nova") == ("User", "Nova") and TL.resolve((None, None), "") == ("User", "Assistant")
    assert TL.check(None) is None
    for bad in ("ab", ("a",), ("a:", "b"), ("", "b"), ("a\nb", "c")):
        with pytest.raises(ValueError):
            TL.check(bad)


def test_default_byte_identical(tmp_path):
    """Switch off: same text reaches the cortex, same replies, state and episodes, no home key."""
    a, b = Spy(), Spy()
    x = Brain(str(tmp_path / "x"), cortex=a, **KW)
    y = Brain(str(tmp_path / "y"), cortex=b, turn_labels=None, **KW)
    rx, ry = _talk(x), _talk(y)
    assert [r for r, _ in rx] == [r for r, _ in ry] and a.seen == b.seen
    assert all(torch.equal(p, q) for p, q in zip(x.state, y.state))
    assert y.raw_cortex is b and y.turn_labels is None
    y.save()
    assert "turn_labels" not in _meta(y)
    assert any("User: " in t for t in b.seen) and any("Assistant:" in t for t in b.seen)


def test_labels_in_every_frame(tmp_path, monkeypatch):
    cx = Spy()
    b = Brain(str(tmp_path / "h"), cortex=cx, turn_labels=("Friend", None), **KW)
    assert b.turn_labels == ("Friend", "Nova")
    inner = cx.pipe.encode
    _talk(b)
    text = "\x00".join(cx.seen)
    assert "User:" not in text and "Assistant:" not in text
    assert f"Friend: {TALK[0]}\n\nNova:" in text                     # reply frame / commit
    assert f"Friend: {TALK[0]}\n\n" in cx.seen                       # the episode write
    assert f"Friend: {TALK[2]}\n\n" in cx.seen                       # the recall cue
    assert "Nova: My name is Nova." in text                          # self-knowledge episodes
    assert all(e.text.startswith("User: ") for e in b.hippocampus.episodes)   # stored text keeps the canonical tag
    assert cx.pipe.encode is inner and not hasattr(cx.pipe, "turn_stops")      # the shared cortex is untouched
    # sleep replays the stored episode text through plastic.cortex.pipe (sleep._ids): the plastic cortex gets the view
    monkeypatch.setattr("brain.brain.PlasticCortex", lambda cortex, **k: types.SimpleNamespace(cortex=cortex))
    cx.seen.clear()
    plastic = b._plastic()
    for e in b._night_episodes():
        SL._ids(plastic.cortex, e.text)
    assert cx.seen and all(t.startswith("Friend: ") and "User:" not in t and "Assistant:" not in t for t in cx.seen)
    b.cortex.plastic = None
    b.save()
    assert _meta(b)["turn_labels"] == ["Friend", "Nova"]
    again = Brain(str(tmp_path / "h"), cortex=Spy(), **KW)           # restored without the keyword (night.py)
    assert again.turn_labels == ("Friend", "Nova")
    with pytest.raises(ValueError):
        Brain(str(tmp_path / "h"), cortex=Spy(), turn_labels=("Other", None), **KW)


def test_refusals(tmp_path):
    with pytest.raises(ValueError):
        Brain(str(tmp_path / "k"), cortex=StubCortex(), turn_labels=("Friend", None), keep_bank="prior", **KW)
    old = Brain(str(tmp_path / "o"), cortex=StubCortex(), **KW)      # lived under User/Assistant
    _talk(old)
    old.save()
    with pytest.raises(ValueError):
        Brain(str(tmp_path / "o"), cortex=StubCortex(), turn_labels=("Friend", None), **KW)


def test_arms_d_e_m(tmp_path):
    missing = str(tmp_path / "none.json")
    assert CR.arm_kwargs("D", "r", names=missing) == {"turn_labels": ("Friend", "Nova")}
    assert set(CR.arm_kwargs("E", "r", names=missing)) == {"reader_path", "turn_labels"}
    assert CR.arm_kwargs("M", "r") == {"memory_off": True}
    (tmp_path / "n.json").write_text(json.dumps({"user": "Zorblat", "self": "Quib"}))
    assert CR.arm_kwargs("D", "r", names=str(tmp_path / "n.json"))["turn_labels"] == ("Zorblat", "Quib")

    kw = dict(KW)
    kw.pop("sleep_on_restart")
    lines = TALK[:4]
    cx = Spy()
    d = CR.run_replay(str(tmp_path / "d"), lines, None, 1, cortex=cx,
                      **CR.arm_kwargs("D", "r", names=missing), **kw)
    assert len(d["turns"]) == 4 and any("Friend: " in t for t in cx.seen)
    assert not any("User:" in t for t in cx.seen)
    m = CR.run_replay(str(tmp_path / "m"), lines, None, 1, cortex=StubCortex(), **CR.arm_kwargs("M", "r"), **kw)
    assert all(t["recalled"] is None and not t["stored"] for t in m["turns"])
    assert any(t["stored"] for t in d["turns"])


def test_ab_for_d_e():
    turns = [{"turn": i, "user": "u", "reply": f"r{i}"} for i in range(1, CR.N_LINES + 1)]
    runs = {x: [{"mode": "free", "seed": 42, "turns": turns}] for x in ("D", "E")}
    md = CR.ab_markdown(runs)
    assert "arm D" in md and "arm E" in md and "arm A" not in md


REF = "a33c4d6f6"   # the last commit before the switch


def test_default_equals_the_code_before_the_switch(tmp_path):
    """brain.py of REF and this one with the switch left alone: same tokenised texts, replies and state."""
    try:
        src = subprocess.run(["git", "-C", CR.REPO, "show", f"{REF}:brain/brain.py"], capture_output=True, text=True,
                             check=True).stdout
    except Exception:
        pytest.skip(f"{REF} not available")
    old = types.ModuleType("brain._ref_turn_labels")
    old.__file__ = f"{CR.REPO}/brain/brain.py"
    sys.modules[old.__name__] = old
    try:
        exec(compile(src, old.__file__, "exec"), old.__dict__)
        a, b = Spy(), Spy()
        x = old.Brain(str(tmp_path / "x"), cortex=a, **KW)
        y = Brain(str(tmp_path / "y"), cortex=b, **KW)
        assert [r for r, _ in _talk(x)] == [r for r, _ in _talk(y)] and a.seen == b.seen
        assert all(torch.equal(p, q) for p, q in zip(x.state, y.state))
    finally:
        sys.modules.pop(old.__name__, None)


def test_blend_stops_with_and_without_labels():
    from brain.blend import blend_speak
    for cx in (StubCortex(), TL.view(StubCortex(), ("Friend", "Nova"))):
        torch.manual_seed(0)
        lg, st = cx.read("User: hi\n\nAssistant:", None)
        text, _ = blend_speak(cx, cx, lg, st, (lg, st), (lg, st), 1.0, max_tokens=5, temperature=0.0)
        assert isinstance(text, str)


def test_sleep_sampler_stops_on_the_new_user_tag():
    pipe = types.SimpleNamespace(decode=lambda ids: "hi\nFriend: more", sample_logits=lambda *a, **k: 1)
    fwd = lambda toks, st: (torch.zeros(4), st)
    plain = SL._sample_reply(pipe, fwd, torch.zeros(4), None, max_tokens=3)
    pipe.turn_stops = TL.DEFAULT_STOPS + ("\nFriend:",)
    named = SL._sample_reply(pipe, fwd, torch.zeros(4), None, max_tokens=3)
    assert len(plain[0]) == 3 and plain[1] == "hi\nFriend: more"
    assert len(named[0]) == 1 and named[1] == "hi"


def test_a_size_without_sleep_defaults_constructs(tmp_path):
    """2.9B has no SLEEP_DEFAULTS row: the replay passes the settings itself (arms A and M at 2.9B)."""
    assert CR.sleep_kwargs("/x/rwkv7-g1l-1.5b-1.pth") == {} and CR.sleep_kwargs(None) == {}
    path = "/x/rwkv7-g1l-2.9b-1.pth"
    cx = StubCortex()
    cx.model_path, cx.model_name = path, "rwkv7-g1l-2.9b-1"
    kw = dict(KW)
    kw.pop("sleep_on_restart")
    kw.update(CR.sleep_kwargs(path))
    m = CR.run_replay(str(tmp_path / "m"), TALK[:2], None, 1, cortex=cx, **CR.arm_kwargs("M", "r"), **kw)
    assert len(m["turns"]) == 2
