"""Brain(think_rescue=N) / brain/think_rescue.py: off byte-identical (pinned), think-only -> visible text, cap held.
Scripted stand-in network (char tokens); no model file needed."""
import pytest
import torch

from brain import think_rescue as TR
from brain.blend import blend_speak
from brain.cortex import Cortex
from brain.habit_mouth import pair_speak


class Pipe:
    def encode(self, t):
        return [ord(c) for c in t]

    def decode(self, ids):
        return "".join(chr(i) for i in ids)

    def sample_logits(self, logits, temperature=1.0, top_p=0.3):
        return int(logits.argmax())


def net(script):
    """A Cortex whose next char is script(text so far); "" = END_OF_TEXT. state = the text so far."""
    c = Cortex.__new__(Cortex)
    c.pipe, c.fed = Pipe(), []

    def lg(text):
        x = torch.zeros(128)
        ch = script(text)
        x[ord(ch) if ch else 0] = 100.0
        return x

    def forward(tokens, state):
        s = state + c.pipe.decode(tokens)
        c.fed += tokens
        return lg(s), s

    c.forward, c.start = forward, lambda: (lg(""), "")
    return c


def seq(full):
    return lambda t: full[len(t)] if len(t) < len(full) else ""


def speak(c, **kw):
    lg, st = c.start()
    return c.speak(lg, st, temperature=0, presence=0, frequency=0, **kw)[0]


def closes(think, answer):
    """A network that reasons until "</think>" is in its context, then answers."""
    def script(t):
        if "</think>" not in t:
            return think[len(t) % len(think)] if t else "<"
        done = len(t) - t.index("</think>") - len(TR.CLOSE.strip("\n")) - 2
        return answer[done] if 0 <= done < len(answer) else ""
    return lambda t: "<think>"[len(t)] if len(t) < 7 else script(t)


# pinned: what the loop returned before the switch existed (same scripted net, max_tokens=16)
PINNED = [("<think>\nhm hm hm hm", "<think>\nhm hm hm"), ("<think></think>\n\nHi.", "<think></think>"),
          ("Hello there.\n\nUser: x", "Hello there."), ("", "")]


@pytest.mark.parametrize("full,want", PINNED)
def test_off_pinned(full, want):
    assert speak(net(seq(full)), max_tokens=16) == want


def test_nonempty_untouched_when_on():
    for full in ("Hello there.\n\nUser: x", "<think>a</think>Hi", "Hello there, this runs long past the budget"):
        a, b = net(seq(full)), net(seq(full))
        log = []
        assert speak(a, max_tokens=24) == speak(b, max_tokens=24, think_rescue=50, rescue_log=log)
        assert a.fed == b.fed and log == []


def test_think_closed_then_blank_line():
    log = []
    assert speak(net(seq("<think>x</think>\n\nHi there.\n\nUser: no")), max_tokens=16, think_rescue=50, rescue_log=log) == "Hi there."
    assert log == [{"tokens": log[0]["tokens"], "closed": False, "visible": True}]


def test_unclosed_at_cap_is_closed():
    log = []
    assert speak(net(closes("abc ", "Yes.")), max_tokens=12, think_rescue=20, rescue_log=log) == "Yes."
    assert log[0]["closed"] and log[0]["visible"] and log[0]["tokens"] <= 20 + 12


def test_end_of_text_inside_think_is_closed():
    def script(t):
        if "</think>" in t:
            return "" if t.endswith("Ok") else ("O" if t.endswith("\n\n") else "k")
        return "<think>ab"[len(t)] if len(t) < 9 else ""
    assert speak(net(script), max_tokens=20, think_rescue=20) == "Ok"


def test_cap_respected():
    c, log = net(lambda t: "<think>"[len(t)] if len(t) < 7 else (" " if "</think>" in t else "z")), []
    assert speak(c, max_tokens=12, think_rescue=20, rescue_log=log) == ""
    assert log == [{"tokens": 32, "closed": True, "visible": False}]
    assert len(c.fed) <= 12 + 32 + len(TR.CLOSE)


def test_end_of_text_with_nothing_said_is_not_the_end():
    c = net(lambda t: "")                       # only ever wants END_OF_TEXT: masked, the next best token is taken
    assert speak(c, max_tokens=5, think_rescue=3) == "\x01" and speak(net(lambda t: ""), max_tokens=5) == ""


def test_blend_and_pair_loops():
    for fn in ("blend", "pair"):
        c = net(closes("abc ", "Yes."))
        lg, st = c.start()
        kw = dict(max_tokens=12, temperature=0, presence=0, frequency=0)
        if fn == "blend":
            run = lambda **k: blend_speak(c, c, lg.clone(), st, (lg, st), (lg, st), 0.0, **kw, **k)[0]
        else:
            run = lambda **k: pair_speak(c, lg.clone(), st, [], **kw, **k)[0]
        assert run().startswith("<think>") and run(think_rescue=20) == "Yes."


def test_cfg():
    assert TR.check_cfg(None) is None and TR.check_cfg(5) == 5
    for bad in (0, -1, True, "5", 1.5):
        with pytest.raises(ValueError):
            TR.check_cfg(bad)


def test_strip_matches_judge_bundle():
    from brain.eval.uu_bundle import strip_think
    for raw in ("<think>a", "<think>a</think>", "<think>a</think> Hi", "</think>Hi", "Hi", "<think>\n</think>\n\n"):
        assert bool(TR.visible(raw)) == bool(strip_think(raw)[0].strip()), raw


def test_brain_kw_reaches_brain():
    """life_long passes --brain-kw verbatim into Brain(**life.arm_kw(arm, brain_kw)) for the trunk and the probe copies."""
    import inspect
    from brain.brain import Brain
    from brain.eval import life, life_long as LL
    assert inspect.signature(Brain.__init__).parameters["think_rescue"].default is None
    a = LL.build_parser().parse_args(["--life", "x", "--seed", "42", "--out", "y", "--brain-kw", '{"think_rescue": 200}'])
    kw = __import__("json").loads(a.brain_kw)
    for arm in ("intact", "consolidated-off", "both-off"):
        parm, pkw = LL._probe_target(arm, kw)
        assert life.arm_kw(parm, pkw)["think_rescue"] == 200
