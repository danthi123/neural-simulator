"""Brain(telling_prefix_fix=...): wh-start tellings and "Pleased ..." are stored when ON; OFF is the old rule."""
import pytest

from brain.brain import _REQUEST, Brain, _is_telling
from brain.tests.test_brain_key_switch import KW
from brain.tests.test_inner_recollection import SampleStub

# The 5 non-'?' turns the old rule dropped on days 1-14 of dev lives L-dev-03/04/05 (synthetic; _scratch_wn/dropped.py).
DROPPED = [
    "what kind of man eats pickled onions out of the jar at seven in the morning. glyn does. the van stinks of vinegar",
    "how did tomos not notice his passport ran out in march. found out checking in online, nearly cried",
    "Pleased with myself tonight. I spoke to her.",
    "What is Aoife after doing to her hair, it's lilac, I nearly drove into a post when she took her hood down.",
    "how is my mother going to line dancing tonight of all nights, the class in the church hall is at seven and she "
    "says sitting in is worse",
]
EXCLAMATIVES = ["What a day, my cat Pixel knocked the whole tree over",
                "How lovely! My sister came round with a cake this morning"]
# Requests with no '?': they stay requests ON and OFF.
REQUESTS = ["what is my cat called", "whats my cat called", "what's the capital of France", "how are you",
            "how do I make an omelette with only two eggs", "who is my sister", "where do I live",
            "when is my dentist appointment", "why is the sky blue", "do you remember my cat", "tell me about my sister",
            "can you help me, I am stuck on this letter to the council", "please remind me. thanks, I keep forgetting it",
            "Please, what car do I drive", "could you say that again, I missed it the first time",
            "let's talk about the weekend, it was a long one", "what a week it has been"]
OTHER = ["My cat is called Pixel.", "I drive a red Volvo.", "Now I drive a green Fiat.", "I live in Norwich.",
         "Who is my sister?", "What is my cat called?", "what a day, my cat knocked the tree over, can you believe it?",
         "", "   ", "?", "what", "please", "Pleased.", "pleasant walk today", "Whole day gone. Nothing done.",
         "However, I finally finished the fence today, all of it", "Whatever.", "  HOW ODD.  ", "How nice.", "Remind me what I drive.",
         "Name three colours of the rainbow.", "I wonder what my cat is doing.", "So what, I missed the bus.",
         "Where I grew up, nobody locked a door.", "whenever it rains the gutter leaks",
         "What a mess. The dog got into the flour and then the sofa."]
VARIED = DROPPED + EXCLAMATIVES + REQUESTS + OTHER


def _old(text):
    t = text.strip().lower()
    return not t.endswith("?") and not t.startswith(_REQUEST)


def test_off_equals_old_rule():
    assert len(VARIED) >= 50 and len(set(VARIED)) == len(VARIED)
    for s in VARIED + ["  " + x.upper() for x in VARIED]:
        assert _is_telling(s) is _old(s), s
        assert _is_telling(s, False) is _old(s), s


@pytest.mark.parametrize("text", DROPPED + EXCLAMATIVES)
def test_dropped_tellings_kept_on(text):
    assert not _is_telling(text)
    assert _is_telling(text, True)


@pytest.mark.parametrize("text", REQUESTS)
def test_requests_stay_requests(text):
    assert not _is_telling(text) and not _is_telling(text, True)


def test_on_only_adds_tellings_and_never_for_question_marks():
    for s in VARIED:
        if _is_telling(s):
            assert _is_telling(s, True), s
        if s.strip().endswith("?"):
            assert not _is_telling(s, True), s


@pytest.mark.parametrize("kw,on", [({}, False), ({"telling_prefix_fix": False}, False), ({"telling_prefix_fix": True}, True)])
def test_brain_switch_reaches_the_store(tmp_path, kw, on):
    b = Brain(str(tmp_path / "h"), cortex=SampleStub(), **KW, **kw)
    try:
        assert b.telling_prefix_fix is on
        for s in VARIED:
            assert b._turn_tell(s) is _is_telling(s, on), s
        b.hear(DROPPED[3])
        b.hear("what is my cat called")
        texts = [e.text for e in b.hippocampus.episodes]
        assert any("lilac" in t for t in texts) is on
        assert not any("what is my cat called" in t for t in texts)
    finally:
        b.release()
