"""Brain(store_answers=) (switch, default OFF = only tellings are stored): on, a question whose recall fetched a lived
episode is stored as the exchange (the q night on the live path, brain/experiments/qlive_brain.py)."""
from brain.brain import Brain
from brain.tests.test_brain_key_switch import KW, StubCortex


def _lived(b):
    return [e.text for e in b.hippocampus.episodes if not getattr(e, "permanent", False)]


def _day(b):
    b.hear("My cat is called Pixel.")
    b.hear("I drive a red Volvo.")
    return b.hear("What is my cat called?")


def test_default_stores_no_question(tmp_path):
    b = Brain(str(tmp_path / "a"), cortex=StubCortex(), **KW)
    _, info = _day(b)
    assert info["stored"] is False
    assert all(not t.endswith("?") and "?" not in t for t in _lived(b))
    assert b.store_answers is False


def test_on_stores_the_answered_exchange_when_recall_fetched(tmp_path, monkeypatch):
    b = Brain(str(tmp_path / "a"), cortex=StubCortex(), **KW, store_answers=True)
    b.hear("My cat is called Pixel.")
    b.hear("I drive a red Volvo.")
    cat = [e for e in b.hippocampus.episodes if "Pixel" in e.text][0]
    monkeypatch.setattr(b.hippocampus, "recall", lambda *a, **k: (cat, 0.9))
    reply, info = b.hear("What is my cat called?")
    q = [t for t in _lived(b) if t.startswith("User: What is my cat called?")]
    assert info["stored"] == "answer" and info["recalled"] == cat.text
    assert q == [f"User: What is my cat called?\n\nAssistant: {reply.strip()}"]


def test_on_stores_no_copy_of_the_fetched_episode(tmp_path, monkeypatch):
    import brain.brain as bb
    b = Brain(str(tmp_path / "a"), cortex=StubCortex(), **KW, store_answers=True)
    b.hear("My cat is called Pixel.")
    cat = [e for e in b.hippocampus.episodes if "Pixel" in e.text][0]
    monkeypatch.setattr(b.hippocampus, "recall", lambda *a, **k: (cat, 0.9))
    monkeypatch.setattr(bb, "_is_copy", lambda reply, earlier: True)
    n = len(b.hippocampus.episodes)
    _, info = b.hear("What is my cat called?")
    assert info["stored"] is False and len(b.hippocampus.episodes) == n


def test_on_stores_nothing_without_a_fetch(tmp_path, monkeypatch):
    b = Brain(str(tmp_path / "a"), cortex=StubCortex(), **KW, store_answers=True)
    b.hear("My cat is called Pixel.")
    monkeypatch.setattr(b.hippocampus, "recall", lambda *a, **k: (None, 0.0))
    n = len(b.hippocampus.episodes)
    _, info = b.hear("What is my dog called?")
    assert info["stored"] is False and len(b.hippocampus.episodes) == n


def test_on_stores_no_echo_of_the_question(tmp_path, monkeypatch):
    b = Brain(str(tmp_path / "a"), cortex=StubCortex(), **KW, store_answers=True)
    b.hear("My cat is called Pixel.")
    cat = [e for e in b.hippocampus.episodes if "Pixel" in e.text][0]
    monkeypatch.setattr(b.hippocampus, "recall", lambda *a, **k: (cat, 0.9))
    monkeypatch.setattr(b, "_spoken", lambda r: "What is your cat called?")
    n = len(b.hippocampus.episodes)
    reply, info = b.hear("What is my cat called?")
    assert reply == "What is your cat called?"
    assert info["stored"] is False and len(b.hippocampus.episodes) == n
