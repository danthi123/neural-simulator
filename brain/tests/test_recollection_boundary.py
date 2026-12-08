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


def test_off_is_byte_identical_to_the_pinned_brain(tmp_path, monkeypatch):
    def never(*a, **k):
        raise AssertionError("the OFF path touched the owner probe or B*")
    # extended for the owner prereg (2026-12-08, G1): OFF never reads the owner probe nor runs B*
    for name in ("owner_check", "owner_score", "bstar", "weighted_winner_permanent"):
        monkeypatch.setattr(recollection, name, never)
    c = StubCortex()
    old = _ref_brain().Brain(str(tmp_path / "old"), cortex=c, **KW)
    new = Brain(str(tmp_path / "new"), cortex=c, **KW)
    assert new.recollection_boundary is None
    r_old, r_new = _talk(old), _talk(new)
    assert r_old == r_new
    assert all(torch.equal(x, y) for x, y in zip(old.state, new.state))
    assert new.recollection_log == []
    for bad in ("Owner", "owners", "", 1, True):     # only None / "plain" / "guard" / "owner" are accepted
        with pytest.raises(ValueError, match="recollection_boundary"):
            Brain(str(tmp_path / f"bad{bad!r}"), cortex=c, recollection_boundary=bad, **KW)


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


# ---- "owner" (brain/research/2026-12-08-owner-matched-recall-prereg.md, G1)
def test_owner_refuses_without_a_probe_or_on_another_size(tmp_path, bar, monkeypatch):
    bar(0.5)
    monkeypatch.setattr(recollection, "_OWNER", {})
    monkeypatch.setattr(recollection, "OWNER_PATH", str(tmp_path / "missing.pt"))
    with pytest.raises(ValueError, match="no owner probe"):
        Brain(str(tmp_path / "a"), cortex=StubCortex(), recollection_boundary="owner", **KW)
    fake = tmp_path / "owner.pt"
    torch.save({"layer": 0, "weight": torch.zeros(32), "bias": 0.0, "size": "1.5b"}, fake)
    monkeypatch.setattr(recollection, "_OWNER", {})
    monkeypatch.setattr(recollection, "OWNER_PATH", str(fake))
    with pytest.raises(ValueError, match="fitted on a 1.5b cortex"):   # the stub has no size
        Brain(str(tmp_path / "b"), cortex=StubCortex(), recollection_boundary="owner", **KW)


def _owner_brain(tmp_path, monkeypatch, o):
    monkeypatch.setattr(recollection, "owner_check", lambda raw: {})
    seen = []
    monkeypatch.setattr(recollection, "owner_score", lambda raw, text: (seen.append(text), o)[1])
    b = Brain(str(tmp_path / "a"), cortex=StubCortex(), recollection_boundary="owner", **KW)
    return b, seen


def test_owner_positive_takes_the_native_path(tmp_path, bar, monkeypatch):
    bar(-float("inf"))
    b, seen = _owner_brain(tmp_path, monkeypatch, 1.5)
    monkeypatch.setattr(recollection, "bstar", lambda *a, **k: (_ for _ in ()).throw(AssertionError("B* ran")))
    calls = []
    o_recall = b.hippocampus.recall
    b.hippocampus.recall = lambda *a, **k: (calls.append(1), o_recall(*a, **k))[1]
    _, info = b.hear("What's your name?")
    assert seen == ["User: What's your name?"]
    assert calls and "boundary" not in info
    assert b.recollection_log[-1] == {"q": "What's your name?", "path": "native", "owner": 1.5}


def test_owner_negative_runs_bstar_without_permanent_episodes(tmp_path, bar, monkeypatch):
    bar(-float("inf"))
    b, _ = _owner_brain(tmp_path, monkeypatch, -2.0)
    torch.manual_seed(0)
    for t in TALK[:2]:
        b.hear(t)
    perm = {i for i, e in enumerate(b.hippocampus.episodes) if e.permanent}
    assert perm and len(b.hippocampus.episodes) > len(perm)
    got = {}
    o_bstar = recollection.bstar
    o_rein = b.raw_cortex.add_delta
    tried = []

    def bstar(h, live, raw, base, cue, bar_, exclude=()):
        got["exclude"] = set(exclude)
        raw.add_delta = lambda base_, delta, gain: (tried.append(next(i for i, e in enumerate(h.episodes)
                                                                       if e.delta is delta)), o_rein(base_, delta, gain))[1]
        try:
            return o_bstar(h, live, raw, base, cue, bar_, exclude)
        finally:
            del raw.add_delta
    monkeypatch.setattr(recollection, "bstar", bstar)
    _, info = b.hear("What is my cat called?")
    assert perm <= got["exclude"]
    assert tried and not (set(tried) & perm)            # no permanent episode among the B* candidates
    r = b.recollection_log[-1]
    assert r["path"] == "bstar" and r["owner"] == -2.0 and r["fire"] and r["winner"] not in perm
    assert info.get("boundary") is True


# ---- "selfmon" (brain/research/2026-12-08-selfmon-gate-prereg.md, G1)
QS = [t for t in TALK if t.endswith("?")]


def _selfmon_brain(tmp_path, monkeypatch, o_q, o_d, name="a", **kw):
    """A selfmon Brain whose owner read gives o_q for "User: q" and o_d for "User: q\\n\\nAssistant: draft"."""
    monkeypatch.setattr(recollection, "owner_check", lambda raw: {})
    seen = []

    def score(raw, text):
        seen.append(text)
        return o_d if "\n\nAssistant: " in text else o_q
    monkeypatch.setattr(recollection, "owner_score", score)
    return Brain(str(tmp_path / name), cortex=StubCortex(), recollection_boundary="selfmon", **KW, **kw), seen


def _uses(b):
    return [(e.uses, e.strength, e.last_used) for e in b.hippocampus.episodes]


def test_selfmon_refuses_without_a_probe(tmp_path, bar, monkeypatch):
    bar(0.5)
    monkeypatch.setattr(recollection, "_OWNER", {})
    monkeypatch.setattr(recollection, "OWNER_PATH", str(tmp_path / "missing.pt"))
    with pytest.raises(ValueError, match="no owner probe"):
        Brain(str(tmp_path / "a"), cortex=StubCortex(), recollection_boundary="selfmon", **KW)


@pytest.mark.parametrize("o_q,o_d", [(-1.0, -1.0), (1.0, 1.0), (1.0, -1.0), (0.0, 1.0)])
def test_selfmon_no_gate_is_the_off_brain(tmp_path, bar, monkeypatch, o_q, o_d):
    bar(-float("inf"))   # B* would fire on everything: any leak into the owner path would show
    monkeypatch.setattr(recollection, "bstar", lambda *a, **k: (_ for _ in ()).throw(AssertionError("B* ran")))
    sm, seen = _selfmon_brain(tmp_path, monkeypatch, o_q, o_d, store_answers=True, reply_monitor=2)
    off = Brain(str(tmp_path / "off"), cortex=StubCortex(), store_answers=True, reply_monitor=2, **KW)
    r_sm, r_off = _talk(sm), _talk(off)
    assert [r for r, _ in r_sm] == [r for r, _ in r_off]
    for (_, i_sm), (_, i_off) in zip(r_sm, r_off):
        got = dict(i_sm)
        sel = got.pop("selfmon", None)
        assert got == i_off
        assert sel is None or sel["gated"] is False
    assert all(torch.equal(x, y) for x, y in zip(sm.state, off.state))
    assert sm._recent_replies == off._recent_replies
    assert sm.monitor_log == off.monitor_log
    assert [u[:2] for u in _uses(sm)] == [u[:2] for u in _uses(off)]   # uses, strength (last_used is the wall clock)
    assert [e.text for e in sm.hippocampus.episodes] == [e.text for e in off.hippocampus.episodes]
    replies = {t: r for t, (r, _) in zip(TALK, r_sm)}
    assert sm.recollection_log == [{"q": q, "path": "selfmon", "o_q": o_q, "o_draft": o_d, "gated": False,
                                    "draft": replies[q]} for q in QS]
    assert seen == [x for q in QS for x in (f"User: {q}", f"User: {q}\n\nAssistant: {replies[q]}")]


def _pre(b):
    torch.manual_seed(0)
    for t in TALK[:2]:
        b.hear(t)
    return [x.clone() for x in b.state], list(b._recent_replies), _uses(b), len(b.hippocampus.episodes), \
        len(b.monitor_log)


@pytest.mark.parametrize("fire", [True, False])
def test_selfmon_gate_runs_the_owner_path_and_never_commits_the_draft(tmp_path, bar, monkeypatch, fire):
    bar(-float("inf") if fire else float("inf"))
    b, _ = _selfmon_brain(tmp_path, monkeypatch, -1.0, 2.0, store_answers=True, reply_monitor=2)
    state0, recent0, uses0, n_ep, n_mon = _pre(b)
    commits, o_commit = [], b.commit_exchange
    b.commit_exchange = lambda text, reply, state: (commits.append((text, reply)), o_commit(text, reply, state))[1]
    q = "What is my cat called?"
    reply, info = b.hear(q)
    b.commit_exchange = o_commit
    sel, own = b.recollection_log[-2], b.recollection_log[-1]
    assert sel["q"] == q and sel["path"] == "selfmon" and sel["gated"] is True
    assert sel["o_q"] == -1.0 and sel["o_draft"] == 2.0 and isinstance(sel["draft"], str)
    assert own["path"] == "bstar" and own["owner"] == -1.0 and own["fire"] is fire   # the owner path, o(q) reused
    assert info["selfmon"] == {"o_q": -1.0, "o_draft": 2.0, "gated": True, "draft": sel["draft"]}
    assert commits == [(q, reply)]                       # one commit, of the final reply only
    want = o_commit(q, reply, state0)                    # boundary: re-committed into the carried pre-turn state
    assert all(torch.equal(x, y) for x, y in zip(b.state, want))
    assert b._recent_replies == recent0 + [reply]
    assert len(b.monitor_log) == n_mon + 1               # the withheld draft's monitor record is gone
    assert bool(info.get("boundary")) is fire
    assert (info["recalled"] is not None) is fire        # no fire: no recall this turn
    assert b.cortex.consolidated_on is True
    eps = b.hippocampus.episodes
    if fire:   # the stored answer (store_answers) carries the final reply, never the draft
        assert len(eps) == n_ep + 1 and eps[-1].text.endswith(f"{q}\n\nAssistant: {reply.strip()}")
    else:
        assert len(eps) == n_ep
    assert _uses(b)[:n_ep] == uses0                      # the draft's native-recall use boost was put back


def test_selfmon_gate_reply_is_the_owner_brain_reply_from_the_same_state(tmp_path, bar, monkeypatch):
    """The gated turn is the "owner" path from the pre-turn state: same reply as an owner Brain given the same state
    and RNG at the moment of the re-speak."""
    bar(-float("inf"))
    b, _ = _selfmon_brain(tmp_path, monkeypatch, -1.0, 2.0, name="sm")
    _pre(b)
    ow = Brain(str(tmp_path / "ow"), cortex=StubCortex(), recollection_boundary="owner", **KW)
    torch.manual_seed(0)
    for t in TALK[:2]:
        ow.hear(t)
    assert all(torch.equal(x, y) for x, y in zip(b.state, ow.state))
    q = "What is my cat called?"
    o_speak = Brain._speak_turn
    rng = {}

    def spy(self, text, info, known, route, o=None):
        if route == "owner":
            rng["state"] = torch.get_rng_state()
        return o_speak(self, text, info, known, route, o)
    monkeypatch.setattr(Brain, "_speak_turn", spy)
    reply, _ = b.hear(q)
    torch.set_rng_state(rng["state"])
    want, _ = ow.hear(q)
    assert reply == want
    assert all(torch.equal(x, y) for x, y in zip(b.state, ow.state))
    assert b._recent_replies == ow._recent_replies


def test_owner_recall_filters_native_candidates_by_the_question_owner(tmp_path, monkeypatch):
    """owner_recall='on': o(q) > 0 -> only permanent episodes may be recalled; o(q) < 0 -> only non-permanent ones."""
    monkeypatch.setattr(recollection, "owner_check", lambda *a, **k: None)
    b = Brain(str(tmp_path / "a"), cortex=StubCortex(), owner_recall="on", **KW)
    torch.manual_seed(0)
    for t in TALK[:2]:
        b.hear(t)
    seen = []
    o_recall = b.hippocampus.recall
    b.hippocampus.recall = lambda *a, **k: (seen.append(set(k.get("exclude", ()))), o_recall(*a, **k))[1]
    perm = {i for i, e in enumerate(b.hippocampus.episodes) if e.permanent}
    allx = set(range(len(b.hippocampus.episodes)))
    for o, want in ((2.0, allx - perm), (-2.0, perm)):
        monkeypatch.setattr(recollection, "owner_score", lambda *a, _o=o, **k: _o)
        _, info = b.hear("What is my cat called?")
        assert seen[-1] == want and info["owner_recall"] == o
    with pytest.raises(ValueError):
        Brain(str(tmp_path / "b"), cortex=StubCortex(), owner_recall="yes", **KW)


def test_owner_recall_boundary_answers_self_questions_from_a_fresh_event(tmp_path, monkeypatch):
    """owner_recall='boundary': o(q) > 0 and an identity episode recalled -> the reply is read from the birth state + that
    episode with the slept synapses ON, and the exchange is re-committed into the carried state; o(q) < 0 -> no fresh event."""
    monkeypatch.setattr(recollection, "owner_check", lambda *a, **k: None)
    b = Brain(str(tmp_path / "a"), cortex=StubCortex(), owner_recall="boundary", **KW)
    perm = [i for i, e in enumerate(b.hippocampus.episodes) if e.permanent]
    assert perm, "the stub brain needs a permanent identity episode"
    torch.manual_seed(0)
    for t in TALK[:2]:
        b.hear(t)
    ep = b.hippocampus.episodes[perm[0]]
    b.hippocampus.recall = lambda *a, **k: (ep, 0.9)
    seen = {}
    o_read = b.cortex.read

    def spy(text, state=None):
        if text.startswith("User: What's your name?") and text.endswith(b._asst) and "state" not in seen:
            seen["state"], seen["on"] = [x.clone() for x in state], b.cortex.consolidated_on
        return o_read(text, state)
    b.cortex.read = spy
    monkeypatch.setattr(recollection, "owner_score", lambda *a, **k: 3.0)
    carried, recent = [x.clone() for x in b.state], list(b._recent_replies)
    reply, info = b.hear("What's your name?")
    assert info.get("self_boundary") is True
    fresh = b.hippocampus.reinstate(b.cortex, [x.clone() for x in b.base], ep)
    assert all(torch.equal(x, y) for x, y in zip(seen["state"], fresh))       # spoken from birth + identity
    assert seen["on"] == b.cortex.active or seen["on"] is True                # slept synapses not switched off
    want = b.commit_exchange("What's your name?", reply, carried)
    assert all(torch.equal(x, y) for x, y in zip(b.state, want))              # back into the carried conversation
    assert b._recent_replies == recent + [reply]
    monkeypatch.setattr(recollection, "owner_score", lambda *a, **k: -3.0)
    _, info = b.hear("What is my cat called?")
    assert "self_boundary" not in info
