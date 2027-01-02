# Capability: Conversation (BET-0102 loop wall)
# Record: brain/research/2026-11-16-own-gain-probe.md (adaptation of recent own output at read-out, untested lead)
# Expected-fail: none (switch plumbing on the stub cortex; no model weights)
"""Brain(own_fatigue): the next turn is spoken from S - k a E_O on the matrix slots, the exchange is committed into the
unadapted state; "meter" only measures; "sham" subtracts noise of the same per-slot norm; default OFF."""
import math

import pytest
import torch

from brain.brain import OWN_FATIGUE_LAMBDA, Brain
from brain.tests.test_brain_key_switch import KW, StubCortex

TALK = ["My cat is called Pixel.", "I drive a red Volvo.", "What is my cat called?", "What car do I drive?",
        "Nice weather today.", "Tell me something."]
PATHS = {"default": {}, "ir": {"inner_recollection": {"gain": 0.5}},
         "blend": {"inner_recollection": {"mode": "blend", "bar": -1.0}}}


def _brain(tmp_path, name, **kw):
    return Brain(str(tmp_path / name), cortex=StubCortex(), **KW, **kw)


def _same(a, b):
    return all(torch.equal(x, y) for x, y in zip(a, b))


def _spy_speaking(b):
    """Records the state each turn is spoken from (self.state at the entry of the speaking block)."""
    seen = []
    for name in ("_speak_turn", "_ir_turn", "_blend_turn"):
        real = getattr(b, name)

        def f(*a, _real=real, **k):
            if not seen or seen[-1][0] != b.meta["turns"]:
                seen.append((b.meta["turns"], b.state))
            return _real(*a, **k)
        setattr(b, name, f)
    return seen


def _trace(b, a=0.7):
    gen = torch.Generator().manual_seed(5)
    e = {i: torch.randn(s.shape, generator=gen) for i, s in enumerate(b.base) if i % 3 == 1}
    b._of = {"E_O": e, "E_H": {i: x.clone() for i, x in e.items()}, "a": a}
    return e


def test_off_reads_nothing_extra(tmp_path, monkeypatch):
    def boom(*a, **k):
        raise AssertionError("own_fatigue helper called with the switch off")
    monkeypatch.setattr(Brain, "_of_adapt", boom)
    monkeypatch.setattr(Brain, "_of_measure", boom)
    b = _brain(tmp_path, "o")
    assert b.own_fatigue is None and b._of is None
    seen = _spy_speaking(b)
    torch.manual_seed(0)
    for text in TALK:
        pre = b.state
        reply, info = b.hear(text)
        assert "own_fatigue" not in info and seen[-1][1] is pre
        assert _same(b.state, b.commit_exchange(text, reply, pre))


@pytest.mark.parametrize("path", PATHS)
def test_meter_is_off_plus_a_record(tmp_path, path):
    off, on = _brain(tmp_path, "o", **PATHS[path]), _brain(tmp_path, "m", **PATHS[path], own_fatigue="meter")
    seen = _spy_speaking(on)
    for n, text in enumerate(TALK):
        torch.manual_seed(n)
        r0, i0 = off.hear(text)
        torch.manual_seed(n)
        pre = on.state
        r1, i1 = on.hear(text)
        rec = i1.pop("own_fatigue")
        assert r0 == r1 and set(i0) == set(i1) and _same(off.state, on.state) and seen[-1][1] is pre
        assert set(rec) == {"pi", "gate", "e_norm"} and rec["e_norm"] > 0
        if n == 0:
            assert rec["pi"] is None and rec["gate"] == 0.0
        else:
            assert rec["gate"] == min(max(rec["pi"], 0.0), 1.0)


def test_measure_by_hand(tmp_path):
    b = _brain(tmp_path, "m", own_fatigue="meter")
    c = b.cortex
    slots = [i for i in range(len(b.base)) if i % 3 == 1]
    flat = lambda d: torch.cat([d[i].flatten() for i in slots])
    cos = lambda x, y: float(torch.nn.functional.cosine_similarity(flat(x), flat(y), dim=0))
    e_o = e_h = None
    S = b.state
    for text, reply in (("Hello there.", "I am here."), ("What is new?", "I am here."), ("Bye now.", "I am here.")):
        rec = b._of_measure(text, reply, S)
        sh = c.read(f"User: {text}\n\n", S)[1]
        su = c.read(f"User: {text}\n\nAssistant:", S)[1]
        sp = c.read(f" {reply}\n\n", su)[1]
        dh, do = {i: sh[i] - S[i] for i in slots}, {i: sp[i] - su[i] for i in slots}
        if e_o is None:
            assert rec["pi"] is None
            e_o, e_h = do, dh
        else:
            assert math.isclose(rec["pi"], cos(do, e_o) - cos(dh, e_h), abs_tol=1e-6)
            lam = OWN_FATIGUE_LAMBDA
            e_o = {i: lam * e_o[i] + (1 - lam) * do[i] for i in slots}
            e_h = {i: lam * e_h[i] + (1 - lam) * dh[i] for i in slots}
        assert all(torch.allclose(e_o[i], b._of["E_O"][i]) for i in slots)
        S = c.read(f"User: {text}\n\nAssistant: {reply}\n\n", S)[1]


@pytest.mark.parametrize("path", PATHS)
def test_speaks_adapted_commits_unadapted(tmp_path, path):
    k = 0.5
    b = _brain(tmp_path, "k", **PATHS[path], own_fatigue=k)
    seen = _spy_speaking(b)
    torch.manual_seed(0)
    b.hear(TALK[0])
    e = _trace(b, a=0.7)
    pre = b.state
    reply, info = b.hear(TALK[2])
    spoke = seen[-1][1]
    assert spoke is not pre
    for i, (s, p) in enumerate(zip(spoke, pre)):
        if i % 3 == 1:
            assert torch.equal(s, p - (k * 0.7 * e[i]).to(p.dtype)) and not torch.equal(s, p)
        else:
            assert torch.equal(s, p)
    assert _same(b.state, b.commit_exchange(TALK[2], reply, pre))
    assert info["own_fatigue"]["e_norm"] > 0


def test_boundary_turn_commits_the_unadapted_state(tmp_path):
    """A recollection-boundary turn hands the speaking state back as `carried`: the commit must use the saved state."""
    b = _brain(tmp_path, "k", own_fatigue=1.0)
    b.hear(TALK[0])
    _trace(b)
    real = b._speak_turn

    def boundary(text, info, known, route, o=None, keep=None):
        carried = (b.state, b._recent_replies)
        b.state, b._recent_replies = [x.clone() for x in b.base], []
        reply, ep, _ = real(text, info, known, route)
        return reply, ep, carried
    b._speak_turn = boundary
    pre = b.state
    reply, _ = b.hear("Nice weather today.")
    assert _same(b.state, b.commit_exchange("Nice weather today.", reply, pre))


def test_shut_gate_speaks_from_the_state_itself(tmp_path):
    b = _brain(tmp_path, "k", own_fatigue=1.0)
    seen = _spy_speaking(b)
    pre = b.state
    b.hear(TALK[0])                     # no trace yet
    assert seen[-1][1] is pre and b._of["a"] == 0.0
    _trace(b, a=0.0)                    # pi <= theta
    pre = b.state
    b.hear(TALK[1])
    assert seen[-1][1] is pre


def test_sham_same_norm_other_direction_deterministic(tmp_path):
    real, sham = _brain(tmp_path, "r", own_fatigue=1.0), _brain(tmp_path, "s", own_fatigue="sham")
    for b in (real, sham):
        _trace(b)
    S = real.state
    r, s, s2 = real._of_adapt(S), sham._of_adapt(S), sham._of_adapt(S)
    assert _same(s, s2)
    for i in range(len(S)):
        if i % 3 != 1:
            assert torch.equal(s[i], S[i])
            continue
        d, z = S[i] - r[i], S[i] - s[i]
        assert math.isclose(float(d.norm()), float(z.norm()), rel_tol=1e-4)
        assert float(torch.nn.functional.cosine_similarity(d.flatten(), z.flatten(), dim=0)) < 0.9
    sham.meta["turns"] += 1             # seeded by the turn index
    assert not _same(s, sham._of_adapt(S))


def test_values_and_exclusions(tmp_path):
    for kw in ({"own_decay": 0.5}, {"own_gain": 0.5}, {"arousal_gain": 1.0}):
        with pytest.raises(ValueError, match="own_fatigue excludes|own_decay excludes|arousal_gain"):
            _brain(tmp_path, "x", own_fatigue=1.0, **({"arousal_calibration": (0.0, 1.0)} if "arousal_gain" in kw else {}),
                   **kw)
    for bad in ("on", True, -1.0):
        with pytest.raises(ValueError):
            _brain(tmp_path, "y", own_fatigue=bad)
