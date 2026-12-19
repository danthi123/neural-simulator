# Capability: Episodic recall
# Record: brain/research/2026-12-18-leak-research-round.md (section 2 Method 1, the critique, the CPU check at the end)
# Expected-fail: none (mechanics only: OFF and 'hwq' / 'hwq_abs' byte-identical vs the previous commit; who speaks the
# reply under 'hwq_led'; blend composition; the lw_probe hled arm runs)
"""Brain(recall_choice='hwq_led') (hippocampus-led speech, brain/recall_choice.py) on the stub cortex + a tiny
RWKV-7-shaped PlasticCortex (CPU, no model weights).

OFF (absent / None) and the existing modes 'hwq' / 'hwq_abs': today's Brain + recall_choice give exactly what the
previous commit's give (replies, info, episodes, saved home, state, RNG). 'hwq_led': the chooser's candidates include
the permanent episodes (and only in this mode); a LIVED winner's reply is spoken with the slept adapters off
(consolidated_on False inside _say only, restored after, also on an exception); a PERMANENT winner keeps them on; an
abstention runs the shipped recall with them on; non-question turns are untouched; with the B*-gated blend both the draft
and the blended reply of a lived-winner turn are spoken adapters off, as one condition with the blend; lw_probe's hled
arm runs end to end on a tiny trunk and keeps a base --brain-kw blend.
"""
import importlib.util
import os
import subprocess
import sys

import pytest
import torch

import brain as brain_pkg
import brain.brain as bb
import brain.eval.life as life
import brain.eval.life_weekly as LW
import brain.experiments.lw_probe as P
import brain.recall_choice as RC
from brain import blend as BL
from brain import clock
from brain.brain import Brain
from brain.tests.test_aew_s0 import _stub_plastic_of
from brain.tests.test_brain_key_switch import KW, ROOT, StubCortex
from brain.tests.test_inner_recollection import SampleStub

PREV = "342506d84"   # the commit before hwq_led (pinned: the OFF / hwq / hwq_abs tests compare with the old code)
T0 = 1_800_000_000.0
LAYER = 1            # the stub has 2 layers (the deployed read is layer 8)
LO_Z0 = -1e9         # below any z: rule D always chooses
HI_Z0 = 1e9          # every cue abstains
BKW = {k: v for k, v in KW.items() if k != "sleep_on_restart"}
NINF = float("-inf")
BLEND_ALWAYS = {"mode": "blend", "lam": 1.0, "gain": 0.5, "gate": "bstar", "bar": NINF}   # B* fires on every question
DAY1 = ["My cat is called Pixel.", "I drive a red Volvo.", "What is my cat called?", "My sister's name is Marguerite.",
        "What car do I drive?", "Tell me something you find interesting.", "Who is my sister?", "What's your name?"]
DAY2 = ["Now I drive a green Fiat.", "What car do I drive?", "I live in Norwich.", "What is my cat called?",
        "Where do I live?", "Who are you?"]


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    life.use_split("dev")
    monkeypatch.setattr(RC, "LAYER", LAYER)
    yield
    life.use_split("dev")
    clock.set(None)


def _ticks():
    t = iter(range(10 ** 7))
    clock.set(lambda: T0 + next(t) * 1e-3)


def _ref_module(rel: str, name: str):
    try:
        src = subprocess.run(["git", "-C", ROOT, "show", f"{PREV}:{rel}"], capture_output=True, text=True,
                             check=True).stdout
    except Exception:
        pytest.skip(f"{PREV} not available")
    path = os.path.join(ROOT, os.path.dirname(rel), f"_ref_{name}_hled_test.py")
    with open(path, "w") as fh:
        fh.write(src)
    try:
        spec = importlib.util.spec_from_file_location(f"brain._ref_{name}_hled_test", path)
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
            if f.endswith(".lock"):
                continue
            p = os.path.join(root, f)
            out[os.path.relpath(p, home)] = open(p, "rb").read()
    return out


def _fake_night(monkeypatch, mod=bb):
    monkeypatch.setattr(mod, "replay_into_cortex", lambda *a, **k: [(1.0, 0.0)] * k["steps"])
    monkeypatch.setattr(mod.Brain, "_plastic", _stub_plastic_of)


def _strip(out):
    """(reply, info) pairs without the wall-clock milliseconds."""
    return [(r, {k: v for k, v in i.items() if k != "recall_choice_ms"}) for r, i in out]


# ---------------------------------------------------------------- OFF, hwq, hwq_abs: byte-identical to PREV
def _live(mod, rcmod, home, monkeypatch, **kw):
    """Two days around a night; with the switch on, rule D alternates between always choosing and always abstaining so
    both paths run. rcmod: the recall_choice module the Brain imports (the previous commit's for the reference)."""
    monkeypatch.setattr(brain_pkg, "recall_choice", rcmod)
    monkeypatch.setitem(sys.modules, "brain.recall_choice", rcmod)
    monkeypatch.setattr(rcmod, "LAYER", LAYER)
    _fake_night(monkeypatch, mod)
    _ticks()
    torch.manual_seed(0)
    b = mod.Brain(home, cortex=SampleStub(), **KW, reply_monitor=1, **kw)
    out = []
    for k, t in enumerate(DAY1 + [None] + DAY2):
        if t is None:
            b.save()
            b.sleep()
            b.save()
            continue
        if b._rc is not None:
            b._rc.z0 = LO_Z0 if k % 2 == 0 else HI_Z0
        out.append(b.hear(t))
    b.save()
    eps = [(e.text, e.strength, e.uses, e.permanent, e.source, e.silent, e.created, e.last_used)
           for e in b.hippocampus.episodes]
    st = [x.clone() for x in b.state]
    rng = torch.get_rng_state()
    b.release()
    clock.set(None)
    monkeypatch.setattr(brain_pkg, "recall_choice", RC)
    monkeypatch.setitem(sys.modules, "brain.recall_choice", RC)
    return _strip(out), eps, _tree(home), st, rng


@pytest.mark.parametrize("kw", [{}, {"recall_choice": None}, {"recall_choice": "hwq"}, {"recall_choice": "hwq_abs"}])
def test_off_and_old_modes_byte_identical_to_prev(tmp_path, monkeypatch, kw):
    ref = _ref_module("brain/brain.py", "brain")
    ref_rc = _ref_module("brain/recall_choice.py", "recall_choice")
    r_ref = _live(ref, ref_rc, str(tmp_path / "ref"), monkeypatch, **kw)
    r_new = _live(bb, RC, str(tmp_path / "new"), monkeypatch, **kw)
    assert r_ref[0] == r_new[0]                                    # replies and info, turn for turn
    assert r_ref[1] == r_new[1]                                    # the episode list, field for field
    assert r_ref[2] == r_new[2]                                    # every file of the saved home, byte for byte
    assert all(torch.equal(a, b) for a, b in zip(r_ref[3], r_new[3]))
    assert torch.equal(r_ref[4], r_new[4])
    recs = [i["recall_choice"] for _, i in r_new[0] if i.get("recall_choice")]
    if kw.get("recall_choice"):
        assert {r["took"] for r in recs} >= {"chosen"} and len({r["took"] for r in recs}) >= 2   # both paths ran
        assert not any("adapters_on" in r for r in recs)
    else:
        assert not recs and RC.STATS_FILE not in r_new[2]


# ---------------------------------------------------------------- hwq_led
def _brain(home, monkeypatch, **kw):
    """A slept hwq_led brain (day 1, night, part of day 2) on the stub."""
    _fake_night(monkeypatch)
    _ticks()
    torch.manual_seed(0)
    b = Brain(home, cortex=StubCortex(), **KW, recall_choice="hwq_led", **kw)
    for t in DAY1:
        b.hear(t)
    b.save()
    b.sleep()
    b.save()
    for t in DAY2[:3]:
        b.hear(t)
    return b


class _Spy:
    """Records, per _say call, the `on` it was handed and the consolidated switch at every speak call inside it."""

    def __init__(self, b, monkeypatch, fail_when_off=False):
        self.b, self.say, self.speak = b, [], []
        orig_say = b._say
        cls = type(b.cortex)
        orig_speak = cls.speak

        def say(text, info, active, on, erm=None):
            self.say.append(bool(on))
            return orig_say(text, info, active, on, erm)

        def speak(cx, logits, state, **k):
            self.speak.append(bool(cx.consolidated_on))
            if fail_when_off and not cx.consolidated_on:
                raise RuntimeError("speak failed")
            return orig_speak(cx, logits, state, **k)
        monkeypatch.setattr(b, "_say", say)
        monkeypatch.setattr(cls, "speak", speak)
        orig_bs = BL.blend_speak

        def blend_speak(slept, *a, **k):
            self.speak.append(bool(slept.consolidated_on))
            return orig_bs(slept, *a, **k)
        monkeypatch.setattr(BL, "blend_speak", blend_speak)

    def reset(self):
        self.say.clear()
        self.speak.clear()


def _force(b, monkeypatch, pick):
    """Make the chooser's rule D return episode index pick(hippo) (a real choice record otherwise)."""
    orig = b._rc.choose

    def choose(hippo, base, cue_text, speaker="User", exclude=()):
        j, info = orig(hippo, base, cue_text, speaker, exclude)
        k = pick(hippo)
        return k, {**info, "why": None, "score": 0.25 if info.get("score") is None else info["score"]}
    monkeypatch.setattr(b._rc, "choose", choose)


def _shipped(b, q):
    h = b.hippocampus
    ch, fz = h.choice, h.FREEZE_USE
    h.choice, h.FREEZE_USE = None, True
    try:
        return h.recall(b.cortex, b.base, q)
    finally:
        h.choice, h.FREEZE_USE = ch, fz


def test_validation():
    assert "hwq_led" in RC.MODES and RC.MODES[:2] == ("hwq", "hwq_abs")
    with pytest.raises(ValueError, match="recall_choice"):
        RC.HwqChooser("led", None, None)


def test_chooser_includes_permanent_only_in_led(tmp_path, monkeypatch):
    b = _brain(str(tmp_path / "h"), monkeypatch)
    try:
        h = b.hippocampus
        perm = {i for i, e in enumerate(h.episodes) if e.permanent}
        assert perm and len(perm) < len(h.episodes)
        seen = []
        orig = RC.decide
        monkeypatch.setattr(RC, "decide", lambda *a, **k: (seen.append(list(a[3])), orig(*a, **k))[1])
        for mode in ("hwq_led", "hwq", "hwq_abs"):
            b._rc.mode = mode
            j, info = b._rc.choose(h, b.base, "What's your name?")
            cand = set(seen[-1])
            if mode == "hwq_led":
                assert cand == set(range(len(h.episodes))) and info["n_cand"] == len(h.episodes)
            else:
                assert cand == set(range(len(h.episodes))) - perm and info["n_cand"] == len(h.episodes) - len(perm)
        b._rc.mode = "hwq_led"
        j, info = b._rc.choose(h, b.base, "What's your name?", exclude=tuple(perm))   # exclude still respected
        assert not set(seen[-1]) & perm
        b._rc.z0 = LO_Z0
        b._rc.active = True
        h.FREEZE_USE = True
        took = set()
        for q in DAY1 + DAY2 + ["Who are you?", "Do you remember my name?"]:
            if not q.endswith("?"):
                continue
            ep, sim = h.recall(b.cortex, b.base, q)
            rc = b._rc.last
            assert ep is h.episodes[rc["chosen"]] and rc["took"] == ("permanent" if ep.permanent else "lived")
            assert rc["adapters_on"] == ep.permanent
            took.add(rc["took"])
        b._rc.active = False
        assert "lived" in took
    finally:
        b.release()


def test_lived_winner_speaks_adapters_off_then_restores(tmp_path, monkeypatch):
    b = _brain(str(tmp_path / "h"), monkeypatch)
    try:
        h = b.hippocampus
        lived = max(i for i, e in enumerate(h.episodes) if not e.permanent)
        _force(b, monkeypatch, lambda hippo: lived)
        spy = _Spy(b, monkeypatch)
        _, info = b.hear("What is my cat called?")
        rc = info["recall_choice"]
        assert rc["took"] == "lived" and rc["chosen"] == lived and rc["adapters_on"] is False
        assert info["recalled"] == h.episodes[lived].text
        assert spy.say == [False] and spy.speak and not any(spy.speak)      # the reply: adapters off
        assert b.cortex.consolidated_on is True and not b._rc.active         # restored after the reply
        spy.reset()
        _, info = b.hear("I like rainy days.")                              # a statement: untouched
        assert info["recall_choice"] is None and spy.say == [True] and all(spy.speak)
        assert b.cortex.consolidated_on is True
    finally:
        b.release()


def test_restored_on_an_exception(tmp_path, monkeypatch):
    b = _brain(str(tmp_path / "h"), monkeypatch)
    try:
        lived = max(i for i, e in enumerate(b.hippocampus.episodes) if not e.permanent)
        _force(b, monkeypatch, lambda hippo: lived)
        _Spy(b, monkeypatch, fail_when_off=True)
        with pytest.raises(RuntimeError, match="speak failed"):
            b.hear("What is my cat called?")
        assert b.cortex.consolidated_on is True and not b._rc.active
    finally:
        b.release()


def test_permanent_winner_keeps_adapters_on(tmp_path, monkeypatch):
    b = _brain(str(tmp_path / "h"), monkeypatch)
    try:
        h = b.hippocampus
        perm = next(i for i, e in enumerate(h.episodes) if e.permanent)
        _force(b, monkeypatch, lambda hippo: perm)
        spy = _Spy(b, monkeypatch)
        _, info = b.hear("What's your name?")
        rc = info["recall_choice"]
        assert rc["took"] == "permanent" and rc["chosen"] == perm and rc["adapters_on"] is True
        assert info["recalled"] == h.episodes[perm].text
        assert spy.say == [True] and spy.speak and all(spy.speak)
        b.set_lesions(consolidated_off=True)                       # a lesioned brain: the record reports the actual setting
        spy.reset()
        _, info = b.hear("What's your name?")
        assert info["recall_choice"]["adapters_on"] is False and spy.say == [False]
        assert b.cortex.consolidated_on is False
    finally:
        b.release()


def test_abstention_uses_the_shipped_path(tmp_path, monkeypatch):
    b = _brain(str(tmp_path / "h"), monkeypatch)
    try:
        h = b.hippocampus
        b._rc.z0 = HI_Z0
        spy = _Spy(b, monkeypatch)
        for q in ("Where do I live?", "What is my cat called?", "What's your name?"):
            want = _shipped(b, q)
            spy.reset()
            _, info = b.hear(q)
            rc = info["recall_choice"]
            assert rc["took"] == "abstain" and rc["abstained"] and rc["chosen"] is None and rc["adapters_on"] is True
            assert info["recalled"] == (want[0].text if want[0] is not None else None)
            assert info["similarity"] == round(want[1], 3)
            assert spy.say == [True] and all(spy.speak)
        # the same turn as mode 'hwq' abstaining (the shipped path), reply for reply
        b._rc.mode = "hwq"
        q = "Where do I live?"
        b.hippocampus.FREEZE_USE = True
        st0, rr0 = [x.clone() for x in b.state], list(b._recent_replies)
        n0 = len(h.episodes)
        r_hwq, i_hwq = b.hear(q)
        b.state, b._recent_replies, h.episodes = st0, rr0, h.episodes[:n0]
        b._rc.mode = "hwq_led"
        torch.manual_seed(5)
        r_led, i_led = b.hear(q)
        assert r_led == r_hwq and i_led["recalled"] == i_hwq["recalled"]
        assert i_hwq["recall_choice"]["took"] == "original" and i_led["recall_choice"]["took"] == "abstain"
    finally:
        b.release()


def test_composes_with_the_blend(tmp_path, monkeypatch):
    """B*-gated blend on: the gate is read as with 'hwq'; on a lived-winner turn the draft (pass 1) and the blended reply
    (pass 2) are both spoken adapters off; a permanent winner keeps both on; restored after."""
    b = _brain(str(tmp_path / "h"), monkeypatch, inner_recollection=BLEND_ALWAYS)
    try:
        h = b.hippocampus
        lived = max(i for i, e in enumerate(h.episodes) if not e.permanent)
        perm = next(i for i, e in enumerate(h.episodes) if e.permanent)
        pick = {"j": lived}
        _force(b, monkeypatch, lambda hippo: pick["j"])
        spy = _Spy(b, monkeypatch)
        _, info = b.hear("What is my cat called?")
        ir, rc = info["inner_recollection"], info["recall_choice"]
        assert ir["mode"] == "blend" and ir["fired"] and ir["draft"] is not None and ir["speak_calls"] >= 1
        assert rc["took"] == "lived" and rc["adapters_on"] is False
        assert spy.say == [False, False] and spy.speak and not any(spy.speak)
        assert b.cortex.consolidated_on is True and "speak" not in b.cortex.__dict__
        pick["j"] = perm
        spy.reset()
        _, info = b.hear("What's your name?")
        assert info["inner_recollection"]["fired"] and info["recall_choice"]["took"] == "permanent"
        assert spy.say == [True, True] and all(spy.speak)
        spy.reset()
        _, info = b.hear("I like rainy days.")                      # not a question: B* not read, the OFF turn
        assert not info["inner_recollection"]["fired"] and info["recall_choice"] is None and spy.say == [True]
    finally:
        b.release()


def test_led_blend_turn_equals_hwq_blend_turn_when_adapters_inert(tmp_path, monkeypatch):
    """On the stub the slept synapses are inert (the fake night writes nothing), so switching them off must change
    nothing: an hwq_led + blend turn with a lived winner equals the hwq + blend turn choosing the same episode (the same
    gate, draft, blend record and reply). Shows the led path is the hwq blend path with only the synapse setting moved."""
    b = _brain(str(tmp_path / "h"), monkeypatch, inner_recollection=BLEND_ALWAYS)
    try:
        h = b.hippocampus
        assert not b.cortex.active                                # inert: on and off speak through the same cortex
        lived = max(i for i, e in enumerate(h.episodes) if not e.permanent)
        _force(b, monkeypatch, lambda hippo: lived)
        h.FREEZE_USE = True
        q = "What is my cat called?"
        st0, rr0, n0 = [x.clone() for x in b.state], list(b._recent_replies), len(h.episodes)
        out = {}
        for mode in ("hwq", "hwq_led"):
            b._rc.mode = mode
            b.state, b._recent_replies, h.episodes = [x.clone() for x in st0], list(rr0), h.episodes[:n0]
            torch.manual_seed(9)
            out[mode] = b.hear(q)
        (r0, i0), (r1, i1) = out["hwq"], out["hwq_led"]
        assert r0 == r1 and i0["recalled"] == i1["recalled"] == h.episodes[lived].text
        assert i0["inner_recollection"] == i1["inner_recollection"]
        assert i0["recall_choice"]["took"] == "chosen" and i1["recall_choice"]["took"] == "lived"
    finally:
        b.release()


# ---------------------------------------------------------------- lw_probe: the hled arms
def test_arm_brain_kw_hled():
    # since the 12-18 default-stack flip every arm passes a stack part it does not set as None (the pre-flip 'absent')
    off = bb.PRE_FLIP_ABSENT
    base = {"recall_choice": "hwq", "inner_recollection": dict(P.BLEND)}
    assert P.arm_brain_kw("hled", 42, base) == {**off, "sleep_seed": 42, "recall_choice": "hwq_led",
                                                "inner_recollection": P.BLEND}            # hled keeps the base blend
    assert P.arm_brain_kw("repro", 42, base) == {**off, "sleep_seed": 42, **base}
    assert P.arm_brain_kw("hled", 7, {"sleep_seed": 1}) == {**off, "sleep_seed": 1, "recall_choice": "hwq_led"}
    assert P.arm_brain_kw("hled_bl", 7, None) == {**off, "sleep_seed": 7, "recall_choice": "hwq_led",
                                                  "inner_recollection": P.BLEND}
    assert "hled" in P.ARMS and "hled_bl" in P.ARMS
    assert not P.has_hwq("hled") and not P.has_tix("hled") and not P.has_oracle("hled") and P.has_hled("hled_bl")
    assert P.void_flags("hled", {"brain_kw": {"recall_choice": "hwq_led"}, "hled": {"logged_rows": 0}}, None, None)
    assert P.void_flags("hled", {"brain_kw": {"recall_choice": "hwq_led"}, "hled": {"logged_rows": 3}}, None, None) == []


def test_lw_probe_hled_arm_end_to_end(tmp_path, monkeypatch):
    _fake_night(monkeypatch)
    monkeypatch.setattr(life, "provenance", lambda c, d: {"code_commit": None})
    monkeypatch.setattr(LW, "free_gpu", lambda: None)
    base = {**BKW, "recall_choice": "hwq", "inner_recollection": BLEND_ALWAYS}
    homes, o = str(tmp_path / "h"), str(tmp_path / "o" / "lw")
    r = LW.run(StubCortex(), 42, "dev", homes, o, ("intact",), base, log=lambda *_: None)
    clock.set(None)
    trunk = os.path.join(homes, "trunk")
    h0 = P.tree_hash(trunk)
    R, E = r["arms"]["intact"]["summary"]["R"], r["arms"]["intact"]["summary"]["E"]
    out = P.run_arms(trunk, StubCortex(), 42, ["repro", "hled"], base, work=str(tmp_path / "w"), expect_r=R,
                     expect_e=E, log=lambda *_: None)
    clock.set(None)
    assert out["trunk_unchanged"] and P.tree_hash(trunk) == h0
    rep, hl = out["arms"]["repro"], out["arms"]["hled"]
    assert rep["void"] == [] and hl["void"] == []
    assert hl["brain_kw"]["recall_choice"] == "hwq_led" and hl["brain_kw"]["inner_recollection"] == BLEND_ALWAYS
    he = hl["hled"]
    nq = sum(x["you"].strip().endswith("?") for x in hl["rows"])
    assert he["logged_rows"] == nq and sum(he["took"].values()) == nq
    assert set(he["took"]) <= {"permanent", "lived", "abstain"}
    assert he["adapters_off"] == he["took"].get("lived", 0)
    assert all(x["inner_recollection"]["mode"] == "blend" for x in hl["rows"])
    assert hl["recall_choice"]["logged_rows"] == nq
    assert "hled" not in rep and "recall_choice" not in rep        # repro's record is unchanged
    P.write_outputs(out, str(tmp_path / "o" / "p"))
    md = open(tmp_path / "o" / "p.md").read()
    assert "hippocampus-led speech" in md and "[hled " in md


def test_recall_led_gain_validation_and_default():
    import pytest
    from brain.brain import Brain
    import inspect
    sig = inspect.signature(Brain.__init__)
    # since the 12-18 flip the default is the DEFAULT stack sentinel; on a cortex with no size row (this stub) it
    # resolves to None, the pre-flip default (test_default_stack pins the resolution)
    assert sig.parameters["recall_led_gain"].default is bb.DEFAULT
    from brain.experiments import lw_probe as LP
    kw = LP.arm_brain_kw("hledg", 42, {"recall_choice": "hwq"})
    assert kw["recall_choice"] == "hwq_led" and kw["recall_led_gain"] == LP.HLEDG_GAIN == 0.5
    assert LP.arm_brain_kw("hled", 42, None)["recall_led_gain"] is None   # pre-flip 'absent' (PRE_FLIP_ABSENT)
