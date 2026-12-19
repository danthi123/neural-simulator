# Capability: Self and identity
# Record: brain/research/2026-12-17-voice-wall-research-round.md (#1 Inner recollection; Step 0 brain/experiments/voice_ir_step0.py)
# Expected-fail: none (mechanics only: OFF byte-identity vs HEAD, the two passes, the gain, records, persistence, probe equivalence)
"""Brain(inner_recollection=...) (IR, declared scaffold, default None) on the stub cortex (no model weights, CPU).

OFF: the Brain of REF (HEAD before the switch, loaded from git) and today's give the same replies and info, the same
episodes, byte-identical episodes.json / meta.json / episode files, and the same night; life_weekly (life + life_weekly of
REF) gives the same rows and nights; weekly.py of REF writes the same transcript. ON: pass 1 is the OFF turn spoken
silently and not committed; pass 2 is the frozen cortex (slept synapses off) speaking with the unlabelled draft's read
added at the gain; the records, the persistence; and life_weekly.probe_arm with the switch reproduces voice_ir_step0's
IR-U@1.0 (and IR-NONE as g=0) replies and drafts row for row (one code path, a sampling stub so the RNG matters).
"""
import importlib.util
import json
import os
import subprocess
import sys

import pytest
import torch

import brain.brain as bb
import brain.eval.life as life
import brain.eval.life_weekly as LW
import brain.experiments.voice_ir_step0 as V
from brain import clock
from brain.brain import STACK_OFF, Brain, LiveCortex, _check_inner_recollection
from brain.cortex import Cortex
from brain.tests.test_brain_key_switch import KW, ROOT, StubCortex, _Pipe
from brain.tests.test_replay_priority import _plastic_of

REF = "7df899038"   # HEAD before the switch (pinned: the OFF tests stay a comparison with the old code)
# The life_weekly OFF harness tests: test_life_weekly_off_matches_preflip compares with the commit before the 12-18
# default-stack flip; test_life_weekly_off_matches_ref_but_identity_swap keeps the REF comparison, with only the
# identity_swap row key stripped (life_weekly amendment A1, e3721a96f, an intended scoring change the REF harness predates).
PRE_FLIP = "34a3f0918"
T0 = 1_800_000_000.0
DAY = ["My cat is called Pixel.", "I drive a red Volvo.", "What is my cat called?", "My sister's name is Marguerite.",
       "What car do I drive?", "Tell me something you find interesting.", "Who is my sister?"]
BKW = {k: v for k, v in KW.items() if k != "sleep_on_restart"}


class _SPipe(_Pipe):
    """Sampling pipe: draws from the global torch RNG, so a stray or missing draw changes the replies."""

    def sample_logits(self, logits, temperature=1.0, top_p=0.3):
        p = torch.softmax(logits.float() / max(temperature, 1e-3), -1)
        return int(torch.multinomial(p, 1))


class SampleStub(StubCortex):
    def __init__(self):
        super().__init__()
        self.pipe = _SPipe()


@pytest.fixture(autouse=True)
def _clean():
    life.use_split("dev")
    yield
    life.use_split("dev")
    clock.set(None)


def _ticks():
    t = iter(range(10 ** 7))
    clock.set(lambda: T0 + next(t) * 1e-3)


def _ref_module(rel: str, name: str, ref: str = REF):
    try:
        src = subprocess.run(["git", "-C", ROOT, "show", f"{ref}:{rel}"], capture_output=True, text=True,
                             check=True).stdout
    except Exception:
        pytest.skip(f"{ref} not available")
    path = os.path.join(ROOT, os.path.dirname(rel), f"_ref_{name}_ir_test.py")
    with open(path, "w") as fh:
        fh.write(src)
    try:
        spec = importlib.util.spec_from_file_location(f"brain._ref_{name}_ir_test", path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
    finally:
        os.remove(path)
    return mod


# ---------------------------------------------------------------- validation
def test_validation_and_shorthand():
    assert _check_inner_recollection(None) is None and _check_inner_recollection(False) is None
    full = {"gain": 1.0, "turns": "all", "speaker": "carried"}
    assert _check_inner_recollection(1.0) == full == _check_inner_recollection(1) == _check_inner_recollection({"gain": 1})
    assert _check_inner_recollection({"gain": 0.5, "turns": "questions", "speaker": "fresh"}) == \
        {"gain": 0.5, "turns": "questions", "speaker": "fresh"}
    assert _check_inner_recollection(0.0)["gain"] == 0.0
    for bad in (True, "1.0", -0.1, float("inf"), float("nan"), {"g": 1.0}, {"gain": 1.0, "x": 1}, {"gain": "1"},
                {"gain": 1.0, "turns": "tellings"}, {"gain": 1.0, "speaker": "birth"}, [1.0], {"gain": True}):
        with pytest.raises(ValueError):
            _check_inner_recollection(bad)


def test_refuses_clashing_switches(tmp_path):
    with pytest.raises(ValueError, match="inner_recollection is a separate condition"):
        Brain(str(tmp_path / "a"), cortex=StubCortex(), **KW, abstain=True, inner_recollection=1.0)
    with pytest.raises(ValueError, match="arousal_gain"):
        Brain(str(tmp_path / "b"), cortex=StubCortex(), **KW, arousal_gain=1.0, arousal_calibration=(1.0, 1.0),
              inner_recollection=1.0)
    b = Brain(str(tmp_path / "c"), cortex=StubCortex(), **KW, inner_recollection=1.0)
    b.know_rule = "B"                       # an attribute set after construction is refused at the turn
    with pytest.raises(ValueError, match="know_rule"):
        b.hear("What is my cat called?")
    b.release()


# ---------------------------------------------------------------- OFF: byte-identical to REF (HEAD before the switch)
def _live(mod, home, monkeypatch, tag, seen, **kw):
    def fake_replay(plastic, base, eps, generic, **k):
        seen.setdefault(tag, []).append([t for t, _ in eps])
        return [(1.0, 0.0)] * k["steps"]
    monkeypatch.setattr(mod, "replay_into_cortex", fake_replay)
    monkeypatch.setattr(mod.Brain, "_plastic", _plastic_of)
    _ticks()
    torch.manual_seed(0)
    b = mod.Brain(home, cortex=SampleStub(), **KW, reply_monitor=1, carry_penalty=True, **kw)
    out = [b.hear(t) for t in DAY]
    b.save()
    b.sleep()
    b.save()
    out += [b.hear(t) for t in ("What is my cat called?", "I live in Norwich.")]
    b.save()
    eps = [(e.text, e.strength, e.uses, e.permanent, e.source, e.silent, e.created, e.last_used)
           for e in b.hippocampus.episodes]
    st = [x.clone() for x in b.state]
    rng = torch.get_rng_state()
    b.release()
    clock.set(None)
    d = os.path.join(home, "episodes")
    files = {f: open(os.path.join(d, f), "rb").read() for f in sorted(os.listdir(d))}
    return out, eps, open(os.path.join(home, "episodes.json"), "rb").read(), \
        open(os.path.join(home, "meta.json"), "rb").read(), files, st, rng


@pytest.mark.parametrize("kw", [{}, {"inner_recollection": None}, {"inner_recollection": False}])
def test_off_is_byte_identical_to_head(tmp_path, monkeypatch, kw):
    ref = _ref_module("brain/brain.py", "brain")
    seen = {}
    r_ref = _live(ref, str(tmp_path / "ref"), monkeypatch, "ref", seen)
    r_new = _live(bb, str(tmp_path / "new"), monkeypatch, "new", seen, **kw)
    assert r_ref[0] == r_new[0]                                    # replies and info, turn for turn
    assert all("inner_recollection" not in info for _, info in r_new[0])
    assert r_ref[1] == r_new[1]                                    # the episode list, field for field
    assert r_ref[2] == r_new[2]                                    # episodes.json
    assert r_ref[3] == r_new[3] and b'"inner_recollection"' not in r_new[3]   # meta.json
    assert r_ref[4] == r_new[4]                                    # every episode file, byte for byte
    assert all(torch.equal(a, b) for a, b in zip(r_ref[5], r_new[5]))   # the carried conversation state
    assert torch.equal(r_ref[6], r_new[6])                         # the same RNG draws
    assert seen["ref"] == seen["new"] and len(seen["new"]) == 1


# ---------------------------------------------------------------- ON: the two passes
@pytest.fixture
def slept(monkeypatch):
    """A 'slept' stub: with the consolidated synapses active the live cortex adds a fixed bias to every logit (so the
    slept and the frozen speaker say different things); raw_cortex is never biased. `calls` logs (consolidated_on,
    active) at each speak."""
    calls = []
    bias = torch.linspace(-2.0, 2.0, _Pipe.V)

    def fwd(self, tokens, state):
        logits, st = self.raw.forward(tokens, state)
        return (logits + bias if self.active else logits), st

    real_speak = LiveCortex.speak

    def speak(self, logits, state, **kw):
        calls.append((self.consolidated_on, self.active))
        return real_speak(self, logits, state, **kw)
    monkeypatch.setattr(LiveCortex, "forward", fwd)
    monkeypatch.setattr(LiveCortex, "speak", speak)
    monkeypatch.setattr(LiveCortex, "read", lambda self, text, state=None: Cortex.read(self, text, state))
    monkeypatch.setattr(bb, "replay_into_cortex", lambda *a, **k: [(1.0, 0.0)] * k["steps"])
    monkeypatch.setattr(Brain, "_plastic", _plastic_of)
    return calls


def _brain(home, **kw):
    _ticks()
    b = Brain(home, cortex=SampleStub(), **KW, **kw)
    b.cortex._changed = True       # the slept synapses are "on" (the fixture's bias)
    return b


def _manual_turn(b, text, g, speaker="carried"):
    """What the switch must do, computed by hand: the OFF turn's draft (from the same RNG), the frozen read of the
    unlabelled draft from birth, added at g; the frozen cortex reads the turn and speaks from the RNG pass 1 started at."""
    rng = bb._rng_get()
    raw = b.raw_cortex
    state = [x.clone() for x in (b.base if speaker == "fresh" else b.state)]
    eps0 = [(e.uses, e.strength, e.last_used) for e in b.hippocampus.episodes]
    info = {}
    draft = b._speak_turn(text, info, True, None)[0]
    for e, (u, s, t) in zip(b.hippocampus.episodes, eps0):
        e.uses, e.strength, e.last_used = u, s, t
    bb._rng_set(rng)
    _, st = raw.read(f"{draft}\n\n", b.base)
    delta = [None if d is None else d.half().cpu() for d in raw.matrix_delta(st, b.base)]
    active = Cortex.add_delta(state, delta, g) if g > 0 else state
    logits, st2 = raw.read(f"User: {text}\n\nAssistant:", active)
    reply = raw.speak(logits, st2)[0]
    bb._rng_set(rng)
    return draft, reply


@pytest.mark.parametrize("speaker", ["carried", "fresh"])
def test_on_two_passes_draft_not_committed_frozen_speaker(tmp_path, slept, speaker):
    b = _brain(str(tmp_path / "h"), inner_recollection={"gain": 1.0, "speaker": speaker})
    for t in DAY[:2]:
        b.hear(t)                                                 # a carried conversation first
    for text in ("What is my cat called?", "I live in Norwich."):
        torch.manual_seed(7)
        st0, n_eps, turns, recent = [x.clone() for x in b.state], len(b.hippocampus.episodes), b.meta["turns"], \
            list(b._recent_replies)
        draft, want = _manual_turn(b, text, 1.0, speaker)
        assert all(torch.equal(x, y) for x, y in zip(b.state, st0))
        torch.manual_seed(7)
        del slept[:]
        reply, info = b.hear(text)
        ir = info["inner_recollection"]
        assert ir["draft"] == draft and reply == want             # pass 1 = the OFF turn; pass 2 = the frozen speaker
        assert slept == [(True, True), (False, False)]            # pass 1 slept synapses on, pass 2 off
        assert ir["applied"] and ir["gain"] == 1.0 and ir["speaker"] == speaker and ir["delta_norm"] > 0
        # committed once: the exchange read into the CARRIED state with the slept synapses on; one telling stored
        assert all(torch.equal(x, y) for x, y in zip(b.state, b.commit_exchange(text, reply, st0)))
        assert len(b.hippocampus.episodes) == n_eps + (text.endswith("."))
        if text.endswith("."):
            assert b.hippocampus.episodes[-1].text == f"User: {text}"   # the user telling, stored exactly as today
        assert b.meta["turns"] == turns + 1 and b._recent_replies == recent + [reply]
        assert b.inner_recollection_log[-1] == {"q": text, **ir, "reply": reply}
    b.release()


def test_pass1_restores_monitor_and_carry(tmp_path, slept):
    b = _brain(str(tmp_path / "h"), reply_monitor=1, carry_penalty=True, inner_recollection=1.0)
    b.hear(DAY[0])
    n, occ = len(b.monitor_log), dict(b._occ)
    reply, info = b.hear("What is my cat called?")
    assert len(b.monitor_log) == n + 1                            # one record: pass 2's (pass 1's put back)
    assert "draft_withheld" in info["inner_recollection"] and "withheld" in info
    assert b._occ != occ                                          # pass 2's draws counted; pass 1's are not
    b.release()


@pytest.mark.parametrize("g", [0.5, 0.0])
def test_gain(tmp_path, slept, monkeypatch, g):
    alphas = []
    real = Cortex.add_delta

    def spy(state, delta, alpha):
        alphas.append(alpha)
        return real(state, delta, alpha)
    b = _brain(str(tmp_path / "h"), inner_recollection=g)
    b.hear(DAY[0])
    monkeypatch.setattr(Cortex, "add_delta", staticmethod(spy))
    torch.manual_seed(3)
    draft, want = _manual_turn(b, "Where do I live?", g)
    del alphas[:]
    torch.manual_seed(3)
    reply, info = b.hear("Where do I live?")
    assert reply == want and info["inner_recollection"]["draft"] == draft
    assert info["inner_recollection"]["applied"] is (g > 0)
    hg = b.hippocampus.GAIN                                       # pass 1: the native fetch at the hippocampal gain
    assert alphas == ([hg, g] if g > 0 else [hg])                # pass 2: the draft once, at g (nothing at g = 0)
    b.release()


def test_turns_questions_only(tmp_path, slept):
    b = _brain(str(tmp_path / "h"), inner_recollection={"gain": 1.0, "turns": "questions"})
    _, i1 = b.hear("My cat is called Pixel.")
    _, i2 = b.hear("What is my cat called?")
    assert "inner_recollection" not in i1 and "inner_recollection" in i2
    b.release()


# ---------------------------------------------------------------- persistence
def _meta(home):
    return json.load(open(os.path.join(home, "meta.json")))


def test_persistence(tmp_path):
    h = str(tmp_path / "h")
    b = Brain(h, cortex=StubCortex(), **KW, inner_recollection=1.0)
    b.save()
    b.release()
    assert _meta(h)["inner_recollection"] == {"gain": 1.0, "turns": "all", "speaker": "carried"}
    b = Brain(h, cortex=StubCortex(), **KW)                       # None = what the home stored
    assert b.inner_recollection == {"gain": 1.0, "turns": "all", "speaker": "carried"}
    assert "inner_recollection" not in b.meta
    b.release()
    b = Brain(h, cortex=StubCortex(), **KW, inner_recollection={"gain": 0.5, "speaker": "fresh"})   # a given value wins
    assert b.inner_recollection["gain"] == 0.5
    b.save()
    b.release()
    assert _meta(h)["inner_recollection"]["speaker"] == "fresh"
    b = Brain(h, cortex=StubCortex(), **KW, inner_recollection=False)   # explicitly off
    assert b.inner_recollection is None
    b.save()
    b.release()
    assert "inner_recollection" not in _meta(h)
    b = Brain(h, cortex=StubCortex(), **KW)
    assert b.inner_recollection is None
    b.release()
    h2 = str(tmp_path / "bad")
    os.makedirs(h2)
    Brain(h2, cortex=StubCortex(), **KW).release()
    m = _meta(h2)
    m["inner_recollection"] = {"gain": -1}
    json.dump(m, open(os.path.join(h2, "meta.json"), "w"))
    with pytest.raises(ValueError):
        Brain(h2, cortex=StubCortex(), **KW)
    m["inner_recollection"] = 1.0
    json.dump(m, open(os.path.join(h2, "meta.json"), "w"))
    with pytest.raises(ValueError, match="separate condition"):   # a saved ON home refuses a clashing switch
        Brain(h2, cortex=StubCortex(), **KW, abstain=True)


# ---------------------------------------------------------------- life_weekly probe == voice_ir_step0 IR-U
def _fake_sleep(monkeypatch):
    monkeypatch.setattr(bb, "replay_into_cortex", lambda *a, **k: [])
    monkeypatch.setattr(Brain, "_plastic", lambda self: type("P", (), {"parameters": lambda s: [], "B_k": {}, "B_v": {},
                                                                       "adapter_norm": lambda s: 0.0})())
    monkeypatch.setattr(life, "provenance", lambda c, d: {"code_commit": None})


@pytest.fixture(scope="module")
def trunk(tmp_path_factory):
    mp = pytest.MonkeyPatch()
    try:
        _fake_sleep(mp)
        d = tmp_path_factory.mktemp("lw")
        LW.run(StubCortex(), 42, "dev", str(d / "h"), str(d / "lw_s42"), ("intact",), BKW, log=lambda *_: None)
    finally:
        mp.undo()
    return d


def test_life_weekly_probe_reproduces_voice_ir_step0(trunk, tmp_path, monkeypatch):
    _fake_sleep(monkeypatch)
    res = json.load(open(trunk / "lw_s42.json"))
    seed = res["seed"]
    qs, ctx = V.rebuild(res)
    rows_q = [q for q in qs if q["kind"] in LW.R_KINDS or q["kind"].startswith("open-") or q["kind"] in V.NEVER_KINDS]
    bkw = {k: (tuple(v) if isinstance(v, list) else v) for k, v in res["brain_kw"].items()}
    tr = str(trunk / "h" / "trunk")
    sha = V._tree_sha(tr)
    cortex = SampleStub()
    sim = life.SimClock()
    clock.set(sim.now)
    probe = V.ir_arms(tr, cortex, rows_q, ctx, sim, seed, bkw, str(tmp_path / "w"), gains=(1.0,), log=lambda *_: None)
    on = {g: LW.probe_arm(tr, cortex, "intact", rows_q, ctx, sim, seed, {**bkw, "inner_recollection": g},
                          str(tmp_path / "w")) for g in (1.0, 0.0)}
    clock.set(None)
    assert V._tree_sha(tr) == sha
    want_u = {r["qid"]: r["brain"] for r in probe["arms"]["IR-U@1.0"]["rows"]}
    want_n = {r["qid"]: r["brain"] for r in probe["arms"]["IR-NONE"]["rows"]}
    got_u = {r["qid"]: r["brain"] for r in on[1.0]["rows"]}
    got_n = {r["qid"]: r["brain"] for r in on[0.0]["rows"]}
    assert len(want_u) == len(rows_q) == 28
    assert got_u == want_u                                        # IR-U@1.0, row for row
    assert got_n == want_n                                        # IR-NONE = the switch at g = 0
    assert {r["qid"]: r["inner_recollection"]["draft"] for r in on[1.0]["rows"]} == \
        {q: p["draft"] for q, p in probe["pass1"].items()}       # the same silent drafts
    assert all(r["inner_recollection"]["applied"] for r in on[1.0]["rows"])
    assert not any(r["inner_recollection"]["applied"] for r in on[0.0]["rows"])
    assert got_u != got_n                                         # the draft's read changes replies (not vacuous)
    assert on[1.0]["dropped_probe_episodes"] == 0 and on[1.0]["use_touched_questions"] == 0
    md = LW._row_md({**on[1.0]["rows"][0], "you": "q"})
    assert "_[draft: " in md


# ---------------------------------------------------------------- OFF: the harnesses of REF write the same thing
def _life_weekly_vs(ref, tmp_path, monkeypatch):
    """The life_weekly harness (life + life_weekly) at commit `ref` vs HEAD, both on today's brain with the default
    stack explicitly off. -> ({tag: run result}, {tag: markdown})."""
    _fake_sleep(monkeypatch)
    import brain.eval as BE
    saved = sys.modules.get("brain.eval.life")
    ref_life = _ref_module("brain/eval/life.py", "life", ref)
    sys.modules["brain.eval.life"] = ref_life
    BE.life = ref_life                          # `from brain.eval import life` reads the package attribute first
    try:
        ref_lw = _ref_module("brain/eval/life_weekly.py", "life_weekly", ref)
    finally:
        sys.modules["brain.eval.life"] = saved
        BE.life = saved
    assert ref_lw.life is ref_life
    monkeypatch.setattr(ref_life, "provenance", lambda c, d: {"code_commit": None})
    out = {}
    for tag, mod in (("ref", ref_lw), ("new", LW)):
        torch.manual_seed(0)
        r = mod.run(SampleStub(), 43, "dev", str(tmp_path / tag), str(tmp_path / f"o_{tag}"), ("intact",),
                    {**BKW, **STACK_OFF}, log=lambda *_: None)   # the default stack explicitly off (12-18 flip)
        out[tag] = r
    return out, {t: open(tmp_path / f"o_{t}.md").read() for t in out}


def test_life_weekly_off_matches_preflip(tmp_path, monkeypatch):
    """Against the pre-flip commit PRE_FLIP (34a3f0918): the OFF harness is unchanged by the default-stack flip."""
    out, md = _life_weekly_vs(PRE_FLIP, tmp_path, monkeypatch)
    strip = lambda rows: [{k: v for k, v in x.items() if k != "seconds"} for x in rows]   # noqa: E731
    assert [strip(d["rows"]) for d in out["ref"]["lived"]] == [strip(d["rows"]) for d in out["new"]["lived"]]
    assert out["ref"]["arms"]["intact"]["rows"] == out["new"]["arms"]["intact"]["rows"]
    assert not any("inner_recollection" in x for d in out["new"]["lived"] for x in d["rows"])
    cut = lambda s: [l for l in s.splitlines() if l.startswith("- ")]   # noqa: E731   the row lines
    assert cut(md["ref"]) == cut(md["new"])


def test_life_weekly_off_matches_ref_but_identity_swap(tmp_path, monkeypatch):
    """Against REF (7df899038, before the inner-recollection switch): equal except life_weekly amendment A1's
    identity_swap row key (e3721a96f, an intended scoring change). No row here is a swap, so its `ok` is untouched."""
    out, md = _life_weekly_vs(REF, tmp_path, monkeypatch)
    strip = lambda rows: [{k: v for k, v in x.items() if k not in ("seconds", "identity_swap")} for x in rows]  # noqa: E731
    new_probe = out["new"]["arms"]["intact"]["rows"]
    assert not any(x.get("identity_swap") for x in new_probe)
    assert [strip(d["rows"]) for d in out["ref"]["lived"]] == [strip(d["rows"]) for d in out["new"]["lived"]]
    assert strip(out["ref"]["arms"]["intact"]["rows"]) == strip(new_probe)
    cut = lambda s: [l for l in s.splitlines() if l.startswith("- ")]   # noqa: E731   the row lines
    assert cut(md["ref"]) == cut(md["new"])


def _weekly_run(mod, tmp_path, tag, monkeypatch, extra=()):
    class _B(Brain):
        def __init__(self, home, **kw):
            super().__init__(home, **{**KW, "sleep_on_restart": True, **kw})
    monkeypatch.setattr(mod, "Brain", _B)
    monkeypatch.setattr(bb, "replay_into_cortex", lambda *a, **k: [(1.0, 0.0)] * k["steps"])
    monkeypatch.setattr(Brain, "_plastic", _plastic_of)
    _ticks()
    out = str(tmp_path / f"{tag}.md")
    mod.main(["--out", out, "--homes", str(tmp_path / f"h_{tag}"), "--shared-sleep", "--seed", "5",
              "--self-completion", *extra], cortex=SampleStub())
    clock.set(None)
    return out


def test_weekly_off_matches_head_and_on_writes_drafts(tmp_path, monkeypatch, capsys):
    import brain.eval.weekly as W
    ref_w = _ref_module("brain/eval/weekly.py", "weekly")
    o_ref = _weekly_run(ref_w, tmp_path, "ref", monkeypatch)
    o_off = _weekly_run(W, tmp_path, "off", monkeypatch)
    assert open(o_ref).read() == open(o_off).read()               # the carried weekly OFF: the same transcript
    assert not os.path.exists(o_off + ".ir.json")
    o_on = _weekly_run(W, tmp_path, "on", monkeypatch, ("--inner-recollection", "1.0"))
    txt = open(o_on).read()
    assert txt.count("_[draft: ") == 8 + 8 + 8 and "inner recollection {'gain': 1.0" in txt
    ir = json.load(open(o_on + ".ir.json"))
    assert sum(len(v) for v in ir.values()) == 24 and all(r["applied"] for v in ir.values() for r in v)
    with pytest.raises(SystemExit):
        W.main(["--inner-recollection", "-1", "--out", str(tmp_path / "x.md")], cortex=SampleStub())
