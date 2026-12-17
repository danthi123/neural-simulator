# Capability: Self and identity
# Record: brain/research/2026-12-17-voice-wall-research-round.md (B*-gated blend Step 0 PASS; next: live switch)
# Expected-fail: none (mechanics only: OFF and IR mode byte-identical vs HEAD, not-fired = OFF turn, fired = the probe's blend, records, persistence)
"""Brain(inner_recollection={"mode": "blend", ...}) (the B*-gated per-token blend, declared scaffold, default OFF) on the
stub cortex (no model weights, CPU).

OFF and the existing IR mode: today's Brain gives exactly what the Brain of HEAD (before the blend mode, loaded from git)
gives (replies, info, episodes, episode files, episodes.json, meta.json, state, RNG). BLEND: a turn where B* does not
fire is the switch-off turn exactly (reply, state, store, RNG); a fired turn at lam 0 or gain 0 is the OFF turn too
(pass 1 uncommitted, RNG put back); a fired turn is committed once into the carried state; "fresh" speaks from birth;
life_weekly.probe_arm with the switch reproduces voice_blend_gated's GATED rows row for row (one shared blend
implementation, brain/blend.py); the records, persistence, weekly.py and life_weekly wiring.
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
import brain.experiments.voice_blend_gated as G
import brain.experiments.voice_ir_step0 as V
from brain import blend as BL
from brain import clock
from brain.brain import Brain, _check_inner_recollection
from brain.tests.test_brain_key_switch import KW, ROOT, StubCortex
from brain.tests.test_inner_recollection import (DAY, BKW, SampleStub, _brain, _clean, _fake_sleep,  # noqa: F401
                                                 _ticks, slept, trunk)
from brain.tests.test_replay_priority import _plastic_of

HEAD = "46e30398b"   # HEAD before the blend mode (pinned: the OFF / IR-mode tests stay a comparison with the old code)
INF, NINF = float("inf"), float("-inf")


def _blend(**kw):
    return {"mode": "blend", **kw}


def _ref_module(rel: str, name: str):
    try:
        src = subprocess.run(["git", "-C", ROOT, "show", f"{HEAD}:{rel}"], capture_output=True, text=True,
                             check=True).stdout
    except Exception:
        pytest.skip(f"{HEAD} not available")
    path = os.path.join(ROOT, os.path.dirname(rel), f"_ref_{name}_blend_test.py")
    with open(path, "w") as fh:
        fh.write(src)
    try:
        spec = importlib.util.spec_from_file_location(f"brain._ref_{name}_blend_test", path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
    finally:
        os.remove(path)
    return mod


# ---------------------------------------------------------------- validation
def test_validation():
    full = {"mode": "blend", "lam": 1.0, "gain": 0.5, "gate": "bstar", "speaker": "carried"}
    assert _check_inner_recollection({"mode": "blend"}) == full
    assert _check_inner_recollection(_blend(lam=1, gain=0.5, gate="bstar")) == full
    assert _check_inner_recollection(_blend(lam=0.5, gain=1.0, speaker="fresh", bar=0.9)) == \
        {"mode": "blend", "lam": 0.5, "gain": 1.0, "gate": "bstar", "speaker": "fresh", "bar": 0.9}
    assert _check_inner_recollection(_blend(lam=0, gain=0))["lam"] == 0.0
    # IR mode unchanged; "mode": "ir" is accepted and dropped (the stored IR dict keeps its old form)
    ir = {"gain": 1.0, "turns": "all", "speaker": "carried"}
    assert _check_inner_recollection(1.0) == ir == _check_inner_recollection({"mode": "ir", "gain": 1.0})
    for bad in (_blend(lam=-1), _blend(gain=INF), _blend(lam=float("nan")), _blend(gate="fok"), _blend(speaker="birth"),
                _blend(turns="questions"), _blend(lam="1"), _blend(gain=True), _blend(bar="0.8"),
                _blend(bar=float("nan")), {"mode": "mix", "gain": 1.0}, {"mode": "ir", "gain": 1.0, "lam": 1.0}):
        with pytest.raises(ValueError):
            _check_inner_recollection(bad)


def test_refuses_clashing_switches_and_needs_a_bar(tmp_path):
    with pytest.raises(ValueError, match="inner_recollection is a separate condition"):
        Brain(str(tmp_path / "a"), cortex=StubCortex(), **KW, abstain=True, inner_recollection=_blend())
    b = Brain(str(tmp_path / "b"), cortex=StubCortex(), **KW, inner_recollection=_blend())   # stub: no size row
    with pytest.raises(ValueError, match="no B\\* bar"):   # the first heard turn (every turn is gated)
        b.hear("My cat is called Pixel.")
    b.release()


# ---------------------------------------------------------------- OFF and IR mode: byte-identical to HEAD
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
    out += [b.hear(t) for t in ("What is my cat called?", "Who is my sister?", "I live in Norwich.")]
    b.save()
    eps = [(e.text, e.strength, e.uses, e.permanent, e.source, e.silent, e.created, e.last_used)
           for e in b.hippocampus.episodes]
    st = [x.clone() for x in b.state]
    rng = torch.get_rng_state()
    extra = (list(b.monitor_log), dict(b._occ), list(b._recent_replies), list(b.inner_recollection_log)
             if hasattr(b, "inner_recollection_log") else None)
    b.release()
    clock.set(None)
    d = os.path.join(home, "episodes")
    files = {f: open(os.path.join(d, f), "rb").read() for f in sorted(os.listdir(d))}
    return {"out": out, "eps": eps, "epj": open(os.path.join(home, "episodes.json"), "rb").read(),
            "meta": open(os.path.join(home, "meta.json"), "rb").read(), "files": files, "state": st, "rng": rng,
            "monitor": extra[0], "occ": extra[1], "recent": extra[2], "log": extra[3]}


def _same(a, b, info=True, meta=True):
    if info:
        assert a["out"] == b["out"]                                # replies and info, turn for turn
    else:
        assert [r for r, _ in a["out"]] == [r for r, _ in b["out"]]
        strip = lambda i: {k: v for k, v in i.items() if k != "inner_recollection"}   # noqa: E731
        assert [strip(i) for _, i in a["out"]] == [strip(i) for _, i in b["out"]]
    for k in ("eps", "epj", "files", "monitor", "occ", "recent"):
        assert a[k] == b[k], k
    if meta:
        assert a["meta"] == b["meta"]
    else:
        strip = lambda m: {k: v for k, v in json.loads(m).items() if k != "inner_recollection"}   # noqa: E731
        assert strip(a["meta"]) == strip(b["meta"])
    assert all(torch.equal(x, y) for x, y in zip(a["state"], b["state"]))   # the carried conversation state
    assert torch.equal(a["rng"], b["rng"])                         # the same RNG draws


@pytest.mark.parametrize("kw", [{}, {"inner_recollection": None}, {"inner_recollection": False},
                                {"inner_recollection": 1.0},
                                {"inner_recollection": {"gain": 0.5, "turns": "questions", "speaker": "fresh"}}])
def test_off_and_ir_mode_byte_identical_to_head(tmp_path, monkeypatch, kw):
    ref = _ref_module("brain/brain.py", "brain")
    seen = {}
    r_ref = _live(ref, str(tmp_path / "ref"), monkeypatch, "ref", seen, **kw)
    r_new = _live(bb, str(tmp_path / "new"), monkeypatch, "new", seen, **kw)
    _same(r_ref, r_new)
    assert r_ref["log"] == r_new["log"]                            # IR mode: the same per-turn records
    assert seen["ref"] == seen["new"] and len(seen["new"]) == 1
    if not kw.get("inner_recollection"):
        assert b'"inner_recollection"' not in r_new["meta"] and r_new["log"] == []


# ---------------------------------------------------------------- BLEND: not fired = the OFF turn exactly
def test_gate_never_firing_is_the_off_turn(tmp_path, monkeypatch):
    seen = {}
    off = _live(bb, str(tmp_path / "off"), monkeypatch, "off", seen)
    reads = []
    real = bb.Brain._blend_gate

    def spy(self, text, bar):
        r = real(self, text, bar)
        reads.append(r)
        return r
    monkeypatch.setattr(bb.Brain, "_blend_gate", spy)
    on = _live(bb, str(tmp_path / "on"), monkeypatch, "on", seen, inner_recollection=_blend(bar=INF))
    _same(off, on, info=False, meta=False)
    assert seen["off"] == seen["on"]
    recs = [i["inner_recollection"] for _, i in on["out"]]
    assert len(recs) == len(on["out"]) and not any(r["fired"] or r["applied"] or r["draft"] for r in recs)
    assert any(r["read"] and r["rho"] is not None for r in recs)   # B* was really read on the questions
    assert all(r["read"] == t.endswith("?") for r, t in zip(recs, DAY))
    assert len(reads) == len(on["out"])
    assert json.loads(on["meta"])["inner_recollection"]["mode"] == "blend"


@pytest.mark.parametrize("arm", [_blend(lam=0.0, gain=0.5, bar=NINF), _blend(lam=1.0, gain=0.0, bar=NINF)])
def test_fired_with_nothing_to_add_is_the_off_turn(tmp_path, monkeypatch, arm):
    """Every question fires (bar -inf); at lam 0 or gain 0 the contrast is 0, so pass 1 (uncommitted, RNG put back)
    plus the blend reply must be the OFF turn exactly, through the reply monitor and the carry counts."""
    seen = {}
    off = _live(bb, str(tmp_path / "off"), monkeypatch, "off", seen)
    on = _live(bb, str(tmp_path / "on"), monkeypatch, "on", seen, inner_recollection=arm)
    _same(off, on, info=False, meta=False)
    recs = [i["inner_recollection"] for _, i in on["out"]]
    fired = [r for r in recs if r["fired"]]
    assert len(fired) == sum(t.endswith("?") for t in DAY) + 2 and all(r["draft"] is not None for r in fired)
    assert all(r["flips"] == 0 for r in fired)
    assert all(r["draft"] == rep for (rep, i) in on["out"] if i["inner_recollection"]["fired"]
               for r in [i["inner_recollection"]])                 # the silent draft IS the reply here


# ---------------------------------------------------------------- BLEND: a fired turn
def test_fired_turn_carried_committed_once_and_records(tmp_path, slept):
    b = _brain(str(tmp_path / "h"), reply_monitor=1, carry_penalty=True,
               inner_recollection=_blend(lam=1.0, gain=0.5, bar=NINF))
    for t in DAY[:2]:
        b.hear(t)                                                  # a carried conversation first (tellings: not read)
    assert [r["read"] for r in b.inner_recollection_log] == [False, False]
    text = "What is my cat called?"
    st0, n_eps, turns, recent = [x.clone() for x in b.state], len(b.hippocampus.episodes), b.meta["turns"], \
        list(b._recent_replies)
    n_mon, uses = len(b.monitor_log), [e.uses for e in b.hippocampus.episodes]
    torch.manual_seed(7)
    del slept[:]
    reply, info = b.hear(text)
    ir = info["inner_recollection"]
    assert ir["fired"] and ir["read"] and ir["applied"] and ir["draft"] is not None and ir["delta_norm"] > 0
    assert (ir["lam"], ir["gain"], ir["speaker"], ir["gate"], ir["bar"]) == (1.0, 0.5, "carried", "bstar", NINF)
    assert ir["speak_calls"] >= 1 and ir["steps"] >= ir["reply_steps"] >= 0 and ir["flips"] >= ir["reply_flips"]
    assert len(ir["first_flips"]) == min(8, ir["reply_flips"]) and "draft_withheld" in ir and "withheld" in info
    assert all(c == (True, True) for c in slept[:1])               # pass 1 speaks with the slept synapses
    assert len(slept) == 1                                         # pass 2 goes through the blend, not Cortex.speak
    # committed once: the exchange read into the CARRIED state; no episode for a question; one monitor record
    assert all(torch.equal(x, y) for x, y in zip(b.state, b.commit_exchange(text, reply, st0)))
    assert len(b.hippocampus.episodes) == n_eps and len(b.monitor_log) == n_mon + 1
    assert sum(e.uses for e in b.hippocampus.episodes) - sum(uses) <= 1   # one fetch's use update (as OFF), not two
    assert b.meta["turns"] == turns + 1 and b._recent_replies == recent + [reply]
    assert b.inner_recollection_log[-1] == {"q": text, **ir, "reply": reply}
    b.release()


def test_blend_changes_replies_with_the_slept_tilt(tmp_path, slept):
    """Not vacuous: with the slept synapses tilting the speaker, the blend changes argmaxes and some replies."""
    texts = ["What is my cat called?", "What car do I drive?", "Who is my sister?", "Where do I live?"]

    def run(**kw):
        b = _brain(str(tmp_path / f"h{len(kw)}{kw.get('inner_recollection', {}).get('lam', '')}"), **kw)
        for t in DAY[:2]:
            b.hear(t)
        out = []
        for t in texts:
            torch.manual_seed(11)
            out.append(b.hear(t))
        b.release()
        return out
    off = run()
    on = run(inner_recollection=_blend(lam=4.0, gain=1.0, bar=NINF))
    assert sum(i["inner_recollection"]["flips"] for _, i in on) > 0
    assert [r for r, _ in on] != [r for r, _ in off]
    assert on[0][1]["inner_recollection"]["draft"] == off[0][0]     # first fired turn: the draft is the OFF reply


def test_fresh_speaker_is_the_birth_state_turn(tmp_path, slept):
    """"fresh": the draft and the reply are spoken from the birth state with no reply history (= a carried-mode turn
    on a brain whose state was reset to birth), and the exchange is committed to the CARRIED state."""
    text = "What is my cat called?"
    res = {}
    for spk in ("fresh", "carried"):
        b = _brain(str(tmp_path / spk), inner_recollection=_blend(lam=1.0, gain=0.5, bar=NINF, speaker=spk))
        for t in DAY[:2]:
            torch.manual_seed(3)
            b.hear(t)
        st0, rec0 = [x.clone() for x in b.state], list(b._recent_replies)
        if spk == "carried":
            b.state, b._recent_replies = [x.clone() for x in b.base], []
        torch.manual_seed(5)
        reply, info = b.hear(text)
        res[spk] = (reply, info["inner_recollection"]["draft"])
        if spk == "fresh":
            assert all(torch.equal(x, y) for x, y in zip(b.state, b.commit_exchange(text, reply, st0)))
            assert b._recent_replies == rec0 + [reply]
        b.release()
    assert res["fresh"] == res["carried"]


# ---------------------------------------------------------------- life_weekly probe == voice_blend_gated GATED rows
@pytest.mark.parametrize("speaker", ["carried", "fresh"])
def test_life_weekly_probe_reproduces_voice_blend_gated(trunk, tmp_path, monkeypatch, speaker):
    _fake_sleep(monkeypatch)
    res = json.load(open(trunk / "lw_s42.json"))
    seed = res["seed"]
    qs, ctx = V.rebuild(res)
    rows_q = [q for q in qs if G.kind_group(q["kind"]) is not None]
    bkw = {k: (tuple(v) if isinstance(v, list) else v) for k, v in res["brain_kw"].items()}
    tr = str(trunk / "h" / "trunk")
    sha = V._tree_sha(tr)
    bar, lam, g = 0.3, 1.0, 0.5                                     # a stub bar that fires on some rows, not all
    cortex = SampleStub()
    w = tmp_path / "w"
    os.makedirs(w)
    probe = G.run_seed(cortex, str(trunk / "lw_s42.json"), tr, str(w), arms=((lam, g),), bar=bar,
                       log=lambda *_: None)
    sim = life.SimClock()
    clock.set(sim.now)
    on = LW.probe_arm(tr, cortex, "intact", rows_q, ctx, sim, seed,
                      {**bkw, "inner_recollection": _blend(lam=lam, gain=g, bar=bar, speaker=speaker)}, str(w))
    clock.set(None)
    assert V._tree_sha(tr) == sha
    want = {r["qid"]: r for r in probe["gated"]["arms"][G.arm_name(lam, g)]["rows"]}
    got = {r["qid"]: r for r in on["rows"]}
    assert set(got) == set(want) and len(got) == 28
    fired = {q for q, r in probe["gated"]["bstar"].items() if r["fire"]}
    assert 0 < len(fired) < 28                                     # both branches exercised
    for q, r in got.items():
        ir = r["inner_recollection"]
        assert r["brain"] == want[q]["brain"], q                    # the reply, row for row
        assert ir["fired"] == (q in fired) and ir["rho"] == probe["gated"]["bstar"][q]["rho"]
        if ir["fired"]:
            assert ir["draft"] == probe["gated"]["drafts"][q]       # the same silent draft
            assert ir["flips"] == want[q]["blend"]["flips"] and ir["steps"] == want[q]["blend"]["steps"]
        else:
            assert ir["draft"] is None and r["brain"] == {x["qid"]: x for x in probe["gated"]["intact"]}[q]["brain"]
    assert any(got[q]["brain"] != {x["qid"]: x for x in probe["gated"]["intact"]}[q]["brain"] for q in fired)
    assert on["dropped_probe_episodes"] == 0 and on["use_touched_questions"] == 0
    md = [LW._row_md({**on["rows"][i], "you": "q"}) for i in range(len(on["rows"]))]
    assert any("_[blend: B* rho" in m and "; draft: " in m for m in md) and any("not fired]_" in m for m in md)


def test_shared_implementation():
    import brain.experiments.voice_blend_step0 as B
    assert B.blend_speak is BL.blend_speak and B.frozen_streams is BL.frozen_streams and B._Blend is BL.Blend
    assert B.contrast is BL.contrast and G.B is B


# ---------------------------------------------------------------- persistence
def _meta(home):
    return json.load(open(os.path.join(home, "meta.json")))


def test_persistence(tmp_path):
    h = str(tmp_path / "h")
    full = _check_inner_recollection(_blend(bar=0.5))
    b = Brain(h, cortex=StubCortex(), **KW, inner_recollection=_blend(bar=0.5))
    b.save()
    b.release()
    assert _meta(h)["inner_recollection"] == full
    b = Brain(h, cortex=StubCortex(), **KW)                         # None = what the home stored
    assert b.inner_recollection == full and "inner_recollection" not in b.meta
    b.release()
    b = Brain(h, cortex=StubCortex(), **KW, inner_recollection=1.0)   # a given value wins (here: IR mode)
    b.save()
    b.release()
    assert _meta(h)["inner_recollection"] == {"gain": 1.0, "turns": "all", "speaker": "carried"}
    b = Brain(h, cortex=StubCortex(), **KW, inner_recollection=False)   # explicitly off
    b.save()
    b.release()
    assert "inner_recollection" not in _meta(h)
    m = _meta(h)
    m["inner_recollection"] = _blend(lam=-1)
    json.dump(m, open(os.path.join(h, "meta.json"), "w"))
    with pytest.raises(ValueError):
        Brain(h, cortex=StubCortex(), **KW)
    m["inner_recollection"] = _blend()
    json.dump(m, open(os.path.join(h, "meta.json"), "w"))
    with pytest.raises(ValueError, match="separate condition"):
        Brain(h, cortex=StubCortex(), **KW, abstain=True)


# ---------------------------------------------------------------- weekly.py and life_weekly wiring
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


def test_weekly_off_and_ir_match_head_and_blend_writes_records(tmp_path, monkeypatch):
    import brain.eval.weekly as W
    ref_w = _ref_module("brain/eval/weekly.py", "weekly")
    assert open(_weekly_run(ref_w, tmp_path, "ref", monkeypatch)).read() == \
        open(_weekly_run(W, tmp_path, "off", monkeypatch)).read()  # the carried weekly OFF: the same transcript
    o_ri = _weekly_run(ref_w, tmp_path, "ref_ir", monkeypatch, ("--inner-recollection", "1.0"))
    o_ni = _weekly_run(W, tmp_path, "new_ir", monkeypatch, ("--inner-recollection", "1.0"))
    assert open(o_ri).read() == open(o_ni).read()                   # IR mode: the same transcript and records
    assert json.load(open(o_ri + ".ir.json")) == json.load(open(o_ni + ".ir.json"))
    arg = json.dumps(_blend(lam=1.0, gain=0.5, gate="bstar", bar=NINF))
    o_on = _weekly_run(W, tmp_path, "on", monkeypatch, ("--inner-recollection", arg))
    txt = open(o_on).read()
    assert "_[blend: B* " in txt and "inner recollection {'mode': 'blend'" in txt
    ir = json.load(open(o_on + ".ir.json"))
    recs = [r for v in ir.values() for r in v]
    assert recs and all(r["mode"] == "blend" for r in recs) and any(r["fired"] for r in recs)
    assert all((r["draft"] is not None) == r["fired"] for r in recs)
    with pytest.raises(SystemExit):
        W.main(["--inner-recollection", json.dumps(_blend(lam=-1)), "--out", str(tmp_path / "x.md")],
               cortex=SampleStub())


def test_life_weekly_lived_days_with_the_switch(tmp_path, monkeypatch):
    _fake_sleep(monkeypatch)
    torch.manual_seed(0)
    r = LW.run(SampleStub(), 43, "dev", str(tmp_path / "h"), str(tmp_path / "o"), ("intact",),
               {**BKW, "inner_recollection": _blend(bar=0.3)}, log=lambda *_: None)
    lived = [x for d in r["lived"] for x in d["rows"] if "inner_recollection" in x]
    assert lived and all(x["inner_recollection"]["mode"] == "blend" for x in lived)
    probe = r["arms"]["intact"]["rows"]
    assert all(x["inner_recollection"]["mode"] == "blend" for x in probe)
    assert any(x["inner_recollection"]["fired"] for x in probe + lived)
    assert "_[blend: B* " in open(str(tmp_path / "o") + ".md").read()
