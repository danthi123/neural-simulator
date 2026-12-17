# Capability: Lifelong learning
# Record: brain/research/2026-12-17-reset-explore-week1-plan.md (L1: mismatch-triggered supersession at write)
# Expected-fail: none (mechanics only: OFF byte-identity, the write rule, persistence, Step 0 rule math)
"""Brain(supersede=(sim_bar, demote)) (L1, declared scaffold, default None) on the stub cortex.

OFF: the Brain, Hippocampus and KeyedHippocampus of REF (the commit before the switch, loaded together from git) and
today's give the same replies, the same store, the same nights' replay lists and byte-identical episodes.json,
meta.json and episode files; KeyedHippocampus's S_all similarities (now read through hippocampus_keys.delta_cosines)
are bit-identical. ON: a near-identical new telling silences and demotes the old non-permanent episode, never a
permanent or self episode, the marks persist across save/reopen, and the switch is kept in meta.json.
"""
import importlib.util
import json
import os
import subprocess
import sys

import pytest
import torch

import brain.brain as bb
from brain import clock
from brain.brain import Brain
from brain.experiments import supersede_step0 as S0
from brain.hippocampus_keys import delta_cosines
from brain.tests.test_brain_key_switch import KW, ROOT, StubCortex
from brain.tests.test_replay_priority import _plastic_of

REF = "c90225ba9"   # the last commit without the supersede switch (pinned: the OFF test stays a comparison with old code)
T0 = 1_800_000_000.0
DAY = ["My cat is called Pixel.", "I drive a red Volvo.", "My sister's name is Marguerite.", "What car do I drive?",
       "I drive a red Volvo now.", "Which car is mine?", "I sold the Volvo; now I drive a green Fiat."]
NEAR = "I drive a red Volvo now."   # near-identical to the Volvo telling: stub S_all cosine about 0.68


def _ref_modules():
    """REF's hippocampus, hippocampus_keys and brain, each importing the REF version of the one before."""
    mods, saved = {}, {k: sys.modules.get(k) for k in ("brain.hippocampus", "brain.hippocampus_keys")}
    try:
        for rel in ("hippocampus", "hippocampus_keys", "brain"):
            try:
                src = subprocess.run(["git", "-C", ROOT, "show", f"{REF}:brain/{rel}.py"], capture_output=True,
                                     text=True, check=True).stdout
            except Exception:
                pytest.skip(f"{REF} not available")
            path = os.path.join(ROOT, "brain", f"_ref_{rel}_supersede_test.py")
            with open(path, "w") as fh:
                fh.write(src)
            try:
                spec = importlib.util.spec_from_file_location(f"brain._ref_{rel}_supersede_test", path)
                mod = importlib.util.module_from_spec(spec)
                sys.modules[spec.name] = mod
                spec.loader.exec_module(mod)
            finally:
                os.remove(path)
            mods[rel] = mod
            if rel != "brain":
                sys.modules[f"brain.{rel}"] = mod
    finally:
        for k, v in saved.items():
            sys.modules[k] = v
    assert mods["brain"].Hippocampus is mods["hippocampus"].Hippocampus   # the REF brain really runs the REF store
    return mods


@pytest.fixture
def fake_night(monkeypatch):
    """A fake replay (records each night's episode texts) on both the current and the REF Brain."""
    seen = {}

    def make(tag):
        def fake_replay(plastic, base, eps, generic, **k):
            seen.setdefault(tag, []).append([t for t, _ in eps])
            return [(1.0, 0.0)] * k["steps"]
        return fake_replay
    yield seen, make


def _ticks():
    t = iter(range(10 ** 7))
    clock.set(lambda: T0 + next(t) * 1e-3)


def _live(mod, home, monkeypatch, fake, tag, **kw):
    monkeypatch.setattr(mod, "replay_into_cortex", fake(tag))
    monkeypatch.setattr(mod.Brain, "_plastic", _plastic_of)
    _ticks()
    torch.manual_seed(0)
    b = mod.Brain(home, cortex=StubCortex(), **KW, **kw)
    out = [b.hear(t) for t in DAY]
    b.save()
    b.sleep()
    b.save()
    b.hear("I drive a red Volvo again.")
    b.save()
    eps = [(e.text, e.strength, e.uses, e.permanent, e.source, e.silent, e.created, e.last_used)
           for e in b.hippocampus.episodes]
    b.release()
    clock.set(None)
    files = {f: open(os.path.join(home, "episodes", f), "rb").read() for f in sorted(os.listdir(os.path.join(home, "episodes")))}
    return out, eps, open(os.path.join(home, "episodes.json"), "rb").read(), \
        open(os.path.join(home, "meta.json"), "rb").read(), files


# ---------------------------------------------------------------- OFF: byte-identical to REF
@pytest.mark.parametrize("kw", [{}, {"supersede": None}, {"key": "S_all"}])
def test_off_is_byte_identical_to_ref(tmp_path, monkeypatch, fake_night, kw):
    seen, fake = fake_night
    ref = _ref_modules()["brain"]
    rk = {k: v for k, v in kw.items() if k != "supersede"}   # REF has no supersede kwarg
    r_ref = _live(ref, str(tmp_path / "ref"), monkeypatch, fake, "ref", **rk)
    r_new = _live(bb, str(tmp_path / "new"), monkeypatch, fake, "new", **kw)
    assert r_ref[0] == r_new[0]                              # replies and info (no "supersede" key when off)
    assert all("supersede" not in info for _, info in r_new[0])
    assert r_ref[1] == r_new[1]                              # the episode list, field for field
    assert r_ref[2] == r_new[2] and b'"supersedes"' not in r_new[2] and b'"silent"' not in r_new[2]
    assert r_ref[3] == r_new[3] and b'"supersede"' not in r_new[3]
    assert r_ref[4] == r_new[4]                              # every episode file, byte for byte
    assert seen["ref"] == seen["new"] and len(seen["new"]) == 1   # the night replayed the same list


def test_sall_similarities_bit_identical_to_ref(tmp_path):
    mods = _ref_modules()
    c = StubCortex()
    b = Brain(str(tmp_path / "h"), cortex=c, **KW, key="S_all")
    for t in DAY:
        b.hear(t)
    h_new = b.hippocampus
    h_ref = mods["hippocampus_keys"].KeyedHippocampus(key="S_all")
    h_ref.episodes = h_new.episodes
    for cue in ("What car do I drive?", "My dog is called Bramble.", "Who is my sister?"):
        assert torch.equal(h_ref.similarities(c, b.base, cue), h_new.similarities(c, b.base, cue))


# ---------------------------------------------------------------- ON: the write rule
def _on(home, bar=0.6, demote=0.25, **kw):
    b = Brain(home, cortex=StubCortex(), **KW, supersede=(bar, demote), **kw)
    return b


def _independent(b, ep_new, before):
    """The superseded set recomputed by hand from the S_all cosines at the write."""
    q = getattr(ep_new, "route_delta", None) or ep_new.delta
    sims = delta_cosines(q, before, [0, 1])
    return sims


def test_near_identical_telling_silences_and_demotes_the_old(tmp_path):
    b = _on(str(tmp_path / "h"))
    for t in DAY[:4]:
        b.hear(t)
    eps = b.hippocampus.episodes
    volvo = next(e for e in eps if e.text == "User: I drive a red Volvo.")
    s_before, u_before = volvo.strength, volvo.uses
    snap = [(e.silent, e.strength) for e in eps]
    before = list(eps)
    _, info = b.hear(NEAR)
    new = eps[-1]
    assert new.text == f"User: {NEAR}"
    rec = info["supersede"]
    assert rec is b.supersede_log[-1] and rec["bar"] == 0.6 and rec["demote"] == 0.25
    sims = _independent(b, new, before)
    want = [j for j, e in enumerate(before) if not e.permanent and float(sims[j]) >= 0.6]
    assert [r["idx"] for r in rec["superseded"]] == want and eps.index(volvo) in want
    boost = b.hippocampus.USE_BOOST * (volvo.uses - u_before)   # the reply's own recall comes before the write
    assert volvo.silent and volvo.strength == pytest.approx((s_before + boost) * 0.25)
    assert new.supersedes == rec["superseded"] and not new.silent and new.strength == 1.0
    for j, (e, (sil, st)) in enumerate(zip(before, snap)):
        if j not in want:
            assert e.silent == sil                               # nothing else silenced (strength moves by recall)
    # a superseded episode is out of the night's replay, kept in the store
    assert volvo not in b._night_episodes() and volvo in eps


def test_questions_and_other_writes_never_supersede(tmp_path):
    b = _on(str(tmp_path / "h"), bar=-0.99)
    n0 = len(b.hippocampus.episodes)
    _, info = b.hear("What car do I drive?")
    assert "supersede" not in info and len(b.hippocampus.episodes) == n0 and b.supersede_log == []


def test_never_touches_permanent_or_self_episodes(tmp_path):
    b = _on(str(tmp_path / "h"))
    h, sup = b.hippocampus, (-0.99, 0.0)                 # every candidate is above the bar; the write rule alone
    h.store(b.cortex, b.base, "My cat is called Pixel.", supersede=sup)
    h.episodes[-1].source = "self"                        # the brain's own words
    h.store(b.cortex, b.base, "I drive a red Volvo.", supersede=sup)
    assert [r["idx"] for r in h.episodes[-1].supersedes] == []   # the only earlier lived one is "self"
    h.store(b.cortex, b.base, "My sister's name is Marguerite.", supersede=sup)
    perm = [(e.silent, e.strength) for e in h.episodes if e.permanent]
    assert perm == [(False, 3.0)] * 3                     # the self episodes, untouched
    selfe, volvo = h.episodes[3], h.episodes[4]
    assert selfe.source == "self" and not selfe.silent and selfe.strength == 1.0
    assert volvo.silent and volvo.strength == 0.0         # the only candidate the third telling had
    assert [r["idx"] for r in h.episodes[-1].supersedes] == [4] and h.last_supersede["n_candidates"] == 1
    # a silent episode is no longer a candidate; a permanent write never supersedes
    h.store(b.cortex, b.base, "My cat is called Pixel.", permanent=True, supersede=sup)
    assert h.last_supersede["n_candidates"] == 0 and not h.episodes[5].silent
    h.store(b.cortex, b.base, "I like tea.", supersede=sup)
    assert [r["idx"] for r in h.last_supersede["superseded"]] == [5]


def test_persists_across_save_and_reopen(tmp_path):
    home = str(tmp_path / "h")
    b = _on(home)
    for t in DAY[:4] + [NEAR]:
        b.hear(t)
    b.save()
    marks = [(e.text, e.silent, e.strength, getattr(e, "supersedes", None) or None) for e in b.hippocampus.episodes]
    assert any(m[1] for m in marks) and any(m[3] for m in marks)
    meta = json.load(open(os.path.join(home, "meta.json")))
    assert meta["supersede"] == [0.6, 0.25]
    idx = open(os.path.join(home, "episodes.json"), "rb").read()
    b.release()
    b2 = Brain(home, cortex=StubCortex(), **KW)                  # reopened WITHOUT the kwarg: the home keeps it
    assert b2.supersede == (0.6, 0.25)
    assert [(e.text, e.silent, e.strength, getattr(e, "supersedes", None) or None)
            for e in b2.hippocampus.episodes] == marks
    b2.save()
    assert open(os.path.join(home, "episodes.json"), "rb").read() == idx   # load + save is a fixed point
    _, info = b2.hear("I drive a red Volvo again.")
    assert "supersede" in info
    b2.release()
    b3 = Brain(home, cortex=StubCortex(), **KW, supersede=(0.9, 0.5))   # a given value wins
    assert b3.supersede == (0.9, 0.5)
    b3.save()
    assert json.load(open(os.path.join(home, "meta.json")))["supersede"] == [0.9, 0.5]
    b3.release()


@pytest.mark.parametrize("bad", [0.5, (0.5,), (1.5, 0.25), (0.5, 1.5), (0.5, -0.1), "0.5,0.25"])
def test_bad_values_are_refused(tmp_path, bad):
    with pytest.raises(ValueError):
        Brain(str(tmp_path / "h"), cortex=StubCortex(), **KW, supersede=bad)


def test_sall_key_brain_passes_it_through(tmp_path):
    b = _on(str(tmp_path / "h"), key="S_all")
    for t in DAY[:4]:
        b.hear(t)
    _, info = b.hear(NEAR)
    assert info["supersede"]["n_candidates"] == 3 and b.hippocampus.episodes[-1].key is None


# ---------------------------------------------------------------- Step 0
def test_stop_rule_math():
    r = S0.stop_rule([0.90, 0.80, 0.85], [0.70, 0.78])
    assert r["go"] and r["gap"] == pytest.approx(0.02) and r["bar"] == pytest.approx(0.79)
    r = S0.stop_rule([0.90, 0.80, 0.85], [0.70, 0.785])
    assert not r["go"] and r["bar"] is None and r["gap"] == pytest.approx(0.015)
    r = S0.stop_rule([0.5, 0.6, 0.7], [0.8, 0.1, 0.2])                # a D-H pair above an update: STOP
    assert not r["go"] and r["gap"] < 0
    assert S0.MARGIN == 0.02
    go = {"seed": 42, "rule": S0.stop_rule([0.9], [0.5])}
    stop = {"seed": 43, "rule": S0.stop_rule([0.6], [0.59])}
    assert S0.verdict([go, go])["verdict"] == "GO"
    v = S0.verdict([go, stop])
    assert v["verdict"] == "STOP" and v["failed_seeds"] == [43]         # either seed failing = STOP
    assert v["common_gap"] == [0.59, 0.6]


def test_step0_schedule_pairs():
    told, upd, dh = S0.schedule(42)
    items = [t[2] for t in told]
    assert upd == [("u_car", "volvo"), ("u_job", "admin"), ("u_city", "u_city:old")]
    assert len(dh) == 3 and all(h in ("pixel", "admin", "marguerite", "volvo") for _, h in dh)
    for new, old in upd + dh:
        assert items.index(old) < items.index(new)
    assert not any(t[3].endswith("?") for t in told)


def test_step0_measure_on_stub_matches_the_write_rule(tmp_path):
    res = S0.measure(42, StubCortex(), str(tmp_path / "s42"), brain_kw=KW)
    assert len(res["update_pairs"]) == 3 and len(res["dh_pairs"]) == 3
    assert all(-1.0 - 1e-6 <= p["cos"] <= 1.0 + 1e-6 for p in res["update_pairs"] + res["dh_pairs"])
    assert set(res["rule"]) >= {"min_update", "max_dh", "gap", "go", "bar"}
    n = res["n_told"]
    assert res["background"]["n"] == n * (n - 1) // 2 - 6
    # the cosines Step 0 reads are the ones the switch thresholds: replay the same writes through store(supersede=)
    told, _, _ = S0.schedule(42)
    b = Brain(str(tmp_path / "chk"), cortex=StubCortex(), **{**KW, "sleep_seed": 42})
    for k, (_, _, _, text) in enumerate(told):
        b.hippocampus.store(b.cortex, b.base, text, speaker="User", supersede=(1.0, 1.0))
        rec = b.hippocampus.last_supersede
        if k:
            assert rec["max_cos"] == res["writes"][k]["max_cos"]
    b.release()
