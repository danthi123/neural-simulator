# Capability: Lifelong learning / uncued use (the brain's own episodic state reinstated on every turn, not only on questions)
# Record: _scratch_rm/BARS.md; brain/research/2026-12-25-teaching-uncued-use-design.md
# Expected-fail: none (mechanics on the real 0.1B cortex and the 1.5B-named stub, CPU)
"""Brain(remind_every_turn=None) (switch, default OFF): on every user turn the hippocampus's own pick (cue = the heard turn) is
reinstated into the speaking state when the turn's own path reinstated nothing (natural), or the gold episodes of a cue the harness
named are (oracle, eval-only).

(a) OFF (unset and None) is byte-identical to REF (the last commit without the switch): 0.1B replies over two sessions with a night,
    state, adapters, meta keys, files, info keys (no remind); and on the 1.5B-named stub (default stack ON: hwq_led + blend, the birth
    inquiry lesson lived in __init__) the same against REF;
(b) natural on 0.1B (no chooser: the shipped competition at the question bars): a statement turn reinstates the pick into the speaking
    state, records it, makes no use update and draws no RNG; a fresh home (only permanent episodes) fires nothing;
(c) natural on the 1.5B-named stub: the birth inquiry lesson path constructs and talks; statement turns use the HWQ choice over the
    non-permanent episodes (z bar given), a turn whose own recall reinstated an episode is source recall (no second reinstatement);
(d) oracle: no gold = the switch-off turn exactly (replies, state); a gold cue speaks from the pre-recall state + every gold episode at
    GAIN, records natural_idx and gold; remind_gold without the switch is refused; bad values are refused;
(e) probes and evals: probe_arm rows and lived rows carry remind; life_long --remind-every-turn OFF JSON unchanged, ON adds the res key,
    intact-noremind drops the switch, the UU pass gets remind_gold; remind_gold() = the C2 gold.
Run: CPUSIM_REMOTE=0 bash tools/cpusim.sh 4 -- python -m pytest brain/tests/test_remind_every_turn.py --basetemp=_scratch/rm_pytest
(also with BRAIN_HOIST_TMIX=0)
"""
import json
import os
import random

import numpy as np
import pytest
import torch

from brain import clock
from brain.brain import Brain
from brain.tests.test_carry_state import KW, TELL, CONV, _ticks, _seed, _talk, _ref_module, _two_sessions, cx  # noqa: F401

REF = "f44891859"   # the last commit without Brain(remind_every_turn) (pinned)
STATEMENTS = ["Thinking about what to cook tonight.", "Work was long today.", "My cat knocked a glass over."]


# ---------------------------------------------------------------- (a) OFF = REF, byte for byte
def test_off_is_byte_identical_to_ref(cx, tmp_path):
    ref_b = _ref_module("brain/brain.py", "brain_rm", ref=REF)
    out = {tag: _two_sessions(cls, str(tmp_path / tag), cx, kw)
           for tag, cls, kw in (("ref", ref_b.Brain, {}), ("unset", Brain, {}), ("off", Brain, {"remind_every_turn": None}))}
    r = out["ref"]
    for tag in ("unset", "off"):
        o = out[tag]
        assert o["s1"] == r["s1"] and o["s2"] == r["s2"]
        assert all(torch.equal(a, c) for a, c in zip(o["state0"], r["state0"]))
        assert all(torch.equal(a, c) for a, c in zip(o["state"], r["state"]))
        assert o["adapters"].keys() == r["adapters"].keys() and all(torch.equal(o["adapters"][k], r["adapters"][k]) for k in r["adapters"])
        assert o["meta"] == r["meta"] and o["files"] == r["files"]
        assert all("remind" not in keys for _, keys in o["s1"] + o["s2"])


def _stub_env(monkeypatch, *mods):
    import brain.brain as bb
    import brain.recall_choice as RC
    from brain.tests.test_aew_s0 import _stub_plastic_of
    monkeypatch.setattr(RC, "LAYER", 1)   # the stub has 2 layers
    for m in (bb, *mods):
        monkeypatch.setattr(m, "replay_into_cortex", lambda *a, **k: [(1.0, 0.0)] * k["steps"])
        monkeypatch.setattr(m.Brain, "_plastic", _stub_plastic_of)


STUB_DAY = ["My cat is called Pixel.", "I drive a red Volvo.", "What is my cat called?", "Thinking of a weekend trip.",
            "My sister lives in Bergen.", "Any plans for dinner?", "Work was long today."]


def _stub_run(cls, home, **kw):
    from brain.tests.test_brain_key_switch import KW as SKW
    from brain.tests.test_default_stack import Stub15
    skw = {k: v for k, v in SKW.items() if k != "inquiry"}   # inquiry "auto": the birth lesson at the 1.5B-named stub
    torch.manual_seed(0)
    b = cls(home, cortex=Stub15(), **skw, **kw)
    try:
        b.inquiry = None   # the stub reads no surprisal: the gate off to talk (as test_default_stack)
        out = []
        for t in STUB_DAY:
            r, info = b.hear(t)
            out.append((r, sorted(info), info.get("remind")))
        b.sleep()
        out.append(("night", [x.clone() for x in b.state], None))
        for t in STUB_DAY[2:]:
            r, info = b.hear(t)
            out.append((r, sorted(info), info.get("remind")))
        return b, out
    finally:
        b.release()


def test_off_on_the_15b_stub_default_stack_is_ref(tmp_path, monkeypatch):
    """The deployed path: default stack ON (hwq_led + blend) and the birth inquiry lesson heard in __init__ (where the MG switch crashed)."""
    ref_b = _ref_module("brain/brain.py", "brain_rm15", ref=REF)
    _stub_env(monkeypatch, ref_b)
    t = iter(range(10 ** 7))
    clock.set(lambda: 1_800_000_000.0 + next(t) * 1e-3)
    try:
        br, r = _stub_run(ref_b.Brain, str(tmp_path / "ref"))
        t = iter(range(10 ** 7))
        clock.set(lambda: 1_800_000_000.0 + next(t) * 1e-3)
        bo, o = _stub_run(Brain, str(tmp_path / "off"), remind_every_turn=None)
    finally:
        clock.set(None)
    assert bo.default_stack["on"] and bo.inquiry_birth and bo.inquiry_episode() is not None
    for x, y in zip(r, o):
        if x[0] == "night":
            assert all(torch.equal(a, c) for a, c in zip(x[1], y[1]))
        else:
            assert x[0] == y[0] and x[1] == y[1] and y[2] is None and "remind" not in y[1]


# ---------------------------------------------------------------- (b) natural on 0.1B (no chooser)
def test_natural_reinstates_the_pick_on_a_statement_no_use_update_no_rng(cx, tmp_path, monkeypatch):
    _ticks()
    try:
        b = Brain(str(tmp_path / "n"), cortex=cx, remind_every_turn="natural", **KW)
        assert b._rc is None
        _, info = b.hear(STATEMENTS[0])   # only permanent episodes: nothing to remind of
        assert info["remind"]["source"] == "none" and not info["remind"]["fired"] and info["remind"]["n_cand"] == 0
        _talk(b, TELL)
        h = b.hippocampus
        monkeypatch.setattr(h, "FAMILIARITY", -1e9)   # the bars out of the way: the pick must fire
        monkeypatch.setattr(h, "MARGIN", -1e9)
        monkeypatch.setattr(h, "FAMILIARITY_SPONTANEOUS", 1e9)   # the turn's own recall must not fire
        seen = {}
        orig = b._say_checked

        def spy(text, info, active, on, erm, ep):
            seen["active"], seen["state"] = [x.clone() for x in active], [x.clone() for x in b.state]
            return orig(text, info, active, on, erm, ep)
        monkeypatch.setattr(b, "_say_checked", spy)
        before = [(e.strength, e.uses, e.last_used) for e in h.episodes]
        _seed()
        r0 = torch.get_rng_state()
        j, z, sc, n = b._remind_pick(STATEMENTS[1])
        assert torch.equal(r0, torch.get_rng_state())
        perm = {i for i, e in enumerate(h.episodes) if e.permanent}
        s = h.scores(b.cortex, b.base, STATEMENTS[1]).clone()
        for i in perm:
            s[i] = -1e9
        assert j == int(s.argmax()) and j not in perm and n == len(h.episodes) - len(perm)
        _, info = b.hear(STATEMENTS[1])
        rec = info["remind"]
        assert rec["fired"] and rec["source"] == "remind" and rec["idx"] == j and rec["natural_idx"] is None
        assert info["recalled"] is None
        want = h.reinstate(b.cortex, seen["state"], h.episodes[j])
        assert all(torch.equal(a, c) for a, c in zip(seen["active"], want))
        n_now = len(before)
        assert [(e.strength, e.uses, e.last_used) for e in h.episodes[:n_now]] == before
        b.release()
    finally:
        clock.set(None)


# ---------------------------------------------------------------- (c) natural on the 1.5B-named stub (HWQ, blend, birth lesson)
def test_natural_on_the_15b_stub_uses_hwq_and_keeps_recall(tmp_path, monkeypatch):
    _stub_env(monkeypatch)
    t = iter(range(10 ** 7))
    clock.set(lambda: 1_800_000_000.0 + next(t) * 1e-3)
    calls = []
    import brain.recall_choice as RC
    orig = RC.HwqChooser.choose

    def spy(self, hippo, base, cue_text, speaker="User", exclude=()):
        calls.append((cue_text, tuple(exclude), self.z0))
        return orig(self, hippo, base, cue_text, speaker, exclude)
    monkeypatch.setattr(RC.HwqChooser, "choose", spy)
    try:
        b, out = _stub_run(Brain, str(tmp_path / "on"), remind_every_turn={"mode": "natural", "z": -1e9})
    finally:
        clock.set(None)
    assert b.default_stack["on"] and b.inquiry_birth and b.inquiry_episode() is not None
    recs = [x[2] for x in out if x[0] != "night"]
    assert all(r is not None and r["mode"] == "natural" for r in recs)
    assert recs[0]["n_cand"] == 0 and not recs[0]["fired"]           # first turn: only permanent episodes stored
    fired = [r for r in recs if r["fired"]]
    assert fired and all(r["source"] == "remind" and not b.hippocampus.episodes[r["idx"]].permanent for r in fired)
    assert any(r["source"] == "remind" for r, t in zip(recs, STUB_DAY) if not t.endswith("?"))
    rem = [c for c in calls if c[2] == -1e9]   # the reminding's own choices: the given z bar, permanent episodes excluded
    perm = {i for i, e in enumerate(b.hippocampus.episodes) if e.permanent}
    assert rem and perm and all(set(c[1]) == perm for c in rem)
    assert all(c[2] != -1e9 for c in calls if c not in rem)   # the turn's own HWQ keeps the chooser's z0
    for r in recs:   # a recall-sourced turn is the turn's own reinstatement, nothing added
        if r["source"] == "recall":
            assert not r["fired"] and r["idx"] == r["natural_idx"]


# ---------------------------------------------------------------- (d) oracle
def test_oracle_without_gold_is_the_off_turn_and_with_gold_reinstates_it(cx, tmp_path, monkeypatch):
    def run(tag, **kw):
        _ticks()
        try:
            b = Brain(str(tmp_path / tag), cortex=cx, **KW, **kw)
            out = _talk(b, TELL + CONV + STATEMENTS)
            st = [x.clone() for x in b.state]
            b.save()
            return b, out, st
        finally:
            clock.set(None)
    b0, o0, s0 = run("off")
    b1, o1, s1 = run("orc", remind_every_turn="oracle")
    assert [x[0] for x in o0] == [x[0] for x in o1] and all(torch.equal(a, c) for a, c in zip(s0, s1))
    b0.release()
    b1.release()
    cue = "Any idea for my weekend?"
    gold = {cue: [TELL[0], TELL[2]]}
    _ticks()
    try:
        b = Brain(str(tmp_path / "orc"), cortex=cx, **KW, remind_every_turn="oracle", remind_gold=gold)
        seen = {}
        orig = b._say_checked

        def spy(text, info, active, on, erm, ep):
            seen["active"], seen["state"] = [x.clone() for x in active], [x.clone() for x in b.state]
            return orig(text, info, active, on, erm, ep)
        monkeypatch.setattr(b, "_say_checked", spy)
        eps = b.hippocampus.episodes
        g = [next(i for i in range(len(eps) - 1, -1, -1) if TELL[k] in eps[i].text and not eps[i].permanent) for k in (0, 2)]
        _, info = b.hear(cue)
        rec = info["remind"]
        assert rec["source"] == "oracle" and rec["fired"] and rec["idx"] == max(i for i, e in enumerate(eps) if TELL[2] in e.text
                                                                                  and not e.permanent)
        assert set(g) <= set(rec["gold_idx"]) and rec["gold"] and rec["gold_missing"] == 0
        h = b.hippocampus
        want = h.reinstate(b.cortex, seen["state"], eps[rec["idx"]])
        for i in rec["gold_idx"]:
            if i != rec["idx"]:
                want = b.cortex.add_delta(want, eps[i].delta, h.GAIN)
        assert all(torch.equal(a, c) for a, c in zip(seen["active"], want))
        _, info2 = b.hear(STATEMENTS[0])   # no gold for this cue: the off turn, recorded
        assert info2["remind"]["source"] in ("none", "recall", "inquiry", "self_belief") and not info2["remind"]["fired"]
        assert "gold" not in info2["remind"]
        b.release()
    finally:
        clock.set(None)
    with pytest.raises(ValueError, match="needs remind_every_turn"):
        Brain(str(tmp_path / "x"), cortex=cx, **KW, remind_gold=gold)
    for bad in ("always", True, {"mode": "natural", "k": 2}, {"mode": "oracle", "z": 1.0}, {"mode": "natural", "z": "2"}):
        with pytest.raises(ValueError):
            Brain(str(tmp_path / "y"), cortex=cx, **KW, remind_every_turn=bad)


# ---------------------------------------------------------------- (e) probes, lived rows, life_long
def test_probe_rows_and_lived_rows_carry_the_record(cx, tmp_path):
    from brain.eval import life, life_weekly as LW
    trunk, work = str(tmp_path / "trunk"), str(tmp_path / "work")
    _ticks()
    try:
        b = Brain(trunk, cortex=cx, remind_every_turn="natural", **KW)
        _talk(b, TELL)
        b.sleep()
        b.save()
        b.release()
        qs = [{"qid": f"q{i}", "kind": "uu", "wall": None, "text": t, "item": None, "meta": {}} for i, t in enumerate(CONV + STATEMENTS)]

        class Sim:
            def to(self, t):
                pass
        kw = {"sleep_seed": 7, "inquiry": None, "sleep_steps": 3}
        v = LW.probe_arm(trunk, cx, "intact", qs, {"cat": {}}, Sim(), 7, {**kw, "remind_every_turn": "natural",
                                                                          "remind_gold": {CONV[2]: [TELL[0]]}}, work)
        vb = LW.probe_arm(trunk, cx, "intact", qs, {"cat": {}}, Sim(), 7, kw, work)
        assert all(r["remind"]["mode"] == "natural" for r in v["rows"]) and all("remind" not in r for r in vb["rows"])
        g = [r for r in v["rows"] if r["you"] == CONV[2]][0]["remind"]
        assert "gold" in g and isinstance(g["gold_idx"], list)
    finally:
        clock.set(None)


def test_remind_gold_is_the_c2_gold():
    from brain.eval import life_long as LL
    from brain.tests.test_life_long import tiny
    L = tiny()
    qs = [{"text": "plan me a walk ", "meta": {"ptype": "uu", "facts": ["f_dog"], "lure_facts": []}},
          {"text": "where to live", "meta": {"ptype": "uu", "facts": ["f_leeds", "f_leic"], "lure_facts": []}},
          {"text": "lure", "meta": {"ptype": "control", "facts": [], "lure_facts": ["f_kate"]}},
          {"text": "plain", "meta": {"ptype": "control", "facts": [], "lure_facts": []}}]
    assert LL.remind_gold(L, qs, 2) == {"plan me a walk": ["juno chewed my glove again"], "where to live": ["moving to leeds soon, ugh"],
                                        "lure": ["my cousin Kate is a midwife"]}
    assert LL.remind_gold(L, qs, 9)["where to live"] == ["moving to leeds soon, ugh", "it's leicester actually, not leeds"]


def test_life_long_flag_off_inert_on_adds_its_keys(tmp_path, monkeypatch):
    from brain.eval import life, life_weekly as LW, life_long as LL
    from brain.tests.test_life_long import tiny
    calls = []

    def fake_live(trunk, cortex, day, ledger, sim, seed, brain_kw, sleeps, *a, **k):
        calls.append(("live", dict(brain_kw)))
        rows = [{"day": day["day"], "kind": t["kind"], "you": t["text"], "brain": "ok", "recalled": None, "item": t["item"]}
                for t in day["turns"]]
        return rows, {"night": day["day"], "live_seconds": 0.0, "seconds": 0.0, "slept": True}

    def fake_probe(trunk, cortex, arm, qs, ctx, sim, seed, brain_kw, work):
        calls.append((arm, dict(brain_kw)))
        rows = []
        for pos, q in enumerate(qs):
            r = LW.score_row(q, "ok", None, ctx)
            r["pos"] = pos
            rows.append(r)
        return {"arm": arm, "rows": rows, "summary": LW.summarize(rows), "seconds": 0.0, "dropped_probe_episodes": 0,
                "dropped_probe_qids": [], "use_touched_questions": 0}
    monkeypatch.setattr(life, "live_day", fake_live)
    monkeypatch.setattr(LW, "probe_arm", fake_probe)
    monkeypatch.setattr(LW, "free_gpu", lambda: None)
    U = {"life_id": "L-dev-99", "version": 2, "_sha256": "u", "probes": [
        {"id": "u1", "type": "uu", "question": "plan me a walk", "cps": [2, 9], "earliest_day": 2, "facts": ["f_dog"]},
        {"id": "c1", "type": "control", "question": "lure", "cps": [9], "earliest_day": 2, "lure_facts": ["f_kate"]}]}

    def go(tag, arms, **kw):
        calls.clear()
        r = LL.run(object(), tiny(), 7, str(tmp_path / tag / "h"), str(tmp_path / tag / "o"), arms=arms, log=lambda *_: None, uu=U, **kw)
        r = json.loads(json.dumps(r, default=str))
        for k in ("timing", "provenance", "host"):
            r.pop(k, None)
        return r, list(calls)
    base, c0 = go("a", ("intact", "both-off"))
    off, c1 = go("b", ("intact", "both-off"), remind=None)
    assert json.dumps(base, sort_keys=True) == json.dumps(off, sort_keys=True) and "remind_every_turn" not in off
    assert all("remind_every_turn" not in kw and "remind_gold" not in kw for _, kw in c0)
    with pytest.raises(ValueError, match="intact-noremind"):
        go("c", ("intact", "intact-noremind"))
    with pytest.raises(ValueError, match="remind-every-turn must be"):
        go("e", ("intact",), remind="sometimes")
    on, c2 = go("d", ("intact", "intact-noremind", "both-off"), remind="oracle")
    assert on["remind_every_turn"] == {"on": True, "mode": "oracle", "noremind_arms": ["intact-noremind"]}
    assert on["brain_kw"]["remind_every_turn"] == "oracle"
    assert all(kw.get("remind_every_turn") == "oracle" and "remind_gold" not in kw for a, kw in c2 if a == "live")
    probes = [(a, kw.get("remind_every_turn"), "remind_gold" in kw) for a, kw in c2 if a != "live"]
    assert ("intact", "oracle", False) in probes and ("intact", "oracle", True) in probes     # LL-R pass, then the UU pass
    assert ("intact", None, False) in probes and not any(a == "intact" and m is None and g for a, m, g in probes)
    ug = [kw["remind_gold"] for a, kw in c2 if a != "live" and "remind_gold" in kw]
    assert ug and all(g.get("plan me a walk") == ["juno chewed my glove again"] for g in ug)
    ap = LL.build_parser()
    assert ap.parse_args(["--life", "x", "--seed", "1", "--out", "o"]).remind_every_turn is None


def test_class_default_before_init_is_off():
    """Regression class (08edb9e67): the birth inquiry lesson can hear before attributes are set; the class default must be OFF."""
    b = Brain.__new__(Brain)
    assert b.remind_every_turn is None and b.remind_gold is None
