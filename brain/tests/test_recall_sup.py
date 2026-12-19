# Capability: Episodic recall
# Record: task 2026-12-19 'hwq near-tie supersession' (diagnosis on the 12 dev CONFIRM-4 lives: hwq chose the new telling
# but the reply stayed stale on 13 of 72 update rows; abstained + stale 9)
# Expected-fail: none (mechanics only: OFF byte-identical vs the previous commit, the default stack unchanged, the
# superseded flag on a synthetic near-tie, the gain moved on superseded lived turns only and restored, the lw_probe sup /
# sup_sham arms and the evaluator's gate branches)
"""Brain(recall_sup_gain) (the supersession signal, brain/recall_choice.py supersession) on the stub cortex + a tiny
RWKV-7-shaped PlasticCortex (CPU, no model weights).

OFF (absent / None): replies, info, episodes, saved home, state and RNG equal the previous commit's; the DEFAULT stack
(hwq_led + led gain 0.5 + blend) also equals it, its chooser record only gaining n_near_lived / superseded. On: rule D's
near-tie set with two lived tellings marks the newest winner superseded; that reply (draft and blended reply) is spoken at
recall_sup_gain, every other lived-winner reply at recall_led_gain; nothing persists across turns. lw_probe's sup arm
lowers exactly the superseded lived turns; sup_sham lowers as many NON-superseded ones, picked by sha256(qid).
"""
import importlib.util
import inspect
import os
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch

import brain as brain_pkg
import brain.brain as bb
import brain.eval.life as life
import brain.eval.life_weekly as LW
import brain.experiments.lw_probe as P
import brain.recall_choice as RC
from brain import clock
from brain.brain import Brain
from brain.tests.test_aew_s0 import _stub_plastic_of
from brain.tests.test_brain_key_switch import KW, ROOT, StubCortex
from brain.tests.test_inner_recollection import SampleStub

PREV = "35c714fbf"   # the commit before recall_sup_gain (pinned: OFF and the default stack compare with the old code)
T0 = 1_800_000_000.0
LAYER = 1
LO_Z0, HI_Z0 = -1e9, 1e9
NINF = float("-inf")
BLEND_ALWAYS = {"mode": "blend", "lam": 1.0, "gain": 0.5, "gate": "bstar", "bar": NINF}
STACK = {"recall_choice": "hwq_led", "recall_led_gain": 0.5, "inner_recollection": BLEND_ALWAYS}
BKW = {k: v for k, v in KW.items() if k != "sleep_on_restart"}
NEW_KEYS = ("n_near_lived", "superseded")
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
    path = os.path.join(ROOT, os.path.dirname(rel), f"_ref_{name}_sup_test.py")
    with open(path, "w") as fh:
        fh.write(src)
    try:
        spec = importlib.util.spec_from_file_location(f"brain._ref_{name}_sup_test", path)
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


def _strip(out, drop=()):
    res = []
    for r, i in out:
        i = {k: v for k, v in i.items() if k != "recall_choice_ms"}
        if i.get("recall_choice") and drop:
            i["recall_choice"] = {k: v for k, v in i["recall_choice"].items() if k not in drop}
        res.append((r, i))
    return res


# ---------------------------------------------------------------- OFF and the default stack: byte-identical to PREV
def _live(mod, rcmod, home, monkeypatch, drop=(), **kw):
    monkeypatch.setattr(brain_pkg, "recall_choice", rcmod)
    monkeypatch.setitem(sys.modules, "brain.recall_choice", rcmod)
    monkeypatch.setattr(rcmod, "LAYER", LAYER)
    _fake_night(monkeypatch, mod)
    _ticks()
    torch.manual_seed(0)
    b = mod.Brain(home, cortex=SampleStub(), **KW, reply_monitor=1, **kw)
    out = []
    for k, t in enumerate(DAY1 + [None] + DAY2 + ["What car do I drive?", "Who is my sister?"]):
        if t is None:
            b.save()
            b.sleep()
            b.save()
            continue
        if b._rc is not None:
            b._rc.z0 = LO_Z0 if k % 3 else HI_Z0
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
    return _strip(out, drop), eps, _tree(home), st, rng


@pytest.mark.parametrize("kw,new_kw", [
    ({}, {}), ({}, {"recall_sup_gain": None}), ({"recall_choice": None}, {"recall_choice": None}),
    (STACK, STACK), (STACK, {**STACK, "recall_sup_gain": None})])
def test_off_and_default_stack_byte_identical_to_prev(tmp_path, monkeypatch, kw, new_kw):
    ref = _ref_module("brain/brain.py", "brain")
    ref_rc = _ref_module("brain/recall_choice.py", "recall_choice")
    r_ref = _live(ref, ref_rc, str(tmp_path / "ref"), monkeypatch, **kw)
    r_new = _live(bb, RC, str(tmp_path / "new"), monkeypatch, drop=NEW_KEYS, **new_kw)
    assert r_ref[0] == r_new[0]                                    # replies and info, turn for turn
    assert r_ref[1] == r_new[1]
    assert r_ref[2] == r_new[2]                                    # every file of the saved home, byte for byte
    assert all(torch.equal(a, b) for a, b in zip(r_ref[3], r_new[3]))
    assert torch.equal(r_ref[4], r_new[4])
    recs = [i["recall_choice"] for _, i in r_new[0] if i.get("recall_choice")]
    if kw.get("recall_choice") == "hwq_led":
        assert {r["took"] for r in recs} >= {"lived", "abstain"}          # both paths ran
        assert any(r.get("led_gain") == 0.5 for r in recs) and not any("sup_applied" in r for r in recs)
    else:
        assert not recs


def test_default_stack_records_the_signal(tmp_path, monkeypatch):
    """The stack's chooser record (unstripped) carries n_near_lived and superseded on every hwq_led choice."""
    r = _live(bb, RC, str(tmp_path / "new"), monkeypatch, **STACK)
    recs = [i["recall_choice"] for _, i in r[0] if i.get("recall_choice")]
    assert recs and all(set(NEW_KEYS) <= set(x) for x in recs)
    assert all(isinstance(x["n_near_lived"], int) and isinstance(x["superseded"], bool) for x in recs)
    assert not any(x["superseded"] for x in recs if x["took"] != "lived")


# ---------------------------------------------------------------- the signal
def _eps(*spec):
    return [SimpleNamespace(permanent=p, created=c) for p, c in spec]


def test_supersession_pure():
    eps = _eps((True, 0.0), (False, 1.0), (False, 2.0), (False, 3.0))
    assert RC.supersession(eps, 3, [1, 3]) == {"n_near_lived": 2, "superseded": True}
    assert RC.supersession(eps, 2, [1, 2, 0]) == {"n_near_lived": 2, "superseded": True}
    assert RC.supersession(eps, 1, [1, 3]) == {"n_near_lived": 2, "superseded": False}   # not the newest
    assert RC.supersession(eps, 3, [0, 3]) == {"n_near_lived": 1, "superseded": False}   # one lived telling
    assert RC.supersession(eps, 0, [0, 1, 2]) == {"n_near_lived": 2, "superseded": False}   # permanent winner
    assert RC.supersession(eps, None, [1, 2]) == {"n_near_lived": 2, "superseded": False}   # abstention
    assert RC.supersession(eps, 3, []) == {"n_near_lived": 0, "superseded": False}


def _brain(home, monkeypatch, **kw):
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


def _scores(monkeypatch, b, top):
    """rule D's scores: 1.0 for the episodes in top() (by index), 0.0 elsewhere (MAD 0: G = exactly the top set)."""
    orig = RC.pool_scores

    def ps(Qraw, Qhat, Ehats, pool, uni=None):
        s, B, pi, u = orig(Qraw, Qhat, Ehats, pool, uni)
        want = top()
        cand = [i for i, e in enumerate(b.hippocampus.episodes)]    # hwq_led: every episode is a candidate
        assert len(cand) == len(Ehats)
        return torch.tensor([1.0 if i in want else 0.0 for i in cand]), B, pi, u
    monkeypatch.setattr(RC, "pool_scores", ps)


def _idx(b, needle):
    return next(i for i, e in enumerate(b.hippocampus.episodes) if needle in e.text and not e.permanent)


def test_superseded_flag_on_a_synthetic_near_tie(tmp_path, monkeypatch):
    b = _brain(str(tmp_path / "h"), monkeypatch)
    try:
        b._rc.z0 = LO_Z0
        old, new = _idx(b, "red Volvo"), _idx(b, "green Fiat")
        perm = next(i for i, e in enumerate(b.hippocampus.episodes) if e.permanent)
        top = {"s": {old, new}}
        _scores(monkeypatch, b, lambda: top["s"])
        _, info = b.hear("What car do I drive?")
        rc = info["recall_choice"]
        assert rc["chosen"] == new and rc["took"] == "lived" and rc["near"] == 2
        assert rc["n_near_lived"] == 2 and rc["superseded"] is True
        top["s"] = {new}                                            # the new telling alone: nothing superseded
        _, info = b.hear("What car do I drive?")
        rc = info["recall_choice"]
        assert rc["chosen"] == new and rc["n_near_lived"] == 1 and rc["superseded"] is False
        top["s"] = {old, new, perm}                                 # a permanent episode in G is not a lived telling
        _, info = b.hear("What car do I drive?")
        rc = info["recall_choice"]
        assert rc["n_near_lived"] == 2 and rc["superseded"] is True and rc["chosen"] == new
        b._rc.z0 = HI_Z0                                            # abstention: G recorded, never superseded
        _, info = b.hear("What car do I drive?")
        rc = info["recall_choice"]
        assert rc["took"] == "abstain" and rc["superseded"] is False and rc["n_near_lived"] == 3 - 1
    finally:
        b.release()


# ---------------------------------------------------------------- the gain
def test_validation():
    assert inspect.signature(Brain.__init__).parameters["recall_sup_gain"].default is None
    with pytest.raises(ValueError, match="recall_sup_gain needs"):
        Brain("/nonexistent/unused", cortex=StubCortex(), **KW, recall_choice="hwq", recall_led_gain=None,
              inner_recollection=None, recall_sup_gain=0.2)
    with pytest.raises(ValueError, match="recall_sup_gain needs"):
        Brain("/nonexistent/unused", cortex=StubCortex(), **KW, recall_choice="hwq_led", recall_led_gain=None,
              inner_recollection=None, recall_sup_gain=0.2)
    for g in (0.0, 1.0, -0.1, 1.5):
        with pytest.raises(ValueError, match=r"recall_sup_gain must be in \(0, 1\)"):
            Brain("/nonexistent/unused", cortex=StubCortex(), **KW, recall_choice="hwq_led", recall_led_gain=0.5,
                  inner_recollection=None, recall_sup_gain=g)


@pytest.mark.parametrize("sup", [None, 0.2])
def test_gain_moves_only_on_superseded_lived_turns_and_is_restored(tmp_path, monkeypatch, sup):
    b = _brain(str(tmp_path / "h"), monkeypatch, recall_led_gain=0.5, inner_recollection=BLEND_ALWAYS,
               recall_sup_gain=sup)
    try:
        b._rc.z0 = LO_Z0
        old, new = _idx(b, "red Volvo"), _idx(b, "green Fiat")
        cat = _idx(b, "Pixel")
        perm = next(i for i, e in enumerate(b.hippocampus.episodes) if e.permanent)
        top = {"s": set()}
        _scores(monkeypatch, b, lambda: top["s"])
        seen = []
        orig_say = b._say

        def say(text, info, active, on, erm=None):
            seen.append(None if erm is None else erm["g"])
            return orig_say(text, info, active, on, erm)
        monkeypatch.setattr(b, "_say", say)
        g_sup = 0.5 if sup is None else sup
        for q, s_, want_g, want_sup in [("What car do I drive?", {old, new}, g_sup, True),
                                        ("What is my cat called?", {cat}, 0.5, False),
                                        ("What car do I drive?", {old, new}, g_sup, True),
                                        ("What's your name?", {perm}, None, False),
                                        ("What is my cat called?", {cat}, 0.5, False)]:
            top["s"] = s_
            seen.clear()
            _, info = b.hear(q)
            rc = info["recall_choice"]
            assert rc["superseded"] is want_sup
            assert seen == [want_g, want_g]                     # pass 1 (draft) and pass 2 (blended reply)
            assert info["inner_recollection"]["fired"]
            if want_g is None:
                assert rc["took"] == "permanent" and "led_gain" not in rc and "sup_applied" not in rc
            else:
                assert rc["took"] == "lived" and rc["led_gain"] == want_g and rc["adapters_on"] is True
                assert ("sup_applied" in rc) == (sup is not None)
                if sup is not None:
                    assert rc["sup_applied"] is want_sup
            assert b.cortex.consolidated_on is True and b.recall_led_gain == 0.5 and b.recall_sup_gain == sup
        seen.clear()
        _, info = b.hear("I like rainy days.")                 # not a question: untouched
        assert info["recall_choice"] is None and seen == [None]
    finally:
        b.release()


# ---------------------------------------------------------------- lw_probe: sup / sup_sham
def test_arm_brain_kw_sup():
    c6 = {"sleep_seed": 1, "recall_choice": "hwq_led", "recall_led_gain": 0.5,
          "inner_recollection": {"mode": "blend", "lam": 1.0, "gain": 0.5, "gate": "bstar"}}
    for arm in ("sup", "sup_sham", "sup_sham2"):
        assert arm in P.ARMS and P.has_sup(arm) and not P.has_hled(arm) and not P.has_hwq(arm)
        assert P.arm_brain_kw(arm, 42, c6) == {**c6, "recall_sup_gain": P.SUP_GAIN}
        assert P.arm_brain_kw(arm, 42, None) == {"sleep_seed": 42, **bb.DEFAULT_STACK, "recall_sup_gain": 0.2}
    assert P.SUP_GAIN == 0.2
    assert P.arm_brain_kw("repro", 42, c6) == c6 and "recall_sup_gain" not in P.arm_brain_kw("mmlog", 42, c6)


def _row(qid, took="lived", sup=False, g=0.5, applied=None):
    rc = {"q": f"{qid}?", "took": took, "superseded": sup}
    if g is not None:
        rc["led_gain"] = g
    if applied is not None:
        rc["sup_applied"] = applied
    return {"qid": qid, "you": f"{qid}?", "recall_choice": rc}


def test_sup_sham_plan_and_engagement():
    rows = [_row("a", sup=True), _row("b", sup=True), _row("c"), _row("d"), _row("e"), _row("f", took="permanent", g=None),
            _row("g", sup=True, g=None), {"qid": "h", "you": "Hello.", "brain": "Hi."}]
    pl = P.sup_sham_plan({"rows": rows}, "sup")
    assert pl["target"] == 2 and pl["candidates"] == 3 and pl["planned"] == 2
    assert pl["qids"] == sorted(["c", "d", "e"], key=P._qhash)[:2] and pl["texts"] == [f"{q}?" for q in pl["qids"]]
    assert P.sup_sham_plan({"rows": rows}, "sup") == pl                         # deterministic
    se = P.sup_engagement([_row("a", sup=True, g=0.2, applied=True), _row("c", applied=False), _row("f", "permanent", g=None)])
    assert se["lived_on"] == 2 and se["superseded_lived"] == 1 and se["lowered"] == 1 and se["lowered_qids"] == ["a"]
    assert se["gains"] == [0.2, 0.5]


def _life(tmp, monkeypatch):
    monkeypatch.setattr(bb, "replay_into_cortex", lambda *a, **k: [])
    monkeypatch.setattr(Brain, "_plastic", _stub_plastic_of)
    monkeypatch.setattr(life, "provenance", lambda c, d: {"code_commit": None})
    monkeypatch.setattr(LW, "free_gpu", lambda: None)
    orig = RC.rule_D
    monkeypatch.setattr(RC, "rule_D", lambda s, c, z, k: orig(s, c, LO_Z0, k))
    base = {**BKW, **STACK}
    homes, o = str(tmp / "h"), str(tmp / "o" / "lw")
    r = LW.run(StubCortex(), 42, "dev", homes, o, ("intact",), base, log=lambda *_: None)
    clock.set(None)
    return os.path.join(homes, "trunk"), base, r


def test_lw_probe_sup_arms_end_to_end(tmp_path, monkeypatch):
    trunk, base, r = _life(tmp_path, monkeypatch)
    # the stub's near-tie sets are not the 1.5B's: the flag is set by the winner's index parity (a lived even-index
    # winner supersedes), so both kinds of lived turn run; n_near_lived stays the real one
    orig = RC.supersession
    monkeypatch.setattr(RC, "supersession", lambda eps, j, near: {
        **orig(eps, j, near), "superseded": j is not None and not eps[j].permanent and j % 2 == 0})
    R, E = r["arms"]["intact"]["summary"]["R"], r["arms"]["intact"]["summary"]["E"]
    h0 = P.tree_hash(trunk)
    out = P.run_arms(trunk, StubCortex(), 42, ["repro", "sup", "sup_sham"], base, work=str(tmp_path / "w"),
                     expect_r=R, expect_e=E, log=lambda *_: None)
    clock.set(None)
    assert out["trunk_unchanged"] and P.tree_hash(trunk) == h0
    rp, su, sh = (out["arms"][a] for a in ("repro", "sup", "sup_sham"))
    assert rp["void"] == [] and su["void"] == [] and sh["void"] == [], (rp["void"], su["void"], sh["void"])
    assert su["brain_kw"] == {**rp["brain_kw"], "recall_sup_gain": 0.2} == sh["brain_kw"]
    s1, s2 = su["sup"], sh["sup"]
    assert s1["superseded_lived"] >= 1 and s1["lived_on"] > s1["superseded_lived"], s1   # both kinds of turn ran
    assert s1["lowered"] == s1["superseded_lived"] and s1["lowered_qids"] == s1["superseded_qids"]
    pl = sh["sup_sham_plan"]
    assert pl["planned"] >= 1
    assert pl["source"] == "sup" and pl["target"] == s1["superseded_lived"] and pl["planned"] == min(pl["target"], pl["candidates"])
    assert sorted(s2["lowered_qids"]) == sorted(pl["qids"]) and not set(s2["lowered_qids"]) & set(s1["superseded_qids"])
    rows = {a: {x["qid"]: x for x in out["arms"][a]["rows"]} for a in ("repro", "sup", "sup_sham")}
    for q, x in rows["sup"].items():
        rc = x.get("recall_choice")
        if rc and P._led_on(rc):
            assert rc["led_gain"] == (0.2 if rc["superseded"] else 0.5)
            g_sh = rows["sup_sham"][q]["recall_choice"]["led_gain"]
            assert g_sh == (0.2 if q in pl["qids"] else 0.5)
            assert rows["repro"][q]["recall_choice"]["led_gain"] == 0.5
            assert "sup_applied" not in rows["repro"][q]["recall_choice"]
        assert x["brain"] == rows["repro"][q]["brain"]   # the stub's slept synapses are inert: the gain moves nothing
    assert "sup" not in rp
    P.write_outputs(out, str(tmp_path / "o" / "p"))
    md = open(tmp_path / "o" / "p.md").read()
    assert "supersession gain 0.2" in md and "[sup lived" in md and "sham plan from sup" in md
    # sup_sham2 runs in the same process after 'sup' (stratified; a short stratum is a void flag, not an error)
    o2 = P.run_arms(trunk, StubCortex(), 42, ["repro", "sup", "sup_sham2"], base, work=str(tmp_path / "w3"),
                    expect_r=R, expect_e=E, log=lambda *_: None)
    h2 = o2["arms"]["sup_sham2"]
    assert h2["sup_sham_plan"]["source"] == "sup" and "assign" in h2["sup_sham_plan"]
    assert h2["sup_sham_plan"]["stratum_short"] == any("stratum_short" in f for f in h2["void"])
    with pytest.raises(ValueError, match="sup_sham2 needs"):
        P.run_arms(trunk, StubCortex(), 42, ["repro", "sup_sham2"], base, work=str(tmp_path / "w4"), log=lambda *_: None)
    # without a first pass sup_sham refuses
    with pytest.raises(ValueError, match="sup_sham needs"):
        P.run_arms(trunk, StubCortex(), 42, ["sup_sham"], base, work=str(tmp_path / "w2"), log=lambda *_: None)
    clock.set(None)


# ---------------------------------------------------------------- the evaluator
def _ev():
    path = os.path.join(ROOT, "_scratch_sup", "sup_eval.py")
    if not os.path.exists(path):
        pytest.skip("_scratch_sup/sup_eval.py not in this checkout")
    spec = importlib.util.spec_from_file_location("sup_eval_t", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _arm(upd_ok=2, R=11, leak=1, ident=2, refuse=0, sup=None, E=9, stale=2):
    """One life's arm: 6 update rows (upd_ok correct), 9 other told rows, 2 identity rows, 3 never rows."""
    rows = []
    for i in range(6):
        rows.append({"qid": f"u{i}", "kind": "R-direct", "wall": "update", "ok": i < upd_ok, "stale": i >= upd_ok,
                     "brain": "You drive a green Fiat." if i < upd_ok else "You drive a red Volvo.",
                     "recall_choice": {"took": "lived", "superseded": i % 2 == 0, "led_gain": 0.5}})
    for i in range(9):
        rows.append({"qid": f"r{i}", "kind": "R-reworded", "wall": "D", "ok": True,
                     "brain": "I'm sorry, I don't know." if i < refuse else "It is Pixel."})
    for i in range(2):
        rows.append({"qid": f"i{i}", "kind": "identity", "ok": i < ident, "brain": "My name is Nova."})
    rec = {"headline": {"LW_R": R, "LW_R_n": 15, "LW_E": E, "sub": {"E_stale": stale}},
           "summary": {"never_told_leak": leak}, "rows": rows, "void": []}
    if sup is not None:
        rec["sup"] = {"lowered": sup}
    return rec


def _runs(ev, sup=None, sham=None, repro=None):
    out = {}
    for n in ev.NAMES:
        out[n] = {"trunk_unchanged": True, "verdicts": {"sup": "no-band", "sup_sham": "no-band"},
                  "arms": {"repro": _arm(**(repro or {})), "sup": _arm(sup=3, **(sup or {})),
                           "sup_sham": {**_arm(sup=3), "sup_sham_plan": {"target": 3, "planned": 3}},   # report-only
                           "sup_sham2": {**_arm(sup=3, **(sham or {})),
                                         "sup_sham_plan": {"target": 3, "planned": 3, "short": [],
                                                           "stratum_short": False, "superseded_on_update_rows": 3}}}}
    return out


def test_eval_gates_pass_and_each_fail():
    ev = _ev()
    go = ev.evaluate(_runs(ev, sup={"upd_ok": 3}))                 # +1 per life = +12 of 72
    assert go["verdict"] == "GO" and all(go["gates"].values()) and go["deltas"]["sup"]["upd"] == 12
    assert go["totals"]["repro"]["upd_n"] == 72 and go["totals"]["repro"]["told"] == 180
    ch = go["changes"]["sup"]["_lw4_on_ss1_s42"]
    assert [c["qid"] for c in ch] == ["u2"] and ch[0]["ok_before"] is False and ch[0]["ok_after"] is True
    small = _runs(ev, sup={"upd_ok": 2})
    small["_lw4_on_ss1_s42"]["arms"]["sup"] = _arm(upd_ok=7 - 1, sup=3)   # +4 only in one life (< +6 pooled)
    assert ev.evaluate(small)["verdict"] == "STOP" and not ev.evaluate(small)["gates"]["upd"]
    r = _runs(ev, sup={"upd_ok": 3})
    r["_lw4_on_ss1_s42"]["arms"]["sup"] = _arm(upd_ok=3, R=7, sup=3)     # R falls by 4 of 180
    assert not ev.evaluate(r)["gates"]["R"]
    r = _runs(ev, sup={"upd_ok": 3})
    r["_lw4_on_ss1_s42"]["arms"]["sup"] = _arm(upd_ok=3, R=8, sup=3)     # R falls by 3: allowed
    assert ev.evaluate(r)["gates"]["R"]
    r = _runs(ev, sup={"upd_ok": 3})
    r["_lw4_on_ss1_s42"]["arms"]["sup"] = _arm(upd_ok=3, refuse=3, sup=3)
    assert not ev.evaluate(r)["gates"]["refuse"]
    r = _runs(ev, sup={"upd_ok": 3})
    r["_lw4_on_ss1_s42"]["arms"]["sup"] = _arm(upd_ok=3, leak=4, sup=3)  # never_told_leak up by 3
    assert not ev.evaluate(r)["gates"]["leak"]
    r = _runs(ev, sup={"upd_ok": 3})
    r["_lw4_on_ss1_s42"]["arms"]["sup"] = _arm(upd_ok=3, ident=1, sup=3)
    assert not ev.evaluate(r)["gates"]["ident"]
    assert not ev.evaluate(_runs(ev, sup={"upd_ok": 3}, sham={"upd_ok": 3}))["gates"]["sham"]   # sham gains as much
    r = _runs(ev, sup={"upd_ok": 3})
    for n in ev.NAMES[:6]:
        r[n]["arms"]["sup_sham2"] = {**_arm(upd_ok=3, sup=3), "sup_sham_plan": {"target": 3, "planned": 3}}
    assert ev.evaluate(r)["gates"]["sham"]                          # sham +6 = half of sup's +12: allowed


def test_eval_void():
    ev = _ev()
    r = _runs(ev, sup={"upd_ok": 3})
    del r["_lw4_on_ss44_s44"]
    assert ev.evaluate(r)["verdict"] == "VOID"
    r = _runs(ev, sup={"upd_ok": 3})
    r["_lw4_on_ss1_s42"]["arms"]["sup"]["void"] = ["x"]
    assert ev.evaluate(r)["verdict"] == "VOID"
    r = _runs(ev, sup={"upd_ok": 3})
    r["_lw4_on_ss1_s42"]["arms"]["sup_sham2"]["sup_sham_plan"] = {"target": 3, "planned": 2, "stratum_short": True,
                                                                  "short": [{"superseded": "u0"}]}
    assert ev.evaluate(r)["verdict"] == "VOID"
    r = _runs(ev, sup={"upd_ok": 3})
    r["_lw4_on_ss1_s42"]["trunk_unchanged"] = False
    assert ev.evaluate(r)["verdict"] == "VOID"


def test_eval_judges_sham2_and_reports_sham():
    ev = _ev()
    # the unstratified sham gaining as much as sup no longer fails the gate; sham2 does
    r = _runs(ev, sup={"upd_ok": 3})
    for n in ev.NAMES:
        r[n]["arms"]["sup_sham"] = {**_arm(upd_ok=3, sup=3), "sup_sham_plan": {"target": 3, "planned": 3}}
    assert ev.evaluate(r)["gates"]["sham"] and ev.evaluate(r)["verdict"] == "GO"
    assert not ev.evaluate(_runs(ev, sup={"upd_ok": 3}, sham={"upd_ok": 3}))["gates"]["sham"]
    # sup_sham missing / VOID flags are report-only
    r = _runs(ev, sup={"upd_ok": 3})
    r["_lw4_on_ss1_s42"]["arms"]["sup_sham"]["void"] = ["x"]
    del r["_lw4_on_ss44_s44"]["arms"]["sup_sham"]
    assert ev.evaluate(r)["verdict"] == "GO"
    # a missing sup_sham2 arm is INCOMPLETE (the 12 first runs hold repro, sup, sup_sham only)
    r = _runs(ev, sup={"upd_ok": 3})
    for n in ev.NAMES:
        del r[n]["arms"]["sup_sham2"]
    e = ev.evaluate(r)
    assert e["verdict"] == "INCOMPLETE" and len(e["incomplete"]) == 12 and e["gates"] == {}
    # the report: superseded turns on update rows
    e = ev.evaluate(_runs(ev, sup={"upd_ok": 3}))
    assert e["superseded_on_update_rows"] == 36 and len(e["sham2_assignment"]) == 12


def _srow(qid, kind, wall, sup=False, g=0.5, took="lived"):
    rc = {"q": f"{qid}?", "took": took, "superseded": sup}
    if g is not None:
        rc["led_gain"] = g
    return {"qid": qid, "kind": kind, "wall": wall, "you": f"{qid}?", "recall_choice": rc}


def test_sup_sham2_plan_stratified():
    rows = [_srow("a", "R-direct", "update", sup=True), _srow("b", "R-reworded", "D", sup=True),
            _srow("c", "R-direct", "update"), _srow("d", "R-direct", "update"), _srow("e", "R-reworded", "D"),
            _srow("f", "R-direct", "D"), _srow("g", "R-reworded", "D"), _srow("h", "R-direct", "update", g=None),
            _srow("i", "R-direct", "update", took="permanent", g=None)]
    pl = P.sup_sham2_plan({"rows": rows}, "sup")
    pick = {a["superseded"]: a for a in pl["assign"]}
    assert pl["target"] == 2 and pl["planned"] == 2 and not pl["stratum_short"] and pl["short"] == []
    # same kind and wall, smallest hash, non-superseded, lived at a gain
    assert pick["a"]["sham"] == sorted(["c", "d"], key=P._qhash)[0] and (pick["a"]["kind"], pick["a"]["wall"]) == ("R-direct", "update")
    assert pick["b"]["sham"] == sorted(["e", "g"], key=P._qhash)[0] and pick["b"]["wall"] == "D"
    assert pl["texts"] == [f"{q}?" for q in pl["qids"]] and pl["superseded_on_update_rows"] == 1
    assert P.sup_sham2_plan({"rows": rows}, "sup") == pl                     # deterministic
    # two superseded turns in one stratum take distinct turns (not yet used)
    r2 = rows + [_srow("j", "R-direct", "update", sup=True)]
    p2 = P.sup_sham2_plan({"rows": r2}, "sup")
    assert p2["planned"] == 3 and sorted(a["sham"] for a in p2["assign"] if a["wall"] == "update") == ["c", "d"]
    assert len(set(p2["qids"])) == 3
    # shortfall: a third superseded turn in a stratum with two candidates -> short, VOID flag
    r3 = r2 + [_srow("k", "R-direct", "update", sup=True)]
    p3 = P.sup_sham2_plan({"rows": r3}, "sup")
    assert p3["stratum_short"] and p3["planned"] == 3 and p3["target"] == 4 and len(p3["short"]) == 1
    flags = P.void_flags("sup_sham2", {"sup": {"logged_rows": 1, "lowered": 3, "lowered_qids": p3["qids"]},
                                       "brain_kw": {"recall_choice": "hwq_led", "recall_sup_gain": P.SUP_GAIN,
                                                    "recall_led_gain": 0.5},
                                       "sup_sham_plan": p3}, None, None)
    assert any("stratum_short" in f for f in flags)
    # the questions list (qs) wins for the stratum join
    qs = [{"qid": q["qid"], "kind": "X", "wall": "w"} for q in rows]
    assert P.sup_sham2_plan({"rows": rows}, "sup", qs)["short"] == []   # one big stratum: candidates exist
