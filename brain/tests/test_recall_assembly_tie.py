# Capability: Episodic recall
# Record: brain/research/2026-12-19-corrected-facts-round.md (section 5, asm test2 PASS-HELDOUT) and
# brain/research/2026-12-19-asm-confirm-prereg.md (the Brain-level switch the CONFIRM runs)
# Expected-fail: none (mechanics only: OFF byte-identical vs the previous commit, off-with-reason, the night-built pair
# table and its persistence, the lazy fallback, the fire in Brain, Brain-switch vs lw_probe asm parity on the stub store)
"""Brain(recall_assembly_tie) (brain/assembly_tie.py design 2 inside the Brain's own HwqChooser) on the stub cortex + a tiny
RWKV-7-shaped PlasticCortex (CPU, no model weights).

OFF (absent / False): replies, info, episodes, saved home (recall_stats.pt included), state and RNG equal the previous
commit's, with the default stack too; no record has 'asm'. On: the pair table is built at the end of every night and kept
in recall_stats.pt; waking looks it up (record table 'night'), or builds lazily when there is none or the store changed
(recorded). A fire speaks the newest of the linked pair as a lived winner (led gain, superseded). The Brain switch and
lw_probe's asm arm fire on the same turns with the same winners and replies, on a trunk lived without the switch (both
lazy) and on one lived with it (Brain: the night's table; probe: an independent lazy rebuild).
"""
import copy
import importlib.util
import json
import os
import subprocess
import sys

import pytest
import torch

import brain.assembly_tie as AT
import brain.brain as bb
import brain.eval.life as life
import brain.eval.life_weekly as LW
import brain.experiments.lw_probe as P
import brain.recall_choice as RC
from brain import clock
from brain.brain import Brain
from brain.tests.test_aew_s0 import _stub_plastic_of
from brain.tests.test_assembly_tie import _M
from brain.tests.test_brain_key_switch import KW, ROOT, StubCortex
from brain.tests.test_recall_sup import (BKW, DAY1, DAY2, HI_Z0, LAYER, LO_Z0, STACK, _brain, _fake_night, _idx, _live,
                                         _scores)

PREV = "370bc2bb7"   # the commit before recall_assembly_tie (pinned: OFF compares with the old code)
_RULE_D = RC.rule_D


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    life.use_split("dev")
    monkeypatch.setattr(RC, "LAYER", LAYER)
    yield
    life.use_split("dev")
    clock.set(None)


def _ref_module(rel: str, name: str):
    try:
        src = subprocess.run(["git", "-C", ROOT, "show", f"{PREV}:{rel}"], capture_output=True, text=True,
                             check=True).stdout
    except Exception:
        pytest.skip(f"{PREV} not available")
    path = os.path.join(ROOT, os.path.dirname(rel), f"_ref_{name}_asmtie_test.py")
    with open(path, "w") as fh:
        fh.write(src)
    try:
        spec = importlib.util.spec_from_file_location(f"brain._ref_{name}_asmtie_test", path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
    finally:
        os.remove(path)
    return mod


# ---------------------------------------------------------------- OFF: byte-identical to PREV
@pytest.mark.parametrize("kw,new_kw", [
    ({}, {}), ({}, {"recall_assembly_tie": False}), (STACK, STACK), (STACK, {**STACK, "recall_assembly_tie": False}),
    # given but resolved OFF (no recall choice): off with a reason, and byte-identical to the switch-less brain
    ({"recall_choice": None}, {"recall_choice": None, "recall_assembly_tie": True})])
def test_off_byte_identical_to_prev(tmp_path, monkeypatch, kw, new_kw):
    ref = _ref_module("brain/brain.py", "brain")
    ref_rc = _ref_module("brain/recall_choice.py", "recall_choice")
    r_ref = _live(ref, ref_rc, str(tmp_path / "ref"), monkeypatch, **kw)
    r_new = _live(bb, RC, str(tmp_path / "new"), monkeypatch, **new_kw)
    assert r_ref[0] == r_new[0]                                    # replies and info, turn for turn (no 'asm' key)
    assert r_ref[1] == r_new[1]
    assert r_ref[2] == r_new[2]                                    # every file of the saved home, byte for byte
    assert all(torch.equal(a, b) for a, b in zip(r_ref[3], r_new[3]))
    assert torch.equal(r_ref[4], r_new[4])
    assert not any("asm" in (i.get("recall_choice") or {}) for _, i in r_new[0])


def test_validation_and_off_with_reason(tmp_path):
    with pytest.raises(ValueError, match="recall_assembly_tie must be True or False"):
        Brain(str(tmp_path / "x"), cortex=StubCortex(), **KW, recall_assembly_tie="yes")
    for rc in (None, "hwq_abs"):
        b = Brain(str(tmp_path / f"h_{rc}"), cortex=StubCortex(), **KW, recall_choice=rc, recall_led_gain=None,
                  inner_recollection=None, recall_assembly_tie=True)
        try:
            assert b.assembly_tie["on"] is False and repr(rc) in b.assembly_tie["reason"]
            assert b._rc is None or b._rc.tie is None
        finally:
            b.release()
    # the stub has no cortex size: the DEFAULT stack resolves off, so the switch is off too (recorded)
    b = Brain(str(tmp_path / "d"), cortex=StubCortex(), **KW, recall_assembly_tie=True)
    try:
        assert b.recall_choice is None and b.assembly_tie["on"] is False and "None" in b.assembly_tie["reason"]
    finally:
        b.release()
    for rc in ("hwq", "hwq_led"):
        b = Brain(str(tmp_path / f"o_{rc}"), cortex=StubCortex(), **KW, recall_choice=rc, recall_led_gain=None,
                  inner_recollection=None, recall_assembly_tie=True)
        try:
            assert b.assembly_tie == {"on": True, "reason": None, "nights_built": 0, "night": None}
            assert isinstance(b._rc.tie, AT.AssemblyTie) and b._rc.tie.design == "asm" and b._rc.tie.use_night
            # the default stack turned off later takes the tie with it (recorded)
            b.default_stack = {"on": True, "defaulted": ["recall_choice"], "reason": None}
            b.default_stack_off("test reason")
            assert b._rc is None and b.assembly_tie["on"] is False and "test reason" in b.assembly_tie["reason"]
        finally:
            b.release()


def test_stats_roundtrip_and_absent_key():
    st = RC.RecallStats(1)
    st.add(torch.randn(5, 4), 2, "What is it?")
    assert "assembly" not in st.state()
    st.assembly = {"version": 1, "pairs": [[1, 2, 0.5, 2.5, True]], "nn": [[1, 2], [2, 1]], "z0": 2.0, "key": "k"}
    o = RC.RecallStats.from_state(st.state())
    assert o.assembly == st.assembly and st.copy().assembly == st.assembly


# ---------------------------------------------------------------- the night table, lookup, lazy fallback, the fire
def test_night_table_equals_lazy_and_persists(tmp_path, monkeypatch):
    home = str(tmp_path / "h")
    b = _brain(home, monkeypatch, recall_assembly_tie=True)      # DAY1, a night, DAY2[:3] (tellings after the night)
    try:
        assert b.assembly_tie["nights_built"] == 1 and b.assembly_tie["night"]["n_episodes"] > 2
        eps = b.hippocampus.episodes
        texts, perm, _ = AT._store(eps)
        assert b._rc.stats.assembly["key"] != AT.store_key(texts, perm)   # tellings heard after the night
        b.sleep()                                                 # night 2: the table of the store as it now stands
        nt = b._rc.stats.assembly
        assert b.assembly_tie["nights_built"] == 2 and nt["night"] == b.meta["sleeps"]
        assert nt["key"] == AT.store_key(texts, perm) and nt["n_episodes"] == len(eps)
        rows = [b._rc._read(b.base, t) for t in texts]
        lazy = AT.AssemblyTie("asm").table(b._rc, rows, texts, perm)   # an independent lazy build, same statistics
        assert AT.unpack(nt) == lazy
        b.save()
    finally:
        b.release()
    saved = torch.load(os.path.join(home, RC.STATS_FILE), weights_only=False)
    assert saved["assembly"] == nt
    b2 = Brain(home, cortex=StubCortex(), **{**KW, "sleep_on_restart": False}, recall_choice="hwq_led",
               recall_assembly_tie=True)
    try:
        assert b2._rc.stats.assembly == nt
        _, info = b2.hear("What car do I drive?")
        assert info["recall_choice"]["asm"]["table"] == "night" and b2._rc.tie.built == 0
    finally:
        b2.release()


def test_fire_in_brain_and_table_sources(tmp_path, monkeypatch):
    b = _brain(str(tmp_path / "h"), monkeypatch, recall_led_gain=0.5, recall_assembly_tie=True)
    try:
        old, new = _idx(b, "red Volvo"), _idx(b, "green Fiat")
        cat = _idx(b, "Pixel")
        monkeypatch.setattr(AT, "trace_matrix", lambda rows, mu: _M(len(rows), {(old, new): 0.9}))
        top = {"s": {old, new}}
        _scores(monkeypatch, b, lambda: top["s"])
        b._rc.z0 = HI_Z0                                          # rule D abstains on every question
        n_built = b._rc.tie.built
        _, info = b.hear("What car do I drive?")
        rc = info["recall_choice"]
        ax = rc["asm"]
        assert ax["table"] == "lazy: store changed since the night"
        assert ax["rule_d_abstained"] and ax["d2"] and ax["fired"] and ax["G"] == sorted([old, new])
        assert ax["mutual_nn"] and ax["pair_z"] >= AT.Z0 and ax["winner"] == new and ax["pick"] == "newest"
        assert rc["chosen"] == new and rc["took"] == "lived" and rc["led_gain"] == 0.5 and rc["superseded"] is True
        assert rc["abstained"] is False and info["recalled"] == b.hippocampus.episodes[new].text
        _, info = b.hear("What car do I drive?")                 # the same store: the cached lazy table
        assert info["recall_choice"]["asm"]["table"] == "lazy cached" and b._rc.tie.built == n_built + 1
        assert len(b._rc.tie._tables) == 1                       # keep=1: the Brain caches one lazy table
        b.sleep()                                                 # the night's table now matches the store
        _, info = b.hear("What car do I drive?")
        assert info["recall_choice"]["asm"]["table"] == "night" and info["recall_choice"]["asm"]["fired"]
        top["s"] = {old, cat}                                     # a pair the store does not link: the abstention stands
        _, info = b.hear("What car do I drive?")
        rc = info["recall_choice"]
        assert not rc["asm"]["fired"] and rc["asm"]["mutual_nn"] is False and rc["took"] == "abstain"
        assert rc["chosen"] is None and "led_gain" not in rc
        top["s"] = {old, new}
        b._rc.z0 = LO_Z0                                          # rule D chooses: nothing for the tie to do
        _, info = b.hear("What car do I drive?")
        rc = info["recall_choice"]
        assert not rc["asm"]["rule_d_abstained"] and not rc["asm"]["fired"] and rc["chosen"] == new
        _, info = b.hear("I like rainy days.")                   # not a question: no chooser record
        assert info["recall_choice"] is None
    finally:
        b.release()


def test_lazy_before_any_night(tmp_path, monkeypatch):
    _fake_night(monkeypatch)
    b = Brain(str(tmp_path / "h"), cortex=StubCortex(), **KW, recall_choice="hwq_led", recall_assembly_tie=True)
    try:
        for t in DAY1[:3]:
            _, info = b.hear(t)
        assert b._rc.stats.assembly is None and info["recall_choice"]["asm"]["table"] == "lazy: no night table"
    finally:
        b.release()


# ---------------------------------------------------------------- Brain switch vs lw_probe's asm arm (stub store)
def _stub_life(tmp, monkeypatch, homes, base):
    monkeypatch.setattr(bb, "replay_into_cortex", lambda *a, **k: [])
    monkeypatch.setattr(Brain, "_plastic", _stub_plastic_of)
    monkeypatch.setattr(life, "provenance", lambda c, d: {"code_commit": None})
    monkeypatch.setattr(LW, "free_gpu", lambda: None)
    r = LW.run(StubCortex(), 42, "dev", str(homes), str(tmp / "o" / homes.name), ("intact",), base, log=lambda *_: None)
    clock.set(None)
    return os.path.join(str(homes), "trunk"), r


def _parity(out_probe, out_brain):
    """Fires, winners, the chooser outcome and the replies, row for row."""
    pr = {x["qid"]: x for x in out_probe["arms"]["asm"]["rows"]}
    br = {x["qid"]: x for x in out_brain["arms"]["repro"]["rows"]}
    assert pr.keys() == br.keys()
    fired = []
    for q, x in pr.items():
        y = br[q]
        assert x["brain"] == y["brain"] and x.get("recalled") == y.get("recalled"), q
        a, c = x.get("recall_choice"), y.get("recall_choice")
        assert (a is None) == (c is None), q
        if a is None:
            continue
        drop = lambda d: {k: v for k, v in d.items() if k != "table"}
        assert drop(a["asm"]) == drop(c["asm"]), q
        for k in ("chosen", "took", "led_gain", "superseded", "abstained", "adapters_on"):
            assert a.get(k) == c.get(k), (q, k)
        if a["asm"]["fired"]:
            fired.append((q, a["asm"]["winner"]))
    return fired


def _patched_probe(monkeypatch, trunk):
    eps = json.load(open(os.path.join(trunk, "episodes.json")))
    lived = [i for i, e in enumerate(eps) if not e["permanent"]]
    a_, b_ = lived[0], lived[-1]
    monkeypatch.setattr(RC, "rule_D", lambda s, c, z, k: _RULE_D(s, c, HI_Z0, k))     # always abstain
    orig_ps = RC.pool_scores

    def ps(Qraw, Qhat, Ehats, pool, uni=None):
        s, B, pi, u = orig_ps(Qraw, Qhat, Ehats, pool, uni)
        if len(Ehats) != len(eps):
            return s, B, pi, u
        return torch.tensor([1.0 if i in (a_, b_) else 0.0 for i in range(len(eps))]), B, pi, u
    monkeypatch.setattr(RC, "pool_scores", ps)
    return eps, a_, b_


@pytest.mark.parametrize("lived_with_switch", [False, True])
def test_brain_switch_matches_lw_probe_asm_arm(tmp_path, monkeypatch, lived_with_switch):
    base = {**BKW, **STACK}
    # the store's link (a synthetic trace matrix) is fixed by the store, so the same pair is linked in the life's nights
    # (Brain's night table) and in the probe's lazy rebuild; the indices come from a first, switch-less life
    monkeypatch.setattr(RC, "rule_D", lambda s, c, z, k: _RULE_D(s, c, LO_Z0, k))       # the life: rule D never abstains
    trunk0, _ = _stub_life(tmp_path, monkeypatch, tmp_path / "h0", base)
    eps0 = json.load(open(os.path.join(trunk0, "episodes.json")))
    lived = [i for i, e in enumerate(eps0) if not e["permanent"]]
    link = (lived[0], lived[-1])
    monkeypatch.setattr(AT, "trace_matrix", lambda rows, mu: _M(len(rows), {link: 0.9} if max(link) < len(rows) else {}))
    if lived_with_switch:
        trunk, _ = _stub_life(tmp_path, monkeypatch, tmp_path / "h1", {**base, "recall_assembly_tie": True})
        saved = torch.load(os.path.join(trunk, RC.STATS_FILE), weights_only=False)
        assert saved["assembly"]["night"] == 2
    else:
        trunk = trunk0
    eps, a_, b_ = _patched_probe(monkeypatch, trunk)
    assert (a_, b_) == link and [e["text"] for e in eps] == [e["text"] for e in eps0]
    out_p = P.run_arms(trunk, StubCortex(), 42, ["asm"], base, work=str(tmp_path / "wp"), log=lambda *_: None)
    out_b = P.run_arms(trunk, StubCortex(), 42, ["repro"], {**base, "recall_assembly_tie": True},
                       work=str(tmp_path / "wb"), log=lambda *_: None)
    clock.set(None)
    assert out_p["trunk_unchanged"] and out_b["trunk_unchanged"]
    fired = _parity(out_p, out_b)
    assert fired and all(w == b_ for _, w in fired)
    assert sorted(q for q, _ in fired) == out_p["arms"]["asm"]["asm"]["fired_qids"]
    src = {x["recall_choice"]["asm"]["table"] for x in out_b["arms"]["repro"]["rows"] if x.get("recall_choice")}
    assert src == ({"night"} if lived_with_switch else {"lazy: no night table", "lazy cached"})
    assert {x["recall_choice"]["asm"]["table"] for x in out_p["arms"]["asm"]["rows"] if x.get("recall_choice")} \
        <= {"lazy: probe", "lazy cached"}
    # the probe arm refuses to stack on the Brain switch
    with pytest.raises(RuntimeError, match="recall_assembly_tie"):
        P.run_arms(trunk, StubCortex(), 42, ["asm"], {**base, "recall_assembly_tie": True}, work=str(tmp_path / "wx"),
                   log=lambda *_: None)
    clock.set(None)


def test_no_fire_parity_and_life_weekly_engagement(tmp_path, monkeypatch):
    """The natural stub store (rule D never abstains): neither fires, and the replies are the repro's; life_weekly's
    probe arm records the switch and the tie's engagement."""
    base = {**BKW, **STACK}
    monkeypatch.setattr(RC, "rule_D", lambda s, c, z, k: _RULE_D(s, c, LO_Z0, k))
    trunk, r = _stub_life(tmp_path, monkeypatch, tmp_path / "h", {**base, "recall_assembly_tie": True})
    ia = r["arms"]["intact"]
    assert ia["assembly_tie"]["on"] and ia["assembly_tie"]["nights_built"] == 0   # a probe copy sleeps no night
    assert ia["recall_choice"]["asm"]["fired"] == 0 and ia["recall_choice"]["asm"]["table"] == {"night": ia["recall_choice"]["asm"]["asm_rows"]}
    assert all(n.get("assembly_tie", {}).get("on") for n in r["nights"])
    out_p = P.run_arms(trunk, StubCortex(), 42, ["repro", "asm"], base, work=str(tmp_path / "wp"), log=lambda *_: None)
    out_b = P.run_arms(trunk, StubCortex(), 42, ["repro"], {**base, "recall_assembly_tie": True},
                       work=str(tmp_path / "wb"), log=lambda *_: None)
    clock.set(None)
    assert _parity(out_p, out_b) == []
    strip = lambda rows: [{k: v for k, v in x.items() if k != "recall_choice"} for x in rows]
    assert strip(out_b["arms"]["repro"]["rows"]) == strip(out_p["arms"]["repro"]["rows"])
