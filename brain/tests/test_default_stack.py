# Capability: Episodic recall
# Record: brain/research/2026-12-18-hledg-confirm4-prereg.md (RESULT: PASS on rules 1-7; "After a PASS": flip the defaults)
# Expected-fail: none (mechanics only: how the default stack resolves, its clash / size / saved-home rules, the row-cache
# bound, the statistics bootstrap, and the evals' explicit-off arms)
"""The default recall/speech stack (brain/brain.py DEFAULT_STACK: recall_choice 'hwq_led', recall_led_gain 0.5, the
B*-gated blend), on the stub cortex + a tiny PlasticCortex (CPU, no model weights). A stub named like a 1.5B checkpoint
gets the stack; the plain stub (no size) resolves it OFF, exactly as explicit STACK_OFF (byte identity of that OFF path
against the pre-flip commit is pinned by test_hwq_led / test_recall_choice / test_inner_recollection*)."""
import json
import os
import shutil
import warnings

import pytest
import torch

import brain.brain as bb
import brain.eval.life as life
import brain.eval.life_weekly as LW
import brain.experiments.lw_probe as P
import brain.recall_choice as RC
from brain import clock
from brain.brain import DEFAULT, DEFAULT_STACK, STACK_OFF, Brain, resolve_default_stack, stack_off, stack_record
from brain.tests.test_aew_s0 import _stub_plastic_of
from brain.tests.test_brain_key_switch import KW, StubCortex

T0 = 1_800_000_000.0
D3 = {"recall_choice": DEFAULT, "recall_led_gain": DEFAULT, "inner_recollection": DEFAULT}
BLEND_N = bb._check_inner_recollection(DEFAULT_STACK["inner_recollection"])
DAY = ["My cat is called Pixel.", "What is my cat called?", "I drive a red Volvo.", "What car do I drive?",
       "Who are you?"]


class Stub15(StubCortex):
    """The stub under a 1.5B checkpoint name (the size the default stack has a row for)."""
    model_name = "rwkv7-stub-1.5b-20261218"


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.setattr(RC, "LAYER", 1)   # the stub has 2 layers (the deployed read is layer 8)
    monkeypatch.setattr(bb, "replay_into_cortex", lambda *a, **k: [(1.0, 0.0)] * k["steps"])
    monkeypatch.setattr(bb.Brain, "_plastic", _stub_plastic_of)
    t = iter(range(10 ** 7))
    clock.set(lambda: T0 + next(t) * 1e-3)
    yield
    clock.set(None)


# ---------------------------------------------------------------- the resolution (pure)
def test_resolve_rules():
    v, r = resolve_default_stack(D3, {}, "1.5b")
    assert r["on"] and r["reason"] is None and v == DEFAULT_STACK
    for sw in bb.STACK_CLASH_KW:                                  # a clashing switch: every defaulted part off
        v, r = resolve_default_stack(D3, {sw: True}, "1.5b")
        assert not r["on"] and r["reason"] == f"clash: {sw}" and v == {k: None for k in D3}
    v, r = resolve_default_stack(D3, {}, None)                    # no size row (a stub; 0.1B)
    assert not r["on"] and "cortex size None" in r["reason"] and v == {k: None for k in D3}
    v, r = resolve_default_stack(D3, {}, "0.4b")
    assert not r["on"] and v == {k: None for k in D3}
    v, r = resolve_default_stack({**D3, "recall_choice": "hwq"}, {}, "1.5b")   # one unit: an off-stack part
    assert not r["on"] and v == {"recall_choice": "hwq", "recall_led_gain": None, "inner_recollection": None}
    v, r = resolve_default_stack({**D3, "inner_recollection": False}, {}, "1.5b")
    assert not r["on"] and v["recall_choice"] is None and v["inner_recollection"] is False
    v, r = resolve_default_stack({**D3, "recall_led_gain": 0.5}, {}, "1.5b")   # a given stack value: still on
    assert r["on"] and v == DEFAULT_STACK and r["defaulted"] == ["recall_choice", "inner_recollection"]
    v, r = resolve_default_stack(dict(STACK_OFF), {"abstain": True}, "1.5b")   # all given: untouched
    assert v == STACK_OFF and not r["on"] and r["defaulted"] == []
    v, r = resolve_default_stack(D3, {}, "1.5b", saved_ir={"gain": 1.0})       # the home's saved value wins
    assert not r["on"] and r["restored_ir"] and v["inner_recollection"] == {"gain": 1.0} and v["recall_choice"] is None
    v, r = resolve_default_stack(D3, {}, "1.5b", saved_ir=dict(BLEND_N))       # ... and a saved stack blend keeps it on
    assert r["on"] and v["recall_choice"] == "hwq_led" and v["inner_recollection"] == BLEND_N
    v, r = resolve_default_stack({**D3, "inner_recollection": None}, {}, "1.5b")   # explicit None: off (as before)
    assert not r["on"] and v["inner_recollection"] is None


def test_sentinel_and_helpers():
    import copy
    import pickle
    assert copy.deepcopy(DEFAULT) is DEFAULT and pickle.loads(pickle.dumps(DEFAULT)) is DEFAULT and repr(DEFAULT) == "DEFAULT"
    sig = __import__("inspect").signature(Brain.__init__).parameters
    assert all(sig[k].default is DEFAULT for k in bb.STACK_KEYS)
    assert stack_off({}) == STACK_OFF
    assert stack_off({"inner_recollection": {"gain": 1.0}, "x": 1}) == {**STACK_OFF, "inner_recollection": {"gain": 1.0},
                                                                        "x": 1}
    assert stack_record({}, "rwkv7-g1d-1.5b-x")["on"] and not stack_record({}, None)["on"]
    assert not stack_record({"expression_mode": "erm"}, "rwkv7-g1d-1.5b-x")["on"]
    assert stack_record(dict(STACK_OFF), "rwkv7-g1d-1.5b-x") is None


@pytest.mark.parametrize("size", ["0.1b", "0.4b", "2.9b"])
def test_sizes_without_a_row_resolve_off(tmp_path, size):
    """Only 1.5B (CONFIRM 4's model) has a row. Elsewhere the default is OFF, recorded, and must be: the explicit stack
    cannot run there (its blend has no B* bar; recollection.BAR_BY_SIZE has only the 1.5B row)."""
    from brain import recollection
    assert bb.DEFAULT_STACK_SIZES == ("1.5b",) and set(bb.DEFAULT_STACK_SIZES) <= set(recollection.BAR_BY_SIZE)

    class S(StubCortex):
        model_name = f"rwkv7-g1d-{size}-20261218"
    b = Brain(str(tmp_path / "d"), cortex=S(), **KW)
    try:
        assert not b.default_stack["on"] and b.default_stack["reason"] == \
            f"no fitted row for cortex size {size!r} (DEFAULT_STACK_SIZES)"
        assert b.recall_choice is None and b.recall_led_gain is None and b.inner_recollection is None and b._rc is None
    finally:
        b.release()
    with pytest.raises(ValueError, match="no B\\* bar for cortex size"):
        b = Brain(str(tmp_path / "e"), cortex=S(), **KW, **DEFAULT_STACK)
        try:
            b.hear("What is my cat called?")
        finally:
            b.release()


# ---------------------------------------------------------------- the Brain
def test_brain_gets_the_stack_at_1p5b_and_off_on_a_sizeless_stub(tmp_path):
    b = Brain(str(tmp_path / "a"), cortex=Stub15(), **KW)
    try:
        assert b.default_stack["on"] and b.recall_choice == "hwq_led" and b.recall_led_gain == 0.5
        assert b.inner_recollection == BLEND_N and b._rc is not None and b.hippocampus.choice is b._rc
        recs = [b.hear(t)[1] for t in DAY]
        assert all("inner_recollection" in i for i in recs)                 # the blend's record on every heard turn
        assert any(i.get("recall_choice") for i in recs)                    # the chooser ran on a question
        b.save()
        meta = json.load(open(os.path.join(b.home, "meta.json")))
        assert "inner_recollection" not in meta                             # a defaulted blend is not saved
        assert os.path.exists(os.path.join(b.home, RC.STATS_FILE))
    finally:
        b.release()
    b = Brain(str(tmp_path / "a"), cortex=Stub15(), **KW)                    # reopen: the default resolves again
    assert b.default_stack["on"] and b.inner_recollection == BLEND_N
    b.release()
    b = Brain(str(tmp_path / "b"), cortex=StubCortex(), **KW)                # no size row: OFF, recorded
    try:
        assert not b.default_stack["on"] and "cortex size" in b.default_stack["reason"]
        assert b.recall_choice is None and b.recall_led_gain is None and b.inner_recollection is None and b._rc is None
    finally:
        b.release()


def _run(home, **kw):
    torch.manual_seed(0)
    b = Brain(home, cortex=Stub15(), **KW, **kw)
    out = [b.hear(t) for t in DAY]
    b.save()
    st = [x.clone() for x in b.state]
    b.release()
    return [(r, {k: v for k, v in i.items() if k != "recall_choice_ms"}) for r, i in out], st


def test_defaulted_equals_the_explicit_stack_and_explicit_off_equals_sizeless_default(tmp_path):
    a, sa = _run(str(tmp_path / "d"))
    b, sb = _run(str(tmp_path / "e"), **DEFAULT_STACK)
    assert a == b and all(torch.equal(x, y) for x, y in zip(sa, sb))
    c, _ = _run(str(tmp_path / "o"), **STACK_OFF)
    assert c != a and not any("inner_recollection" in i or "recall_choice" in i for _, i in c)


@pytest.mark.parametrize("kw", [{"abstain": True}, {"arousal_gain": 0.5, "arousal_calibration": (5.0, 1.0)}])
def test_a_given_clash_turns_the_default_off_instead_of_raising(tmp_path, kw):
    b = Brain(str(tmp_path / "a"), cortex=Stub15(), **KW, **kw)
    try:
        assert not b.default_stack["on"] and b.default_stack["reason"].startswith("clash: ")
        assert b._rc is None and b.inner_recollection is None and b.recall_led_gain is None
    finally:
        b.release()
    with pytest.raises(ValueError, match="separate condition"):           # explicit clashes still raise
        Brain(str(tmp_path / "b"), cortex=Stub15(), **KW, **kw, inner_recollection=DEFAULT_STACK["inner_recollection"])


def test_expression_mode_clash(tmp_path):
    with pytest.raises(ValueError, match="recall_led_gain and expression_mode"):
        Brain(str(tmp_path / "a"), cortex=Stub15(), **KW, recall_choice="hwq_led", recall_led_gain=0.5,
              expression_mode="damp:0.5")
    r, _ = resolve_default_stack(D3, {"expression_mode": True}, "1.5b")
    assert r == {k: None for k in D3}


def test_clash_set_after_construction_turns_the_default_off_at_the_turn(tmp_path):
    b = Brain(str(tmp_path / "a"), cortex=Stub15(), **KW)
    try:
        b.hear(DAY[0])
        b.know_rule = "B"                       # an attribute set later: an explicit blend would raise at the turn
        _, info = b.hear(DAY[1])
        assert not b.default_stack["on"] and b.default_stack["reason"] == "clash at turn 1: know_rule"
        assert b._rc is None and b.hippocampus.choice is None and b.inner_recollection is None
        assert "inner_recollection" not in info and "recall_choice" not in info
    finally:
        b.release()
    b = Brain(str(tmp_path / "b"), cortex=Stub15(), **KW, inner_recollection=DEFAULT_STACK["inner_recollection"])
    try:
        b.know_rule = "B"
        with pytest.raises(ValueError, match="know_rule"):
            b.hear(DAY[1])
    finally:
        b.release()


def test_saved_home_precedence(tmp_path):
    h = str(tmp_path / "h")
    b = Brain(h, cortex=Stub15(), **KW, inner_recollection={"gain": 1.0})   # a GIVEN value is saved
    b.hear(DAY[0])
    b.save()
    b.release()
    b = Brain(h, cortex=Stub15(), **KW)                                     # saved wins over the default ...
    try:
        assert b.inner_recollection == {"gain": 1.0, "turns": "all", "speaker": "carried"}
        assert not b.default_stack["on"] and b.default_stack["restored_ir"] and b._rc is None   # ... one unit: off
    finally:
        b.release()
    b = Brain(h, cortex=Stub15(), **KW, inner_recollection=False)           # explicit wins over the saved
    try:
        assert b.inner_recollection is None and b.default_stack["on"] is False
        assert b.default_stack["reason"].startswith("given off-stack")
    finally:
        b.release()
    b = Brain(h, cortex=Stub15(), **KW, inner_recollection=None)            # explicit None = the saved (as before)
    try:
        assert b.inner_recollection == {"gain": 1.0, "turns": "all", "speaker": "carried"}
    finally:
        b.release()


# ---------------------------------------------------------------- (b) the row cache bound
def _chooser_run(tmp_path, tag, cap):
    b = Brain(str(tmp_path / tag), cortex=StubCortex(), **KW, recall_choice="hwq", **{
        k: v for k, v in STACK_OFF.items() if k != "recall_choice"})
    try:
        b._rc.cache_max = cap
        b._rc.z0 = -1e9
        out = [b.hear(t)[1].get("recall_choice") for t in DAY + DAY]
        return out, dict(b._rc.cost), len(b._rc._rows)
    finally:
        b.release()


def test_row_cache_lru_no_change_below_the_cap(tmp_path):
    assert RC.ROW_CACHE_MAX == 512
    big, cb, nb = _chooser_run(tmp_path, "big", 10 ** 6)
    cap, cc, nc = _chooser_run(tmp_path, "cap", RC.ROW_CACHE_MAX)   # this store is far below 512 texts
    assert big == cap and cb["read_n"] == cc["read_n"] and nb == nc and "evicted_n" not in cc
    tiny, ct, nt = _chooser_run(tmp_path, "tiny", 2)                 # above the cap: bounded, same choices
    assert nt <= 2 and ct["evicted_n"] > 0 and ct["read_n"] > cb["read_n"]
    assert [None if r is None else (r["chosen"], r["took"]) for r in tiny] == \
        [None if r is None else (r["chosen"], r["took"]) for r in big]


# ---------------------------------------------------------------- (c) the statistics bootstrap
def test_bootstrap_from_stored_lived_episodes(tmp_path):
    h = str(tmp_path / "old")
    b = Brain(h, cortex=StubCortex(), **KW, episode="lived", **STACK_OFF)   # an old home, lived with the switch off
    for t in DAY:
        b.hear(t)
    b.save()
    texts = [e.text for e in b.hippocampus.episodes if not e.permanent]
    b.release()
    assert texts and not os.path.exists(os.path.join(h, RC.STATS_FILE))
    runs = []
    for k in range(2):                                                   # deterministic: two copies, equal statistics
        cp = str(tmp_path / f"c{k}")
        shutil.copytree(h, cp)
        with pytest.warns(UserWarning, match="bootstrapped"):
            b = Brain(cp, cortex=StubCortex(), **KW, recall_choice="hwq_led")
        try:
            assert b._rc.bootstrapped == {"episodes": len(texts), "rows": b._rc.stats.mu_n, "cues": 0}
            assert b._rc.stats_missing and b._rc.stats.turns == len(texts) and b._rc.stats.mu_n > 0
            runs.append(b._rc.stats.state())
            b._rc.z0 = -1e9
            _, info = b.hear("What is my cat called?")
            assert info["recall_choice"]["stats_bootstrapped"]
        finally:
            b.release()
    assert torch.equal(runs[0]["mu_sum"], runs[1]["mu_sum"]) and runs[0]["mu_n"] == runs[1]["mu_n"]
    # the expected rows: a lived-format episode is read as that exchange (lived_ids), from the birth base
    b = Brain(str(tmp_path / "c0"), cortex=StubCortex(), **KW, **STACK_OFF)
    try:
        s = RC.RecallStats(1)
        for t in texts:
            heard, _, said = t.partition("\n\nAssistant: ")
            ids, n_h = RC.lived_ids(b.raw_cortex.pipe.encode, heard, said)
            s.add(RC.read_rows(b._plastic(), b.base, ids, 1), n_h, heard)
        assert torch.equal(s.mu_sum, runs[0]["mu_sum"])
    finally:
        b.release()


def test_bootstrap_survives_a_restart_night(tmp_path):
    """An old home opened with sleep_on_restart and a pending day: the bootstrap runs BEFORE the restart night, whose
    save() writes the bootstrapped statistics (bootstrapping after it left an empty recall_stats.pt on disk, so the next
    open neither loaded nor rebuilt them). The record survives the reopen."""
    h = str(tmp_path / "old")
    b = Brain(h, cortex=StubCortex(), **KW, episode="lived", **STACK_OFF)
    for t in DAY:
        b.hear(t)
    b.save()
    b.release()
    ref = str(tmp_path / "ref")                                          # the same home bootstrapped without a night
    shutil.copytree(h, ref)
    with pytest.warns(UserWarning, match="bootstrapped"):
        b = Brain(ref, cortex=StubCortex(), **KW, episode="lived", recall_choice="hwq_led")
    want = b._rc.stats.state()
    b.release()
    with pytest.warns(UserWarning, match="bootstrapped"):
        b = Brain(h, cortex=StubCortex(), **{**KW, "sleep_on_restart": True}, episode="lived", recall_choice="hwq_led")
    try:
        assert b.meta["sleeps"] == 1 and b._rc.bootstrapped["episodes"] > 0
    finally:
        b.release()                                                       # no save of its own: the night's save counts
    d = RC.RecallStats.load(h, 1)
    assert d.mu_n == want["mu_n"] > 0 and torch.equal(d.mu_sum, want["mu_sum"]) and d.turns == want["turns"]
    assert d.bootstrapped == b._rc.bootstrapped
    with warnings.catch_warnings():
        warnings.simplefilter("error")                                    # loaded, not rebuilt: no warning
        b = Brain(h, cortex=StubCortex(), **KW, episode="lived", recall_choice="hwq_led")
    try:
        assert b._rc.bootstrapped is None and b._rc.stats.bootstrapped == d.bootstrapped
        b._rc.z0 = -1e9
        _, info = b.hear("What is my cat called?")
        assert info["recall_choice"]["stats_bootstrapped"]               # still recorded after the reopen
    finally:
        b.release()


def test_fresh_home_bootstrap_reads_nothing(tmp_path):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        b = Brain(str(tmp_path / "new"), cortex=StubCortex(), **KW, recall_choice="hwq_led")
    try:
        assert b._rc.bootstrapped == {"episodes": 0, "rows": 0, "cues": 0} and b._rc.stats.mu_n == 0
        assert b._rc.cost["read_n"] == 0 and not b._rc.stats_missing and b.cortex.plastic is None
    finally:
        b.release()
    d = torch.load(os.path.join(str(tmp_path / "new"), RC.STATS_FILE), weights_only=False)
    assert "bootstrapped" not in d and d["mu_n"] == 0      # the birth file is the pre-bootstrap one (no record key)


# ---------------------------------------------------------------- (e)/(g) the evals
def test_eval_arms_and_flags():
    kw = {"sleep_seed": 1}
    assert life.arm_kw("both-off", kw) == {**STACK_OFF, "sleep_seed": 1, "sleep_on_restart": False}
    for arm in ("intact", "hippocampus-off", "adapters-off", "consolidated-off"):
        assert life.arm_kw(arm, kw) == {"sleep_seed": 1, "sleep_on_restart": False}
    a = LW.parse_args(["--seed", "42", "--stack-off"])
    assert a.brain_kw_dict == STACK_OFF
    a = LW.parse_args(["--seed", "42", "--stack-off", "--brain-kw", '{"inner_recollection": {"gain": 1.0}}'])
    assert a.brain_kw_dict == {**STACK_OFF, "inner_recollection": {"gain": 1.0}}
    # lw_probe: every arm (repro included) keeps its pre-flip meaning (absent parts = None)
    assert P.arm_brain_kw("repro", 42, None) == {"sleep_seed": 42, **bb.PRE_FLIP_ABSENT}
    assert P.arm_brain_kw("bl", 42, None)["recall_choice"] is None
    g = P.arm_brain_kw("hledg", 42, {"inner_recollection": dict(P.BLEND)})
    assert g["recall_choice"] == "hwq_led" and g["recall_led_gain"] == 0.5 and g["inner_recollection"] == P.BLEND
    assert P.arm_brain_kw("hled", 42, None)["recall_led_gain"] is None


def test_lw_probe_provenance_fields():
    p = P.run_provenance(StubCortex())
    assert {"host", "code_commit", "brain_tree_dirty"} <= set(p) and p["host"]
