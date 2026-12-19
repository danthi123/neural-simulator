# Capability: Episodic recall
# Record: brain/research/2026-12-17-next-step-decision.md
"""lw_probe harness: oracle patch, trunk never written, repro == probe_arm on the tiny fixture, verdict functions. CPU only
(the stub cortex of test_brain_key_switch)."""
import json
import os

import pytest

import brain.brain as bb
import brain.eval.life as life
import brain.eval.life_weekly as LW
import brain.experiments.lw_probe as P
from brain import clock
from brain.brain import Brain
from brain.hippocampus import Hippocampus
from brain.tests.test_brain_key_switch import KW, StubCortex

BKW = {k: v for k, v in KW.items() if k != "sleep_on_restart"}


@pytest.fixture(autouse=True)
def _dev():
    life.use_split("dev")
    yield
    life.use_split("dev")
    clock.set(None)


@pytest.fixture
def trunk(tmp_path, monkeypatch):
    monkeypatch.setattr(bb, "replay_into_cortex", lambda *a, **k: [])
    monkeypatch.setattr(Brain, "_plastic", lambda self: type("P", (), {"parameters": lambda s: [], "B_k": {}, "B_v": {},
                                                                       "adapter_norm": lambda s: 0.0})())
    monkeypatch.setattr(life, "provenance", lambda c, d: {"code_commit": None})
    monkeypatch.setattr(LW, "free_gpu", lambda: None)
    LW.run(StubCortex(), 42, "dev", str(tmp_path / "h"), str(tmp_path / "o" / "lw"), ("intact",), BKW, log=lambda *_: None)
    return str(tmp_path / "h" / "trunk")


def test_oracle_returns_source_and_restores(trunk):
    inp = P.build_inputs(42)
    qs, cat = inp["qs"], inp["cat"]
    orig = Hippocampus.recall
    b = Brain(trunk, cortex=StubCortex(), lock=True, **{**BKW, "sleep_on_restart": False})
    try:
        h = b.hippocampus
        told = [q for q in qs if q["kind"] in LW.R_KINDS and any(life.episode_is_source(cat[q["item"]], e.text)
                                                                  for e in h.episodes)]
        assert told
        other = next(q for q in qs if q["kind"] not in LW.R_KINDS)
        with P.oracle_recall(qs, cat) as log:
            assert Hippocampus.recall is not orig
            for q in told:
                ep, sim = h.recall(b.cortex, b.base, q["text"])
                assert sim == 1.0 and life.episode_is_source(cat[q["item"]], ep.text)
                assert ep is [e for e in h.episodes if life.episode_is_source(cat[q["item"]], e.text)][-1]
            assert len(log) == len(told) and all(x["found"] for x in log)
            n = len(log)
            h.recall(b.cortex, b.base, other["text"])           # falls through, not logged
            assert len(log) == n
        assert Hippocampus.recall is orig
        with pytest.raises(RuntimeError):
            with P.oracle_recall(qs, cat):
                raise RuntimeError
        assert Hippocampus.recall is orig
    finally:
        b.release()


def test_repro_equals_probe_arm_and_trunk_untouched(trunk, tmp_path, monkeypatch):
    monkeypatch.setattr(LW, "free_gpu", lambda: None)
    inp = P.build_inputs(42)
    sim = life.SimClock()
    clock.set(sim.now)
    direct = LW.probe_arm(trunk, StubCortex(), "intact", inp["qs"], inp["ctx"], sim, 42, {**BKW, "sleep_seed": 42},
                          str(tmp_path / "w"))
    clock.set(None)
    h0 = P.tree_hash(trunk)
    out = P.run_arms(trunk, StubCortex(), 42, ["repro", "orc"], BKW, work=str(tmp_path / "w2"),
                     expect_r=direct["summary"]["R"], expect_e=direct["summary"]["E"], log=lambda *_: None)
    assert P.tree_hash(trunk) == h0 and out["trunk_unchanged"] and out["trunk_sha_before"] == h0
    rep = out["arms"]["repro"]
    assert [r["brain"] for r in rep["rows"]] == [r["brain"] for r in direct["rows"]]
    assert rep["headline"] == LW.headline({"intact": direct}) and rep["void"] == []
    assert out["arms"]["orc"]["brain_kw"]["inner_recollection"] is None     # (the stub has no B* bar: blend arms are GPU-only)
    assert {"host", "code_commit", "brain_tree_dirty", "brain_tree_dirty_after"} <= set(out["provenance"])
    assert out["arms"]["orc"]["forced_calls"] >= 1
    assert out["arms"]["repro"]["forced_calls"] == 0 and out["arms"]["repro"]["engagement"]["R_rows"] == 15
    P.write_outputs(out, str(tmp_path / "o" / "p"))
    assert json.load(open(tmp_path / "o" / "p.json"))["seed"] == 42 and "orc" in open(tmp_path / "o" / "p.md").read()
    assert not os.path.exists(tmp_path / "w2")


def test_repro_mismatch_is_void(trunk, tmp_path, monkeypatch):
    monkeypatch.setattr(LW, "free_gpu", lambda: None)
    out = P.run_arms(trunk, StubCortex(), 42, ["repro", "orc"], BKW, work=str(tmp_path / "w"), expect_r=99, expect_e=99,
                     gate="s42loss", log=lambda *_: None)
    assert out["arms"]["repro"]["void"] and out["verdicts"]["orc"] == "VOID"


def test_arm_brain_kw():
    kw = {"replay_priority": "loss"}
    off = P.PRE_FLIP_ABSENT   # since the 12-18 default-stack flip: a stack part the arm does not set is passed as None
    assert P.arm_brain_kw("repro", 42, kw) == {**off, "sleep_seed": 42, "replay_priority": "loss"}
    assert P.arm_brain_kw("orc", 42, None) == {**off, "sleep_seed": 42}
    for arm in ("bl", "orc_bl"):
        assert P.arm_brain_kw(arm, 7, kw) == {**off, "sleep_seed": 7, "replay_priority": "loss",
                                              "inner_recollection": P.BLEND}
    assert P.arm_brain_kw("repro", 7, {"sleep_seed": 1})["sleep_seed"] == 1


def test_verdicts():
    assert P.verdict_s42loss(8, 11) == "PASS-s42" and P.verdict_s42loss(9, 7) == "PASS-s42"
    assert P.verdict_s42loss(7, 5) == "KILL" and P.verdict_s42loss(9, 12) == "KILL" and P.verdict_s42loss(6, 7) == "KILL"
    assert P.verdict_a2(42, 10, 13) == "PASS" and P.verdict_a2(42, 10, 15) == "STOP"
    assert P.verdict_a2(42, 9, 11) == "PASS" and P.verdict_a2(42, 7, 11) == "STOP" and P.verdict_a2(42, 9, 14) == "STOP"
    assert P.verdict_a2(102, 10, 12) == "PASS" and P.verdict_a2(102, 8, 10) == "PASS" and P.verdict_a2(102, 9, 13) == "STOP"
    assert P.verdict_a2(43, 9, 9) is None


def test_void_flags_and_engagement():
    rec = {"headline": {"LW_R": 9, "LW_E": 14}, "engagement": {"share": 0.9}}
    assert P.void_flags("repro", rec, 9, 14) == [] and P.void_flags("repro", rec, 9, 13)
    assert P.void_flags("orc", rec, None, None) and not P.void_flags("orc", {**rec, "engagement": {"share": 0.95}}, None, None)
    rows = [{"kind": "R-direct", "wall": "update", "right_episode": True}, {"kind": "R-direct", "wall": "H", "right_episode": False},
            {"kind": "never"}]
    assert P.engagement(rows) == {"R_rows": 2, "source": 1, "share": 0.5, "U_rows": 1, "U_source": 1, "U_share": 1.0}


def test_argparse_smoke():
    a = P.build_parser().parse_args(["--seed", "42", "--trunk", "t", "--arms", "repro,bl", "--out", "o", "--gate", "s42loss"])
    assert a.seed == 42 and a.gate == "s42loss" and a.expect_r is None


def test_build_inputs_refuses_test2():
    import pytest
    from brain.experiments import lw_probe as P
    with pytest.raises(ValueError):
        P.build_inputs(42, "test2")
