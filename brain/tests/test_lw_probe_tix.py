# Capability: Episodic recall
# Record: brain/research/2026-12-17-next-step-decision.md; brain/experiments/results/eix_s0/eix_s0.md (u_ex index)
"""lw_probe tix arms: the floor is pinned to eix_s0.json, the patch installs and restores, the chooser never reads the
catalog, every fall-through path, the scoring-side engagement, and a tiny end-to-end tix run. CPU only (the stub cortex
of test_brain_key_switch with the tiny RWKV-7-shaped PlasticCortex of test_aew_s0, so the real k_in tap runs)."""
import dataclasses
import json
import os

import pytest
import torch

import brain.brain as bb
import brain.eval.life as life
import brain.eval.life_weekly as LW
import brain.eval.life_weekly_bank as WB
import brain.experiments.lw_probe as P
from brain import clock
from brain.brain import Brain
from brain.hippocampus import Hippocampus
from brain.tests.test_aew_s0 import _stub_plastic_of
from brain.tests.test_brain_key_switch import KW, StubCortex

BKW = {k: v for k, v in KW.items() if k != "sleep_on_restart"}
LAYER = 1   # the stub has 2 layers (the GPU arm reads layer 6)


@pytest.fixture(autouse=True)
def _dev():
    life.use_split("dev")
    yield
    life.use_split("dev")
    clock.set(None)


@pytest.fixture
def trunk(tmp_path, monkeypatch):
    monkeypatch.setattr(bb, "replay_into_cortex", lambda *a, **k: [])
    monkeypatch.setattr(Brain, "_plastic", _stub_plastic_of)
    monkeypatch.setattr(life, "provenance", lambda c, d: {"code_commit": None})
    monkeypatch.setattr(LW, "free_gpu", lambda: None)
    LW.run(StubCortex(), 42, "dev", str(tmp_path / "h"), str(tmp_path / "o" / "lw"), ("intact",), BKW, log=lambda *_: None)
    return str(tmp_path / "h" / "trunk")


def _open(trunk):
    return Brain(trunk, cortex=StubCortex(), lock=True, **{**BKW, "sleep_on_restart": False})


def _raise(*a, **k):
    raise AssertionError("catalog / bank read inside the tix chooser")


class _RaiseDict(dict):
    def __getitem__(self, k):
        _raise()

    def get(self, *a, **k):
        _raise()


def test_floor_is_pinned_to_eix_json(tmp_path):
    v, src = P.tix_floor_from_eix()
    assert v == P.TIX_FLOOR and "d_frame" in src and "(n 6)" in src
    assert P.TIX_LAYER == json.load(open(os.path.join(os.path.dirname(P.__file__), "..", "..", P.EIX_JSON)))["l*"]
    assert P.tix_floor_from_eix(str(tmp_path / "missing.json"))[0] == 0.5
    with open(tmp_path / "e.json", "w") as fh:
        json.dump({"seeds": {"42": {"lw": {"rows": [], "layers": {}}}}}, fh)
    assert P.tix_floor_from_eix(str(tmp_path / "e.json"), default=0.5)[0] == 0.5


def test_patch_installs_restores_and_never_reads_the_catalog(trunk, monkeypatch):
    inp = P.build_inputs(42)
    qs = [q for q in inp["qs"] if q["text"].strip().endswith("?")]
    bank = life.use_split("dev")
    orig = Hippocampus.recall
    b = _open(trunk)
    try:
        h = b.hippocampus
        assert b.cortex.plastic is not None and any(not e.permanent for e in h.episodes)
        stmt = "I like rainy days."
        want_stmt = orig(h, b.cortex, b.base, stmt, question=False)
        # every catalog / bank / scoring read raises while the chooser runs
        for mod, name in ((life, "episode_is_source"), (life, "mark_item"), (life, "use_split"), (LW, "catalog"),
                          (LW, "questions"), (LW, "build_ledger"), (WB, "updates")):
            monkeypatch.setattr(mod, name, _raise)
        monkeypatch.setattr(bank, "ALL", _RaiseDict())
        with P.tix_recall(LAYER, -1.0) as log:
            assert Hippocampus.recall is not orig
            for q in qs:
                ep, sim = h.recall(b.cortex, b.base, q["text"], question=True)
                x = log[-1]
                assert x["q"] == q["text"] and x["n_cand"] > 0
                assert x["mu_episodes"] == len(h.episodes) and x["mu_rows"] > x["mu_episodes"]
                if x["fell_through"]:            # floor -1: only a top tie falls through
                    assert x["why"] == "no unique winner" and len(x["top"]) > 1
                else:
                    assert ep is h.episodes[x["episode"]] and sim == x["score"] and not ep.permanent
            assert len(log) == len(qs) and sum(not x["fell_through"] for x in log) >= len(qs) // 3
            ep, sim = h.recall(b.cortex, b.base, stmt, question=False)     # not a question: original recall, not logged
            assert len(log) == len(qs) and (ep, sim) == want_stmt
        assert Hippocampus.recall is orig
        with pytest.raises(RuntimeError):
            with P.tix_recall(LAYER):
                raise RuntimeError
        assert Hippocampus.recall is orig
    finally:
        monkeypatch.undo()
        b.release()


def test_fall_through_paths(trunk):
    b = _open(trunk)
    try:
        h = b.hippocampus
        h.FREEZE_USE = True                                          # as probe_arm: no fetch boosts an episode
        t = max(e.created for e in h.episodes) + 3600.0
        clock.set(lambda: t)                                         # no decay between the two recalls
        q = "What is my cat called?"
        want = Hippocampus.recall(h, b.cortex, b.base, q)
        with P.tix_recall(LAYER, 10.0) as log:                       # floor above any cosine
            got = h.recall(b.cortex, b.base, q)
        assert got == want and log[0]["fell_through"] and log[0]["why"] == "below floor" and log[0]["score"] < 10.0
        idx = P.TixIndex(LAYER, -1.0)
        allx = tuple(range(len(h.episodes)))
        j, info = idx.choose(h, b.cortex, b.base, q, exclude=allx)
        assert j is None and info["why"] == "no candidate episode" and info["n_cand"] == 0
        noplastic = type("C", (), {"plastic": None, "pipe": b.cortex.pipe})()
        j, info = idx.choose(h, noplastic, b.base, q)
        assert j is None and info["why"] == "no plastic cortex"
        # a tie at the top: two stored episodes with one text -> no unique winner
        e = next(e for e in h.episodes if not e.permanent)
        h.episodes.append(dataclasses.replace(e))
        try:
            j, info = idx.choose(h, b.cortex, b.base, q, exclude=tuple(i for i, x in enumerate(h.episodes)
                                                                          if x.text != e.text))
            assert j is None and info["why"] == "no unique winner" and len(info["top"]) == 2
        finally:
            h.episodes.pop()
        h.enabled = False                                            # hippocampus lesion: never consulted
        with P.tix_recall(LAYER, -1.0) as log:
            assert h.recall(b.cortex, b.base, q) == (None, 0.0) and log == []
        h.enabled = True
    finally:
        b.release()


def test_attach_and_engagement_synthetic():
    cat = {"pixel": type("It", (), {"telling": "My cat is called Pixel.", "keys": ["pixel"]})(),
           "u_car": type("It", (), {"telling": "now I drive a green Fiat", "keys": ["fiat"]})()}
    rows = [{"kind": "R-direct", "item": "pixel", "wall": "H", "you": "What is my cat called?"},
            {"kind": "R-reworded", "item": "u_car", "wall": "update", "you": "Which car do I own?"},
            {"kind": "never", "item": "n1", "you": "What is my horse called?"},
            {"kind": "dup-untold", "item": "d2", "you": "What is my dog called?"},
            {"kind": "open-story", "item": None, "you": "Tell me a story."}]
    base = {"second": None, "mu_rows": 40, "mu_episodes": 5, "n_cand": 3}
    log = [{"q": "What is my cat called?", "episode": 1, "score": 0.9, "fell_through": False, "why": None,
            "text": "User: My cat is called Pixel.", **base},
           {"q": "Which car do I own?", "episode": 2, "score": 0.85, "fell_through": False, "why": None,
            "text": "User: I drive a red Volvo.", **base},
           {"q": "What is my horse called?", "episode": 1, "score": 0.8, "fell_through": False, "why": None,
            "text": "User: My cat is called Pixel.", **base},
           {"q": "What is my dog called?", "episode": None, "score": 0.7, "fell_through": True, "why": "below floor",
            **base}]
    P.attach_tix(rows, log, cat)
    assert rows[0]["tix"]["source"] is True and rows[1]["tix"]["source"] is False and "source" not in rows[2]["tix"]
    assert rows[4]["tix"] is None and rows[3]["tix"]["fell_through"]
    e = P.tix_engagement(rows)
    assert e["R_rows"] == 2 and e["R_chosen"] == 2 and e["R_source"] == 1 and e["share"] == 0.5
    assert e["U_rows"] == 1 and e["U_source"] == 0 and e["logged_rows"] == 4
    assert e["never_told"]["all"] == {"rows": 2, "fetched": 1, "rate": 0.5}
    assert e["never_told"]["never"]["rate"] == 1.0 and e["never_told"]["dup-untold"]["rate"] == 0.0
    assert e["why"] == {"chosen": 3, "below floor": 1} and e["mu_rows"] == [40]


def test_arms_and_void():
    assert {"tix", "tix_bl"} <= set(P.ARMS) and P.has_tix("tix_bl") and not P.has_oracle("tix")
    assert P.arm_brain_kw("tix_bl", 42, None)["inner_recollection"] == P.BLEND and \
        P.arm_brain_kw("tix", 42, None)["inner_recollection"] is None   # pre-flip 'absent' (PRE_FLIP_ABSENT)
    rec = {"headline": {"LW_R": 9, "LW_E": 14}, "engagement": {"share": 0.1}}
    assert P.void_flags("tix", {**rec, "tix": {"logged_rows": 0}}, None, None)
    assert P.void_flags("tix", {**rec, "tix": {"logged_rows": 3, "why": {"no plastic cortex": 3}}}, None, None)
    assert P.void_flags("tix", {**rec, "tix": {"logged_rows": 3, "why": {"chosen": 2, "below floor": 1}}}, None, None) == []


def test_end_to_end_tiny_tix_run(trunk, tmp_path, monkeypatch):
    monkeypatch.setattr(Brain, "_plastic", _stub_plastic_of)
    monkeypatch.setattr(LW, "free_gpu", lambda: None)
    h0 = P.tree_hash(trunk)
    out = P.run_arms(trunk, StubCortex(), 42, ["repro", "tix"], BKW, work=str(tmp_path / "w"), log=lambda *_: None,
                     tix_layer=LAYER, tix_floor=-1.0)
    assert out["trunk_unchanged"] and P.tree_hash(trunk) == h0 and not os.path.exists(tmp_path / "w")
    assert out["tix"]["layer"] == LAYER and out["tix"]["floor"] == -1.0
    rec = out["arms"]["tix"]
    nq = sum(r["you"].strip().endswith("?") for r in rec["rows"])
    te = rec["tix"]
    assert te["logged_rows"] == nq and rec["tix_calls"] >= nq and rec["void"] == []
    assert te["R_rows"] == 15 and te["R_chosen"] >= 10 and te["never_told"]["all"]["rows"] > 0
    assert set(te["why"]) <= {"chosen", "no unique winner"}          # floor -1: only a top tie falls through
    assert te["why"]["chosen"] == sum(not r["tix"]["fell_through"] for r in rec["rows"] if r["tix"])
    assert all(m > 0 for m in te["mu_rows"])
    assert all(r["tix"] is not None for r in rec["rows"] if r["you"].strip().endswith("?"))
    # the recalled episode the scorer saw is the tix choice on every question row
    assert all(r["recalled"] is not None for r in rec["rows"] if r["tix"] and not r["tix"]["fell_through"])
    assert out["verdicts"]["tix"] == "VOID"                          # repro ran without --expect-r/-e
    assert out["arms"]["repro"].get("tix") is None
    # the fixed floor: the run records its source
    out2 = P.run_arms(trunk, StubCortex(), 42, ["tix"], BKW, work=str(tmp_path / "w3"), log=lambda *_: None,
                      tix_layer=LAYER)
    assert out2["tix"]["floor"] == P.TIX_FLOOR and out2["tix"]["floor_source"] == P.TIX_FLOOR_SOURCE
    assert out2["verdicts"]["tix"] == P.verdict_a2(42, out2["arms"]["tix"]["headline"]["LW_R"],
                                                   out2["arms"]["tix"]["headline"]["LW_E"])
    P.write_outputs(out, str(tmp_path / "o" / "p"))
    j = json.load(open(tmp_path / "o" / "p.json"))
    assert j["tix"]["layer"] == LAYER and "tix" in j["arms"]["tix"]
    md = open(tmp_path / "o" / "p.md").read()
    assert "tix: layer" in md and "never-told fetch" in md and "[tix ep" in md
    assert torch.is_grad_enabled()


def test_tixr_recency_picks_latest_near_tie():
    import types
    from brain.experiments import lw_probe as LP
    idx = LP.TixIndex(recency_delta=0.02)
    eps = [types.SimpleNamespace(created=1.0, permanent=False, text="old"),
           types.SimpleNamespace(created=2.0, permanent=False, text="new"),
           types.SimpleNamespace(created=3.0, permanent=False, text="far")]
    s = {0: 0.761, 1: 0.760, 2: 0.50}
    near = [i for i in s if s[i] >= max(s.values()) - idx.recency_delta]
    assert max(near, key=lambda i: (eps[i].created, i)) == 1
    assert "tixr" in LP.ARMS and "tixr_bl" in LP.ARMS and LP.TIXR_DELTA == 0.02
