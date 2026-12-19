# Capability: Episodic recall
# Record: brain/experiments/results/rbench/rbench_score.md (S1_HWQ|off|res|l8|hf|none|sal, rule D z0 2.0 kap 1.0)
"""lw_probe hwq arms (rbench's S1 winner, live): the cell is pinned to rbench_score.json; PARITY on the saved s42 dump (the
live chooser fed the dump's rows picks rbench's S1 choice for every dumped question, and the live key encoding rebuilds the
dump's token ids from the trunk's own life transcript); on a stub trunk the live reads equal rbench's dump rows and the
patched recall picks rbench's S1 choice end to end; the patch installs and restores, never reads the catalog, and the two
abstention modes. CPU only (stub cortex + tiny RWKV-7-shaped PlasticCortex; the s42 dump is loaded on CPU if present)."""
import json
import os

import pytest
import torch

import brain.brain as bb
import brain.eval.life as life
import brain.eval.life_weekly as LW
import brain.eval.life_weekly_bank as WB
import brain.experiments.lw_probe as P
import brain.experiments.rbench as RB
from brain import clock
from brain.brain import Brain
from brain.hippocampus import Hippocampus
from brain.tests.test_aew_s0 import _stub_plastic_of
from brain.tests.test_brain_key_switch import KW, StubCortex

BKW = {k: v for k, v in KW.items() if k != "sleep_on_restart"}
LAYER = 1   # the stub has 2 layers (the GPU arm reads layer 8)
LO_Z0 = -1e9   # the stub's z at z0 2.0 abstains on most cues: a second pass below any z exercises the choosing path
DUMPS = os.path.join(RB.REPO, "brain/experiments/results/rbench")


@pytest.fixture(autouse=True)
def _dev():
    life.use_split("dev")
    yield
    life.use_split("dev")
    clock.set(None)


@pytest.fixture(scope="module")
def stub(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("hwq")
    mp = pytest.MonkeyPatch()
    mp.setattr(bb, "replay_into_cortex", lambda *a, **k: [])
    mp.setattr(Brain, "_plastic", _stub_plastic_of)
    mp.setattr(life, "provenance", lambda c, d: {"code_commit": None})
    mp.setattr(LW, "free_gpu", lambda: None)
    life.use_split("dev")
    LW.run(StubCortex(), 42, "dev", str(tmp / "h"), str(tmp / "o" / "lw"), ("intact",), BKW, log=lambda *_: None)
    clock.set(None)
    spec = {"name": "s42", "seed": 42, "trunk": str(tmp / "h" / "trunk"), "transcript": str(tmp / "o" / "lw.json")}
    d = RB.dump_trunk(spec, StubCortex(), str(tmp / "dumps"), str(tmp / "work"), rep_layers=(0, 1), a_layers=(0, 1), K=2,
                      log=lambda *_: None)
    tb = RB.TB(d)
    out = {}
    RB.score_s1(tb, out, layers=[LAYER], conds=["off"], rhos=("res",))
    want = out[RB.s1_group("off", "res", LAYER, "hf", "none", "sal")]["z0=2.0,kap=1.0"].choice
    # rbench's own S1 pieces at a z0 below any z (rule D always chooses: the recency near-set decides), on the stub dump
    sp = RB.S1Space(tb, "off", "res", LAYER, "hf", "none")
    Eh = [sp.Ehat[i] for i in tb.cand]
    want_lo, again = [], []
    for n, t in enumerate(tb.qtext):
        Qraw, Qhat = sp.cue_vec(tb.rows("off", "res", LAYER, f"q:{n}"), t)
        sc = RB.pool_scores(Qraw, Qhat, Eh, "sal")[0]
        want_lo.append(RB._ep(tb, RB.rule_D(sc, tb.created, LO_Z0, 1.0)))
        again.append(RB._ep(tb, RB.rule_D(sc, tb.created, 2.0, 1.0)))
    assert again == want and all(c is not None for c in want_lo) and len(set(want_lo)) > 3
    yield {"spec": spec, "dump": d, "want": want, "want_lo": want_lo, "tmp": tmp, "mp": mp}
    mp.undo()
    clock.set(None)


def _open(trunk):
    return Brain(trunk, cortex=StubCortex(), lock=True, **{**BKW, "sleep_on_restart": False})


def _raise(*a, **k):
    raise AssertionError("catalog / bank read inside the hwq chooser")


class _RaiseDict(dict):
    def __getitem__(self, k):
        _raise()

    def get(self, *a, **k):
        _raise()


# ---------------------------------------------------------------- the cell is rbench's selection
def test_cell_pinned_to_rbench_selection():
    sel = json.load(open(os.path.join(RB.REPO, P.RBENCH_SCORE_JSON)))["selection"]
    c = P.HWQ_CELL
    assert RB.s1_group(c["cond"], c["rho"], c["l"], c["cent"], c["wh"], c["pool"]) == sel["s1_group"]
    assert {"z0": P.HWQ_Z0, "kap": P.HWQ_KAP} == sel["s1_params"]
    assert {"hwq", "hwq_bl", "hwq_abs"} <= set(P.ARMS) and P.has_hwq("hwq_abs") and not P.has_tix("hwq")
    assert P.hwq_mode("hwq") == P.hwq_mode("hwq_bl") == "fallthrough" and P.hwq_mode("hwq_abs") == "none"
    assert P.hwq_mode("tix") is None
    assert P.arm_brain_kw("hwq_bl", 42, None)["inner_recollection"] == P.BLEND
    assert P.arm_brain_kw("hwq_abs", 42, None)["inner_recollection"] is None   # pre-flip 'absent' (PRE_FLIP_ABSENT)
    assert P.hwq_name_of("brain_data/_lw_ss1_s102/trunk") == "ss1_s102" and P.hwq_name_of("x/_lw_s42/trunk") == "s42"
    assert P.hwq_lived_path("brain_data/_lw_ss1_s42/trunk").endswith("2026-12-17-lw-ss1-s42.json")
    assert P.hwq_lived_path("brain_data/_lw_s102/trunk").endswith("2026-12-18-lw-s102.json")
    with pytest.raises(ValueError):
        P.hwq_lived_path("brain_data/other/trunk")


# ---------------------------------------------------------------- PARITY on the saved s42 dump
@pytest.mark.skipif(not os.path.exists(os.path.join(DUMPS, "s42.pt")), reason="the rbench s42 dump is not on disk")
def test_parity_on_the_saved_s42_dump():
    from rwkv.utils import PIPELINE
    score = json.load(open(os.path.join(DUMPS, "rbench_score.json")))
    want = score["judged"]["S1_HWQ"]["choices"]["s42"]
    d = RB.load_dump(os.path.join(DUMPS, "s42.pt"))
    tb0 = RB.TB(d)
    l = P.HWQ_CELL["l"]
    keys = [k for k in d["offsets"] if k.split(":")[0] in ("ep", "q", "lv")]
    rows = {k: tb0.rows("off", "res", l, k) for k in keys}
    lived, _ = RB.lived_of(P.hwq_lived_path(d["meta"]["trunk"]), 42)
    qs = RB.bench_questions(42)
    ids, lv = P.hwq_keys([e["text"] for e in d["episodes"]], lived, qs, d["meta"]["asst"],
                         PIPELINE(None, "rwkv_vocab_v20230424").encode)
    assert set(ids) == set(keys) and all(ids[k] == d["ids"][k] for k in keys)
    assert [(x["you"], x["n_h"], x["question"]) for x in lv] == [(x["you"], x["n_h"], x["question"]) for x in d["lived"]]
    tb = P.hwq_tb(d["episodes"], lv, qs, rows, l)
    sp = P.hwq_space(tb, l, history="trans")   # parity is against rbench (transductive history)
    live = []
    for n, q in enumerate(qs):
        j, info = P.hwq_decide(sp, tb, rows[f"q:{n}"], q["text"])
        assert (j is None) == (info["why"] == "abstain") == (info["z"] < P.HWQ_Z0)
        assert j is None or (j in tb.cand and info["near"] >= 1)
        live.append(j)
    assert live == want
    lab = json.load(open(os.path.join(DUMPS, "s42.labels.json")))["labels"]
    m = RB.metrics(RB.VR(live, True), lab)
    assert m["TOP1"] == 1.0 and m["U_NEW"] == 6 and m["SIB_ERR"] == 0.0


# ---------------------------------------------------------------- stub: live reads and the live choice == rbench
def test_live_reads_equal_the_rbench_dump_rows(stub):
    d = stub["dump"]
    lived, _ = RB.lived_of(stub["spec"]["transcript"], 42)
    qs = RB.bench_questions(42)
    b = _open(stub["spec"]["trunk"])
    try:
        eps = [e.text for e in b.hippocampus.episodes]
        assert eps == [e["text"] for e in d["episodes"]]
        ids, lv = P.hwq_keys(eps, lived, qs, b._asst, b.cortex.pipe.encode)
        assert all(ids[k] == d["ids"][k] for k in ids)
        rows = P.hwq_read(b.cortex.plastic, b.base, ids, LAYER)
        tb = RB.TB(d)
        for k in ids:
            assert torch.equal(rows[k], tb.rows("off", "res", LAYER, k)), k
        assert [x["n_h"] for x in lv] == [x["n_h"] for x in d["lived"]]
    finally:
        b.release()


def test_patch_matches_rbench_installs_restores_and_never_reads_the_catalog(stub, monkeypatch):
    lived, _ = RB.lived_of(stub["spec"]["transcript"], 42)
    qs = RB.bench_questions(42)
    bank = life.use_split("dev")
    orig = Hippocampus.recall
    b = _open(stub["spec"]["trunk"])
    try:
        h = b.hippocampus
        h.FREEZE_USE = True
        skip = tuple(i for i, e in enumerate(h.episodes) if e.permanent)
        for mod, name in ((life, "episode_is_source"), (life, "mark_item"), (life, "use_split"), (LW, "catalog"),
                          (LW, "questions"), (LW, "build_ledger"), (WB, "updates")):
            monkeypatch.setattr(mod, name, _raise)
        monkeypatch.setattr(bank, "ALL", _RaiseDict())
        with P.hwq_recall(lived, qs, "none", b._asst, LAYER) as log:
            assert Hippocampus.recall is not orig
            got = []
            for q in qs:
                ep, sim = h.recall(b.cortex, b.base, q["text"], question=True, exclude=skip)
                x = log[-1]
                assert x["q"] == q["text"] and x["mu_episodes"] == len(h.episodes) and x["prov_missing"] == ()
                if x["episode"] is None:
                    assert x["abstained"] and x["took"] == "none" and ep is None and sim == x["score"]
                else:
                    assert ep is h.episodes[x["episode"]] and sim == x["score"] and not ep.permanent
                got.append(x["episode"])
            assert got == stub["want"]                                   # the live choice IS rbench's S1 choice
        with P.hwq_recall(lived, qs, "none", b._asst, LAYER, z0=LO_Z0) as log:
            for q in qs:
                ep, _ = h.recall(b.cortex, b.base, q["text"], question=True, exclude=skip)
                assert ep is h.episodes[log[-1]["episode"]] and log[-1]["near"] >= 1
            assert [x["episode"] for x in log] == stub["want_lo"]
            stmt = "I like rainy days."
            n = len(log)
            h.recall(b.cortex, b.base, stmt, question=False)             # not a question: original, not logged
            assert len(log) == n
        assert Hippocampus.recall is orig
        with pytest.raises(RuntimeError):
            with P.hwq_recall(lived, qs, "fallthrough", b._asst, LAYER):
                raise RuntimeError
        assert Hippocampus.recall is orig
        with pytest.raises(ValueError):
            with P.hwq_recall(lived, qs, "bogus"):
                pass
    finally:
        monkeypatch.undo()
        b.release()


def test_abstention_modes(stub):
    """z0 above any z: every question abstains; 'fallthrough' returns the original recall, 'none' fetches nothing."""
    lived, _ = RB.lived_of(stub["spec"]["transcript"], 42)
    qs = RB.bench_questions(42)
    b = _open(stub["spec"]["trunk"])
    try:
        h = b.hippocampus
        h.FREEZE_USE = True
        t = max(e.created for e in h.episodes) + 3600.0
        clock.set(lambda: t)
        q = qs[3]["text"]
        want = Hippocampus.recall(h, b.cortex, b.base, q)
        with P.hwq_recall(lived, qs, "fallthrough", b._asst, LAYER, z0=1e9) as log:
            assert h.recall(b.cortex, b.base, q) == want
        assert log[0]["abstained"] and log[0]["took"] == "original" and log[0]["fell_through"]
        with P.hwq_recall(lived, qs, "none", b._asst, LAYER, z0=1e9) as log:
            ep, sim = h.recall(b.cortex, b.base, q)
        assert ep is None and log[0]["took"] == "none" and sim == log[0]["score"]
        idx = P.HwqIndex(lived, qs, b._asst, LAYER)
        j, info = idx.choose(h, b.cortex, b.base, q, exclude=tuple(range(len(h.episodes))))
        assert j is None and info["why"] == "no candidate episode"
        noplastic = type("C", (), {"plastic": None, "pipe": b.cortex.pipe})()
        j, info = idx.choose(h, noplastic, b.base, q)
        assert j is None and info["why"] == "no plastic cortex"
        h.enabled = False
        with P.hwq_recall(lived, qs, "none", b._asst, LAYER) as log:
            assert h.recall(b.cortex, b.base, q) == (None, 0.0) and log == []
        h.enabled = True
    finally:
        b.release()


def test_engagement_and_void():
    cat = {"u_car": type("It", (), {"telling": "now I drive a green Fiat", "keys": ["fiat"], "old_item": "u_car:old"})(),
           "u_car:old": type("It", (), {"telling": "I drive a red Volvo", "keys": ["volvo"], "old_item": None})()}
    orig = life.episode_is_source
    life.episode_is_source = lambda it, text: bool(text) and it.keys[0] in text.lower()
    try:
        rows = [{"kind": "R-reworded", "item": "u_car", "wall": "update", "you": "Which car do I own?"},
                {"kind": "never", "item": "n1", "you": "What is my horse called?"}]
        base = {"second": None, "mu_rows": 40, "mu_episodes": 5, "n_cand": 3, "near": 2}
        log = [{"q": "Which car do I own?", "episode": 2, "score": 0.5, "fell_through": False, "why": None, "z": 3.0,
                "abstained": False, "took": "chosen", "text": "User: I drive a red Volvo.", **base},
               {"q": "What is my horse called?", "episode": None, "score": 0.1, "fell_through": True, "why": "abstain",
                "z": 1.0, "abstained": True, "took": "none", **base}]
        P.attach_tix(rows, log, cat, key="hwq")
    finally:
        life.episode_is_source = orig
    assert rows[0]["hwq"]["source"] is False and rows[0]["hwq"]["old"] is True and rows[0]["hwq"]["z"] == 3.0
    assert "tix" not in rows[0] and rows[1]["hwq"]["took"] == "none"
    e = P.hwq_engagement(rows)
    assert e["R_old"] == 1 and e["abstained"] == 1 and e["R_abstained"] == 0 and e["took"] == {"chosen": 1, "none": 1}
    assert e["never_told"]["all"] == {"rows": 1, "fetched": 0, "rate": 0.0}
    rec = {"headline": {"LW_R": 9, "LW_E": 14}, "engagement": {"share": 0.1}}
    assert P.void_flags("hwq", {**rec, "hwq": {"logged_rows": 0}}, None, None)
    assert P.void_flags("hwq", {**rec, "hwq": {"logged_rows": 3, "why": {"no plastic cortex": 3}}}, None, None)
    assert P.void_flags("hwq", {**rec, "hwq": {"logged_rows": 3, "why": {"chosen": 3}}, "hwq_provenance_missing": ["x"]},
                        None, None)
    assert P.void_flags("hwq", {**rec, "hwq": {"logged_rows": 3, "why": {"chosen": 2, "abstain": 1}}}, None, None) == []


def test_end_to_end_tiny_hwq_run(stub, tmp_path):
    trunk = stub["spec"]["trunk"]
    h0 = P.tree_hash(trunk)
    out = P.run_arms(trunk, StubCortex(), 42, ["repro", "hwq", "hwq_abs"], BKW, work=str(tmp_path / "w"),
                     log=lambda *_: None, hwq_lived=stub["spec"]["transcript"], hwq_layer=LAYER)
    assert out["trunk_unchanged"] and P.tree_hash(trunk) == h0 and not os.path.exists(tmp_path / "w")
    assert out["hwq"]["cell"] == RB.s1_group("off", "res", LAYER, "hf", "none", "sal") and out["hwq"]["bench_cues"] == 23
    qtext = [q["text"] for q in RB.bench_questions(42)]
    for arm in ("hwq", "hwq_abs"):
        rec = out["arms"][arm]
        assert rec["void"] == [] and rec["hwq_provenance_missing"] == []
        nq = sum(r["you"].strip().endswith("?") for r in rec["rows"])
        he = rec["hwq"]
        assert he["logged_rows"] == nq and he["R_rows"] == 15
        for r in rec["rows"]:     # every bench question: the probe's live choice is rbench's S1 choice on the dump
            if r["you"].strip() in qtext and r.get("hwq"):
                assert r["hwq"]["episode"] == stub["want"][qtext.index(r["you"].strip())]
        took = he["took"]
        assert took.get("original", 0) + took.get("none", 0) == he["abstained"] + he["why"].get("no candidate episode", 0)
        assert ("none" in took) == (arm == "hwq_abs" and he["abstained"] > 0)
    md = P.render_md(out)
    assert "hwq: S1_HWQ|off|res|l1|hf|none|sal" in md and "[hwq " in md
