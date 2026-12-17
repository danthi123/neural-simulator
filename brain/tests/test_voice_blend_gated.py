"""voice_blend_gated (the voice_blend_step0 blend only where B* fires): not-fired rows are the INTACT rows exactly, fired
rows are the ungated Step 0 blend replies exactly, the B* read commits nothing (and the check would see it if it did),
S1-S5 rule math, fire counts, and one end-to-end plumbing run on the stub cortex (no model weights, CPU)."""
import json
import os

import pytest

import brain.eval.life_weekly as LW
import brain.experiments.voice_blend_gated as G
import brain.experiments.voice_blend_step0 as B
import brain.experiments.voice_ir_step0 as V
from brain import clock, recollection
from brain.brain import Brain
from brain.eval import life
from brain.tests.test_brain_key_switch import StubCortex
from brain.tests.test_voice_blend_step0 import _dev, stub_trunk  # noqa: F401  (fixtures)

NOLOG = dict(log=lambda *_: None)


def _seed(stub_trunk, tag, bar=G.BAR, arms=G.ARMS):
    homes, tmp_path = stub_trunk
    w = tmp_path / f"w_{tag}"
    os.makedirs(w, exist_ok=True)
    return G.run_seed(StubCortex(), str(tmp_path / "lw_s42.json"), str(homes / "trunk"), str(w), arms=arms, bar=bar,
                      **NOLOG)


def _intact(s):
    return {r["qid"]: r for r in s["gated"]["intact"]}


# ---------------------------------------------------------------- the gate
def test_not_fired_rows_are_intact_exactly(stub_trunk):
    s = _seed(stub_trunk, "inf", bar=float("inf"))                   # nothing can fire
    it = _intact(s)
    assert s["n_rows"] == 28 and len(s["gated"]["intact"]) == 30 and s["intact_vs_banked_diff"] == []
    assert not any(r["fire"] for r in s["gated"]["bstar"].values())
    for name, a in s["gated"]["arms"].items():
        assert len(a["rows"]) == (15 if "SHAM" in name else 28)
        for r in a["rows"]:
            assert r["gate"] == {"fire": False, "reply": "INTACT"} and "blend" not in r
            assert {k: v for k, v in r.items() if k != "gate"} == it[r["qid"]]   # the scored INTACT row, unchanged


def _fire_on(monkeypatch, qtexts: set):
    """B* fires exactly on the given question texts (the real B* arithmetic still runs; only `fire` is overridden)."""
    real = recollection.bstar

    def fake(h, live, raw, base, cue, bar, exclude=()):
        j, rho, _ = real(h, live, raw, base, cue, bar, exclude)
        return (0 if cue in qtexts else None), rho, cue in qtexts

    monkeypatch.setattr(recollection, "bstar", fake)


def test_fired_rows_are_the_ungated_blend_and_the_rest_intact(stub_trunk, monkeypatch):
    homes, tmp_path = stub_trunk
    w = tmp_path / "w_b"
    os.makedirs(w)
    ung = B.run_seed(StubCortex(), str(tmp_path / "lw_s42.json"), str(homes / "trunk"), str(w), arms=G.ARMS, **NOLOG)
    res = json.load(open(tmp_path / "lw_s42.json"))
    qs, _ = V.rebuild(res)
    rows_q = [q for q in qs if G.kind_group(q["kind"])]
    r_rows = [q for q in rows_q if q["kind"] in LW.R_KINDS]
    opens = [q for q in rows_q if G.kind_group(q["kind"]) == "open" and q["text"].endswith("?")]
    fire = {q["text"] for q in r_rows[::2]} | {q["text"] for q in opens[:1]}   # a mixed gate: half the R, one open
    _fire_on(monkeypatch, fire)
    s = _seed(stub_trunk, "mix")
    it = _intact(s)
    assert {r["qid"] for r in s["gated"]["bstar"].values() if r["fire"]} == {q["qid"] for q in rows_q
                                                                            if q["text"] in fire}
    n_fired = 0
    for lam, g in G.ARMS:
        for sham in (False, True):
            ref = {r["qid"]: r for r in ung["blend"]["arms"][B.arm_name(lam, g, sham)]["rows"]}
            for r in s["gated"]["arms"][G.arm_name(lam, g, sham)]["rows"]:
                if r["gate"]["fire"]:
                    n_fired += 1
                    assert r["brain"] == ref[r["qid"]]["brain"] and r.get("ok") == ref[r["qid"]].get("ok")
                    assert r["trace_of"] == ref[r["qid"]]["trace_of"]       # own draft / the same deranged draft
                else:
                    assert r["brain"] == it[r["qid"]]["brain"]
    assert n_fired == 2 * (len(fire) + len(r_rows[::2]))


def test_bar_minus_inf_fires_every_read_question(stub_trunk):
    s = _seed(stub_trunk, "minf", bar=float("-inf"), arms=(G.PRIMARY,))
    for r in s["gated"]["bstar"].values():
        assert r["fire"] == r["read"]
        assert r["read"] == (r["qid"] in {q["qid"] for q in s["gated"]["arms"][G.arm_name(*G.PRIMARY)]["rows"]
                                          if q["gate"]["fire"]})


# ---------------------------------------------------------------- B* is read-only
@pytest.fixture
def stub_brain(stub_trunk):
    homes, tmp_path = stub_trunk
    res = json.load(open(tmp_path / "lw_s42.json"))
    qs, _ = V.rebuild(res)
    sim = life.SimClock()
    clock.set(sim.now)
    sim.to(life.day_start(3))
    bkw = {k: (tuple(v) if isinstance(v, list) else v) for k, v in res["brain_kw"].items()}
    import shutil
    cp = tmp_path / "bcopy"
    shutil.copytree(homes / "trunk", cp)
    b = Brain(str(cp), cortex=StubCortex(), lock=True, **{**bkw, "sleep_on_restart": False})
    b.hippocampus.FREEZE_USE = True
    yield b, [q for q in qs if G.kind_group(q["kind"])]
    b.release()
    clock.set(None)


def test_bstar_read_commits_nothing(stub_brain):
    b, rows = stub_brain
    hp = b.hippocampus
    assert hp.episodes, "the stub home must have episodes for B* to read"
    before = [(e.strength, e.uses, e.last_used) for e in hp.episodes]
    n0, meta0 = len(hp.episodes), json.dumps(b.meta, sort_keys=True, default=str)
    recs = [G.bstar_probe(b, 42, q, float("-inf")) for q in rows]
    assert any(r["fire"] for r in recs) and any(r["read"] for r in recs)
    for r in recs:
        assert r["calls"] == {"bstar": int(r["read"]), "store": 0, "recall": 0}
        assert not r["committed"] and r["rng_same"] and r["state_same"]
    assert [(e.strength, e.uses, e.last_used) for e in hp.episodes] == before and len(hp.episodes) == n0
    assert json.dumps(b.meta, sort_keys=True, default=str) == meta0
    assert recollection.bstar.__name__ == "bstar" and "store" not in hp.__dict__ and "recall" not in hp.__dict__
    ro = G.read_only_summary({42: {r["qid"]: r for r in recs}})
    assert ro["store_calls"] == ro["recall_calls"] == ro["committed"] == ro["rng_changed"] == ro["state_changed"] == 0
    assert ro["bstar_calls"] == ro["reads"]


def test_bstar_probe_would_see_a_use_boost_and_rng_draw(stub_brain, monkeypatch):
    b, rows = stub_brain
    real = recollection.bstar

    def leaky(h, *a, **k):
        h.episodes[0].uses += 1
        import random
        random.random()
        return real(h, *a, **k)

    monkeypatch.setattr(recollection, "bstar", leaky)
    q = next(q for q in rows if q["text"].endswith("?"))
    r = G.bstar_probe(b, 42, q, 0.0)
    assert r["committed"] and not r["rng_same"]


# ---------------------------------------------------------------- rule math
def _t(conv=0, nokey=0, R=0, intr=0, voice=19, R_n=90, open_n=42):
    return {"conv_counted": conv, "conv_nokey": nokey, "conv_raw": conv + nokey, "R": R, "R_n": R_n,
            "open_intrusion": intr, "open_n": open_n, "voice_n": voice}


INTACT_SEED = {42: 6, 43: 5, 44: 2, 100: 5, 101: 5, 102: 10}         # sums to 33
P = G.PRIMARY
PN = G.arm_name(*P)
OTHER = next(a for a in G.ARMS if a != P)


def _tallies(arms: dict, shams: dict, seed_r: dict | None = None):
    t = {"INTACT": _t(R=33, intr=12)}
    per = {"INTACT": dict(INTACT_SEED)}
    for lam, g in G.ARMS:
        n, ns = G.arm_name(lam, g), G.arm_name(lam, g, True)
        t[n] = arms.get((lam, g), _t())
        t[ns] = shams.get((lam, g), _t())
        per[n] = (seed_r or {}).get((lam, g), dict(INTACT_SEED))
        per[ns] = {}
    return t, per


def test_constants_fixed_and_primary():
    assert (G.S1_MIN, G.S2_MARGIN, G.S2_SEED_LOSS, G.S3_WITHIN, G.S4_MARGIN, G.S5_MAX) == (6, 4, 1, 1, 0, 3)
    assert G.PRIMARY == (1.0, 0.5) and set(G.ARMS) == {(1.0, 0.5), (1.0, 1.0)}
    assert G.BAR == recollection.BAR_BY_SIZE["1.5b"] == 0.873
    assert PN == "GATED@1.0/g0.5" and G.RULES["S1"].startswith("GATED@1.0/g0.5") and "< 6" in G.RULES["S1"]


def test_rules_pass_at_the_boundary():
    # S1 6 >= 6; S2 37 >= 33 + 4, every seed loses <= 1; S3 sham 4 < 6 - 1; S4 12 <= 12; S5 3 <= 3
    seeds = {**INTACT_SEED, 42: 5, 43: 4}
    t, per = _tallies({P: _t(conv=6, R=37, intr=12)}, {P: _t(conv=4)}, {P: seeds})
    r = G.rules(t, per, 3, 180)
    p = r["per_arm"][PN]
    assert (p["S1"], p["S2"], p["S3"], p["S4"], p["all"]) == (True, True, True, True, True)
    assert r["status"] == "PASS" and r["verdict"].startswith(f"STEP-0 PASS at {PN}") and "carried-weekly" in r["verdict"]


@pytest.mark.parametrize("u,sham,seeds,failed", [
    (_t(conv=5, R=40), _t(), None, "S1"),                             # 5 < 6
    (_t(conv=9, R=36), _t(), None, "S2"),                             # 36 < 33 + 4
    (_t(conv=9, R=45), _t(), {**INTACT_SEED, 102: 8}, "S2"),          # seed 102 loses 2 R net
    (_t(conv=9, R=40), _t(conv=8), None, "S3"),                       # sham 8 >= 9 - 1
    (_t(conv=6, R=40), _t(conv=5), None, "S3"),                       # sham 5 >= 6 - 1
    (_t(conv=9, R=40, intr=13), _t(), None, "S4"),                    # 13 > 12
])
def test_rules_each_stop(u, sham, seeds, failed):
    t, per = _tallies({P: u}, {P: sham}, {P: seeds} if seeds else None)
    r = G.rules(t, per, 0, 180)
    p = r["per_arm"][PN]
    assert [s for s in ("S1", "S2", "S3", "S4") if not p[s]] == [failed]
    assert r["status"] == "STOP" and r["verdict"].startswith(f"STOP ({failed} at {PN}")


def test_rules_nokey_conversions_do_not_count_for_s1():
    t, per = _tallies({P: _t(conv=5, nokey=5, R=40)}, {})
    assert not G.rules(t, per, 0, 180)["per_arm"][PN]["S1"]


def test_rules_void_first_and_other_arm_only_alone():
    good = _t(conv=10, R=40)
    t, per = _tallies({P: _t(conv=2, R=30), OTHER: good}, {OTHER: _t(conv=1)})
    r = G.rules(t, per, 4, 180)
    assert r["status"] == "VOID" and r["verdict"].startswith("VOID (S5") and not r["S5"]
    r = G.rules(t, per, 0, 180)
    assert r["status"] == "STOP" and r["other_arms_pass"] == [G.arm_name(*OTHER)]
    t, per = _tallies({P: _t(conv=2, R=30), OTHER: good}, {OTHER: _t(conv=9)})   # its own sham fails it
    assert G.rules(t, per, 0, 180)["other_arms_pass"] == []


def test_fire_counts_by_kind_group():
    recs = {42: {"a": {"group": "R-direct", "fire": True}, "b": {"group": "R-reworded", "fire": False},
                 "c": {"group": "open", "fire": True}, "d": {"group": "never/dup", "fire": False}},
            43: {"e": {"group": "R-direct", "fire": False}, "f": {"group": "open", "fire": True}}}
    fc = G.fire_counts(recs)
    assert fc["per_seed"][42] == {"R-direct": [1, 1], "R-reworded": [0, 1], "open": [1, 1], "never/dup": [0, 1]}
    assert fc["pooled"] == {"R-direct": [1, 2], "R-reworded": [0, 1], "open": [2, 2], "never/dup": [0, 1]}
    assert [G.kind_group(k) for k in ("R-direct", "R-reworded", "open-advice", "never", "dup-untold", "identity")] == \
        ["R-direct", "R-reworded", "open", "never/dup", "never/dup", None]


# ---------------------------------------------------------------- end-to-end plumbing on the stub
def test_stub_end_to_end(stub_trunk):
    homes, tmp_path = stub_trunk
    out = G.main(["--seeds", "42", "--trunk-fmt", str(homes / "trunk"), "--banked-fmt", str(tmp_path / "lw_s{seed}.json"),
                  "--blend-banked", "", "--work", str(tmp_path / "w"), "--out", str(tmp_path / "o" / "vbg")],
                 cortex=StubCortex(), **NOLOG)
    s = out["seeds"][0]
    assert s["intact_vs_banked_diff"] == [] and s["n_rows"] == 28
    assert set(s["gated"]["arms"]) == {G.arm_name(l, g, sh) for l, g in G.ARMS for sh in (False, True)}
    assert out["rules"]["status"] in ("PASS", "STOP", "VOID") and out["rules"]["verdict"]
    assert out["read_only"]["committed"] == 0 and out["read_only"]["store_calls"] == 0
    j = json.load(open(tmp_path / "o" / "vbg.json"))
    assert j["constants"]["S1_MIN"] == 6 and j["primary"] == [1.0, 0.5] and j["bar"] == 0.873
    assert j["queue"].startswith("bash /home/dant123/Projects/sim/tools/gpu_queue.sh add") and j["gpu_estimate"]
    md = open(tmp_path / "o" / "vbg.md").read()
    assert "**Verdict:**" in md and "Queue: `" in md and "GPU estimate:" in md
    assert "| seed | kind | question | B* fire (rho) | intact | GATED@1.0/g0.5 |" in md
    assert "## B* fires per row kind" in md
    assert not os.listdir(tmp_path / "w")
    assert V._tree_sha(str(homes / "trunk")) == s["trunk_sha256"]


def test_banked_blend_diff_reads_the_step0_json(stub_trunk, tmp_path):
    s = _seed(stub_trunk, "bb", bar=float("-inf"))
    bk = {"seeds": [{"seed": 42, "blend": {"arms": {
        B.arm_name(*a, sham=sh): {"rows": [{"qid": r["qid"], "brain": r["brain"]}
                                           for r in s["gated"]["arms"][G.arm_name(*a, sh)]["rows"]]}
        for a in G.ARMS for sh in (False, True)}}}]}
    first = s["gated"]["arms"][G.arm_name(*G.PRIMARY)]["rows"]
    k = next(i for i, r in enumerate(first) if r["gate"]["fire"])
    bk["seeds"][0]["blend"]["arms"][B.arm_name(*G.PRIMARY)]["rows"][k]["brain"] = "something else"
    p = tmp_path / "bk.json"
    p.write_text(json.dumps(bk))
    d = G.banked_blend_diff([s], str(p))
    assert d[G.arm_name(*G.PRIMARY)]["differ"] == 1 and d[G.arm_name(*G.PRIMARY)]["fired_compared"] > 0
    assert all(v["differ"] == 0 for n, v in d.items() if n != G.arm_name(*G.PRIMARY))
    assert G.banked_blend_diff([s], "") is None
