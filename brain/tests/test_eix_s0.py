# Capability: Memory selection (pattern completion and separation)
# Scope: EIX Step 0 harness (brain/experiments/eix_s0.py): the usage weight is monotone in n_sim, the w_loo keep mask (own question and telling left out), the report-only E4_ex caveat, the score algebra (weighted / unweighted max, top-2 sum, winning tokens), ties lose, the metrics on synthetic rows, every fixed verdict branch, the k_in tap (forward unchanged, equals wrb_s0's C0, uninstalls), both lived-JSON layouts, the rows built from the world, TODAY pinned to Brain._speak_turn's recall, and an end-to-end tiny run that never writes a source home
# Record: brain/research/2026-12-17-entity-key-design-round.md (sections 10-11)
# Expected-fail: none (mechanics only; whether the usage-weighted index retrieves the told episode at 1.5B is measured on the GPU, not here)
"""CPU only, no model weights: the random tiny PlasticCortex of test_aew_s0, the stub Brain lives of test_aew_s0
(life_weekly day 1 and 2 turns), the stub cortex of test_keep_bank."""
import json
import os
import subprocess
import sys

import pytest
import torch

import brain.experiments.eix_s0 as E
import brain.experiments.wrb_s0 as W
from brain.tests.test_aew_s0 import _base, _live_tiny, _stub_plastic_of, _tiny, _tree_hash, TEXTS
from brain.tests.test_brain_key_switch import KW, ROOT
from brain.tests.test_keep_bank import SampStub, small  # noqa: F401  (fixture)


# ---------------------------------------------------------------- the usage weight and the score (pure)
def test_weight_is_monotone_decreasing_in_n_sim_and_one_at_zero():
    n = torch.arange(0, 50)
    w = E.usage_weight(n)
    assert float(w[0]) == 1.0 and bool((w[1:] < w[:-1]).all()) and bool((w > 0).all())
    assert abs(float(E.usage_weight(3)) - 0.25) < 1e-7


def test_n_sim_counts_rows_at_or_above_tau_and_falls_as_tau_rises():
    g = torch.Generator().manual_seed(0)
    Lv = torch.nn.functional.normalize(torch.randn(200, 6, generator=g), dim=1)
    Q = torch.cat([Lv[:3], torch.nn.functional.normalize(torch.randn(4, 6, generator=g), dim=1)])
    for tau in E.TAUS:
        ref = torch.tensor([sum(float(q @ r) >= tau for r in Lv) for q in Q])
        assert torch.equal(E.n_sim(Q, Lv, tau), ref)
        assert bool((E.n_sim(Q[:3], Lv, tau) >= 1).all())                # a lived row counts itself
    assert bool((E.n_sim(Q, Lv, 0.7) >= E.n_sim(Q, Lv, 0.8)).all()) and bool((E.n_sim(Q, Lv, 0.8) >= E.n_sim(Q, Lv, 0.9)).all())
    # a row the life produces often (many near copies) weighs less than a rare one
    common = Lv[0:1]
    Lv2 = torch.cat([Lv, common.repeat(30, 1)])
    w = E.usage_weight(E.n_sim(torch.cat([common, Q[3:4]]), Lv2, 0.8))
    assert float(w[0]) < float(w[1])


def test_n_sim_keep_mask_and_loo_rows():
    g = torch.Generator().manual_seed(1)
    Lv = torch.nn.functional.normalize(torch.randn(9, 5, generator=g), dim=1)
    seg = torch.tensor([0, 0, 0, 1, 1, 1, 2, 2, 2])
    you = ["What is my cat called?", " My cat is called Pixel. ", "hello"]
    keep = E.loo_keep(seg, you, {"What is my cat called?", "My cat is called Pixel."})
    assert keep.tolist() == [False] * 6 + [True] * 3
    Q = Lv[[0, 4, 7]]
    full, part = E.n_sim(Q, Lv, 0.8), E.n_sim(Q, Lv, 0.8, keep)
    assert part.tolist() == [0, 0, 1] and bool((full >= part).all()) and full.tolist()[:2] == [1, 1]
    assert torch.equal(E.n_sim(Q, Lv, 0.8, torch.ones(9, dtype=torch.bool)), full)       # an all-True keep is a no-op
    assert E.loo_keep(seg, [], {"x"}).tolist() == [True] * 9                            # no lived text: keep all
    eps = {3: "User: My cat is called Pixel.", 5: "User: I drive a Volvo."}
    assert E.loo_drop({"q": " What is my cat called? ", "own": 3}, eps) == {"What is my cat called?",
                                                                            "My cat is called Pixel."}
    assert E.loo_drop({"q": "Do I have a dog?", "own": None}, eps) == {"Do I have a dog?"}
    assert E.loo_drop({"q": "q?", "own": 9}, eps) == {"q?"}                             # own not indexed


def test_e4_ex_caveat_is_report_only():
    per = {"42": {"lw": _m(w=0.9, u=0.2)}, "43": {"lw": _m(w=0.9, u=0.2)}}
    cav = {"42": {"lw": {"top1_u_ex": 0.8, "top1_w_loo": 0.95, "false_w_loo": 0.1}},
           "43": {"lw": {"top1_u_ex": 0.85}}}
    c = E.e4_ex_caveat(per, cav)
    assert c["E4_ex"] == {"42/lw": True, "43/lw": False} and not c["E4_ex_all"]
    assert c["gain_w_over_u_ex"]["42/lw"] == pytest.approx(0.1) and c["w_loo"]["42/lw"]["top1_w_loo"] == 0.95
    assert c["w_loo"]["43/lw"] == {"top1_w_loo": None, "false_w_loo": None}
    c = E.e4_ex_caveat(per, {"42": {"lw": {"top1_u_ex": 0.5}}})
    assert c["E4_ex"] == {"42/lw": True, "43/lw": None} and c["E4_ex_all"]              # None (missing) is not judged
    assert E.e4_ex_caveat({}, {})["E4_ex_all"] is False
    # the verdict itself ignores it: E4 passes on u alone (mechanically easy) even where E4_ex fails
    assert E.eix_verdict(4, _per(m43=_m(w=0.9, u=0.2)))["verdict"] == "GO-EIX"
    assert "E4_ex" in E._caveat_line(c) or "u_ex gain" in E._caveat_line(c)
    assert "no E4_ex read" in E._caveat_line(None)


def test_unit_centred():
    X, mu = torch.tensor([[2.0, 1.0], [0.0, 3.0]]), torch.tensor([1.0, 1.0])
    U = E.unit_centred(X, mu)
    assert torch.allclose(U, torch.tensor([[1.0, 0.0], [-0.4472136, 0.8944272]]), atol=1e-6)


def test_score_algebra():
    e = torch.eye(4)
    Q = torch.stack([e[0], e[1], (e[2] + e[3]) / 2 ** 0.5])           # three question tokens
    Ep = torch.stack([e[0], e[2]])                                     # episode tokens
    w = torch.tensor([0.1, 1.0, 0.5])
    s = E.episode_scores(Q, w, Ep)
    # per token best cos: t0 1.0 (u0), t1 0.0, t2 0.7071 (u1); weighted: 0.1, 0.0, 0.3536
    assert s["u"] == pytest.approx(1.0) and s["w"] == pytest.approx(0.5 / 2 ** 0.5, abs=1e-6)
    assert s["t"] == 2 and s["u_tok"] == 1
    assert s["top2"] == pytest.approx(0.1 + 0.5 / 2 ** 0.5, abs=1e-6)
    s1 = E.episode_scores(Q, torch.ones(3), Ep)                        # weights 1: weighted == unweighted
    assert s1["w"] == pytest.approx(s1["u"]) and s1["t"] == 0
    s2 = E.episode_scores(Q[:1], torch.tensor([0.3]), Ep)              # one token: top2 = its own value
    assert s2["top2"] == pytest.approx(0.3) and s2["w"] == pytest.approx(0.3)


def test_u_ex_drops_the_universal_prefix_token():
    e = torch.eye(4)
    Q = torch.stack([e[0], (e[1] + e[2]) / 2 ** 0.5])                 # t0 = the shared prefix, t1 = content
    eps = {0: torch.stack([e[0], e[1]]), 1: torch.stack([e[0], e[3]])}
    sc = {j: E.episode_scores(Q, torch.ones(2), X) for j, X in eps.items()}
    assert sc[0]["u"] == sc[1]["u"] == pytest.approx(1.0)               # S_u ties at the prefix
    uni = E.add_u_ex(sc)
    assert uni.tolist() == [True, False]
    assert sc[0]["u_ex"] == pytest.approx(2 ** -0.5) and sc[1]["u_ex"] == pytest.approx(0.0, abs=1e-7)
    assert E.top1({j: d["u_ex"] for j, d in sc.items()})[0] == 0
    one = {0: E.episode_scores(Q[:1], torch.ones(1), eps[0])}
    E.add_u_ex(one)
    assert one[0]["u_ex"] == float("-inf")                               # only universal tokens: nothing left


def test_top1_ties_lose_and_classify():
    assert E.top1({1: 0.5, 2: 0.2}) == (1, [1])
    assert E.top1({1: 0.5, 2: 0.5, 3: 0.1}) == (None, [1, 2])
    assert E.top1({}) == (None, [])
    r = {"own": 1, "sibs": [2], "old": 3, "new": 4}
    assert [E.classify(r, j, [j]) for j in (1, 2, 3, 4, 5)] == ["own", "sibling", "old", "new", "other"]
    assert E.classify(r, None, [1, 2]) == "tie" and E.classify(r, None, []) == "none"


def _r(kind, own=None, sibs=(), old=None, tag="direct", shared=True):
    return {"kind": kind, "item": "x", "tag": tag, "own": own, "sibs": list(sibs), "old": old, "new": None,
            "shared_word": shared}


def test_summarise_metrics_on_synthetic_rows():
    rows = [_r("told", 0, [1]), _r("told", 1, [0], tag="reworded", shared=False), _r("told", 2, old=3),
            _r("told", 3, [4]), _r("d_frame"), _r("d_frame"), _r("identity")]
    sc = [{0: 0.9, 1: 0.2, 2: 0.1, 3: 0.0, 4: 0.0},      # own
          {0: 0.8, 1: 0.3, 2: 0.0, 3: 0.0, 4: 0.0},      # sibling wins
          {0: 0.1, 1: 0.1, 2: 0.6, 3: 0.4, 4: 0.0},      # own; new over old
          {0: 0.0, 1: 0.0, 2: 0.0, 3: 0.5, 4: 0.5},      # tie with a sibling: loses, a sibling hit
          {0: 0.7, 1: 0.0, 2: 0.0, 3: 0.0, 4: 0.0},      # D row >= the told median (0.7): FALSE
          {0: 0.2, 1: 0.0, 2: 0.0, 3: 0.0, 4: 0.0},
          {0: 0.9, 1: 0.0, 2: 0.0, 3: 0.0, 4: 0.0}]      # identity: not in any judged metric
    m = E.summarise(rows, sc)
    assert m["n_told"] == 4 and m["top1"] == 0.5 and m["n_sib_rows"] == 3
    assert m["sib_err"] == pytest.approx(2 / 3)
    assert m["told_best_median"] == pytest.approx(0.7) and m["false"] == 0.5 and m["n_d"] == 2
    assert m["upd_new_over_old"] == 1.0 and m["n_upd"] == 1
    assert [p["cls"] for p in m["rows"][:4]] == ["own", "sibling", "own", "tie"]
    assert m["top1_direct"] == pytest.approx(2 / 3) and m["top1_reworded"] == 0.0
    assert m["top1_shared_word_true"] == pytest.approx(2 / 3) and m["top1_shared_word_false"] == 0.0
    e = E.summarise([_r("d_frame")], [{0: 0.1}])
    assert e["top1"] is None and e["false"] is None and e["sib_err"] is None


def test_summarise_today():
    rows = [_r("told", 0, [1]), _r("told", 1, [0]), _r("told", 2), _r("d_frame"), _r("d_frame")]
    m = E.summarise_today(rows, [0, 0, None, None, 4], [0, 0, 2, 1, 4])
    assert m["top1"] == pytest.approx(1 / 3) and m["sib_err"] == 0.5 and m["false"] == 0.5
    assert m["fired_told"] == pytest.approx(2 / 3) and m["forced_top1"] == pytest.approx(2 / 3)
    assert m["forced_sib_err"] == 0.5


# ---------------------------------------------------------------- verdicts
def test_pick_layer():
    assert E.pick_layer({2: 0.5, 4: 0.7, 6: 0.7, 8: None}) == 4
    assert E.pick_layer({"8": 0.9, "2": 0.1}) == 8
    assert E.pick_layer({2: None}) is None and E.pick_layer({}) is None


def _m(w=0.9, u=0.6, h=0.5, sib=0.05, false=0.1):
    return {"top1_w": w, "top1_u": u, "top1_h": h, "sib_err": sib, "false": false}


def _per(m43=None, m42=None):
    return {"42": {"lw": m42 or _m(), "uon": m42 or _m()}, "43": {"lw": _m(), "uon": m43 or _m()}}


def test_verdict_every_branch():
    v = E.eix_verdict(4, _per())
    assert v["verdict"] == "GO-EIX" and v["l*"] == 4 and set(v["checks"]) == {"42/lw", "42/uon", "43/lw", "43/uon"}
    for bad, rule in ((_m(w=0.79), "E1"), (_m(sib=0.11), "E2"), (_m(false=0.26), "E3"), (_m(w=0.85, u=0.76), "E4"),
                      (_m(w=0.85, h=0.66), "E5"), (_m(sib=None), "E2"), (_m(false=None), "E3")):
        v = E.eix_verdict(4, _per(m43=bad))
        assert v["verdict"] == "STOP-EIX" and rule in v["why"] and "43/uon" in v["why"], (bad, v)
    v = E.eix_verdict(4, _per(m42=_m(w=0.5, u=0.5)))                 # the selection seed must pass too
    assert v["verdict"] == "STOP-EIX" and "42/lw" in v["why"]
    # boundaries pass (>= / <=)
    assert E.eix_verdict(4, _per(m43=_m(0.80, 0.70, 0.60, 0.10, 0.25)))["verdict"] == "GO-EIX"
    assert E.eix_verdict(None, _per())["verdict"] == "INCOMPLETE"
    p = _per()
    del p["43"]["lw"]
    assert E.eix_verdict(4, p)["verdict"] == "INCOMPLETE"
    v = E.eix_verdict(4, _per(), {"43/lw": ["no lived row"], "42/lw": []})
    assert v["verdict"] == "VOID" and "43/lw" in v["why"] and "42/lw" not in v["why"]
    c = E.eix_checks({})
    assert c == {k: False for k in ("E1", "E2", "E3", "E4", "E5")}


# ---------------------------------------------------------------- lived stream, tap, rows
def test_lived_rows_both_layouts(tmp_path):
    lv = [{"day": 1, "rows": [{"you": "a", "brain": "b"}]}, {"day": 2, "rows": [{"you": "c", "brain": "d"}]},
          {"day": 3, "rows": [{"you": "e", "brain": "f"}]}]
    f1, f2 = tmp_path / "s.json", tmp_path / "l.json"
    f1.write_text(json.dumps({"seeds": {"42": {"lived": lv}}}))
    f2.write_text(json.dumps({"seed": 42, "lived": lv}))
    assert E.lived_rows(str(f1), 42) == E.lived_rows(str(f2), 42) == [("a", "b"), ("c", "d")]
    with pytest.raises(ValueError, match="no lived"):
        E.lived_rows(str(f1), 43)
    with pytest.raises(ValueError, match="seed 42"):
        E.lived_rows(str(f2), 43)
    assert E.lived_texts([("hi", " yo ")], "Nova:") == ["User: hi\n\nNova: yo\n\n"]


def test_kin_tap_leaves_the_forward_unchanged_equals_wrb_c0_and_uninstalls():
    p = _tiny()
    ids = p.cortex.pipe.encode(TEXTS[1])
    with torch.no_grad():
        plain, st0 = p(ids, _base())
    with torch.no_grad(), E.KinTap(p, [0, 2]) as tap:
        out, st1 = p(ids, _base())
    assert torch.equal(plain, out) and all(torch.equal(a, b) for a, b in zip(st0, st1))
    assert "_cmix" not in p.__dict__ and set(tap.rows) == {0, 2} and tap.rows[2].shape == (len(ids), p.C)
    p.enabled = True
    for on in (False, True):
        ours = E.kin_reads(p, _base(), p.cortex.pipe, TEXTS[:2], [1, 2], on=on)
        ref = W.read_texts(p, _base(), p.cortex.pipe, TEXTS[:2], [1, 2], on=on)
        for t in TEXTS[:2]:
            assert ours[t]["ids"] == ref[t]["ids"]
            for l in (1, 2):
                assert torch.equal(ours[t]["rows"][l], ref[t]["rows"]["C0"][l])
    assert p.enabled is True
    a = E.kin_reads(p, _base(), p.cortex.pipe, TEXTS[:1], [1], on=True)[TEXTS[0]]["rows"][1]
    b = E.kin_reads(p, _base(), p.cortex.pipe, TEXTS[:1], [1], on=False)[TEXTS[0]]["rows"][1]
    assert not torch.equal(a, b)                                       # adapters move layer 1's input
    with E.KinTap(p, [0]):
        with pytest.raises(RuntimeError, match="already installed"):
            E.KinTap(p, [0]).__enter__()
    with pytest.raises(ValueError, match="outside"):
        E.kin_reads(p, _base(), p.cortex.pipe, TEXTS[:1], [p.L], on=False)


def test_build_rows_on_the_s42_world():
    w = E.A.build_world(42)
    tells = {i: w["cat"][i].telling for i in w["told"]}
    eps = {3 + k: f"User: {t}" for k, t in enumerate(tells.values())}
    idx = {i: 3 + k for k, i in enumerate(tells)}
    rows = E.build_rows(w, eps)
    told = {r["item"] for r in rows if r["kind"] == "told"}
    assert told == {"pixel", "marguerite", "d05", "d01", "u_job", "d06", "u_city", "u_car"}   # superseded items out
    assert {r["item"] for r in rows if r["kind"] == "old"} == {"admin", "volvo"}            # u_city:old has no question
    assert {r["item"] for r in rows if r["kind"] == "d_frame"} == set(w["untold"])
    assert {r["item"] for r in rows if r["kind"] == "identity"} == set(w["identity"])
    by = {(r["item"], r["tag"]): r for r in rows}
    assert by[("pixel", "direct")]["own"] == idx["pixel"] and by[("pixel", "direct")]["sibs"] == [idx["d06"]]
    assert by[("d05", "direct")]["sibs"] == sorted([idx["admin"], idx["u_job"]])   # aew sibling pairs, both ways
    assert by[("u_job", "direct")]["old"] == idx["admin"] and idx["admin"] not in by[("u_job", "direct")]["sibs"]
    assert by[("u_car", "reworded")]["shared_word"] is False and by[("pixel", "direct")]["shared_word"] is True
    assert by[("admin", "direct")]["new"] == idx["u_job"]
    assert all(r["q"] == r["q"].strip() for r in rows)
    lost = E.build_rows(w, {k: v for k, v in eps.items() if k != idx["pixel"]})
    assert next(r for r in lost if r["item"] == "pixel")["own"] is None


# ---------------------------------------------------------------- TODAY pinned to Brain._speak_turn
def test_today_rows_recall_matches_speak_turn(tmp_path, small, monkeypatch):
    from brain.brain import Brain
    monkeypatch.setattr(Brain, "_plastic", _stub_plastic_of)
    root = str(tmp_path / "brain_data")
    _live_tiny(root, 42, False)
    bkw = {k: v for k, v in KW.items() if k != "sleep_on_restart"}
    w = E.A.build_world(42)
    cm, _ = E._open(SampStub(), 42, "uon", root, str(tmp_path / "work"), bkw)
    with cm as b:
        h = b.hippocampus
        eps = {j: e.text for j, e in enumerate(h.episodes) if not e.permanent}
        rows = E.build_rows(w, eps)
        before = [(e.uses, e.strength, e.last_used) for e in h.episodes]
        got, forced, rec = E.today_rows(b, rows)
        assert [(e.uses, e.strength, e.last_used) for e in h.episodes] == before     # scalars put back
        assert len(got) == len(rows) == len(rec) and any(g is not None for g in got)
        seen = []
        b._say = lambda text, info, active, on, erm=None: ""
        try:
            for r in rows:
                snap = [(e.uses, e.strength, e.last_used) for e in h.episodes]
                lf = getattr(h, "last_fetch", None)
                info = {}
                _, ep, _ = b._speak_turn(r["q"], info, True, None)
                seen.append((next((i for i, e in enumerate(h.episodes) if e is ep), None), info["similarity"]))
                for e, (u, st, lu) in zip(h.episodes, snap):
                    e.uses, e.strength, e.last_used = u, st, lu
                h.last_fetch = lf
        finally:
            del b._say
        b.owner_recall = "filter"
        with pytest.raises(ValueError, match="default recall"):
            E.today_rows(b, rows[:1])
        b.owner_recall = None
    assert [s[0] for s in seen] == got
    assert [s[1] for s in seen] == [round(x["similarity"], 3) for x in rec]
    assert all(f is not None for f in forced)


# ---------------------------------------------------------------- CLI and end to end
def test_cli_parse_and_help():
    a = E.parse_args(["--seeds", "42,43"])
    assert a.seeds == [42, 43] and a.layers == E.LAYERS and a.homes == ["lw", "uon"]
    assert E.parse_args(["--layers", "0,1", "--homes", "uon"]).layers == (0, 1)
    with pytest.raises(SystemExit):
        E.parse_args(["--homes", "nope"])
    r = subprocess.run([sys.executable, "-m", "brain.experiments.eix_s0", "--help"], cwd=ROOT, capture_output=True,
                       text=True, env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
    assert r.returncode == 0 and "--layers" in r.stdout and "--lived-lw" in r.stdout


def _lived_json(path, seed, top_level: bool):
    from brain.eval import life
    from brain.eval import life_weekly as LW
    from brain.eval import life_weekly_bank as WB
    bank = life.use_split("dev")
    ups = WB.updates("dev")
    sched = LW.build_days(seed, "dev", bank, ups, LW.draws(seed, bank))
    lived = [{"day": d["day"], "rows": [{"you": t["text"], "brain": "Okay, noted."} for t in d["turns"]]}
             for d in sched[:2]]
    d = {"seed": seed, "lived": lived} if top_level else {"seeds": {str(seed): {"lived": lived}}}
    with open(path, "w") as fh:
        json.dump(d, fh)


def test_end_to_end_tiny_run_never_writes_a_source_home(tmp_path, small, monkeypatch):
    from brain.brain import Brain
    monkeypatch.setattr(Brain, "_plastic", _stub_plastic_of)
    root = str(tmp_path / "brain_data")
    for s in (42, 43):
        for loss in (False, True):
            _live_tiny(root, s, loss)
        _lived_json(str(tmp_path / f"lw_{s}.json"), s, True)
        _lived_json(str(tmp_path / f"uon_{s}.json"), s, False)
    hashes = {d: _tree_hash(os.path.join(root, d)) for d in os.listdir(root)}
    out, work = str(tmp_path / "out"), str(tmp_path / "work")
    os.makedirs(work)
    with open(os.path.join(work, "keep.txt"), "w") as fh:
        fh.write("x")
    bkw = json.dumps({k: v for k, v in KW.items() if k != "sleep_on_restart"})
    v = E.main(["--seeds", "42", "43", "--layers", "0,1", "--data-root", root, "--work", work, "--out", out,
                "--lived-lw", str(tmp_path / "lw_{seed}.json"), "--lived-uon", str(tmp_path / "uon_{seed}.json"),
                "--brain-kw", bkw], cortex=SampStub(), log=lambda *x: None)
    assert {d: _tree_hash(os.path.join(root, d)) for d in os.listdir(root)} == hashes    # sources byte-unchanged
    assert os.listdir(work) == ["keep.txt"]
    res = json.load(open(os.path.join(out, "eix_s0.json")))
    assert v == res["verdict"]["verdict"] and v in ("GO-EIX", "STOP-EIX", "VOID")
    assert res["l*"] in (0, 1) and res["l*"] == E.pick_layer({int(k): x for k, x in res["l*_scores"].items()})
    assert set(res["judged"]) == {"42", "43"} and all(set(d) == {"lw", "uon"} for d in res["judged"].values())
    for s in ("42", "43"):
        for home in ("lw", "uon"):
            e = res["engaged"]["seeds"][s][home]
            assert e["lived"]["matches_home"] and e["lived"]["n_rows"] > 0 and e["void"] == []
            assert e["rows"]["told"] > 0 and e["rows"]["d_frame"] == 6 and e["rows"]["identity"] == 4
            pl = e["per_layer"]["1"]
            assert pl["episodes"] > 0 and pl["rows_indexed"] > pl["episodes"] and pl["n_lived_rows"] == e["lived"]["n_rows"]
            wq = e["weights_tau_0.8"]["1"]
            assert wq["entity"]["n"] > 0 and wq["frame"]["n"] > 0
            hd = res["seeds"][s][home]
            assert set(hd["layers"]["0"]) == {"off", "on"} and set(hd["layers"]["0"]["off"]["tau"]) == {"0.7", "0.8", "0.9"}
            t = hd["layers"]["1"]["off"]["tau"]["0.8"]
            assert {"w", "u", "top2", "u_ex", "w_loo", "weights", "winners"} <= set(t) and "_weights_rows" not in t
            assert e["abstain"] is False and len(hd["layers"]["1"]["off"]["loo_dropped_rows"]) == len(hd["rows"])
            told_drop = [n for r, n in zip(hd["rows"], hd["layers"]["1"]["off"]["loo_dropped_rows"]) if r["kind"] == "told"]
            assert told_drop and all(n > 0 for n in told_drop)   # the own telling's lived turn is left out
            assert t["w"]["n_told"] == hd["today"]["n_told"] == e["rows"]["told"]
            assert len(hd["today_record"]) == len(hd["rows"])
            j = res["judged"][s][home]
            assert j["top1_w"] == hd["layers"][str(res["l*"])]["off"]["tau"]["0.8"]["w"]["top1"]
            assert j["top1_h"] == hd["today"]["top1"]
    md = open(os.path.join(out, "eix_s0.md")).read()
    assert "**Verdict:" in md and "## Rows at l*" in md and "TOP1 today" in md
    assert "CAVEAT: E4 is mechanically easy; weighted vs u_ex gain =" in md and "TOP1 w_loo" in md
    cv = res["verdict"]["caveat"]
    assert set(cv["E4_ex"]) == {"42/lw", "42/uon", "43/lw", "43/uon"} and "E4_ex (caveat, report-only)" in res["verdict"]["rules"]
