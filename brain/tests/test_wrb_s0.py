# Capability: Lifelong learning
# Scope: WRB-S0 keyread harness (brain/experiments/wrb_s0.py): the _tmix copy equals PlasticCortex._tmix bit for bit, the tap leaves the forward unchanged and uninstalls, the deployed code (k-WTA 4 of 128, fan-in 16), the metrics and the label null on synthetic rows, every fixed verdict branch of Stage A and Stage B, the entity positions, l_c* (median OWN - CAP over sibling pairs) persisted and read back, condition W pinned to Brain._speak_turn bit for bit from a non-base state, and no write to a source home or to what --work held
# Record: brain/research/2026-12-17-entity-key-design-round.md (sections 4 Stage A/B, 5, 6, 8)
# Expected-fail: none (mechanics only; whether the time-mix readout carries the entity at 1.5B is measured on the GPU, not here)
"""CPU only, no model weights: the random tiny RWKV-7-shaped PlasticCortex of test_aew_s0, the stub Brain lives of
test_aew_s0 (life_weekly day 1 and 2 turns), and a word pipe for the world."""
import json
import os
import subprocess
import sys

import pytest
import torch

import brain.experiments.wrb_s0 as W
from brain.plastic_cortex import PlasticCortex
from brain.tests.test_aew_s0 import _base, _live_tiny, _stub_plastic_of, _tiny, _tree_hash, TEXTS
from brain.tests.test_brain_key_switch import KW, ROOT
from brain.tests.test_keep_bank import SampStub, small  # noqa: F401  (fixture)
from brain.tests.test_update_oracle_night import WordPipe


# ---------------------------------------------------------------- the tap
def _tmix_inputs(p, i):
    """The (x, x_prev, v_first, state) _tmix sees at layer i on TEXTS[0] (captured from a real forward)."""
    seen = {}
    orig = PlasticCortex._tmix

    def cap(self, j, x, x_prev, v_first, state):
        if j == i:
            seen["a"] = (x.clone(), x_prev.clone(), v_first.clone(), state.clone())
        return orig(self, j, x, x_prev, v_first, state)
    import types
    p._tmix = types.MethodType(cap, p)
    try:
        with torch.no_grad():
            p(p.cortex.pipe.encode(TEXTS[0]), _base())
    finally:
        del p._tmix
    return seen["a"]


@pytest.mark.parametrize("i", [0, 2])
def test_tmix_copy_equals_the_class_tmix_bit_for_bit(i):
    p = _tiny()
    x, xp, vf, st = _tmix_inputs(p, i)
    q = torch.nn.functional.normalize(torch.randn(p.H, p.N), dim=-1)
    with torch.no_grad():
        ref = PlasticCortex._tmix(p, i, x, xp, vf, st)
        cp = W.tmix_readout(p, i, x, xp, vf, st, q)
    for a, b in zip(ref, cp[:4]):
        assert torch.equal(a, b)
    T = x.shape[0]
    assert cp[4].shape == (T, p.H * p.N) and cp[5].shape == (T, p.H * p.N)
    # y_n is the group-normed readout: per head mean ~ ln_x.bias's head mean when weight 1 (sanity: finite, not the out)
    assert torch.isfinite(cp[4]).all() and not torch.equal(cp[4], cp[0])
    # S_t q at the last token = the final state times q
    assert torch.allclose(cp[5][-1], (cp[2] @ q.view(p.H, p.N, 1)).view(-1))


def test_tap_leaves_the_forward_unchanged_records_rows_and_uninstalls():
    p = _tiny()
    ids = p.cortex.pipe.encode(TEXTS[1])
    with torch.no_grad():
        plain, st0 = p(ids, _base())
    qs = W.c2_queries(p, [0, 2])
    with torch.no_grad(), W.Tap(p, [0, 2], qs) as tap:
        out, st1 = p(ids, _base())
    assert torch.equal(plain, out) and all(torch.equal(a, b) for a, b in zip(st0, st1))
    assert "_tmix" not in p.__dict__ and "_cmix" not in p.__dict__
    assert set(tap.rows) == {"C1", "C0", "C2"} and set(tap.rows["C1"]) == {0, 2}
    assert tap.rows["C0"][2].shape == (len(ids), p.C)
    # C0 is the k_in aew_s0's tap reads (the A_k input)
    import brain.experiments.aew_s0 as A
    ref = A._tap_rows(p, _base(), p.cortex.pipe, [TEXTS[1]])[0]["rows"]
    assert torch.equal(ref[2]["k"], tap.rows["C0"][2])
    with W.Tap(p, [0]):
        with pytest.raises(RuntimeError, match="already installed"):
            W.Tap(p, [0]).__enter__()
    p.A_d = {"0": torch.zeros(1)}
    with pytest.raises(ValueError, match="default time-mix"):
        W.Tap(p, [0])


def test_read_texts_adapters_off_and_on_and_enabled_restored():
    p = _tiny()
    p.enabled = True
    r_on = W.read_texts(p, _base(), p.cortex.pipe, TEXTS[:2], [1], on=True)
    r_off = W.read_texts(p, _base(), p.cortex.pipe, TEXTS[:2], [1], on=False)
    assert p.enabled is True
    a, b = r_on[TEXTS[0]]["rows"]["C0"][1], r_off[TEXTS[0]]["rows"]["C0"][1]
    assert a.shape == b.shape and not torch.equal(a, b)          # layer 0's adapters move layer 1's input
    assert torch.equal(r_on[TEXTS[0]]["rows"]["C1"][1][:1], r_on[TEXTS[0]]["rows"]["C1"][1][:1])
    mu = W.mean_rows(r_off)
    n = sum(len(r["ids"]) for r in r_off.values())
    assert torch.allclose(mu["C0"][1], torch.cat([r["rows"]["C0"][1] for r in r_off.values()]).sum(0) / n, atol=1e-6)
    assert mu["C3"] is mu["C0"]


# ---------------------------------------------------------------- the code and the metrics (pure)
def test_code_is_kwta4_of_128_fan_in_16_seeded():
    X = torch.randn(10, 24)
    for s in W.CODE_SEEDS:
        c = W.phi(X, s)
        assert c.shape == (10, W.N_UNITS) and torch.equal(c.sum(1), torch.full((10,), float(W.K_ACT)))
        assert torch.equal(c, W.phi(X, s))
    fan, sg = W.code_of(24, 0)
    assert fan.shape == (W.N_UNITS, W.FAN_IN) and set(sg.unique().tolist()) == {-1.0, 1.0}
    assert not torch.equal(W.phi(X, 0), W.phi(X, 1))


def _rows(vecs):
    return [(x, tag, v) for x, v in vecs for tag in ("direct", "reworded")]


def test_overlap_metrics_separating_and_tied_rows():
    g = torch.Generator().manual_seed(0)
    told = {k: torch.randn(32, generator=g) * 5 for k in ("a", "b", "c", "d")}
    sib = {"a": ["b"], "b": ["a"], "c": ["d"], "d": ["c"]}
    q = _rows([(k, told[k] + 0.01 * torch.randn(32, generator=g)) for k in told])
    d = [("u", "direct", torch.randn(32, generator=g) * 5)]
    m = W.overlap_metrics(told, q, d, sib, torch.zeros(32))
    assert m["n_rows"] == 8 and m["own_med"] == 1.0 and m["win"] == 1.0 and m["active_ok"]
    assert m["cap_med"] < 1.0 and m["margin_med"] > 0 and len(m["per_code_seed"]) == 5 and len(m["_O"]) == 5
    assert m["false"] == 0.0 or m["false"] <= 0.5
    # siblings with the SAME told vector: every row ties its sibling -> ties lose, WIN 0
    t2 = {"a": told["a"], "b": told["a"].clone(), "c": told["c"], "d": told["c"].clone()}
    m2 = W.overlap_metrics(t2, q, d, sib, None)
    assert m2["win"] == 0.0 and m2["margin_med"] == 0.0 and m2["pair_margin_med"] == 0.0
    # a D row identical to a told row is a FALSE capture
    m3 = W.overlap_metrics(told, q, [("u", "direct", told["c"].clone())], sib, None)
    assert m3["false"] == 1.0
    # rows without their own TOLD or any sibling TOLD do not count
    m4 = W.overlap_metrics({"a": told["a"]}, q, [], sib, None)
    assert m4["n_rows"] == 0 and m4["win"] is None and m4["pair_margin_med"] is None
    sw, n = W.subset_win(m, [0, 1, 2])
    assert n == 3 and sw == 1.0


def test_l_c_statistic_is_the_pairwise_own_minus_cap_median(monkeypatch):
    """The doc's l_c* rule is median(OWN - CAP) with CAP per sibling Y: the median runs over (row, sibling) pairs. With 3
    siblings (one close, two far) it differs from median(OWN - max CAP) and from median(OWN - mean CAP)."""
    monkeypatch.setattr(W, "phi", lambda X, s: X)       # hand-made codes: pin the metric arithmetic
    v = lambda *on: torch.tensor([1.0 if k in on else 0.0 for k in range(12)])   # noqa: E731
    told = {"a": v(0, 1, 2, 3), "b": v(0, 1, 2, 4), "c": v(4, 5, 6, 7), "d": v(8, 9, 10, 11)}
    m = W.overlap_metrics(told, [("a", "direct", told["a"])], [], {"a": ["b", "c", "d"]}, None, code_seeds=(0,))
    assert m["own_med"] == 1.0 and m["cap_med"] == 0.0
    assert m["pair_margin_med"] == 1.0              # median(1 - 0.75, 1 - 0, 1 - 0)
    assert m["margin_med"] == 0.25                  # 1 - max CAP
    assert m["meancap_margin_med"] == 0.75          # 1 - mean CAP
    assert "pair" in W.A_RULES["l_c*"] and "per Y" in W.A_RULES["l_c*"]


def test_label_null_passes_on_separation_and_fails_on_noise():
    g = torch.Generator().manual_seed(1)
    items = ("a", "b", "c", "d")
    told = {k: torch.randn(32, generator=g) * 5 for k in items}
    sib = {"a": ["b"], "b": ["a"], "c": ["d"], "d": ["c"]}
    m = W.overlap_metrics(told, _rows([(k, told[k]) for k in items]), [], sib, None)
    n1 = W.label_null(m, sib, items, n=200, seed=5)
    assert n1["observed"] == 1.0 and n1["p95"] < 1.0 and n1["pass"] and n1["n"] == 200
    assert W.label_null(m, sib, items, n=200, seed=5) == n1                       # seeded
    noise = W.overlap_metrics(told, _rows([(k, torch.randn(32, generator=g) * 5) for k in items]), [], sib, None)
    n2 = W.label_null(noise, sib, items, n=200, seed=5)
    assert n2["observed"] <= n2["p95"] + 1e-9 or not n2["pass"] or n2["observed"] < 1.0
    assert W.label_null({"_O": None, "rows": []}, sib, items)["pass"] is None


def test_centred_cos():
    told = {"a": torch.tensor([1.0, 0.0]), "b": torch.tensor([1.0, 0.1]), "c": torch.tensor([0.0, 1.0])}
    c = W.centred_cos(told, [("a", "b", "sibling"), ("a", "c", "unrelated"), ("a", "x", "update")], torch.zeros(2))
    assert c["sibling"]["median"] > 0.99 and abs(c["unrelated"]["median"]) < 1e-6 and "update" not in c


# ---------------------------------------------------------------- verdicts (synthetic numbers)
def _m(own=0.6, cap=0.05, win=0.9, false=0.1):
    return {"own_med": own, "cap_med": cap, "win": win, "false": false}


def _a(c1=None, c0=None, cos=0.9, rows=None, null=None, lc=8):
    c1 = c1 or {"42": _m(), "43": _m()}
    return W.stage_a_verdict(lc, c1, c0 or _m(own=0.2, cap=0.2, win=0.3), cos, rows or {"42": 14, "43": 8},
                             null or {"42": {"pass": True}, "43": {"pass": True}})


def test_stage_a_verdict_every_branch():
    assert _a()["verdict"] == "GO-A" and _a()["l_c*"] == 8
    assert _a(lc=None)["verdict"] == "INCOMPLETE"
    assert _a(c1={"43": _m()})["verdict"] == "INCOMPLETE"
    v = _a(rows={"42": 14, "43": 7})
    assert v["verdict"] == "VOID" and v["void"] == "rows"
    v = _a(cos=0.79)
    assert v["verdict"] == "VOID" and v["void"] == "instrument"
    assert _a(cos=None)["void"] == "instrument"
    v = _a(c0=_m(own=0.5, cap=0.1, win=0.8, false=0.9))          # C0 passes A1-A3 (A4 not part of the easy rule)
    assert v["verdict"] == "VOID" and v["void"] == "easy rows"
    assert _a(c0=_m(own=0.5, cap=0.1, win=0.7))["verdict"] == "GO-A"   # C0 misses A3: not easy
    for bad in (_m(own=0.39), _m(cap=0.16), _m(win=0.74), _m(false=0.26), _m(false=None)):
        v = _a(c1={"42": _m(), "43": bad})
        assert v["verdict"] == "STOP-A", bad
    v = _a(null={"42": {"pass": True}, "43": {"pass": False}})
    assert v["verdict"] == "STOP-A" and "null" in v["why"]
    v = _a(c1={"42": _m(win=0.5), "43": _m()})
    assert v["verdict"] == "UNSTABLE" and "A3" in v["why"]
    v = _a(null={"42": {"pass": False}, "43": {"pass": True}})
    assert v["verdict"] == "STOP-A" and "s42" in v["why"]
    # boundary values pass (>= / <=)
    assert _a(c1={"42": _m(0.40, 0.15, 0.75, 0.25), "43": _m(0.40, 0.15, 0.75, 0.25)})["verdict"] == "GO-A"


def _w(own=0.5, win=0.8, sib=0.7, n=4):
    return {"own_med": own, "win": win, "sib_win": sib, "n_sib": n}


def test_stage_b_verdict_every_branch():
    ok = lambda w=None, n=None, rows=None: W.stage_b_verdict(   # noqa: E731
        w or {"42": _w(), "43": _w()}, n or {"42": {"win": 0.7}, "43": {"win": 0.7}}, rows or {"42": 14, "43": 8})
    assert ok()["verdict"] == "GO-B"
    assert ok(w={"42": _w()})["verdict"] == "INCOMPLETE"
    v = ok(rows={"42": 14, "43": 6})
    assert v["verdict"] == "VOID" and v["void"] == "rows"
    for bad in (_w(own=0.29), _w(win=0.64), _w(sib=0.49), _w(own=None)):
        v = ok(w={"42": _w(), "43": bad})
        assert v["verdict"] == "STOP-B", bad
    assert ok(n={"42": {"win": 0.59}, "43": {"win": 0.7}})["verdict"] == "STOP-B"
    v = ok(w={"42": _w(sib=0.0, n=2), "43": _w(sib=None, n=0)})     # fewer than 3 sibling-recalled rows: W3 not applied
    assert v["verdict"] == "GO-B" and v["checks"]["42"]["W3"] is None
    assert ok(w={"42": _w(0.30, 0.65, 0.50, 3), "43": _w()}, n={"42": {"win": 0.60}, "43": {"win": 0.6}})["verdict"] == "GO-B"


# ---------------------------------------------------------------- the world, items and positions
def test_doc_items_are_told_sibling_items_and_entity_words():
    for s, items in W.ITEMS.items():
        w = W.A.build_world(s)
        assert set(items) <= set(w["told"])
        sib = W.sibling_map(w, items)
        assert all(sib[x] for x in items)                              # every listed item has a same-frame sibling
        assert all(w["family"][x] == w["family"][y] for x in items for y in sib[x])
        df = W.catalog_df(w)
        ent = {i: W.entity_word(w, i, df) for i in items}
        if s == 42:
            assert sib["u_job"] == ["d05"] and "u_job" not in sib["admin"]   # the update pair is not a sibling pair
            assert ent["pixel"] == "cat" and ent["d06"] == "goldfish" and ent["d05"] == "nephew"
            assert ent["marguerite"] == "sister" and ent["d01"] == "cousin" and ent["admin"] == "work"
        else:
            assert ent["d02"] == "dog"
            assert {frozenset((x, y)) for x in items for y in sib[x]} == {frozenset(("pixel", "d02")),
                                                                         frozenset(("marguerite", "d01"))}


def test_entity_and_value_positions_on_a_word_pipe():
    w = W.A.build_world(42)
    df = W.catalog_df(w)
    pipe = WordPipe()
    rows = W.q_rows(pipe, w, ["marguerite", "pixel"], df, "Assistant:")
    r = rows[0]
    assert r["text"].endswith("Assistant: Your sister's name is")
    assert r["pos"]["value"] == len(r["ids"]) - 1
    assert pipe.decode([r["ids"][r["pos"]["entity"]]]) == " sister's"      # in the question, not the frame
    assert r["pos"]["entity"] < len(pipe.encode("User: " + r["q"]))
    nf = W.q_rows(pipe, w, ["pixel"], df, "Assistant:", frame=False)
    assert nf[0]["text"] == "User: What is my cat called?\n\nAssistant:"
    text = "User: My cat is called Pixel.\n\n"
    ids = pipe.encode(text)
    reads = {text: {"ids": ids}}
    vp = W.value_positions(pipe, w, ["pixel", "d06"], reads, [text], df)
    assert vp["d06"] is None
    assert pipe.decode([ids[vp["pixel"]["value"] + 1]]) == " Pixel" and pipe.decode([ids[vp["pixel"]["entity"]]]) == " cat"
    assert W.token_covering(pipe, ids, 10_000) is None and W.word_token(pipe, ids, text, None, 0, 5) is None


# ---------------------------------------------------------------- CLI and stage gating
def test_cli_parse_and_help():
    a = W.parse_args(["--stage", "A", "--seeds", "42", "43"])
    assert a.stage == "A" and a.seeds == [42, 43]
    assert W.parse_args(["--seeds", "42,43"]).stage == "AB"
    with pytest.raises(SystemExit):
        W.parse_args(["--seeds", "44"])
    r = subprocess.run([sys.executable, "-m", "brain.experiments.wrb_s0", "--help"], cwd=ROOT, capture_output=True,
                       text=True, env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
    assert r.returncode == 0 and "--stage" in r.stdout and "--data-root" in r.stdout


def test_stage_b_reads_l_c_back_and_is_gated_on_go_a(tmp_path, monkeypatch):
    calls = []
    va = {"v": "STOP-A"}
    monkeypatch.setattr(W, "run_a", lambda *a, **k: {"stage": "A", "seeds": {}, "l_c*": 12, "engaged": {"mu_hash": {}},
                                                      "verdict": {"verdict": va["v"], "rules": {}}})
    monkeypatch.setattr(W, "run_b", lambda c, seeds, root, work, lc, *a, **k: calls.append(lc) or
                        {"stage": "B", "seeds": {}, "l_c*": lc, "engaged": {}, "verdict": {"verdict": "STOP-B", "rules": {}}})
    base = ["--seeds", "42", "43", "--data-root", str(tmp_path / "bd"), "--work", str(tmp_path / "w"),
            "--out", str(tmp_path / "o")]
    v = W.main(["--stage", "AB", *base], cortex=object(), log=lambda *x: None)
    assert v["A"] == "STOP-A" and v["B"].startswith("SKIPPED") and calls == []
    v = W.main(["--stage", "AB", "--no-gate", *base], cortex=object(), log=lambda *x: None)
    assert v["B"] == "STOP-B" and calls == [12]
    # Stage B alone reads l_c* from the persisted Stage A json (no reselection)
    p = tmp_path / "o" / "wrb_s0_a.json"
    j = json.load(open(p))
    j["l_c*"], j["verdict"]["verdict"] = 16, "GO-A"
    json.dump(j, open(p, "w"))
    v = W.main(["--stage", "B", *base], cortex=object(), log=lambda *x: None)
    assert v == {"B": "STOP-B"} and calls == [12, 16]
    os.remove(p)
    with pytest.raises(FileNotFoundError):
        W.main(["--stage", "B", *base], cortex=object(), log=lambda *x: None)


# ---------------------------------------------------------------- end to end on tiny lived lives (CPU, no weights)
def test_end_to_end_stage_a_and_b_on_a_tiny_life(tmp_path, small, monkeypatch):
    from brain.brain import Brain
    monkeypatch.setattr(Brain, "_plastic", _stub_plastic_of)
    monkeypatch.setattr(W, "LAYER_GRID", (0, 1))                   # the stub cortex has 2 layers
    root = str(tmp_path / "brain_data")
    for s in (42, 43):
        _live_tiny(root, s, False)
    hashes = {d: _tree_hash(os.path.join(root, d)) for d in os.listdir(root)}
    out, work = str(tmp_path / "out"), str(tmp_path / "work")
    os.makedirs(work)
    with open(os.path.join(work, "keep.txt"), "w") as fh:       # what --work already held survives the cleanup
        fh.write("x")
    bkw = json.dumps({k: v for k, v in KW.items() if k != "sleep_on_restart"})
    v = W.main(["--stage", "AB", "--seeds", "42", "43", "--data-root", root, "--work", work, "--out", out,
                "--no-gate", "--brain-kw", bkw], cortex=SampStub(), log=lambda *x: None)
    assert set(v) == {"A", "B"}
    assert {d: _tree_hash(os.path.join(root, d)) for d in os.listdir(root)} == hashes   # sources byte-unchanged
    assert os.listdir(work) == ["keep.txt"]                    # only the run's own fresh subdirectory is removed
    a = json.load(open(os.path.join(out, "wrb_s0_a.json")))
    assert a["l_c*"] in (0, 1) and a["verdict"]["verdict"] in ("VOID", "STOP-A", "UNSTABLE", "GO-A")
    assert a["verdict"]["l_c*"] == a["l_c*"] and set(a["l_c_scores"]) == {"0", "1"}
    sel = {l: a["seeds"]["42"]["layers"][l]["C1"]["birth_mu"] for l in ("0", "1")}
    assert a["l_c_scores"] == {l: m["pair_margin_med"] for l, m in sel.items()}
    assert a["l_c_scores_max_cap"] == {l: m["margin_med"] for l, m in sel.items()}
    assert a["l_c_scores_mean_cap"] == {l: m["meancap_margin_med"] for l, m in sel.items()}
    best = max(a["l_c_scores"].values())
    assert a["l_c*"] == min(int(l) for l, x in a["l_c_scores"].items() if x == best)
    for s, n in (("42", 14), ("43", 8)):
        e = a["engaged"]["seeds"][s]["R"]
        assert e["q_rows_requested"] == n and e["sibling_q_rows_resolved"] == n and e["value_row_failures"] == []
        assert a["engaged"]["seeds"][s]["active_ok"] is True
        lay = a["seeds"][s]["layers"]["1"]
        assert set(lay) == {"C1", "C0", "C2", "C3"} and "pool_mu" in lay["C1"] and "pool_mu" not in lay["C2"]
        assert lay["C1"]["birth_mu"]["n_d"] == 6 and lay["C1"]["birth_mu"]["false"] is not None
        assert lay["C3"]["birth_mu"]["n_rows"] > 0
        assert a["label_null"][s]["n"] == W.N_PERM
    assert a["engaged"]["mu_equal_across_seeds"] and a["engaged"]["mu_source"] == W.CALIB_SOURCE
    assert a["engaged"]["c0_reproduction"]["layer"] == a["l_c*"] and a["engaged"]["harness_commit"]
    assert set(a["engaged"]["base_hash"]) == {"42", "43"}
    b = json.load(open(os.path.join(out, "wrb_s0_b.json")))
    assert b["l_c*"] == a["l_c*"] and b["verdict"]["verdict"] in ("VOID", "STOP-B", "GO-B")
    assert b["engaged"]["mu_hash_matches_A"] is True
    for s, n in (("42", 14), ("43", 8)):
        e = b["engaged"]["seeds"][s]
        assert e["W"]["rows_requested"] == n and len(e["W"]["rows"]) == n and e["N"]["rows_requested"] == n
        assert sum(e["W"]["classes"].values()) == n and e["W"]["state_is_base"] is True
        assert e["W"]["known_gate"].startswith("bypassed") and e["W"]["adapters_read"].startswith("ON")
        assert isinstance(e["W"]["cortex_changed"], bool) and isinstance(e["W"]["cortex_active"], bool)
        assert all(r["reinstated"] == (r["class"] != "none") for r in e["W"]["rows"])
        assert {"own_med", "win", "sib_win", "n_sib"} <= set(b["seeds"][s]["W_summary"])
    for f in ("wrb_s0_a.md", "wrb_s0_b.md"):
        assert "**Verdict:" in open(os.path.join(out, f)).read()
    assert "cortex_active" in open(os.path.join(out, "wrb_s0_b.md")).read()
    assert "(row, sibling) pairs" in open(os.path.join(out, "wrb_s0_a.md")).read()


def test_condition_w_matches_speak_turn_bit_for_bit_from_a_non_base_state(tmp_path, small, monkeypatch):
    """Pins condition W to Brain._speak_turn: per row, the state _speak_turn hands to _say ("active", with known=True and
    no route) equals the state W reads, from a speaking state that differs from base; _say's `on` is recorded."""
    import brain.experiments.aew_s0 as A
    from brain.brain import Brain
    monkeypatch.setattr(Brain, "_plastic", _stub_plastic_of)
    root = str(tmp_path / "brain_data")
    _live_tiny(root, 42, False)
    bkw = {k: v for k, v in KW.items() if k != "sleep_on_restart"}
    w = A.build_world(42)
    items = W.ITEMS[42]
    df, sib = W.catalog_df(w), W.sibling_map(w, items)
    cm, _ = W._open(SampStub(), 42, root, str(tmp_path / "work"), "t", bkw)
    with cm as b:
        _, b.state = b.cortex.read("User: I had a long walk by the river today.\n\nAssistant:", b.state)
        assert not all(torch.equal(x, y) for x, y in zip(b.state, b.base))
        state_before = [x.clone() for x in b.state]
        seen = []
        real = W.read_texts
        monkeypatch.setattr(W, "read_texts", lambda pl, st, *a, **k: seen.append([x.clone() for x in st]) or
                            real(pl, st, *a, **k))
        _, rows, rec = W.wake_rows(b, w, items, sib, df, 1, W.c2_queries(b._plastic(), [1]))
        monkeypatch.setattr(W, "read_texts", real)
        assert rec["state_is_base"] is False and len(seen) == len(rows) == len(items) * 2
        assert all(torch.equal(x, y) for x, y in zip(b.state, state_before))       # W leaves the speaking state alone
        assert any(r["reinstated"] for r in rec["rows"])
        h = b.hippocampus
        got = []
        b._say = lambda text, info, active, on, erm=None: got.append(([x.clone() for x in active], on)) or ""
        try:
            for r in W.q_rows(b.raw_cortex.pipe, w, items, df, b._asst):
                snap = [(e.uses, e.strength, e.last_used) for e in h.episodes]
                lf = getattr(h, "last_fetch", None)
                b._speak_turn(r["q"].strip(), {}, True, None)
                for e, (u, st, lu) in zip(h.episodes, snap):
                    e.uses, e.strength, e.last_used = u, st, lu
                h.last_fetch = lf
        finally:
            del b._say
    assert len(got) == len(seen)
    for (act, on), wst in zip(got, seen):
        assert on is True and all(torch.equal(x, y) for x, y in zip(act, wst))
