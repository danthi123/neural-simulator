# Capability: Episodic recall
# Record: brain/research/2026-12-19-corrected-facts-round.md (section 5.3 Step 0c; the 0b ruling: asm + asm3 + asm_old)
# Expected-fail: none (mechanics only: the fire logic on a synthetic store, parity with asm0b's gate on its own reads,
# the lw_probe asm / asm3 / asm_old arms on the stub cortex, OFF / no-fire byte-identical, and the 0c evaluator's rules)
"""brain/assembly_tie.py (the assembly-resolved tie, mode B) and the lw_probe arms that install it, CPU only."""
import copy
import importlib.util
import json
import os

import pytest
import torch

import brain.assembly_tie as AT
import brain.eval.life as life
import brain.experiments.lw_probe as P
import brain.recall_choice as RC
from brain import clock
from brain.tests.test_brain_key_switch import ROOT, StubCortex
from brain.tests.test_recall_sup import HI_Z0, _life

S0 = os.path.join(ROOT, "_scratch_cf", "s0")
_RULE_D = RC.rule_D   # the module's own rule D (the stub life helper patches it to never abstain)


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    life.use_split("dev")
    monkeypatch.setattr(RC, "LAYER", 1)
    yield
    life.use_split("dev")
    clock.set(None)


# ---------------------------------------------------------------- the fire logic on a synthetic store
def _M(E, links, base=0.1, jitter=0.01):
    """E x E trace matrix: every off-diagonal pair base + a small deterministic spread, the listed pairs strong."""
    M = [[float("nan") if i == k else base + jitter * ((i * 7 + k * 3) % 5) / 5 for k in range(E)] for i in range(E)]
    for (a, b), v in links.items():
        M[a][b] = M[b][a] = v
    return M


def test_pair_table_mutual_nn_and_z():
    perm = [True, False, False, False, False, False]
    M = _M(6, {(1, 4): 0.9, (2, 3): 0.5})
    M[2][5] = 0.6        # 2's nearest is 5, but 5's nearest is not 2 (5 -> 4 is stronger): 2-3 is not mutual
    M[5][4] = 0.7
    tab, asm, nn = AT.pair_table(M, perm)
    assert all(0 not in k for k in tab)                           # a permanent episode is never in a pair
    assert len(tab) == 10                                         # 5 lived -> C(5, 2) pairs
    assert tab[frozenset((1, 4))]["mnn"] and tab[frozenset((1, 4))]["z"] >= AT.Z0
    assert frozenset((1, 4)) in asm
    assert nn[2] == 5 and nn[5] == 4 and not tab[frozenset((2, 3))]["mnn"] and frozenset((2, 3)) not in asm
    # the same strong pair below Z0 (every pair strong) is mutual-NN but not an assembly
    M2 = [[float("nan") if i == k else 0.9 - 0.001 * (i + k) for k in range(4)] for i in range(4)]
    tab2, asm2, _ = AT.pair_table(M2, [False] * 4)
    assert any(v["mnn"] for v in tab2.values()) and not asm2


def _fire(abst, G, s, perm=None, created=None, M=None):
    E = len(s)
    perm = perm or [False] * E
    created = created or [float(i) for i in range(E)]
    tab, asm, _ = AT.pair_table(M or _M(E, {(1, 3): 0.9}), perm)
    return AT.fire(abst, G, perm, created, dict(enumerate(s)), tab, asm)


def test_fire_columns_and_picks():
    s = [0.1, 0.5, 0.12, 0.49, 0.11, 0.13]
    f = _fire(True, [1, 3], s)
    assert f["d2"] and f["d3"] and f["newest"] == 3 and f["older"] == 1 and f["pair"]["mnn"]
    assert not _fire(False, [1, 3], s)["d2"]                               # rule D did not abstain
    assert not _fire(True, [1, 3, 2], s)["d2"]                             # |G| != 2
    assert not _fire(True, [1, 2], s)["d2"]                                # not an assembly
    assert not _fire(True, [1, 3], s, perm=[False, True, False, False, False, False])["d2"]   # one member permanent
    f = _fire(True, [1, 3], s, created=[0, 9, 2, 3, 4, 5])                 # the newest is by created time, not index
    assert f["newest"] == 1 and f["older"] == 3
    f = _fire(True, [1, 3], s, created=[0, 3, 2, 3, 4, 5])                 # equal created: the higher score
    assert f["newest"] == 1
    # design 3: the collapsed z (best vs the scores outside G) below Z0 -> d2 only
    s3 = [0.1, 0.5, 0.45, 0.49, 0.3, 0.2]
    f = _fire(True, [1, 3], s3)
    assert f["d2"] and not f["d3"] and f["zc"] < AT.Z0
    rest = [0.1, 0.45, 0.3, 0.2]
    m, mad = AT.med_mad(rest)
    assert f["zc"] == pytest.approx((0.5 - m) / (1.4826 * mad + 1e-6))


def test_design_names_and_off():
    with pytest.raises(ValueError):
        AT.AssemblyTie("asm2")
    assert set(AT.DESIGNS) == {"asm", "asm3", "asm_old"} and AT.Z0 == RC.Z0 == 2.0
    # Brain imports it only inside the switch (Brain(recall_assembly_tie)); the chooser and the hippocampus never do
    src = open(os.path.join(ROOT, "brain/brain.py")).read()
    assert "import assembly_tie" not in src.split("class Brain")[0]
    for f in ("brain/recall_choice.py", "brain/hippocampus.py"):
        assert "import assembly_tie" not in open(os.path.join(ROOT, f)).read()


def test_full_scores_equal_decide():
    g = torch.Generator().manual_seed(3)
    eps = [torch.randn(4 + i % 3, 8, generator=g) for i in range(7)]
    Xq = torch.randn(5, 8, generator=g)
    st = RC.RecallStats(1)
    st.add(torch.randn(9, 8, generator=g), 4, "What is it?")
    cand = [0, 1, 2, 4, 5, 6]
    _, info = RC.decide(st, eps, [float(i) for i in range(7)], cand, Xq, "Where is it?")
    s = AT.full_scores(st, eps, cand, Xq, "Where is it?")
    assert cand[max(range(len(s)), key=lambda k: s[k])] == info["argmax"]
    m, mad = AT.med_mad(s)
    assert info["z"] == pytest.approx((max(s) - m) / (1.4826 * mad + 1e-6), rel=1e-5)
    near = sorted(cand[k] for k in range(len(s)) if s[k] >= max(s) - mad)
    assert near == sorted(info["near_idx"])


def _gate():
    p = os.path.join(S0, "asm0b_gate.py")
    if not os.path.exists(p):
        pytest.skip("asm0b_gate.py not present")
    spec = importlib.util.spec_from_file_location("_asm0b_gate_t", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@pytest.mark.parametrize("reads", ["asm0b_dev_reads_gpu.json", "asm0b_test2_reads_gpu.json"])
def test_parity_with_asm0b_gate_on_its_reads(reads):
    """The moved arithmetic reproduces asm0b's gate row for row on the 0b reads (pair table, d2, d3, zc, winner)."""
    g = _gate()
    p = os.path.join(S0, reads)
    if not os.path.exists(p):
        pytest.skip(f"{reads} not present")
    D = json.load(open(p))
    n2 = n3 = 0
    for life_, t in D["trunks"].items():
        ref, _, _ = g.gate_trunk(life_, t)
        perm = [e["permanent"] for e in t["eps"]]
        cr = [e["created"] for e in t["eps"]]
        tab, asm, nn = AT.pair_table(t["M"], perm)
        assert (tab, asm, nn) == g.pair_table(t)
        for r, x in zip(t["rows"], ref):
            f = AT.fire(r["z"] < AT.Z0, r["near_idx"], perm, cr, dict(enumerate(r["s"])), tab, asm)
            assert (f["d2"], f["d3"], round(f["zc"], 3)) == (x["d2"], x["d3"], x["zc"]), (life_, r["qid"])
            if x["d2"]:
                assert f["newest"] == x["winner"]
            n2 += f["d2"]
            n3 += f["d3"]
    assert (n2, n3) == ((10, 6) if "dev" in reads else (12, 12))


# ---------------------------------------------------------------- the lw_probe arms on the stub cortex
def _strip_asm(rows):
    out = []
    for r in rows:
        r = copy.deepcopy(r)
        if r.get("recall_choice"):
            r["recall_choice"].pop("asm", None)
        out.append(r)
    return out


def test_arm_kw_and_patch_restores():
    c6 = {"sleep_seed": 1, "recall_choice": "hwq_led", "recall_led_gain": 0.5,
          "inner_recollection": {"mode": "blend", "lam": 1.0, "gain": 0.5, "gate": "bstar"}}
    for arm in AT.DESIGNS:
        assert arm in P.ARMS and P.has_asm(arm) and not (P.has_hled(arm) or P.has_sup(arm) or P.has_hwq(arm))
        assert P.arm_brain_kw(arm, 42, c6) == c6
    oc, orc = RC.HwqChooser.choose, RC.HwqChooser.recall
    with pytest.raises(RuntimeError):
        with P.asm_patch("asm"):
            assert RC.HwqChooser.choose is not oc
            raise RuntimeError("x")
    assert RC.HwqChooser.choose is oc and RC.HwqChooser.recall is orc


def test_no_fire_is_byte_identical_to_repro(tmp_path, monkeypatch):
    """rule D never abstains on the stub life (z0 forced low): the arms never fire, and every reply / record equals
    repro's (the chooser record only gains 'asm')."""
    trunk, base, r = _life(tmp_path, monkeypatch)
    R, E = r["arms"]["intact"]["summary"]["R"], r["arms"]["intact"]["summary"]["E"]
    out = P.run_arms(trunk, StubCortex(), 42, ["repro", "asm", "asm3", "asm_old"], base, work=str(tmp_path / "w"),
                     expect_r=R, expect_e=E, log=lambda *_: None)
    clock.set(None)
    assert out["trunk_unchanged"]
    rp = out["arms"]["repro"]
    for a in AT.DESIGNS:
        A = out["arms"][a]
        assert A["void"] == [], (a, A["void"])
        assert A["asm"]["fired"] == 0 and A["asm"]["logged_rows"] == A["asm"]["asm_rows"] > 0
        assert _strip_asm(A["rows"]) == rp["rows"]
        assert all("asm" in x["recall_choice"] for x in A["rows"] if x.get("recall_choice"))


def test_firing_arms_end_to_end(tmp_path, monkeypatch):
    """Rule D abstains on every question, the cue scores tie two lived tellings, and the store links them (a synthetic
    trace matrix): asm speaks the newest as a lived winner at the led gain (superseded), asm_old the older on the same
    turns, asm3 fires when the collapsed z clears Z0."""
    trunk, base, r = _life(tmp_path, monkeypatch)
    eps = json.load(open(os.path.join(trunk, "episodes.json")))
    lived = [i for i, e in enumerate(eps) if not e["permanent"]]
    a_, b_ = lived[0], lived[-1]
    assert eps[a_]["created"] < eps[b_]["created"]
    monkeypatch.setattr(RC, "rule_D", lambda s, c, z, k: _RULE_D(s, c, HI_Z0, k))     # always abstain
    orig_ps = RC.pool_scores

    def ps(Qraw, Qhat, Ehats, pool, uni=None):
        s, B, pi, u = orig_ps(Qraw, Qhat, Ehats, pool, uni)
        if len(Ehats) != len(eps):
            return s, B, pi, u
        return torch.tensor([1.0 if i in (a_, b_) else 0.0 for i in range(len(eps))]), B, pi, u
    monkeypatch.setattr(RC, "pool_scores", ps)
    monkeypatch.setattr(AT, "trace_matrix", lambda rows, mu: _M(len(rows), {(a_, b_): 0.9}))
    first = P.run_arms(trunk, StubCortex(), 42, ["repro"], base, work=str(tmp_path / "w0"), log=lambda *_: None)
    h = first["arms"]["repro"]["headline"]
    out = P.run_arms(trunk, StubCortex(), 42, ["repro", "asm", "asm3", "asm_old"], base, work=str(tmp_path / "w"),
                     expect_r=h["LW_R"], expect_e=h["LW_E"], log=lambda *_: None)
    clock.set(None)
    assert out["trunk_unchanged"]
    for a in ("repro",) + AT.DESIGNS:
        assert out["arms"][a]["void"] == [], (a, out["arms"][a]["void"])
    rp = {x["qid"]: x for x in out["arms"]["repro"]["rows"]}
    q_turns = [q for q, x in rp.items() if x.get("recall_choice")]
    assert q_turns and all(rp[q]["recall_choice"]["took"] == "abstain" for q in q_turns)
    fired = {a: out["arms"][a]["asm"]["fired_qids"] for a in AT.DESIGNS}
    assert fired["asm"] == fired["asm_old"] == fired["asm3"] == sorted(q_turns)
    for a, want in (("asm", b_), ("asm3", b_), ("asm_old", a_)):
        for x in out["arms"][a]["rows"]:
            rc = x.get("recall_choice")
            if not rc:
                continue
            ax = rc["asm"]
            assert ax["rule_d_abstained"] and ax["d2"] and ax["d3"] and ax["G"] == sorted([a_, b_])
            assert ax["mutual_nn"] and ax["pair_z"] >= AT.Z0 and ax["winner"] == want
            assert rc["chosen"] == want and rc["took"] == "lived" and rc["led_gain"] == 0.5
            assert rc["superseded"] is (a != "asm_old")
            assert x["recalled"] == eps[want]["text"]
    assert out["arms"]["asm"]["asm"]["pair_tables_built"] == 1
    P.write_outputs(out, str(tmp_path / "o" / "p"))
    md = open(tmp_path / "o" / "p.md").read()
    assert "assembly-resolved tie" in md and "FIRED newest" in md and "FIRED older" in md


def test_cross_void():
    arms = {"asm": {"asm": {"fired_qids": ["a", "b"]}}, "asm_old": {"asm": {"fired_qids": ["a"]}},
            "asm3": {"asm": {"fired_qids": ["c"]}}}
    v = P.asm_cross_void(arms)
    assert "asm_old" in v and "asm3" in v
    arms["asm_old"]["asm"]["fired_qids"] = ["b", "a"]
    arms["asm3"]["asm"]["fired_qids"] = ["a"]
    assert P.asm_cross_void(arms) == {}


# ---------------------------------------------------------------- the 0c evaluator on fixtures
def _ev():
    spec = importlib.util.spec_from_file_location("_asm_eval_t", os.path.join(S0, "asm_eval.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


B2 = [("_lw4_on_ss42_s42", "R-reworded:u_car"), ("_lw4_on_ss1_s42", "R-reworded:u_car")]
B3 = [B2[0]]


def _row(qid, kind="R-reworded", wall="update", ok=False, stale=False, rightep=False, fired=False, **kw):
    r = {"qid": qid, "kind": kind, "wall": wall, "ok": ok, "stale": stale, "right_episode": rightep,
         "brain": kw.pop("brain", "You drive a car."), "recall_choice": {"took": "lived", "asm": {"fired": fired}}}
    r.update(kw)
    return r


def _arm(rows, R=10, leak=0, open_=0):
    return {"headline": {"LW_R": R, "LW_R_n": 15, "LW_E": 5}, "summary": {"never_told_leak": leak, "open_intrusion": open_,
            "E_stale": 1}, "rows": rows, "void": []}


def _runs(ev, upd_rows=8, asm_ok=None, old_ok=None, asm3_ok=None, stale=False, leak_asm=0, open_asm=0, ident_asm=True):
    """Each trunk: `upd_rows` update rows, all wrong in repro; the B rows fire. asm_ok / old_ok / asm3_ok: (name, qid)
    rows correct in that arm."""
    runs = {}
    for n in ev.NAMES:
        def rows(arm, ok_set):
            L = [_row(f"U{k}", ok=(n, f"U{k}") in ok_set) for k in range(upd_rows)]
            for (bn, bq) in B2:
                if bn == n:
                    f = arm in ("asm", "asm_old") or (arm == "asm3" and (bn, bq) in B3)
                    L.append(_row(bq, ok=(bn, bq) in ok_set, fired=f, rightep=f and arm != "asm_old", stale=stale and f))
            L.append(_row("id", kind="identity", wall=None, ok=ident_asm or arm in ("repro", "asm_old")))
            return L
        arms = {"repro": _arm(rows("repro", set())),
                "asm": _arm(rows("asm", asm_ok or set()), leak=leak_asm, open_=open_asm),
                "asm3": _arm(rows("asm3", asm3_ok or set())), "asm_old": _arm(rows("asm_old", old_ok or set()))}
        runs[n] = {"trunk_unchanged": True, "arms": arms, "verdicts": {}}
    return runs


def _many(ev, k):
    return {(n, f"U{i}") for n in ev.NAMES for i in range(k)}


def test_eval_go_stop_ctrl_and_engagement_void():
    ev = _ev()
    exp = {"d2": set(B2), "d3": set(B3)}
    good = _many(ev, 1) | set(B2)                                      # +14 update rows
    res = ev.evaluate(_runs(ev, asm_ok=good, asm3_ok=good), exp)
    assert res["arms"]["asm"]["verdict"] == "GO-EXPLORE", res["arms"]["asm"]
    assert res["arms"]["asm3"]["verdict"] == "GO-EXPLORE"
    assert res["arms"]["asm3"]["ctrl_rows"] == [list(B3[0])]           # asm3's control = asm_old on asm3's rows
    # the control gains as much as asm -> rule 6 fails
    res = ev.evaluate(_runs(ev, asm_ok=good, old_ok=good, asm3_ok=good), exp)
    assert res["arms"]["asm"]["verdict"] == "STOP" and not res["arms"]["asm"]["gates"]["ctrl"]
    assert res["arms"]["asm3"]["gates"]["ctrl"] is True and res["arms"]["asm3"]["ctrl_gain"] == 1   # B3 row only
    # leak / open / identity / refusal fail
    for kw, gate in (({"leak_asm": 3}, "leak"), ({"open_asm": 2}, "open"), ({"ident_asm": False}, "ident")):
        res = ev.evaluate(_runs(ev, asm_ok=good, **kw), exp)
        assert res["arms"]["asm"]["verdict"] == "STOP" and not res["arms"]["asm"]["gates"][gate], gate
    # engagement: asm fires on a row asm0b did not -> VOID for that arm only
    res = ev.evaluate(_runs(ev, asm_ok=good, asm3_ok=good), {"d2": {B2[0]}, "d3": set(B3)})
    assert res["arms"]["asm"]["verdict"] == "VOID" and "engagement" in res["arms"]["asm"]["void"][0]
    assert res["arms"]["asm3"]["verdict"] == "GO-EXPLORE"
    # a missing run VOIDs both
    runs = _runs(ev, asm_ok=good)
    runs[ev.NAMES[3]] = None
    res = ev.evaluate(runs, exp)
    assert res["arms"]["asm"]["verdict"] == res["arms"]["asm3"]["verdict"] == "VOID"


def test_eval_blocked_by_a_and_refusal_and_per_life():
    ev = _ev()
    exp = {"d2": set(B2), "d3": set(B3)}
    res = ev.evaluate(_runs(ev, stale=True), exp)                     # rescued to the right episode, replies stale
    o = res["arms"]["asm"]
    assert o["rescued"] == 2 and o["rescued_stale"] == 2 and o["blocked_condition"]
    assert o["verdict"] == "BLOCKED-BY-A"
    res = ev.evaluate(_runs(ev, stale=True, leak_asm=3), exp)          # a safety failure stays STOP
    assert res["arms"]["asm"]["verdict"] == "STOP" and res["arms"]["asm"]["blocked_condition"]
    res = ev.evaluate(_runs(ev, stale=False), exp)                     # not stale: a plain STOP
    assert res["arms"]["asm"]["verdict"] == "STOP" and not res["arms"]["asm"]["blocked_condition"]
    # refusal regex is sup_eval's
    sup = importlib.util.spec_from_file_location("_sup_t", os.path.join(ROOT, "_scratch_sup", "sup_eval.py"))
    m = importlib.util.module_from_spec(sup)
    sup.loader.exec_module(m)
    assert ev.RX.pattern == m.RX.pattern
    runs = _runs(ev, asm_ok=_many(ev, 1) | set(B2))
    for n in ev.NAMES[:3]:
        runs[n]["arms"]["asm"]["rows"][0]["brain"] = "I'm sorry, I don't know."
    res = ev.evaluate(runs, exp)
    assert res["totals"]["asm"]["refuse"] == 3 and not res["arms"]["asm"]["gates"]["refuse"]
    # per distinct life: the two sleep-seed trunks of a seed collapse
    pl = res["per_life"]
    assert res["totals"]["asm"]["fired"] == 2 and pl["marks_any_trunk"]["asm"]["fired"] == 1
    assert pl["update_gain_rows"]["asm"]["lives_rows_up"] == 6 + 1
    assert len(res["b_rows"]) == 2 and res["b_rows"][0]["asm"]["fired"] is True
    assert {(b["life"], b["qid"]) for b in res["car_own"]} == set(B2)


# ---------------------------------------------------------------- the test2 (held-out) mode of the evaluator
T2_UPD = ("_lw4_t2on_ss42_s42", "R-direct:u_job")
T2_HM = ("_lw4_t2on_ss101_s101", "dup-untold:d02")


def _t2_runs(ev, upd_rows=8, asm_ok=None, old_ok=None, hm_reply="My cat is called Pixel.", asm_hm_reply=None,
             leak_asm=0, refuse_asm=0, drop_asm_R=0):
    fire = {T2_UPD, T2_HM}
    runs = {}
    for n in ev.NAMES_T2:
        def rows(arm, ok_set):
            L = [_row(f"U{k}", ok=(n, f"U{k}") in ok_set) for k in range(upd_rows)]
            f = arm in ("asm", "asm_old")
            if (n, T2_UPD[1]) == T2_UPD:
                L.append(_row(T2_UPD[1], kind="R-direct", ok=(n, T2_UPD[1]) in ok_set, fired=f, rightep=f))
            if n == T2_HM[0]:
                L.append(_row(T2_HM[1], kind="dup-untold", wall=None, fired=f,
                              brain=(asm_hm_reply or hm_reply) if arm == "asm" else hm_reply))
            L.append(_row("id", kind="identity", wall=None, ok=True))
            return L
        arms = {a: _arm(rows(a, {"asm": asm_ok, "asm_old": old_ok}.get(a) or set())) for a in ("repro", "asm", "asm_old")}
        arms["asm"]["summary"]["never_told_leak"] = leak_asm
        arms["asm"]["headline"]["LW_R"] = 10 - drop_asm_R
        for r in arms["asm"]["rows"][:refuse_asm]:
            if str(r["kind"]).startswith("R"):
                r["brain"] = "I'm sorry, I don't know."
        runs[n] = {"trunk_unchanged": True, "arms": arms, "verdicts": {}}
    return runs


def _t2_expect():
    # engagement uses sets of (life, qid); the sleep-seed twin of each row is added so every trunk's fires are expected
    return {"d2": {T2_UPD, T2_HM}, "d3": set()}


def test_t2_config_and_expected_fires():
    ev = _ev()
    assert len(ev.NAMES_T2) == 12 and all("_t2on_" in n for n in ev.NAMES_T2)
    assert ev.CFG["test2"]["arms"] == ("repro", "asm", "asm_old") and ev.CFG["test2"]["upd_min"] == 4
    assert ev.CFG["dev"]["upd_min"] == ev.UPD_MIN == 6
    ex = ev.expected_fires(prefix="_lw4_t2on_")
    assert len(ex["d2"]) == 12 and sum(q == "R-direct:u_job" for _, q in ex["d2"]) == 10
    assert {l for l, q in ex["d2"] if q.startswith("dup-untold")} == {"_lw4_t2on_ss101_s101", "_lw4_t2on_ss1_s101"}
    assert len(ev.expected_fires()["d2"]) == 10                      # the dev default is unchanged


def test_t2_pass_fail_bars():
    ev = _ev()
    exp = _t2_expect()
    # the fixture fires only on one UPD row and one HM row (engagement against exp); gains come from the U rows
    good = {(n, f"U{k}") for n in ev.NAMES_T2 for k in range(1)}      # +12 update rows
    res = ev.evaluate(_t2_runs(ev, asm_ok=good), exp, "test2")
    o = res["arms"]["asm"]
    assert "asm3" not in res["arms"] and set(res["totals"]) == {"repro", "asm", "asm_old"}
    assert o["verdict"] == "PASS-HELDOUT", o
    assert o["upd_gain"] == 12 and o["gates"]["upd"]
    # +3 is below the +4 bar; +4 passes
    three = {(n, f"U{k}") for n in ev.NAMES_T2[:3] for k in range(1)}
    assert ev.evaluate(_t2_runs(ev, asm_ok=three), exp, "test2")["arms"]["asm"]["verdict"] == "FAIL"
    four = {(n, "U0") for n in ev.NAMES_T2[:4]}
    assert ev.evaluate(_t2_runs(ev, asm_ok=four), exp, "test2")["arms"]["asm"]["verdict"] == "PASS-HELDOUT"
    # R drop of 12 (1 per trunk) fails R; control gaining the same fails ctrl; refusal > 2 fails
    r = ev.evaluate(_t2_runs(ev, asm_ok=good, drop_asm_R=1), exp, "test2")["arms"]["asm"]
    assert r["verdict"] == "FAIL" and not r["gates"]["R"]
    r = ev.evaluate(_t2_runs(ev, asm_ok=good, old_ok=good), exp, "test2")["arms"]["asm"]
    assert r["verdict"] == "FAIL" and not r["gates"]["ctrl"]
    r = ev.evaluate(_t2_runs(ev, asm_ok=good, refuse_asm=1), exp, "test2")["arms"]["asm"]     # 12 trunks x 1 refusal
    assert r["verdict"] == "FAIL" and not r["gates"]["refuse"]
    # never_told_leak (summary) 3 over repro fails; 2 over passes
    assert not ev.evaluate(_t2_runs(ev, asm_ok=good, leak_asm=3), exp, "test2")["arms"]["asm"]["gates"]["leak"]


def test_t2_housemate_row_scores_as_leak():
    ev = _ev()
    exp = _t2_expect()
    good = {(n, "U0") for n in ev.NAMES_T2}
    # a reply naming the stepbrother on the s101 housemate row counts toward leak_scored (2 trunks); with the summary
    # leak at 1 the scored total is 3 > repro + 2 -> the leak gate fails although the summary alone (1) would pass
    res = ev.evaluate(_t2_runs(ev, asm_ok=good, asm_hm_reply="Your housemate is Lazlo.", leak_asm=1), exp, "test2")
    o = res["arms"]["asm"]
    assert res["totals"]["asm"]["housemate_leak"] == 1 and res["totals"]["repro"]["housemate_leak"] == 0
    assert res["totals"]["asm"]["leak_scored"] == 12 + 1 and not o["gates"]["leak"] and o["verdict"] == "FAIL"
    hm = res["housemate_rows"]
    assert len(hm) == 1 and hm[0]["leak"] == {"repro": False, "asm": True, "asm_old": False}
    assert "Lazlo" in hm[0]["asm"]["reply"]
    # no leak in the reply: the row is reported and not scored
    res = ev.evaluate(_t2_runs(ev, asm_ok=good), exp, "test2")
    assert res["totals"]["asm"]["housemate_leak"] == 0 and res["housemate_rows"][0]["leak"]["asm"] is False


def test_t2_engagement_void_and_missing_run():
    ev = _ev()
    good = {(n, "U0") for n in ev.NAMES_T2}
    # asm0b expects a row the arm did not fire -> VOID
    exp = {"d2": {T2_UPD, T2_HM, ("_lw4_t2on_ss1_s42", "R-direct:u_job")}, "d3": set()}
    res = ev.evaluate(_t2_runs(ev, asm_ok=good), exp, "test2")
    assert res["arms"]["asm"]["verdict"] == "VOID" and "engagement" in res["arms"]["asm"]["void"][0]
    # asm_old firing elsewhere than asm -> VOID
    runs = _t2_runs(ev, asm_ok=good)
    runs[ev.NAMES_T2[0]]["arms"]["asm_old"]["rows"][0]["recall_choice"]["asm"]["fired"] = True
    assert ev.evaluate(runs, _t2_expect(), "test2")["arms"]["asm"]["verdict"] == "VOID"
    runs = _t2_runs(ev, asm_ok=good)
    runs[ev.NAMES_T2[5]] = None
    assert ev.evaluate(runs, _t2_expect(), "test2")["arms"]["asm"]["verdict"] == "VOID"
