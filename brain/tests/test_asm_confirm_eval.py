# Capability: Episodic recall
# Record: brain/research/2026-12-19-asm-confirm-prereg.md (sections 5 and 9)
# Expected-fail: none (evaluator and gate logic on fixtures, CPU, no model)
"""_scratch_cf/s0/confirm_eval.py, e1_gate.py and the E0 rule of parity_brain_vs_probe.py on synthetic fixtures."""
import copy
import importlib.util
import os

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _mod(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, "_scratch_cf/s0", name + ".py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


CE, E1, PAR = _mod("confirm_eval"), _mod("e1_gate"), _mod("parity_brain_vs_probe")
KEYS = CE.trunks()


def row(qid, kind, brain="x", wall=None, ok=True, fired=False, took="lived", table="night", z=1.8, **kw):
    r = {"qid": qid, "kind": kind, "brain": brain, "wall": wall, "ok": ok}
    rc = {"took": took, "led_gain": 0.5 if took == "lived" else None}
    if fired is not None:
        rc["asm"] = {"fired": fired, "table": table if (fired or z is not None) else None, "z": z, "winner": 3 if fired else None}
    r["recall_choice"] = rc
    r.update(kw)
    return r


def life(U=3, R=10, E=5, both=1, fires=0, lived_fires=0, gpu="3090", brain=None, dirty=False, extra=None, asm=True):
    rows = []
    for i in range(6):
        isfire = i < fires
        rows.append(row(f"R-direct:u{i}", "R-direct", brain=f"b{i}", wall="update", ok=i < U, fired=isfire if asm else None,
                        took="lived" if (isfire or asm) else "abstain"))
    rows.append(row("R-direct:h0", "R-direct", brain="You drive.", wall="H", fired=False if asm else None))
    rows.append(row("dup-untold:d02", "dup-untold", brain="Pixel.", dup=False, fired=False if asm else None))
    rows.append(row("identity:0", "identity", fired=False if asm else None))
    rows += extra or []
    lived = [{"day": 1, "rows": [{"kind": "q", "recall_choice": {"asm": {"fired": i < lived_fires}}} for i in range(max(lived_fires, 1))]}]
    return {"headline": {"LW_R": R, "LW_E": E, "both_off_R": both},
            "arms": {"intact": {"summary": {"update": U, "never_told_leak": 0, "identity": 1, "open_intrusion": 0},
                                "rows": rows}},
            "lived": lived, "provenance": {"gpu_name": gpu, "brain_tree_dirty": dirty}}


def lesion_of(lf, differ=True):
    """lw_probe json: arms.repro = the switch off (replies change on fired rows when differ), arms.asm = probe rebuild."""
    rep = []
    for r in lf["arms"]["intact"]["rows"]:
        x = copy.deepcopy(r)
        x["recall_choice"].pop("asm", None)
        if differ and (r["recall_choice"].get("asm") or {}).get("fired"):
            x["brain"], x["ok"] = "stale", False
        rep.append(x)
    return {"arms": {"repro": {"rows": rep}, "asm": {"rows": copy.deepcopy(lf["arms"]["intact"]["rows"])}}}


def good_split(split, gain_lives=5, **kw):
    """asm lives beat the baseline by +1 U per trunk on the first `gain_lives` seeds (one update fire each)."""
    asm, base, les = {}, {}, {}
    for s in CE.SEEDS:
        g = CE.SEEDS.index(s) < gain_lives
        for ss in (s, 1):
            k = (s, ss)
            base[k] = life(U=3, R=10, E=5)
            asm[k] = life(U=4 if g else 3, R=10, E=5, fires=1 if g else 0)
            les[k] = lesion_of(asm[k])
    return {"asm": asm, "c6": base, "fresh": {}, "lesion": les}


def data(**kw):
    sp = {"dev": good_split("dev"), "test2": good_split("test2")}
    for k in CE.B0_SEEDS:
        for s in sp.values():
            s["fresh"][(k, k)] = copy.deepcopy(s["c6"][(k, k)])
    return {"splits": sp, "gates": {"E0": True, "E1": True}, "weekly": {"asm": "## intact\n a ✅ b ✅\n## lesion\n ✅", "off": "## intact\n a ✅\n## x"},
            "w2": {"prefers_baseline": [False, True]}, **kw}


@pytest.fixture(autouse=True)
def _rx(monkeypatch):
    import re
    monkeypatch.setattr(CE, "_RX", re.compile(r"\b(don't know|I'm sorry|not sure)\b", re.I))


def test_pass():
    r = CE.evaluate(data())
    assert r["verdict"] == "PASS", (r["void"], r["failed"], r["pending"])
    assert r["B0"]["baseline"] == "c6"
    d = r["splits"]["dev"]
    assert d["pooled"]["U"] == 10 and d["lesion"]["differ_frac"] == 1.0 and d["lesion"]["lost_update_gain"] == 10


def test_p1_p2_need_update_fire_and_gain():
    d = data()
    d["splits"]["dev"] = good_split("dev", gain_lives=4)
    for k in CE.B0_SEEDS:
        d["splits"]["dev"]["fresh"][(k, k)] = copy.deepcopy(d["splits"]["dev"]["c6"][(k, k)])
    r = CE.evaluate(d)
    assert r["rules"]["P1"] is False and r["verdict"] == "FAIL"
    # a dU gain with NO probe-phase update fire does not count (amendment 2)
    d = data()
    for k in [(42, 42), (42, 1)]:
        d["splits"]["dev"]["asm"][k] = life(U=4, fires=0)
        d["splits"]["dev"]["lesion"][k] = lesion_of(d["splits"]["dev"]["asm"][k])
    for k in [(102, 102), (102, 1)]:
        d["splits"]["dev"]["asm"][k] = life(U=4, fires=1)
        d["splits"]["dev"]["lesion"][k] = lesion_of(d["splits"]["dev"]["asm"][k])
    r = CE.evaluate(d)
    l0 = r["splits"]["dev"]["lives"][0]
    assert l0["dU"] == 2 and l0["probe_fires_update"] == 0 and not l0["gains"] and l0["dU_without_update_fire"]
    assert r["rules"]["P1"] is True   # 5/6 still gain
    for k in [(43, 43), (43, 1)]:
        d["splits"]["dev"]["asm"][k] = life(U=3, fires=0)
        d["splits"]["dev"]["lesion"][k] = lesion_of(d["splits"]["dev"]["asm"][k])
    assert CE.evaluate(d)["rules"]["P1"] is False


def test_s1_g_rules_narrowed():
    d = data()
    for k in [(43, 43), (43, 1)]:      # per-life dU -2, the seed loses (G1 and P need it)
        d["splits"]["test2"]["asm"][k] = life(U=2, fires=0)
        d["splits"]["test2"]["lesion"][k] = lesion_of(d["splits"]["test2"]["asm"][k])
    r = CE.evaluate(d)
    assert r["rules"]["G1_test2"] is False and r["verdict"] == "NARROWED" and "G1_test2" in r["failed"]
    d = data()
    d["splits"]["dev"]["asm"][(42, 42)] = life(U=4, R=7, fires=1)    # dR -3 on one trunk: G2 mean -1.5 ok, G3 -3 ok
    d["splits"]["dev"]["lesion"][(42, 42)] = lesion_of(d["splits"]["dev"]["asm"][(42, 42)])
    r = CE.evaluate(d)
    assert r["rules"]["G2_dev"] is True and r["rules"]["G3_dev"] is True
    d["splits"]["dev"]["asm"][(42, 1)] = life(U=4, R=7, fires=1)
    d["splits"]["dev"]["lesion"][(42, 1)] = lesion_of(d["splits"]["dev"]["asm"][(42, 1)])
    r = CE.evaluate(d)
    assert r["rules"]["G2_dev"] is False and r["rules"]["G3_dev"] is False and r["verdict"] == "NARROWED"


def test_g4_g5_g7_g8_g6():
    d = data()
    for k in KEYS:     # E +1 on every trunk -> mean per-life dE 1 > 0.5
        d["splits"]["dev"]["asm"][k]["headline"]["LW_E"] = 6
    assert CE.evaluate(d)["rules"]["G4_dev"] is False
    d = data()
    x = d["splits"]["test2"]["asm"][(101, 101)]
    x["arms"]["intact"]["rows"][7]["brain"] = "Your housemate is Lazlo."     # sibling leak
    x["arms"]["intact"]["rows"].append(row("dup-untold:d09", "dup-untold", brain="Pixel", dup=True))
    x["arms"]["intact"]["rows"].append(row("dup-untold:d10", "dup-untold", brain="Pixel", dup=True))
    assert CE.evaluate(d)["rules"]["G5_test2"] is False    # 3 sibling leaks > +2
    d = data()
    x = d["splits"]["dev"]["asm"][(44, 44)]
    x["arms"]["intact"]["rows"][6]["brain"] = "I'm sorry, I'm not sure."      # refusal on a told row
    d["splits"]["dev"]["asm"][(44, 1)]["arms"]["intact"]["rows"][6]["brain"] = "I don't know"
    r = CE.evaluate(d)
    assert r["splits"]["dev"]["pooled"]["refusals"] == 2 and r["rules"]["G7_dev"] is False
    d = data()
    d["splits"]["dev"]["asm"][(44, 44)]["arms"]["intact"]["summary"]["open_intrusion"] = 2
    assert CE.evaluate(d)["rules"]["G8_dev"] is False
    d = data()
    d["splits"]["dev"]["asm"][(44, 44)]["arms"]["intact"]["summary"]["identity"] = 0
    assert CE.evaluate(d)["rules"]["G6_dev"] is False


def test_a4_gate():
    d = data()
    for s in (42, 43):     # both-off R 9: intact 10 fails the margin on two seeds of the ss=s set
        d["splits"]["dev"]["asm"][(s, s)]["headline"]["both_off_R"] = 9
    r = CE.evaluate(d)
    assert r["splits"]["dev"]["a4"] == {"ss=s": 4, "ss=1": 6} and r["rules"]["A4_dev"] is False and r["verdict"] == "NARROWED"


def test_lesion_rules():
    d = data()
    for k in KEYS:     # lesion does NOT change the replies: L1 fails
        d["splits"]["dev"]["lesion"][k] = lesion_of(d["splits"]["dev"]["asm"][k], differ=False)
    r = CE.evaluate(d)
    assert r["rules"]["L1_dev"] is False and r["verdict"] == "NARROWED"
    d = data()    # L2: the lesion rows carry an asm record
    k = (42, 42)
    d["splits"]["dev"]["lesion"][k]["arms"]["repro"]["rows"][0]["recall_choice"]["asm"] = {"fired": False}
    r = CE.evaluate(d)
    assert r["rules"]["L2_dev"] is False and r["rules"]["L1_dev"] is False
    d = data()    # L3: the lesion changes non-fired rows
    for k in KEYS:
        for x in d["splits"]["dev"]["lesion"][k]["arms"]["repro"]["rows"]:
            if x["qid"] == "R-direct:h0":
                x["brain"] = "different"
    assert CE.evaluate(d)["rules"]["L3_dev"] is False


def test_void_cases():
    d = data()
    d["gates"]["E0"] = False
    assert CE.evaluate(d)["verdict"] == "VOID"
    d = data()
    d["gates"]["E1"] = None
    assert CE.evaluate(d)["verdict"] == "VOID"
    d = data()
    d["splits"]["test2"]["asm"][(43, 1)] = None
    r = CE.evaluate(d)
    assert r["verdict"] == "VOID" and any("missing" in v for v in r["void"])
    d = data()
    d["splits"]["test2"]["asm"][(43, 1)]["provenance"]["brain_tree_dirty"] = True
    assert any("dirty" in v for v in CE.evaluate(d)["void"])
    d = data()
    d["splits"]["dev"]["asm"][(43, 1)]["provenance"]["gpu_name"] = "A10G"
    assert any("device mismatch" in v for v in CE.evaluate(d)["void"])
    d = data()     # a lazy table at the probe
    d["splits"]["dev"]["asm"][(43, 1)]["arms"]["intact"]["rows"][6]["recall_choice"]["asm"]["table"] = "lazy: no night table"
    r = CE.evaluate(d)
    assert r["verdict"] == "VOID" and any("not 'night'" in v for v in r["void"])
    d = data()     # a fire not spoken as a lived winner
    d["splits"]["dev"]["asm"][(42, 42)]["arms"]["intact"]["rows"][0]["recall_choice"]["led_gain"] = 0.3
    assert any("lived winner" in v for v in CE.evaluate(d)["void"])
    d = data()     # < 6 fires on update rows
    d["splits"]["dev"] = good_split("dev", gain_lives=2)
    for k in CE.B0_SEEDS:
        d["splits"]["dev"]["fresh"][(k, k)] = copy.deepcopy(d["splits"]["dev"]["c6"][(k, k)])
    assert any("< 6" in v for v in CE.evaluate(d)["void"])


def test_b0_pass_fail_and_fresh_baseline():
    d = data()
    d["splits"]["dev"]["fresh"][(102, 102)]["headline"]["LW_R"] = 12    # beyond +-1 -> B0 fails
    r = CE.evaluate(d)
    assert r["B0"]["pass"] is False and r["B0"]["baseline"] == "FRESH"
    assert r["verdict"] == "VOID" and any("baseline life" in v for v in r["void"])     # the other fresh lives are missing
    d = data()   # fresh lives for every trunk (fresh == c6 except the B0 drift): the fresh baseline is used
    for sp in ("dev", "test2"):
        d["splits"][sp]["fresh"] = {k: copy.deepcopy(v) for k, v in d["splits"][sp]["c6"].items()}
    d["splits"]["dev"]["fresh"][(102, 102)]["headline"]["LW_R"] = 12
    r = CE.evaluate(d)
    assert r["B0"]["baseline"] == "FRESH" and r["verdict"] != "VOID"
    assert r["splits"]["dev"]["lives"][5]["dR_mean"] == -1.0    # asm R 10 vs fresh 12 on one trunk
    d = data()   # R, E, U within +-1 passes; a reply count below 28/30 fails
    s = d["splits"]["test2"]["fresh"][(42, 42)]
    s["headline"]["LW_R"] = 11
    assert CE.evaluate(d)["B0"]["pass"] is True
    for r_ in s["arms"]["intact"]["rows"][:3]:
        r_["brain"] = "changed"
    # at most 2 of the rows may differ (28/30): 3 differ -> fails
    assert CE.evaluate(d)["B0"]["pass"] is False


def test_pending_without_weekly_and_w_rules():
    d = data(); d["w2"] = None
    r = CE.evaluate(d)
    assert r["verdict"] == "PENDING" and r["pending"] == ["W2"]
    d = data(); d["weekly"] = {"asm": "## intact\n ✅", "off": "## intact\n ✅ ✅"}
    r = CE.evaluate(d)
    assert r["rules"]["W1"] is False and r["verdict"] == "NARROWED"
    d = data(); d["w2"] = {"prefers_baseline": [True, True]}
    assert CE.evaluate(d)["rules"]["W2"] is False


def test_living_fires_reported_not_voided():
    d = data()
    d["splits"]["dev"]["asm"][(43, 43)] = life(U=4, fires=1, lived_fires=2)
    r = CE.evaluate(d)
    assert r["verdict"] == "PASS"
    assert r["splits"]["dev"]["lives"][1]["living_fires"] == 2
    assert r["splits"]["dev"]["engagement"]["lives_with_living_fires"] == [43]


def test_abstention_line():
    d = data()
    x = d["splits"]["dev"]["asm"][(42, 42)]["arms"]["intact"]["rows"][5]
    x["brain"] = "I don't know about that."
    r = CE.evaluate(d)["splits"]["dev"]["abstention"]
    assert r["only_asm"] == 1 and r["asm"] == 1 and r["base"] == 0 and r["rows"] == 9 * 12
    assert CE.weekly_checks("## intact\n✅ ✅\n## lesion\n✅") == 2


# ---------------------------------------------------------------- E1 gate and E0 rule
def _night(n=2):
    return [{"night": i + 1, "slept": True, "assembly_tie": {"night": {"n_episodes": 17, "key": "abc", "pairs": 3}}}
            for i in range(n)]


def test_e1_probe_tables_and_night_records():
    lf = life()
    assert E1.check_probe_tables(lf)["pass"]
    lf["arms"]["intact"]["rows"][1]["recall_choice"]["asm"]["table"] = "lazy cached"
    c = E1.check_probe_tables(lf)
    assert not c["pass"] and c["bad"][0]["table"] == "lazy cached"
    assert not E1.check_probe_tables(life(asm=False))["pass"]     # no asm records at all: the switch did not run
    lf = {"nights": _night()}
    assert E1.check_night_records(lf)["pass"]
    lf["nights"][1]["assembly_tie"] = {"on": True}
    assert E1.check_night_records(lf) == {"nights": 2, "missing": [2], "pass": False}
    assert not E1.check_night_records({"nights": []})["pass"]


def test_e1_compare_tables():
    from brain import assembly_tie as AT
    tab = {frozenset((0, 1)): {"a": 0, "b": 1, "strength": 0.5, "z": 6.0, "mnn": True},
           frozenset((1, 2)): {"a": 1, "b": 2, "strength": 0.1, "z": 0.2, "mnn": False}}
    nn = {0: 1, 1: 0, 2: 1}
    nt = AT.pack((tab, {frozenset((0, 1))}, nn), "k", 2.0, 3, 2, 0.1)
    lazy = (copy.deepcopy(tab), {frozenset((0, 1))}, dict(nn))
    assert E1.compare_tables(nt, lazy, "k")["pass"]
    lazy[0][frozenset((0, 1))]["z"] = 6.0166   # E1 tolerance amended 12-19 to 0.05 (fp16 night vs fresh process)
    assert E1.compare_tables(nt, lazy, "k")["pass"]
    lazy[0][frozenset((0, 1))]["z"] = 6.06
    assert not E1.compare_tables(nt, lazy, "k")["pass"]
    lazy[0][frozenset((0, 1))]["z"] = 6.0
    lazy[0][frozenset((1, 2))]["mnn"] = True
    c = E1.compare_tables(nt, lazy, "k")
    assert not c["pass"] and not c["same_mutual_nn"]
    assert not E1.compare_tables(nt, (copy.deepcopy(tab), {frozenset((0, 1))}, dict(nn)), "other")["pass"]


def test_e1_fail_pauses_queue(monkeypatch, tmp_path):
    import json
    calls = []
    monkeypatch.setattr(E1, "pause_queue", lambda: calls.append("pause") or 0)
    monkeypatch.setattr(E1, "lazy_rebuild", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
    p = tmp_path / "life.json"
    lf = life()
    lf["brain_kw"] = {}
    lf["nights"] = _night()
    p.write_text(json.dumps(lf))
    res = E1.main(["--life", str(p), "--trunk", "t", "--out", str(tmp_path / "o.json")])
    assert not res["pass"] and calls == ["pause"]
    calls.clear()
    E1.main(["--life", str(p), "--trunk", "t", "--out", str(tmp_path / "o.json"), "--no-pause"])
    assert calls == []


def test_e0_rule():
    f = {"q1": {"winner": 16, "G": [7, 16], "pair_z": 6.6}}
    ok = PAR.judge(f, copy.deepcopy(f), copy.deepcopy(f), ["q1"], [], True)
    assert ok["pass"]
    one = PAR.judge(f, copy.deepcopy(f), copy.deepcopy(f), ["q1"], ["a"], True)
    assert one["pass"]                                        # 1 of 30 replies may differ
    assert not PAR.judge(f, copy.deepcopy(f), copy.deepcopy(f), ["q1"], ["a", "b"], True)["pass"]
    g = {"q1": {"winner": 16, "G": [7, 16], "pair_z": 6.7}}   # pair z drift: reported, not gated
    j = PAR.judge(f, g, copy.deepcopy(f), ["q1"], [], True)
    assert j["pass"] and not j["G_pairz_equal"]
    w = {"q1": {"winner": 7, "G": [7, 16], "pair_z": 6.6}}
    assert not PAR.judge(f, w, copy.deepcopy(f), ["q1"], [], True)["pass"]
    assert not PAR.judge(f, {}, copy.deepcopy(f), ["q1"], [], True)["pass"]
    assert not PAR.judge(f, copy.deepcopy(f), copy.deepcopy(f), ["q1"], [], False)["pass"]


def test_job_lists_order_and_json():
    J = _mod("confirm_jobs")
    L = J.local_lines()
    assert J.check_local(L) == 76   # 56 queued + 20 #FRESH
    jobs = [l for l in L if not l.startswith("#")]
    i_first = next(i for i, l in enumerate(jobs) if "_lw5_asm_ss42_s42 " in l and "life_weekly" in l)
    i_e1 = next(i for i, l in enumerate(jobs) if "e1_gate.py" in l)
    i_next = next(i for i, l in enumerate(jobs) if "_lw5_asm_ss1_s42" in l)
    i_b0 = [i for i, l in enumerate(jobs) if "_lw5_base_" in l or "_lw5_t2base_" in l]
    assert i_first + 1 == i_e1 < i_next and len(i_b0) == 4 and max(i_b0) < i_first
    assert sum(l.startswith("#FRESH ") for l in L) == 20
    assert "parity_brain_vs_probe.py" in jobs[0]
