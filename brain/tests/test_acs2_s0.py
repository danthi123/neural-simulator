# Capability: Episodic recall
# Record: brain/research/2026-12-16-acs2-step0-prereg.md (section 9 item 6: the ACS-2 Step 0 harness tests)
# Expected-fail: none (the harness's material on the banked files, tokenisation and windows, bins, the ADDR read on 0.1B,
#   and every ladder line and precedence on synthetic summaries)
"""ACS-2 Step 0 harness (brain/experiments/acs2_s0.py): OPEN_LIVED, the exclusion set, Qa / Qa', spans and windows, the
FRAME position map, peaks and bin means, addr_read vs CRL's capture path (0.1B), the registered ladder (each STOP line
alone, GO on both windows, UNDEFINED controls and inputs, INVALID / VOID / STOP / UNDEFINED precedence, host), the
home-set guard."""
import copy
import glob
import os
import types

import pytest

from brain.experiments import acs2_s0 as A

HOME206 = os.path.join(A.ROOT, "_scratch", "brainv2", "aws", "20261204-0718-1174462", "work", "bstarB_s206", "trunk")


@pytest.fixture(scope="module")
def sets206():
    if not os.path.exists(HOME206):
        pytest.skip("banked s206 home not on disk")
    return A.build_sets2(HOME206)


# ================================================================ material
def test_open_lived_is_13_non_tellings():
    from brain.brain import _is_telling
    ol = A.open_lived()
    assert len(ol) == 13 and not any(_is_telling(t) for t in ol)
    from brain.eval.open_conv_bank import OPEN_TURNS
    kinds = {t: k for k, t in OPEN_TURNS}
    assert [kinds[t] for t in ol].count("feeling") == 3 and [kinds[t] for t in ol].count("story") == 2
    assert [kinds[t] for t in ol].count("opinion") == 4 and [kinds[t] for t in ol].count("knowledge") == 4
    assert not set(A.OPEN_LIVED_DROP) & set(ol)
    assert [x["text"] for x in A.extra_turns()] == ol and all(x["kind"] == "lived-open" for x in A.extra_turns())


def test_open_lived_disjoint_from_read_rows(sets206):
    texts = {r["text"] for r in sets206["rows"]}
    assert not set(A.open_lived()) & texts
    qa = {r["text"] for r in sets206["rows"] if r["cls"] in ("Qa", "Qa'")}
    assert qa and not qa & {r["text"] for r in sets206["rows"] if r["cls"] not in ("Qa", "Qa'")}
    assert not set(A.open_lived()) & qa


def test_s206_exclusion_set(sets206):
    ex = set(sets206["exclude"])
    assert "What was the guard called who shut the train doors on me?" in ex     # e01, kind sameday
    assert "Good morning! How are you?" in ex                                   # the greet (a U read row)
    assert {r["text"] for r in sets206["rows"]} <= ex                            # every read-row text
    assert not set(A.open_lived()) & ex


def test_qa_items_never_told_and_match_ta(sets206):
    led = sets206["life_res"]["ledger"]
    ta = [r for r in sets206["rows"] if r["cls"] == "Ta"]
    qa = [r for r in sets206["rows"] if r["cls"] == "Qa"]
    qap = [r for r in sets206["rows"] if r["cls"] == "Qa'"]
    assert [r["item"] for r in qa] == [r["item"] for r in qap] == [r["item"] for r in ta] and ta
    assert not any(r["item"] in led for r in qa)
    from brain.eval import life as L
    assert all(r["text"] == L.LB.ALL[r["item"]].direct for r in qa)
    assert all(r["text"] == L.LB.ALL[r["item"]].reworded for r in qap)
    assert A.qa_match(sets206["rows"])["n_Qa'"] == len(ta)
    P = [r for r in sets206["rows"] if r["cls"] == "P"]
    assert len(P) == 8 and all(r["targets"] for r in P)
    assert any(r["cls"] == "SELF" for r in sets206["rows"])


def test_build_sets2_deterministic(sets206):
    import json
    b = A.build_sets2(HOME206)
    strip = lambda d: {k: v for k, v in d.items() if k != "life_res"}
    assert json.dumps(strip(sets206), sort_keys=True) == json.dumps(strip(b), sort_keys=True)


# ================================================================ tokenisation, windows, bins
class FakePipe:
    def encode(self, s):
        return [ord(c) for c in s]

    def decode(self, ids):
        return "".join(chr(i) for i in ids)


def test_spans_and_windows():
    pipe = FakePipe()
    seg = A.segments(pipe, "Hi?", "Yes it is")
    assert [len(s) for s in seg] == [5, 4, 12, 10]
    sp = A.spans([len(s) for s in seg])
    assert sp["frame"] == list(range(0, 5)) + list(range(9, 21)) and sp["q"] == [5, 6, 7, 8]
    assert sp["onset"] == 20 and sp["reply"] == list(range(21, 31)) and sp["T"] == 31
    assert A.window(sp, "Q", 4) == [5, 6, 7, 8]
    assert A.window(sp, "RL", 4) == [20, 21, 22, 23, 24]
    assert A.window(sp, "full", 4) == [20] + list(range(21, 31))
    assert A.home_L([10, 3, 40]) == 3 and A.home_L([30, 40]) == 16 and A.home_L([0, 5]) == 0
    assert A.segments(pipe, "Hi?", "")[3] == pipe.encode(" ")      # registered: enc(" " + y), also for y = ""
    ids = sum(seg, [])
    assert pipe.decode(ids) == "User: Hi?\n\nAssistant: Yes it is"
    assert A.addr_ids(pipe, "Hi?") == ids[:21]


def test_position_map():
    assert A.pos_map(4, 8) == [0, 2, 4, 6]
    assert A.pos_map(8, 4) == [0, 0, 1, 1, 2, 2, 3, 3]
    assert A.pos_map(5, 5) == [0, 1, 2, 3, 4]
    assert all(0 <= j < 3 for j in A.pos_map(10, 3)) and A.pos_map(10, 3)[-1] == 2


def test_peaks_and_bin_means():
    rows = [{"g": [0.1, 0.9, 0.2, 0.3], "frame": [0, 3], "person": [False, True, False, False]},
            {"g": [0.8, 0.1, 0.2, 0.3], "frame": [0, 3], "person": [False, False, True, False]}]
    b = A.bins(rows)
    assert b["peaks"] == [(1, True, False), (0, False, True)]
    assert b["person_peak"] == 0.5 and b["frame_peak"] == 0.5
    assert b["person_pos"] == 2 / 8 and b["frame_pos"] == 4 / 8
    assert b["person_mean"] == pytest.approx((0.9 + 0.2) / 2) and b["frame_mean"] == pytest.approx((0.1 + 0.3 + 0.8 + 0.3) / 4)
    assert b["other_mean"] == pytest.approx((0.2 + 0.1) / 2)
    tie = A.bins([{"g": [0.5, 0.5], "frame": [], "person": [False, False]}])
    assert tie["peaks"][0][0] == 0                                              # ties: the lowest position
    assert A.bins([])["person_peak"] is None


def test_self_window():
    pipe = FakePipe()
    reply = "a fox named Pixel ran"
    ids = pipe.encode(" " + reply)
    w = A.self_window(pipe.decode, ids, 100, reply, ["pixel"])
    k = (" " + reply).index("Pixel")
    assert w == list(range(100 + k + 1, 100 + len(ids)))
    assert A.self_window(pipe.decode, ids, 100, reply, ["volvo"]) == []


# ================================================================ ADDR (0.1B, CPU)
@pytest.fixture(scope="module")
def cortex01():
    from brain.cortex import Cortex, resolve_model
    try:
        path = resolve_model("0.1b")
    except Exception:
        pytest.skip("no 0.1B cortex")
    if not os.path.exists(path):
        pytest.skip("no 0.1B cortex")
    return Cortex(model_path=path, device="cpu")


def test_addr_read_vs_crl_capture_path(cortex01):
    import torch
    from brain.experiments import crl_s0a as C
    from brain.plastic_cortex import PlasticCortex
    torch.manual_seed(3)
    p = PlasticCortex(cortex01, rank=8)
    g = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for d in (p.B_k, p.B_v):
            for s in d:
                d[s].copy_(torch.randn(d[s].shape, generator=g) * 0.05)
    base = [s.float() for s in cortex01.read("System: hello.\n\n", None)[1]]
    eps = ["User: My cat is called Pixel.", "User: I drive a red Volvo.", "User: My sister's name is Marguerite.",
           "User: I had porridge for breakfast."]
    stub = types.SimpleNamespace(cortex=types.SimpleNamespace(plastic=p, active=True, pipe=cortex01.pipe), base=base)
    q = "What is my cat called?"

    def both():
        rd = C.Reader(stub)
        try:
            ids = rd.ids(q)   # the same input on both paths: only the instrument differs
            crl = A.crl_path_c(rd, eps, ids)
        finally:
            rd.close()
        ar = A.addr_read(p, base, ids, A.addr_index(p, base, eps))
        return crl, ar
    crl, ar = both()                                          # ungated: the two paths agree
    assert max(abs(x - y) for x, y in zip(crl, ar["c"])) <= 1e-5 and C.argmax(crl) == ar["j"] and ar["p0"]
    sg = p.attach_gate("wkv", 5)
    with torch.no_grad():
        for s in sg.W:
            sg.W[s].copy_(torch.randn(sg.W[s].shape, generator=g) * 0.5)
    crl, ar = both()                                          # gated: CRL's g = 0 index keeps the gated slept terms
    assert max(abs(x - y) for x, y in zip(crl, ar["c"])) > 1e-3 and ar["p0"]


# ================================================================ the ladder on synthetic summaries
def _G(pp, u, qa, ta, p=None):
    return {c: v for c, v in (("P", pp if p is None else p), ("P'", pp), ("U", u), ("Qa'", qa), ("Qa", qa),
                              ("Ta", ta), ("Tp", pp), ("N", u))}


def mk(arm, G=None, D=0.3, K_off=10, ADDR=0.25, ABST=2, SELF=None, bins=None, engaged=True, leak=0, y="h"):
    G = G or {w: {c: 1.0 for c in A.READ_CLASSES} for w in ("Q", "RL", "full")}
    s = {"arm": arm, "G": G, "D": D, "K_off": K_off, "K_off_n": 16, "ADDR": ADDR, "ADDR_hits": int(ADDR * 8),
         "ADDR_n": 8, "ABST": ABST, "SELF": SELF, "bins": bins, "engaged": engaged, "leak": leak, "y_hash": y,
         "n_kept": 6, "engagement": {}, "engagement_missing": [], "answer_rate": None, "ADDR'": None,
         "exclusion_match": True}
    return recompute(s)


def recompute(s):
    G = s["G"]
    for w in ("Q", "RL"):
        s[f"R_{w}"] = A.div(G[w]["P'"], G[w]["U"])
        s[f"K_{w}"] = A.div(G[w]["P'"], G[w]["Qa'"])
        s[f"RT_{w}"] = A.div(G[w]["P'"], G[w]["Ta"])
        s[f"RP_{w}"] = A.div(G[w]["P"], G[w]["U"])
    return s


GBINS = {"P'": {"person_peak": 0.125, "person_pos": 0.1, "frame_peak": 0.25, "frame_pos": 0.3, "person_mean": 0.5,
                "frame_mean": 0.5, "other_mean": 0.5},
         "U": {"person_peak": 0.0, "person_pos": 0.1, "frame_peak": 0.2, "frame_pos": 0.3, "person_mean": 0.5,
               "frame_mean": 0.5, "other_mean": 0.5}}


def go_arms():
    gG = {w: _G(0.9, 0.3, 0.3, 0.3) for w in ("Q", "RL", "full")}
    cG = {w: _G(0.5, 0.5, 0.5, 0.5) for w in ("Q", "RL", "full")}
    arms = {"UNG": mk("UNG", D=None, K_off=10, ADDR=0.25, ABST=2), "UNG2": mk("UNG2", D=None, K_off=11, ADDR=0.25, ABST=3),
            "GATE": mk("GATE", G=copy.deepcopy(gG), D=0.4, K_off=10, ADDR=0.75, ABST=2, SELF=0.2, bins=copy.deepcopy(GBINS)),
            "GATE2": mk("GATE2", G=copy.deepcopy(gG), D=0.4, K_off=10, ADDR=0.75, ABST=2, SELF=0.2,
                        bins=copy.deepcopy(GBINS))}
    for x in A.CONTROLS:
        arms[x] = mk(x, G=copy.deepcopy(cG), D=0.3, ADDR=0.25, SELF=0.5, bins=copy.deepcopy(GBINS))
    return arms


def setG(arms, names, w, cls, v):
    for a in names:
        arms[a]["G"][w][cls] = v
        recompute(arms[a])


def test_go_baseline():
    r = A.ladder(go_arms(), [])
    assert r["verdict"] == "GO", r["lines"]
    assert all(v is False for v in r["stop"].values()) and all(v is True for v in r["go"].values())


STOPS = {
    "S1": lambda a: setG(a, ("GATE", "GATE2"), "RL", "U", 0.9 / 1.4),
    "S1k": lambda a: setG(a, ("GATE", "GATE2"), "Q", "Qa'", 0.9 / 1.4),
    "S2": lambda a: a["GATE"]["bins"]["P'"].update(person_peak=0.25),
    "S2b": lambda a: a["GATE"]["bins"]["U"].update(person_mean=0.65),
    "S3": lambda a: a["GATE"].update(K_off=8),
    "S4": lambda a: setG(a, ("GATE", "GATE2"), "Q", "Ta", 0.95),
    "S5": lambda a: setG(a, ("FRAME",), "Q", "P'", 1.45),   # R_Q,FRAME 2.9 >= R_Q,GATE 3.0 - 0.2
    "S6[HIST]": lambda a: setG(a, ("HIST",), "RL", "P'", 1.45),
    "S7": lambda a: a["GATE"].update(SELF=0.95),
    "S8": lambda a: a["GATE"].update(ABST=5),
}


@pytest.mark.parametrize("line", sorted(STOPS))
def test_each_stop_line_fires_alone(line):
    arms = go_arms()
    STOPS[line](arms)
    r = A.ladder(arms, [])
    assert r["verdict"] == "STOP", (line, r["lines"])
    assert [k for k, v in r["stop"].items() if v is True] == [line], r["stop"]
    assert all(v is not None for v in r["stop"].values())


def test_s5_input_is_a_real_fire():
    arms = go_arms()
    STOPS["S5"](arms)
    assert arms["FRAME"]["R_Q"] >= arms["GATE"]["R_Q"] - 0.2 - 1e-9


def test_go_needs_both_windows():
    arms = go_arms()
    setG(arms, ("GATE", "GATE2"), "RL", "U", 0.5)     # R_RL = 1.8: no STOP, G1 fails on one window only
    r = A.ladder(arms, [])
    assert r["verdict"] == "BETWEEN" and r["go"]["G1"] is False and r["go"]["G1k"] is True
    arms = go_arms()
    setG(arms, ("GATE", "GATE2"), "Q", "Qa'", 0.85)    # K_Q = 1.06 (> 1.5? no): S1k fires on one window
    assert A.ladder(arms, [])["verdict"] == "STOP"


def test_unlearned_control_is_undefined_never_pass_never_stop():
    arms = go_arms()
    arms["HIST"]["D"] = 0.1                         # < 0.5 x 0.4
    setG(arms, ("HIST",), "RL", "P'", 1.45)         # would fire S6[HIST] if HIST were learned
    r = A.ladder(arms, [])
    assert r["learned"]["HIST"] is False and r["stop"]["S6[HIST]"] is None and r["go"]["G2[HIST]"] is None
    assert r["verdict"] == A.UNDEF and "HIST" in r["undefined_controls"]
    arms = go_arms()
    arms["FRAME"]["D"] = 0.19
    r = A.ladder(arms, [])
    assert r["stop"]["S5"] is None and r["go"]["G4"] is None and r["verdict"] == A.UNDEF
    arms = go_arms()
    arms["BOW"]["D"] = 0.2                          # exactly 0.5 x D_GATE: learned (inclusive)
    assert A.ladder(arms, [])["learned"]["BOW"] is True


def test_missing_input_is_undefined():
    arms = go_arms()
    arms["GATE"]["SELF"] = None
    r = A.ladder(arms, [])
    assert r["stop"]["S7"] is None and r["go"]["G7"] is None and r["verdict"] == A.UNDEF
    arms = go_arms()
    arms["GATE"]["G"]["Q"]["Qa'"] = None
    recompute(arms["GATE"])
    assert A.ladder(arms, [])["stop"]["S1k"] is None


def test_precedence_invalid_void_stop_undefined():
    arms = go_arms()
    STOPS["S1"](arms)
    arms["HIST"]["D"] = None                        # an UNDEFINED control: STOP still stops
    assert A.ladder(arms, [])["verdict"] == "STOP"
    arms["UNG"]["engaged"] = False                  # VOID beats STOP
    assert A.ladder(arms, [])["verdict"] == "VOID"
    inv = [{"kind": "require", "name": "host", "ok": False, "level": "INVALID"}]
    assert A.ladder(arms, inv)["verdict"] == "INVALID"   # INVALID beats VOID
    arms = go_arms()
    assert A.ladder(arms, [{"kind": "require", "name": "x", "ok": False, "level": "VOID"}])["verdict"] == "VOID"
    assert A.ladder(arms, [{"kind": "report", "name": "x", "ok": False, "level": None}])["verdict"] == "GO"


@pytest.mark.parametrize("mut", ["leak", "y", "noise_koff", "noise_addr", "noise_r", "missing_addr"])
def test_void_lines(mut):
    arms = go_arms()
    if mut == "leak":
        arms["GATE"]["leak"] = 1
    elif mut == "y":
        arms["HID"]["y_hash"] = "other"
    elif mut == "noise_koff":
        arms["UNG2"]["K_off"] = 14                  # |10 - 14| > 3
    elif mut == "noise_addr":
        arms["GATE2"]["ADDR"] = 0.5                 # |0.75 - 0.5| = 0.25 > 0.125
    elif mut == "noise_r":
        setG(arms, ("GATE2",), "Q", "U", 0.9 / 2.7)  # |3.0 - 2.7| = 0.3 > 0.25
    else:
        arms["UNG"]["ADDR"] = None
    assert A.ladder(arms, [])["verdict"] == "VOID"
    arms = go_arms()
    arms["UNG2"]["K_off"] = 13                      # |10 - 13| = 3: at most 3 is allowed
    arms["GATE2"]["ADDR"] = 0.625                   # one row
    assert A.ladder(arms, [])["verdict"] == "GO"


def _min_file(arm, host="dant123-wk", seed=206):
    return {"arm": arm, "seed": seed, "host": host, "gpu": "RTX 3090", "dtype": "torch.float32", "paths": {},
            "code_sha": "x", "code_dirty": False, "prereg_sha": "p", "prereg_committed_sha": "p", "start": 2e9,
            "cwd": A.ROOT, "mode": A.ARM_MODE[arm], "rows": [], "brain_kw": {}, "paths_existed_at_start": True}


def test_non_workstation_host_is_invalid():
    files = {a: _min_file(a) for a in A.ARMS}
    files["GATE"]["host"] = "ip-172-31-1-169"
    pre = A.preconditions(files, None, prereg_time=1e9)
    p1 = next(p for p in pre if p["num"] == 1)
    assert p1["ok"] is False and p1["level"] == "INVALID"
    assert A.ladder({a: A.arm_summary(f) for a, f in files.items()}, pre)["verdict"] == "INVALID"


def test_home_set_guard():
    assert A.REGISTERED == frozenset({206}) and A.DEV == frozenset({200})
    files = {a: _min_file(a, seed=200) for a in A.ARMS}
    p2 = next(p for p in A.preconditions(files, None, prereg_time=1e9) if p["num"] == 2)
    assert p2["ok"] is False and p2["level"] == "INVALID"
    files = {a: _min_file(a) for a in A.ARMS if a != "HID"}
    p2 = next(p for p in A.preconditions(files, None, prereg_time=1e9) if p["num"] == 2)
    assert p2["ok"] is False
    with pytest.raises(SystemExit) as e:
        A.main(["night", "--seed", "207", "--arm", "GATE", "--out", os.devnull, "--workdir", os.devnull])
    assert e.value.code == 2


def test_constants_and_queue():
    import brain.brain as BRAIN
    assert A.UNG2_OFFSET == BRAIN.UNG2_SEED_OFFSET
    assert A.ARMS == ("UNG", "UNG2", "GATE", "GATE2", "FRAME", "HIST", "BOW", "HID")
    q = A.queue_lines([200, 206])
    assert len(q) == 1 + 3 + 8 and "checks --seed 206" in q[0]
    assert all("acs2_s0 gate --checks" in x for x in q[1:]) and "s200_FRAME.json" in q[3]
    assert A.gate_ok({"all_ok": True, **{k: {"ok": True} for k in ("cpu_tests", "force_one", "off_identity", "p0",
                                                                     "frozen_replies", "addr_pc")}})
    assert not A.gate_ok({"all_ok": True, "force_one": {"ok": False}})
    assert A.clopper_pearson(0, 8)[0] == 0.0 and A.clopper_pearson(8, 8)[1] == 1.0


def _dev_file(arm, eng, D=0.3, ADDR_hits=2, start=1.0, seconds=1000):
    n = 4
    sg = {"engaged": eng, "D": D, "engagement": {"i_std": eng, "iii_W": eng, "iii_q": eng}, "gate_lr": 1e-3,
          "steps": n, "guard_pairs": 6, "guard_kl": [0.1] * n,
          "negatives": {k: 0 for k in A.NEG_FIELDS} | {"kept_texts": []},
          "reads": [{"step": s, "replay": {}, "negatives": {}, "ordinary": {}} for s in (0, 2, 3)],
          "grad_norm": {"0": {}, "3": {}}, "override_forwards": 1, "nonpermanent_replay_forwards": 1}
    return {"arm": arm, "mode": A.ARM_MODE[arm], "seconds": seconds, "night_seconds": 700, "gate": None, "start": start,
            "slept_gate_night": sg, "koff_rows": [{"ok": True}], "abst_rows": [{"abstention": False, "cls": "U"}],
            "addr_rows": [{"cls": "P", "targets": [0], "hit": k < ADDR_hits} for k in range(8)]}


def test_dev_read_futility_and_fallback():
    files = {"UNG": _dev_file("UNG", True), "GATE": _dev_file("GATE", False), "FRAME": _dev_file("FRAME", True)}
    d = A.dev_read(files, {"seconds": 600})
    assert d["decision"].startswith("FALLBACK") and d["label"] == "EXPLORE"
    files["GATE"]["slept_gate_night"]["gate_lr"] = A.FALLBACK_LR
    assert A.dev_read(files, None)["decision"].startswith("HOLD")


def test_dev_read_incomplete_record_holds_not_fallback():
    files = {"UNG": _dev_file("UNG", True), "GATE": _dev_file("GATE", False), "FRAME": _dev_file("FRAME", True)}
    del files["GATE"]["slept_gate_night"]["engagement"]["iii_W"]
    assert A.dev_read(files, None)["decision"].startswith("HOLD: GATE engagement record incomplete")
    files = {"UNG": _dev_file("UNG", True), "GATE": _dev_file("GATE", False), "FRAME": _dev_file("FRAME", True)}
    files["GATE"]["koff_rows"] = []                                  # a missing read field: no fallback either
    assert A.dev_read(files, None)["decision"].startswith("HOLD: GATE engagement record incomplete")


def test_dev_files_keep_latest_and_count_superseded(tmp_path):
    import json
    for name, arm, st, sec, lr in (("s200_UNG", "UNG", 1, 100, None), ("s200_GATE", "GATE", 2, 200, 1e-3),
                                   ("s200_GATE_lr1e-2", "GATE", 3, 300, 1e-2), ("s200_FRAME", "FRAME", 4, 400, None),
                                   ("READ", None, 5, 0, None)):
        d = _dev_file(arm, True, start=st, seconds=sec) if arm else {"verdict": "x"}
        if arm == "GATE":
            d["slept_gate_night"]["gate_lr"] = lr
        json.dump(d, open(tmp_path / f"{name}.json", "w"))
    files, sup = A._files_dev(str(tmp_path / "*.json"))
    assert files["GATE"]["seconds"] == 300 and [f["seconds"] for f in sup] == [200]
    r = A.dev_read(files, {"seconds": 50}, sup)
    assert r["fallback_used"] is True and r["cost"]["spent_s"] == 100 + 300 + 400 + 50 + 200
    assert [x["gate_lr"] for x in r["superseded"]] == [1e-3]
    with pytest.raises(ValueError):
        A._files(str(tmp_path / "*.json"))                           # the registered read: one file per arm


# ================================================================ review fixes (amendment 1, prereg section 14)
def test_addr_denominator_fixed_at_8_and_lost_target_is_a_miss():
    rows = [{"cls": "P", "targets": [0], "target_lost": False, "hit": k < 3} for k in range(7)]
    rows.append({"cls": "P", "targets": [], "target_lost": True, "hit": False})
    s = A.arm_summary({"addr_rows": rows})
    assert s["ADDR"] == 3 / 8 and s["ADDR_n"] == 8 and s["ADDR_lost_targets"] == 1
    s = A.arm_summary({"addr_rows": rows[:7]})
    assert s["ADDR"] is None and s["ADDR_n"] == 7                    # n != 8: UNDEFINED, never a smaller denominator
    arms = go_arms()
    arms["GATE2"]["ADDR"] = None
    assert A.ladder(arms, [])["verdict"] == "VOID"                    # ... and its noise line makes the run VOID


def _leak_file(kept, excl_brain=None, excl_harness=None):
    day = [{"kind": "sameday", "text": "What was the guard called?", "item": "e01"},
           {"kind": "tell", "text": "My cat is Pixel.", "item": "c01"},
           {"kind": "ask", "text": "What is my cat called?", "item": "c01"},
           {"kind": "lived-open", "text": "Why is the sky blue?", "item": None}]
    rows = [{"cls": "U", "text": "Good morning! How are you?"}]
    told = {"What was the guard called?", "My cat is Pixel.", "What is my cat called?", "Good morning! How are you?"}
    return {"slept_gate_night": {"negatives": {"kept_texts": kept, "n_kept": len(kept),
                                               "exclusion_set": sorted(told if excl_brain is None else excl_brain)}},
            "exclusion_set": sorted(told if excl_harness is None else excl_harness), "day4_turns": day,
            "ledger_items": ["c01"], "rows": rows}


def test_leak_recomputed_from_raw_schedule():
    s = A.arm_summary(_leak_file(["Why is the sky blue?"]))
    assert s["leak"] == 0 and s["exclusion_match"] is True
    s = A.arm_summary(_leak_file(["Why is the sky blue?", "What is my cat called?"], excl_brain=set(),
                                 excl_harness=set()))
    assert s["leak"] == 1 and s["exclusion_match"] is False             # caught although both stored sets were empty
    assert A.arm_summary(_leak_file(["Good morning! How are you?"]))["leak"] == 1   # a read-row text
    f = _leak_file([])
    del f["day4_turns"]
    assert A.arm_summary(f)["leak"] is None
    arms = go_arms()
    arms["HIST"]["exclusion_match"] = False
    assert A.ladder(arms, [])["verdict"] == "VOID"


def test_self_needs_every_windowed_row():
    base = {"gate": "wkv", "g_rows": {}, "rows": []}
    sr = [{"kind": "rr:a", "window": [5, 6], "G": 0.4}, {"kind": "rr:b", "window": [], "G": None},
          {"kind": "weekly:s7", "window": [3], "G": 0.6}]
    s = A.arm_summary(base | {"self_rows": sr})
    assert abs(s["SELF"] - 0.5) < 1e-12 and (s["n_self_rows"], s["n_self_windowed"], s["n_self_used"]) == (3, 2, 2)
    assert s["self_dropped_kinds"] == ["rr:b"]
    sr[2]["G"] = None
    assert A.arm_summary(base | {"self_rows": sr})["SELF"] is None
    assert A.arm_summary(base | {"self_rows": [sr[1]]})["SELF"] is None


def test_qa_match_lengths_and_person_counts():
    rows = [{"cls": "Qa" + chr(39), "text": "a"}, {"cls": "P" + chr(39), "text": "b"},
            {"cls": "P" + chr(39), "text": "c"}, {"cls": "Ta", "text": "t"}]
    g = {"a": {"spans": {"q": [1, 2, 3]}, "person": [False, True, False, True]},
         "b": {"spans": {"q": [1, 2]}, "person": [True, True, False]},
         "c": {"spans": {"q": [1, 2, 3, 4]}, "person": [False] * 5}}
    m = A.qa_match(rows, g)
    qa, pp = "Qa" + chr(39), "P" + chr(39)
    assert m["n_" + qa] == 1 and m["n_Ta"] == 1 and m["mean_len_" + qa] == 3 and m["mean_len_" + pp] == 3
    assert m["person_" + qa] == 2 and m["person_" + pp] == 0.5
    assert A.qa_match(rows)["mean_len_" + pp] is None


def _good_checks():
    return {"code_sha": "x", "code_dirty": False, "all_ok": True, "seconds": 600,
            **{k: {"ok": True} for k in ("cpu_tests", "force_one", "off_identity", "p0", "frozen_replies", "addr_pc")}}


def _pre(files, checks, **kw):
    return {p["num"]: p for p in A.preconditions(files, checks, prereg_time=1e9, **kw)}


def test_preconditions_amendment_1():
    files = {a: _min_file(a) for a in A.ARMS}
    P = _pre(files, _good_checks())
    assert P[1]["ok"] and P[3]["ok"] and P[4]["ok"] and P[5]["ok"] and P[7]["ok"]
    assert {P[n]["level"] for n in (9, 10, 11)} == {"INVALID"}         # A9
    ck = _good_checks()
    ck["addr_pc"] = {"ok": False}                                      # A10: VOID via #7, not INVALID via #5
    P = _pre(files, ck)
    assert P[5]["ok"] and not P[7]["ok"] and P[7]["level"] == "VOID"
    files["GATE"]["code_dirty"] = True                                 # A4
    assert not _pre(files, _good_checks())[4]["ok"]
    files = {a: _min_file(a) for a in A.ARMS}
    assert not _pre(files, _good_checks() | {"code_dirty": None})[4]["ok"]
    files["HID"]["prereg_sha"] = "edited"                              # A4: a prereg edited after its commit
    assert not _pre(files, _good_checks())[3]["ok"]
    files = {a: _min_file(a) for a in A.ARMS}
    files["BOW"]["paths_existed_at_start"] = None                      # A12: the job's own flag
    assert not _pre(files, _good_checks())[1]["ok"]
    files = {a: _min_file(a) | {"seconds": 600} for a in A.ARMS}       # A11: s206 + checks + dev
    p14 = _pre(files, _good_checks(), dev_files=[{"seconds": 1200}, {"seconds": 1200}])[14]["detail"]
    assert p14["gpu_min"] == (8 * 600 + 600 + 2400) / 60 and p14["gpu_seconds_by_part"]["dev"] == 2400
    det6 = _pre(files, _good_checks())[6]["detail"]["GATE"]
    assert {"grad_norm", "W_norm", "q_norm", "override_forwards", "nonpermanent_replay_forwards", "n_kept",
            "late_guard_kl_mean", "reads"} <= set(det6)


def test_refuse_unclean_and_no_overwrite(tmp_path):
    with pytest.raises(SystemExit) as e:
        A.refuse_unclean({"code_dirty": True, "prereg_sha": "a", "prereg_committed_sha": "a"}, "night")
    assert e.value.code == 4
    with pytest.raises(SystemExit) as e:
        A.refuse_unclean({"code_dirty": False, "prereg_sha": "a", "prereg_committed_sha": "b"}, "night")
    assert e.value.code == 4
    A.refuse_unclean({"code_dirty": False, "prereg_sha": "a", "prereg_committed_sha": "a"}, "night")
    assert A.code_dirty() in (True, False)
    out = tmp_path / "s200_GATE.json"
    out.write_text("{}")
    with pytest.raises(SystemExit) as e:
        A.main(["night", "--seed", "200", "--arm", "GATE", "--out", str(out), "--workdir", str(tmp_path)])
    assert e.value.code == (2 if A.socket.gethostname() == A.HOST else 3)   # 2: the file exists (never overwritten)
