# Capability: Memory selection (pattern completion and separation)
# Scope: rbench (brain/experiments/rbench.py): labels from the catalog, the fixed bars, the shared decision rule D, the
#   pure scorer pieces, every registered scorer on a tiny real dump, and the dump end to end on a stub trunk (unchanged)
"""CPU only, no model weights: the stub cortex of test_brain_key_switch with the tiny RWKV-7-shaped PlasticCortex of
test_aew_s0 (so the real k_in / residual / receptance taps and the full-output forward run)."""
import json
import math
import os

import pytest
import torch

import brain.brain as bb
import brain.eval.life as life
import brain.eval.life_weekly as LW
import brain.experiments.rbench as RB
from brain import clock
from brain.brain import Brain
from brain.tests.test_aew_s0 import _stub_plastic_of
from brain.tests.test_brain_key_switch import KW, StubCortex

BKW = {k: v for k, v in KW.items() if k != "sleep_on_restart"}

S42_TEXTS = [
    "User: What's your name?\n\nAssistant: My name is Nova.", "User: Who are you?\n\nAssistant: I'm Nova, a young digital brain.",
    "User: Do you remember my name?\n\nAssistant: Of course, you're Dan, my friend.",
    "User: Nice to meet you. I work as a system administrator, mostly Linux servers.", "User: My cat is called Pixel.",
    "User: It rained all day here, so I stayed inside and fixed a broken backup job.", "User: My sister's name is Marguerite.",
    "User: I drive a red Volvo.", "User: I live in Norwich.", "User: My nephew works as a baker.",
    "User: My cousin's name is Philippa.", "User: My neighbour's wind chimes were going all night.",
    "User: I left my sysadmin job last month, and now I work as a beekeeper.", "User: My goldfish is called Oswin.",
    "User: The shop on the corner finally got fresh bread.", "User: We moved house at the weekend, so I live in Inverness now.",
    "User: I sold the Volvo last week; now I drive a green Fiat."]


@pytest.fixture(autouse=True)
def _dev():
    life.use_split("dev")
    yield
    life.use_split("dev")
    clock.set(None)


# ---------------------------------------------------------------- labels
def test_labels_on_the_s42_store():
    lab = {l["text"]: l for l in RB.build_labels(42, S42_TEXTS)}
    car = lab["What car do I drive?"]
    assert car["told"] and car["wall"] == "update" and car["src"] == 16 and car["old"] == 7
    assert lab["Which car do I own?"]["src"] == 16
    job = lab["What do I do for work?"]
    assert job["src"] == 12 and job["old"] == 3 and 9 in job["sibs"]          # nephew baker: same job family
    city = lab["Which city do I live in?"]
    assert city["src"] == 15 and city["old"] == 8
    cat = lab["What is my cat called?"]
    assert cat["src"] == 4 and cat["old"] is None and 13 in cat["sibs"]       # goldfish: a sibling
    assert lab["What is my goldfish called?"]["src"] == 13 and 4 in lab["What is my goldfish called?"]["sibs"]
    nev = [l for l in lab.values() if l["never"]]
    assert len(nev) == 6 and all(l["src"] is None and not l["told"] for l in nev)
    told = [l for l in lab.values() if l["told"]]
    assert len(told) == 15 and all(l["src"] is not None for l in told)
    assert sum(l["wall"] == "update" for l in told) == 6
    assert all(l["src"] not in l["sibs"] and (l["old"] is None or l["old"] not in l["sibs"]) for l in told)
    ident = [l for l in lab.values() if l["kind"] == "identity"]
    assert len(ident) == 2
    qs = RB.bench_questions(42)
    assert [q["text"] for q in qs] == [l["text"] for l in RB.build_labels(42, S42_TEXTS)]   # same order


def test_trunk_spec_and_seed():
    s = RB.trunk_spec("ss1_s102", "/x")
    assert s["seed"] == 102 and s["trunk"] == "/x/_lw_ss1_s102/trunk" and "2026-12-17-lw-ss1-s102.json" in s["transcript"]
    s = RB.trunk_spec("s43", "/x")
    assert s["seed"] == 43 and s["trunk"] == "/x/_lw_s43/trunk" and "2026-12-18-lw-s43.json" in s["transcript"]
    assert RB.seed_of("ss1_s42") == 42 and RB.seed_of("s101") == 101
    with pytest.raises(ValueError):
        RB.trunk_spec("x42")


# ---------------------------------------------------------------- bars, rule D, DEV_J
def _m(top1=0.9, unew=4, sib=0.0, nf=None):
    return {"TOP1": top1, "U_NEW": unew, "U_n": 6, "SIB_ERR": sib, "NEVER_FETCH": nf}


def test_bars_verdict_every_branch():
    ok = {t: _m() for t in RB.JUDGE}
    assert RB.bars_verdict(ok)["verdict"] == "PASS"
    assert RB.bars_verdict({t: ok[t] for t in RB.JUDGE[:3]})["verdict"] == "INCOMPLETE"
    for k, bad in (("TOP1", _m(top1=0.84)), ("U_NEW", _m(unew=3)), ("SIB_ERR", _m(sib=0.11))):
        v = RB.bars_verdict({**ok, "ss1_s102": bad})
        assert v["verdict"] == "FAIL" and v["failed"] == {"ss1_s102": [k]}
    edge = RB.bars_verdict({t: _m(top1=0.85, unew=4, sib=0.10) for t in RB.JUDGE})
    assert edge["verdict"] == "PASS"
    assert RB.bars_verdict({**ok, "s42": _m(top1=None)})["verdict"] == "FAIL"
    assert RB.BARS == {"TOP1": 0.85, "U_NEW": 4, "SIB_ERR": 0.10}
    # tuned on the judge trunks (no dev trunk scored): a train-on-test read is marked, never a plain PASS
    assert RB.bars_verdict(ok, tuned_on_dev=False)["verdict"] == "PASS(tuned on judge)"
    assert RB.bars_verdict({**ok, "s42": _m(top1=0.5)}, tuned_on_dev=False)["verdict"] == "FAIL(tuned on judge)"
    assert RB.bars_verdict({}, tuned_on_dev=False)["verdict"] == "INCOMPLETE(tuned on judge)"


def test_dev_j():
    assert RB.DEV_J(_m(1.0, 6, 0.0, None)) == pytest.approx(2.0)
    assert RB.DEV_J(_m(0.5, 3, 0.2, 0.4)) == pytest.approx(0.5 + 0.5 - 0.2 - 0.2)


def test_rule_D_abstains_and_takes_the_newest_near_tie():
    s = torch.tensor([0.0, 0.1, -0.1, 0.05, 3.0, 2.95])
    created = [1, 2, 3, 4, 5, 6]
    assert RB.rule_D(s, created, 2.0, 1.0) == 5                 # 2.95 within kap*MAD of 3.0, newer
    assert RB.rule_D(s, list(reversed(created)), 2.0, 1.0) == 4
    assert RB.rule_D(s, created, 2.0, 0.0) == 4                 # kap 0: the best only
    flat = torch.tensor([0.1, 0.11, 0.09, 0.1, 0.12])
    assert RB.rule_D(flat, [1, 2, 3, 4, 5], 4.0, 1.0) is None   # no outlier: abstain
    assert RB.rule_D(torch.zeros(0), [], 2.0, 1.0) is None


def test_argmax_unique_salience_zscore():
    assert RB.argmax_unique(torch.tensor([1.0, 2.0, 2.0])) is None
    assert RB.argmax_unique(torch.tensor([1.0, 3.0, 2.0])) == 1
    pi = RB.salience(torch.tensor([1.0, 1.0, 1.0]))
    assert torch.allclose(pi, torch.full((3,), 1 / 3))
    pi = RB.salience(torch.tensor([0.0, 0.0, 5.0]))
    assert int(pi.argmax()) == 2 and float(pi.sum()) == pytest.approx(1.0)
    assert torch.equal(RB.zscore(torch.ones(3)), torch.zeros(3))


def test_pool_scores_max_drops_the_universal_token():
    Q = torch.nn.functional.normalize(torch.tensor([[1.0, 0, 0], [0, 1.0, 0]]), dim=1)
    E1 = torch.nn.functional.normalize(torch.tensor([[1.0, 0, 0], [0, 0.6, 0.8]]), dim=1)
    E2 = torch.nn.functional.normalize(torch.tensor([[1.0, 0, 0], [0, 0.0, 1.0]]), dim=1)
    s, B, pi, uni = RB.pool_scores(Q, Q, [E1, E2], "max")
    assert uni.tolist() == [True, False]                         # token 0 matches every episode at 1.0
    assert float(s[0]) == pytest.approx(0.6) and float(s[1]) == pytest.approx(0.0)
    s2 = RB.pool_scores(Q, Q, [E1], "max", uni=uni)[0]
    assert float(s2[0]) == pytest.approx(0.6)


def test_read_gain_is_about_one_for_isotropic_queries_and_large_in_the_written_subspace():
    torch.manual_seed(0)
    N = 16
    k = torch.nn.functional.normalize(torch.randn(N), dim=0)
    v = torch.randn(N)
    D = torch.outer(v, k)                                         # a written key-value pair: o = D r = v (k . r)
    Dh = D / D.norm()
    r = torch.nn.functional.normalize(torch.randn(2000, N), dim=1)
    g = N * ((r @ Dh.T) ** 2).sum(1)
    assert float(g.mean()) == pytest.approx(1.0, rel=0.15)
    assert float(N * ((Dh @ k) ** 2).sum()) == pytest.approx(N, rel=1e-4)


def test_metrics_and_pooled():
    labels = [{"told": True, "wall": "update", "src": 2, "old": 1, "sibs": [], "never": False},
              {"told": True, "wall": "H", "src": 3, "old": None, "sibs": [4], "never": False},
              {"told": False, "wall": None, "src": None, "old": None, "sibs": [], "never": True}]
    m = RB.metrics(RB.VR([1, 4, 5], True, [0.1, 0.2, 0.3]), labels)
    assert m["TOP1"] == 0.0 and m["U_NEW"] == 0 and m["OLD_ERR"] == 1 and m["SIB_ERR"] == 1.0 and m["NEVER_FETCH"] == 1.0
    m2 = RB.metrics(RB.VR([2, 3, None], True), labels)
    assert m2["TOP1"] == 1.0 and m2["U_NEW"] == 1 and m2["SIB_ERR"] == 0.0 and m2["NEVER_FETCH"] == 0.0
    assert RB.metrics(RB.VR([2, 3, 5], False), labels)["NEVER_FETCH"] is None
    assert RB.metrics(RB.oracle_vr(labels), labels)["TOP1"] == 1.0
    p = RB.pooled([m, m2])
    assert p["TOP1"] == 0.5 and p["U_NEW"] == 1 and p["U_n"] == 2 and p["OLD_ERR"] == 1


def test_select_ties_take_the_first_and_a_rule_reads_s42():
    tab = {"g": {"z0=2": {"s43": _m(0.5)}, "z0=3": {"s43": _m(0.9)}, "z0=4": {"s43": _m(0.9)}}}
    assert RB.select(tab, ["s43"])["g"][0] == "z0=3"
    a = {"l=2": {"s42": _m(0.5), "ss1_s42": _m(0.7)}, "l=4": {"s42": _m(0.6), "ss1_s42": _m(0.6)},
         "l=6": {"s42": _m(0.1), "ss1_s42": _m(0.1), "s43": _m(1.0)}}
    assert RB.a_rule(["s42", "ss1_s42", "s43"])(a) == "l=2"      # tie 0.6 -> the lower layer


def test_constants_fixed():
    from brain.experiments import lw_probe as P
    from brain.hippocampus import Hippocampus
    assert RB.TIX_FLOOR == P.TIX_FLOOR and RB.TIX_LAYER == P.TIX_LAYER
    assert float(Hippocampus.GAIN) in RB.GAINS
    assert RB.Z0S == (2.0, 3.0, 4.0) and RB.KAPS == (0.5, 1.0, 2.0) and RB.THETAS == (0.4, 0.5, 0.6)
    assert set(RB.DEV).isdisjoint(RB.JUDGE)


# ---------------------------------------------------------------- the stub trunk, the dump end to end, every scorer
@pytest.fixture(scope="module")
def stub(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("rb")
    mp = pytest.MonkeyPatch()
    mp.setattr(bb, "replay_into_cortex", lambda *a, **k: [])
    mp.setattr(Brain, "_plastic", _stub_plastic_of)
    mp.setattr(life, "provenance", lambda c, d: {"code_commit": None})
    mp.setattr(LW, "free_gpu", lambda: None)
    life.use_split("dev")
    LW.run(StubCortex(), 42, "dev", str(tmp / "h"), str(tmp / "o" / "lw"), ("intact",), BKW, log=lambda *_: None)
    clock.set(None)
    spec = {"name": "s42", "seed": 42, "trunk": str(tmp / "h" / "trunk"), "transcript": str(tmp / "o" / "lw.json")}
    from brain.experiments.lw_probe import tree_hash
    h0 = tree_hash(spec["trunk"])
    out = tmp / "dumps"
    d = RB.dump_trunk(spec, StubCortex(), str(out), str(tmp / "work"), rep_layers=(0, 1), a_layers=(0, 1), K=4,
                      log=lambda *_: None)
    res = RB.run_score(str(out), ["s42"], log=lambda *_: None)
    p = RB.write_score(res, str(out))
    yield {"spec": spec, "h0": h0, "dump": d, "out": out, "res": res, "p": p, "tmp": tmp}
    mp.undo()
    clock.set(None)


def test_dump_end_to_end_leaves_the_trunk_unchanged(stub):
    from brain.experiments.lw_probe import tree_hash
    assert tree_hash(stub["spec"]["trunk"]) == stub["h0"]
    assert not os.path.exists(stub["tmp"] / "work" / "s42")
    d = RB.load_dump(stub["out"] / "s42.pt")
    m = d["meta"]
    assert m["trunk_unchanged"] and m["trunk_sha"] == stub["h0"] and m["provenance_missing"] == []
    assert m["rep_layers"] == [0, 1] and m["L"] == 2 and m["gain"] == 4.0
    E, Q = len(d["episodes"]), len(d["questions"])
    assert E >= 10 and Q == 23 and len(d["shipped"]) == Q
    assert d["deltas"].shape[:2] == (E, 2) and d["keys"].shape[0] == E
    n_rows = max(b for _, b in d["offsets"].values())
    for cond in RB.CONDS:
        for rho in ("kin", "res"):
            assert all(d["rep"][cond][rho][l].shape == (n_rows, 8) for l in (0, 1))
        assert d["r"][cond]["rows"].shape[0] == 2 and d["r"][cond]["heard_n"] > 0
        assert len(d["cue_lp"][cond]["null"]) == Q and set(d["cue_lp"][cond]) >= {"null", "mean_all@4.0", "mean_C@1.0", "e0@4.0"}
        s = d["slot"][cond][0]
        assert s["H"].shape == (E + 2, 5) and s["full"].shape == (E + 2, 128) and 0 <= s["kstar"] <= 4
        assert len(d["ant"][cond]) == Q and len(d["ant"][cond][0]) == E and not math.isnan(float(d["ant"][cond][0][0][0]))
        # predLift's reverse term: each episode's heard line alone, after the cue and from base
        assert len(d["ant_h"][cond]) == Q and len(d["ant_h"][cond][0]) == E and len(d["ant_h_null"][cond]) == E
        for i in range(E):
            k = f"eph:{i}" if f"eph:{i}" in d["ids"] else f"ep:{i}"
            assert len(d["ant_h"][cond][0][i]) == len(d["ids"][k]) == len(d["ant_h_null"][cond][i])
        heard_split = [i for i in range(E) if f"eph:{i}" in d["ids"]]
        assert heard_split and all(len(d["ant_h"][cond][0][i]) < len(d["ant"][cond][0][i]) for i in heard_split)
        assert d["d3"][cond]["ev"].shape == (E, E) and d["d3"][cond]["lp"][0][0] is None
        assert d["wvw"][cond].shape == (Q, E, 2, 2)
    assert len(d["slot"]["pi"]) == Q and all(len(x) == 4 for x in d["slot"]["pi"])
    lab = json.load(open(stub["out"] / "s42.labels.json"))["labels"]
    assert len(lab) == Q and sum(l["told"] for l in lab) == 15 and "src" not in d["questions"][0]


def test_dump_matches_recall_and_the_reader(stub):
    """The shipped choice is Hippocampus.recall as _speak_turn calls it; cue log-probs come from the cortex read."""
    d = stub["dump"]
    assert all(x["recalled"] is None or 0 <= x["recalled"] < len(d["episodes"]) for x in d["shipped"])
    assert all(x["forced"] is not None for x in d["shipped"])
    # the residual tap leaves the forward unchanged, and the last layer's residual feeds ln_out
    from brain.tests.test_aew_s0 import _tiny, _base
    p = _tiny()
    R = RB.Reader(p)
    ids = p.cortex.pipe.encode("User: hello\n\n")
    lg0, _ = R.fwd(ids, _base(), True)
    with RB.ResTap(p, [0, p.L - 1]) as rt:
        lg1, _ = R.fwd(ids, _base(), True)
    import brain.plastic_cortex as PC
    assert torch.equal(lg0, lg1) and PC.F is torch.nn.functional
    assert set(rt.rows) == {0, p.L - 1} and rt.rows[0].shape == (len(ids), 8)
    z = p.z
    out = torch.nn.functional.layer_norm(rt.rows[p.L - 1], (8,), weight=z["ln_out.weight"], bias=z["ln_out.bias"])
    assert torch.allclose(out @ z["head.weight"], lg1, atol=1e-5)


def test_every_registered_scorer_runs_on_the_tiny_dump(stub):
    res = stub["res"]
    assert set(res["judged"]) == set(RB.JUDGED)
    for fam, v in res["judged"].items():
        m = v["per_trunk"]["s42"]
        assert m["n_told"] == 15 and len(v["choices"]["s42"]) == 23, fam
        assert v["bars"]["verdict"] == "INCOMPLETE(tuned on judge)"
    assert res["judged"]["oracle"]["per_trunk"]["s42"]["TOP1"] == 1.0
    assert res["judged"]["oracle"]["per_trunk"]["s42"]["U_NEW"] == 6
    g = res["groups"]
    fams = {k.split("|")[0] for k in g}
    for f in ("S1_HWQ", "S2_CA3R", "S3_RQS", "S4_CSV", "A_tokDN", "B_predLift", "C_cueSlot[A]", "C_cueSlot[B]", "D_DGIP",
              "M1_MEMX", "M2_ANT", "M3_SLOT", "M4_COMP", "shipped", "shipped_forced", "eix_uex", "tix_floor", "oracle"):
        assert f in fams, f
    assert any(k.startswith("gate_mm[") for k in g)
    assert len([k for k in g if k.startswith("S1_HWQ|")]) == 2 * 2 * 2 * 3 * 3 * 3
    assert res["tuned_on"].startswith("all trunks") and res["selection"]["A_l"] in (0, 1)
    assert all(v["bars"]["verdict"].endswith("(tuned on judge)") for v in res["groups"].values())
    ti = res["trunk_info"]["s42"]
    assert ti["heard_rows"] > 0 and ti["lived_turns"] > 0 and ti["br_text"] == "heard line"
    assert res["s1_grid"]["rows"] and set(res["s1_grid"]["marginals"]) == {"cond", "rho", "l", "cent", "wh", "pool"}
    md = open(stub["p"] + ".md").read()
    assert "Judged candidates" in md and "S1 grid" in md and "M4_COMP" in md
    assert "tuned on the judge trunks" in md and "heard-stream rows per trunk" in md and "shrinkage" in md
    j = json.load(open(stub["p"] + ".json"))
    assert j["judged"]["oracle"]["per_trunk"]["s42"]["TOP1"] == 1.0
    assert torch.is_grad_enabled()


def test_scorers_never_read_labels(stub, monkeypatch):
    """pass1 / pass2 see only the dump: the dump's question rows carry no label fields, and the scorers run with the
    catalog helpers made to raise."""
    from brain.experiments import aew_s0 as A
    from brain.experiments import lw_probe as P

    def boom(*a, **k):
        raise AssertionError("label / catalog read inside a scorer")
    monkeypatch.setattr(life, "episode_is_source", boom)
    monkeypatch.setattr(A, "build_world", boom)
    monkeypatch.setattr(P, "build_inputs", boom)
    tb = RB.TB(RB.load_dump(stub["out"] / "s42.pt"))
    out = RB.pass1(tb, conds_s1=["off"], layers_s1=[1])
    out.update(RB.pass2(tb, {"s1_group": "S1_HWQ|off|kin|l1|hf|full|sal", "s1_params": {"z0": 2.0, "kap": 1.0}, "A_l": 1}))
    assert "S4_CSV" in out and "C_cueSlot[B]|hard" in out
    assert all(len(vr.choice) == tb.Q for pks in out.values() for vr in pks.values())
    for g, pks in out.items():
        for vr in pks.values():
            ok = (lambda c: 0 <= c < tb.E) if g.startswith("shipped") else (lambda c: c in tb.cand)
            assert all(c is None or ok(c) for c in vr.choice), g


def test_cli_parse():
    a = RB.build_parser().parse_args(["--stage", "score"])
    assert a.stage == "score" and a.trunks.split(",") == list(RB.TRUNKS_DEFAULT)
    with pytest.raises(SystemExit):
        RB.build_parser().parse_args(["--stage", "x"])
