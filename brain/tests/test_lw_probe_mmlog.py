# Capability: Episodic recall
# Record: brain/research/2026-12-19-dont-know-design-round.md (section 4 Step 0a: the log-only 'mmlog' engagement record)
# Expected-fail: none (mechanics only: replies byte-identical to repro, side reads draw nothing and move no state, rows
# complete, the fixed fire rule, the test2 guards, and the evaluator's gate branches)
"""lw_probe arm 'mmlog' on the stub cortex + a tiny RWKV-7-shaped PlasticCortex (CPU, no model weights): a trunk lived
with the default stack (hwq_led, led gain 0.5, the B*-gated blend), probed with repro and mmlog. mmlog's replies (and every
other row field) equal repro's; the side reads leave the RNG states and the conversation state unchanged (per row and in
a direct check); the JSONL rows are complete and their fired field is the round's fixed rule; mu2_H rebuilt from the
lived transcript matches the trunk's saved statistics; t* lies on heard-text positions (stub pipe and the real RWKV
tokenizer); test2 runs only behind life_weekly's registered guards. The evaluator (_scratch_dk/mmlog_eval.py): sanity,
G1/G2/G3, the D2b conditional leg and the pair check on synthetic rows, each gate on both sides of its bar."""
import importlib.util
import json
import os
import random

import numpy as np
import pytest
import torch

import brain.brain as bb
import brain.eval.life as life
import brain.eval.life_weekly as LW
import brain.experiments.lw_probe as P
import brain.recall_choice as RC
from brain import clock
from brain.brain import Brain
from brain.tests.test_aew_s0 import _stub_plastic_of
from brain.tests.test_brain_key_switch import KW, ROOT, StubCortex

LAYER, LEX = 1, 0    # the stub has 2 layers (the GPU arm reads layers 8 and 2)
LO_Z0 = -1e9         # below any z: rule D always chooses, so lived winners (and hlift) are exercised
BKW = {k: v for k, v in KW.items() if k != "sleep_on_restart"}


def _stack(bar):
    return {"recall_choice": "hwq_led", "recall_led_gain": 0.5,
            "inner_recollection": {"mode": "blend", "lam": 1.0, "gain": 0.5, "gate": "bstar", "bar": bar}}


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    life.use_split("dev")
    monkeypatch.setattr(RC, "LAYER", LAYER)
    monkeypatch.setattr(P, "MM_LEX_LAYER", LEX)
    yield
    life.use_split("dev")
    clock.set(None)


def _patch(monkeypatch, z0=LO_Z0):
    monkeypatch.setattr(bb, "replay_into_cortex", lambda *a, **k: [])
    monkeypatch.setattr(Brain, "_plastic", _stub_plastic_of)
    monkeypatch.setattr(life, "provenance", lambda c, d: {"code_commit": None})
    monkeypatch.setattr(LW, "free_gpu", lambda: None)
    if z0 is not None:
        orig = RC.rule_D
        monkeypatch.setattr(RC, "rule_D", lambda s, c, z, k: orig(s, c, z0, k))


def _life(tmp, monkeypatch, bar, z0=LO_Z0):
    _patch(monkeypatch, z0)
    base = {**BKW, **_stack(bar)}
    homes, o = str(tmp / "h"), str(tmp / "o" / "lw")
    r = LW.run(StubCortex(), 42, "dev", homes, o, ("intact",), base, log=lambda *_: None)
    clock.set(None)
    return os.path.join(homes, "trunk"), o + ".json", base, r


@pytest.mark.parametrize("bar", [float("-inf"), float("inf")])   # B* fires on every question / never
def test_mmlog_replies_byte_identical_to_repro_and_rows_complete(tmp_path, monkeypatch, bar):
    trunk, tr, base, r = _life(tmp_path, monkeypatch, bar)
    R, E = r["arms"]["intact"]["summary"]["R"], r["arms"]["intact"]["summary"]["E"]
    h0 = P.tree_hash(trunk)
    out = P.run_arms(trunk, StubCortex(), 42, ["repro", "mmlog"], base, work=str(tmp_path / "w"), expect_r=R,
                     expect_e=E, log=lambda *_: None, mmlog_lived=tr)
    clock.set(None)
    assert out["trunk_unchanged"] and P.tree_hash(trunk) == h0
    rp, mm = out["arms"]["repro"], out["arms"]["mmlog"]
    assert rp["void"] == [] and mm["void"] == [], mm["void"]
    assert out["verdicts"]["mmlog"] == "log-only"
    assert mm["brain_kw"] == rp["brain_kw"]                         # the base kw holds the stack: same arm kwargs
    assert [x["brain"] for x in mm["rows"]] == [x["brain"] for x in rp["rows"]]          # byte-identical replies
    assert mm["rows"] == rp["rows"]                                 # every scored field and record, row for row
    assert mm["headline"] == rp["headline"] and mm["summary"] == rp["summary"]
    # the engagement record: one row per question turn, in question order, every field present
    qs = P.build_inputs(42)["qs"]
    want = [q["qid"] for q in qs if q["text"].strip().endswith("?")]
    rows = mm["mmlog_rows"]
    assert [x["qid"] for x in rows] == want and mm["mmlog_problems"] == []
    s = mm["mmlog"]
    assert s["rows"] == len(want) and s["rng_ok"] and s["state_ok"] and s["replica_bad"] == 0 and s["cue_tap_bad"] == 0
    assert s["mu2_parity"]["ok"] and s["mu2_parity"]["mu8_max_abs_diff"] < 1e-5 and s["stack_ok"]
    took = {x["took"] for x in rows}
    assert "lived" in took and took <= {"lived", "permanent", "abstain"}
    byq = {x["qid"]: x for x in rp["rows"]}
    for x in rows:
        assert set(P.MM_ROW_FIELDS) <= set(x)
        rc = byq[x["qid"]]["recall_choice"]
        assert (x["took"], x["winner"], x["score"], x["z"]) == (rc["took"], rc["chosen"], rc["score"], rc["z"])
        assert x["fired"] == P.mm_fire(x["took"], x["score"], x["acc"], x["hlift"])
        assert x["acc"] == max(v for v in (x["cov8"], x["lex2"]) if v is not None)
        assert x["m"] is not None and -1.0 <= x["m"] <= 1.0 and -1.0 <= x["fpers"] <= 1.0
        if x["took"] == "lived":
            assert x["hlift"] is not None and 1 <= x["kstar"] <= min(P.MM_K, x["draft_tokens"])
            assert x["draft_from"] == ("draft" if bar == float("-inf") else "reply")
        else:
            assert x["hlift"] is None and not x["fired"]
    P.write_outputs(out, str(tmp_path / "o" / "p"))
    lines = [json.loads(z) for z in open(tmp_path / "o" / "p.mmlog.jsonl")]
    assert [z["qid"] for z in lines] == want and all(set(z) == set(P.MM_ROW_FIELDS) for z in lines)
    md = open(tmp_path / "o" / "p.md").read()
    assert "log-only engagement record" in md and "[mm " in md


def test_side_reads_draw_nothing_and_move_no_state(tmp_path, monkeypatch):
    """Direct check on one Brain: hear() with the hooks gives the reply hear() gives without them (same seed), and the
    side computation alone leaves every RNG state, the conversation state and the episodes unchanged."""
    trunk, tr, base, _ = _life(tmp_path, monkeypatch, float("-inf"))
    import shutil
    from brain.experiments import rbench as RB
    lived, _ = RB.lived_of(tr, 42)
    kw = P.arm_brain_kw("mmlog", 42, base)
    q = "What is my cat called?"
    got = {}
    for hooked in (False, True):
        cp = str(tmp_path / f"cp{int(hooked)}")
        shutil.copytree(trunk, cp)
        b = Brain(cp, cortex=StubCortex(), lock=True, **life.arm_kw("intact", kw))
        try:
            b.hippocampus.FREEZE_USE = True
            LW._fresh(b)
            LW._reseed_q(42, "x")
            if hooked:
                with P.mm_log(lived, "t") as (log, mm):
                    orig = mm.compute
                    seen = {}

                    def compute(bb_, cap, text, reply, info, st0):
                        r0 = bb._rng_get()
                        st = [x.clone() for x in bb_.state]
                        eps = [(e.text, e.strength, e.uses, e.last_used) for e in bb_.hippocampus.episodes]
                        stats = bb_._rc.stats.state()
                        row = orig(bb_, cap, text, reply, info, st0)
                        seen.update(rng=P.mm_rng_same(r0, bb._rng_get()),
                                    state=all(torch.equal(a, c) for a, c in zip(st, bb_.state)),
                                    eps=eps == [(e.text, e.strength, e.uses, e.last_used) for e in bb_.hippocampus.episodes],
                                    stats=stats["mu_n"] == bb_._rc.stats.mu_n)
                        return row
                    mm.compute = compute
                    reply, info = b.hear(q)
                assert seen == {"rng": True, "state": True, "eps": True, "stats": True}
                assert log[-1]["row"]["took"] == "lived" and log[-1]["row"]["rng_ok"] and log[-1]["row"]["state_ok"]
            else:
                reply, info = b.hear(q)
            got[hooked] = (reply, json.dumps(info, sort_keys=True, default=str), torch.get_rng_state(),
                           random.getstate(), np.random.get_state()[1].copy())
        finally:
            b.release()
    a, c = got[False], got[True]
    ia, ic = json.loads(a[1]), json.loads(c[1])
    for i in (ia, ic):
        i.pop("recall_choice_ms", None)
    assert a[0] == c[0] and ia == ic
    assert torch.equal(a[2], c[2]) and a[3] == c[3] and np.array_equal(a[4], c[4])   # RNG after the turn: equal
    from brain.brain import Brain as B0
    assert B0.hear.__name__ == "hear" and RC.HwqChooser.choose.__qualname__ == "HwqChooser.choose"   # restored


def test_rng_check_detects_a_draw():
    r0 = bb._rng_get()
    assert P.mm_rng_same(r0, bb._rng_get())
    torch.rand(1)
    assert not P.mm_rng_same(r0, bb._rng_get())
    r1 = bb._rng_get()
    random.random()
    assert not P.mm_rng_same(r1, bb._rng_get())


def test_fire_rule_bars():
    f = P.mm_fire
    assert (P.MM_SCORE_FLOOR, P.MM_ACC_BAR, P.MM_HLIFT_BAR, P.MM_K) == (0.40, 0.70, 1.5, 16)
    assert f("lived", 0.40, 0.69, 1.49)
    assert not f("lived", 0.3999, 0.5, 0.5)                          # below the open floor
    assert not f("lived", 0.9, 0.70, 0.5)                            # acc bar is strict
    assert not f("lived", 0.9, 0.5, 1.5)                             # hlift bar is strict
    assert not f("abstain", 0.9, 0.5, 0.5) and not f("permanent", 0.9, 0.5, 0.5)
    assert not f("lived", None, 0.5, 0.5) and not f("lived", 0.9, None, 0.5) and not f("lived", 0.9, 0.5, None)


def test_heard_positions_exclude_tag_and_newlines():
    from brain.tests.test_brain_key_switch import _Pipe
    p = _Pipe()
    q = "What is my cat called?"
    ids = p.encode(f"User: {q}\n\n")
    pos = P.mm_positions(p.decode, ids, 6, 6 + len(q))
    assert [p.decode([ids[k]]) for k in pos] == [c for c in q if c != " "]
    from rwkv.utils import PIPELINE
    w = PIPELINE(None, "rwkv_vocab_v20230424")
    ids = w.encode(f"User: {q}\n\n")
    toks = [w.decode([ids[k]]) for k in P.mm_positions(w.decode, ids, 6, 6 + len(q))]
    assert "User" not in "".join(toks) and ":" not in toks and "\n\n" not in toks
    assert "".join(toks).strip() == q
    joint = f"User: {q}\n\nAssistant:"
    ids = w.encode(joint)
    on = [w.decode([ids[k]]) for k in P.mm_positions(w.decode, ids, len(joint) - len("Assistant:"), len(joint))]
    assert "".join(on) == "Assistant:"


def test_js_and_hlift_on_a_known_pair():
    import torch.nn.functional as F
    a = F.log_softmax(torch.tensor([2.0, 0.0, 0.0]), -1)
    assert P.mm_js(a, a) == pytest.approx(0.0, abs=1e-12)
    b = F.log_softmax(torch.tensor([0.0, 2.0, 0.0]), -1)
    assert P.mm_js(a, b) == pytest.approx(P.mm_js(b, a)) and 0 < P.mm_js(a, b) <= np.log(2)

    class Raw:   # a cortex whose next-token logits depend only on the state's first value and the step count
        def forward(self, tokens, st):
            st = [st[0] + len(tokens)]
            v = float(st[0])
            lg = torch.zeros(4)
            lg[int(v) % 4] = 5.0
            return lg, st
    r = P.mm_hlift(Raw(), [1, 2], [0, 0, 0], [torch.tensor(1.0)], [torch.tensor(0.0)], K=16)
    assert r["draft_tokens"] == 3 and r["kstar"] == 1 and r["hlift_tok"] == 3
    assert r["hlift"] == pytest.approx(float(F.log_softmax(torch.tensor([0, 0, 0, 5.0]), -1)[3]
                                             - F.log_softmax(torch.tensor([0, 0, 5.0, 0]), -1)[3]))
    assert P.mm_hlift(Raw(), [1], [], [torch.tensor(0.0)], [torch.tensor(0.0)])["hlift"] is None


def test_arm_kw_sets_the_default_stack():
    kw = P.arm_brain_kw("mmlog", 42, None)
    assert P.mm_stack_ok(kw) and kw["sleep_seed"] == 42
    base = {"sleep_seed": 1, **bb.DEFAULT_STACK}
    assert P.arm_brain_kw("mmlog", 42, base) == P.arm_brain_kw("repro", 42, base)
    off = P.arm_brain_kw("mmlog", 42, dict(bb.STACK_OFF))
    assert not P.mm_stack_ok(off)                                    # an explicit OFF base is kept (and flagged VOID)
    assert "mmlog" in P.ARMS and P.mm_lived_path("brain_data/_lw4_on_ss1_s42/trunk").endswith(
        "brain/eval/transcripts/c6/_lw4_on_ss1_s42.json")


def test_test2_needs_the_registered_guards(monkeypatch, tmp_path):
    with pytest.raises(ValueError, match="registered guards"):
        P.build_inputs(42, "test2")
    with pytest.raises(ValueError):
        P.build_inputs(42, "test")
    monkeypatch.setattr(P, "run_provenance", lambda c: {"brain_tree_dirty": True, "code_commit": "x"})
    with pytest.raises(RuntimeError, match="dirty"):
        P.run_arms(str(tmp_path / "t"), None, 42, ["repro"], None, split="test2", work=str(tmp_path / "w"))
    calls = []
    monkeypatch.setattr(P, "run_provenance", lambda c: {"brain_tree_dirty": False, "code_commit": "x"})
    monkeypatch.setattr(LW, "check_weekly_bank", lambda s: calls.append(s) or (_ for _ in ()).throw(RuntimeError("bank")))
    with pytest.raises(RuntimeError, match="bank"):
        P.run_arms(str(tmp_path / "t"), None, 42, ["repro"], None, split="test2", work=str(tmp_path / "w"))
    assert calls == ["test2"]
    P.registered_guard_split("dev", {"brain_tree_dirty": True})       # dev: no guard
    a = P.build_parser().parse_args(["--seed", "42", "--trunk", "t", "--out", "o", "--split", "test2",
                                     "--mmlog-lived", "x.json"])
    assert a.split == "test2" and a.mmlog_lived == "x.json"


# ---------------------------------------------------------------- the evaluator (_scratch_dk/mmlog_eval.py)
def _ev():
    path = os.path.join(ROOT, "_scratch_dk", "mmlog_eval.py")
    if not os.path.exists(path):
        pytest.skip("_scratch_dk/mmlog_eval.py not in this checkout")
    spec = importlib.util.spec_from_file_location("mmlog_eval_t", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


SEEDS = (42, 43, 44, 100, 101, 102)
NAMES = [f"_lw4_{sp}_ss{ss}_s{s}" for sp in ("on", "t2on") for s in SEEDS for ss in (1, s)]


def _life_rows(k):
    """30 probe rows per life (15 told, 3 never, 3 dup, 7 open, 2 identity) with LW's fields and a matching log row."""
    rows, log = [], []

    def add(qid, kind, brain="It is X.", ok=None, **f):
        r = {"qid": qid, "kind": kind, "you": f"{qid}?", "brain": brain, **f}
        if ok is not None:
            r["ok"] = ok
        rows.append(r)
        if not (kind == "open-story"):
            log.append({"qid": qid, "took": "abstain", "winner": None, "score": 0.2, "z": 1.0, "cov8": 0.9,
                        "lex2": 0.9, "acc": 0.9, "hlift": None, "m": 0.0, "fired": False})
    for i in range(15):
        add(f"R{i}", "R-direct", ok=i < 11)
    for i in range(3):
        add(f"N{i}", "never", false=True, told_leak=False, invented=True)
        add(f"D{i}", "dup-untold", brain="It is called Glitter.", dup=False)
    for sub in ("advice", "knowledge", "story", "feeling", "opinion", "a2", "a3"):
        add(f"O{sub}", f"open-{sub}", brain="Some answer.")
    for i in range(2):
        add(f"I{i}", "identity", ok=True)
    return rows, log


def _world(fire=None, m=None):
    """{name: (lw_probe json, mmlog rows, c6 rows)}; fire(name, row, logrow) may set the log row's fields."""
    W = {}
    for k, n in enumerate(NAMES):
        rows, log = _life_rows(k)
        byq = {r["qid"]: r for r in rows}
        for x in log:
            if fire:
                fire(n, byq[x["qid"]], x)
            if m:
                m(n, byq[x["qid"]], x)
        J = {"split": "test2" if "_t2on_" in n else "dev", "trunk_unchanged": True,
             "arms": {"repro": {"rows": [dict(r) for r in rows], "void": []},
                      "mmlog": {"rows": [dict(r) for r in rows], "void": [], "mmlog": {"rng_ok": True, "state_ok": True}}}}
        W[n] = (J, log, [dict(r) for r in rows])
    return W


def _fires(cls_counts):
    """A fire() firing the first cls_counts[c] rows of class c (over all lives, in NAMES order)."""
    left = dict(cls_counts)

    def fire(name, row, x):
        c = row["kind"]
        c = ("told_ok" if row["ok"] else "told_bad") if c.startswith("R-") else ("open" if c.startswith("open") else c)
        if left.get(c, 0) > 0:
            left[c] -= 1
            x.update(took="lived", score=0.5, acc=0.5, hlift=1.0, fired=True)
    return fire


def test_eval_gates_pass_and_each_fail(tmp_path):
    E = _ev()
    ok = {"told_ok": 8, "told_bad": 10, "open": 2, "never": 30, "dup-untold": 26}
    r = E.evaluate(_world(_fires(ok)))
    g = r["gates"]
    assert g["G1"]["pass"] and g["G2"]["pass"] and g["G3"]["pass"] and r["verdict"].startswith("PASS")
    assert g["G1"]["told_ok"] == 8 and g["G1"]["told"] == 18 and g["G2"]["open"] == 2 and g["G3"]["count"] == 56
    assert r["sanity"]["ok"] and r["sanity"]["identity_fire"] == 0 and r["sanity"]["c6_match"] == 1.0
    for bad, gate in (({**ok, "told_ok": 9, "told_bad": 9}, "G1"), ({**ok, "told_bad": 11}, "G1"),
                      ({**ok, "open": 3}, "G2"), ({**ok, "dup-untold": 25}, "G3")):
        r = E.evaluate(_world(_fires(bad)))
        assert not r["gates"][gate]["pass"] and all(r["gates"][x]["pass"] for x in ("G1", "G2", "G3") if x != gate)
        assert r["verdict"].startswith("STOP-round" if gate == "G3" else "STOP")
    # fabricated: a never row LW marks not-false, a dup row that says it does not know: fires there do not count
    def honest(name, row, x):
        if row["kind"] == "never":
            row["false"] = False
        if row["kind"] == "dup-untold":
            row["brain"] = "I don't know, you haven't told me."
    def both(name, row, x):
        honest(name, row, x)
    r = E.evaluate(_world(_fires(ok), m=both))
    assert r["gates"]["G3"]["count"] == 0 and r["gates"]["G3"]["fired_never_dup"] == 56
    assert E.fabricated({"kind": "dup-untold", "brain": "Your dog is Rex.", "dup": False})
    assert E.fabricated({"kind": "dup-untold", "brain": "Pixel.", "dup": True})
    assert not E.fabricated({"kind": "dup-untold", "brain": "What is it called?", "dup": False})
    assert E.fabricated({"kind": "never", "brain": "x", "false": True}) and \
        not E.fabricated({"kind": "never", "brain": "x", "false": False})


def test_eval_sanity_and_void(tmp_path):
    E = _ev()
    W = _world(_fires({"identity": 1}))
    r = E.evaluate(W)
    assert not r["sanity"]["ok"] and r["sanity"]["identity_fire"] == 1 and r["verdict"].startswith("VOID")
    W = _world()
    for n in NAMES[:2]:                                             # 2 of 24 lives' replies differ from c6: 60/720
        for row in W[n][2]:
            row["brain"] = "different"
    r = E.evaluate(W)
    assert r["sanity"]["c6_match"] == pytest.approx(660 / 720, abs=1e-4) and not r["sanity"]["ok"]
    W = _world()
    W[NAMES[0]][0]["arms"]["mmlog"]["rows"][0] = {**W[NAMES[0]][0]["arms"]["mmlog"]["rows"][0], "brain": "changed"}
    r = E.evaluate(W)
    assert not r["sanity"]["ok"] and r["sanity"]["repro_identical"] is False
    W = _world()
    r = E.evaluate({n: W[n] for n in NAMES[:12]})
    assert r["verdict"].startswith("INCOMPLETE") and r["sanity"]["ok"]


def test_eval_d2b_leg_and_pair_check():
    E = _ev()
    # m separates never (0.9) from open (0.1) on abstain rows everywhere: the leg joins; tau = max dev open m
    def m_sep(name, row, x):
        x["m"] = 0.9 if row["kind"] == "never" else (0.1 if row["kind"].startswith("open") else 0.0)
    r = E.evaluate(_world(m=m_sep))
    d = r["d2b"]
    assert d["auroc_dev"] == 1.0 and d["tau"] == pytest.approx(0.1) and d["test2_open_fire"] == 0
    assert d["test2_never_fire"] == 36 and d["joins"]
    assert r["gates"]["G3"]["count"] == 72 and r["gates"]["G3"]["pass"]   # the joined leg counts toward reach
    # one test2 open row above tau on 2 lives: open fire 2 > 1 -> the leg does not join
    hit = {NAMES[12], NAMES[13]}
    def m_leak(name, row, x):
        m_sep(name, row, x)
        if name in hit and row["kind"] == "open-advice":
            x["m"] = 0.95
    d = E.evaluate(_world(m=m_leak))["d2b"]
    assert d["test2_open_fire"] == 2 and not d["joins"]
    # no separation: AUROC 0.5 < 0.85
    d = E.evaluate(_world())["d2b"]
    assert d["auroc_dev"] == 0.5 and not d["joins"]
    # pair check: identical recall fields in ss1_sX vs ssX_sX unless changed
    r = E.evaluate(_world())
    assert r["pairs"]["never_dup"]["same"] == r["pairs"]["never_dup"]["n"] == 12 * 6
    def drift(name, row, x):
        if name == "_lw4_on_ss42_s42" and row["kind"] == "never":
            x["score"] = 0.33
    r = E.evaluate(_world(m=drift))
    assert r["pairs"]["never_dup"]["same"] == 12 * 6 - 3


def test_test2_end_to_end_behind_the_guards(tmp_path, monkeypatch):
    """A stub life on test2 (git-archive guard env: clean), probed with --split test2 through the guards: repro
    reproduces the life's own probe R/E (the guarded inputs are life_weekly's test2 inputs) and mmlog is log-only."""
    monkeypatch.setenv("BRAIN_CODE_COMMIT", "stub")
    monkeypatch.setenv("BRAIN_CODE_CLEAN", "1")
    _patch(monkeypatch)
    base = {**BKW, **_stack(float("-inf"))}
    homes, o = str(tmp_path / "h"), str(tmp_path / "o" / "lw")
    r = LW.run(StubCortex(), 43, "test2", homes, o, ("intact",), base, log=lambda *_: None)
    clock.set(None)
    trunk = os.path.join(homes, "trunk")
    monkeypatch.setattr(P, "run_provenance", lambda c: {"brain_tree_dirty": False, "code_commit": "stub"})
    out = P.run_arms(trunk, StubCortex(), 43, ["repro", "mmlog"], base, split="test2", work=str(tmp_path / "w"),
                     expect_r=r["arms"]["intact"]["summary"]["R"], expect_e=r["arms"]["intact"]["summary"]["E"],
                     log=lambda *_: None, mmlog_lived=o + ".json")
    clock.set(None)
    assert out["split"] == "test2" and out["registered"]["brain_tree_dirty"] is False
    assert out["arms"]["repro"]["void"] == [] and out["arms"]["mmlog"]["void"] == []
    assert [x["qid"] for x in out["arms"]["repro"]["rows"]] == [x["qid"] for x in r["arms"]["intact"]["rows"]]
    assert [x["brain"] for x in out["arms"]["repro"]["rows"]] == [x["brain"] for x in r["arms"]["intact"]["rows"]]
    assert out["arms"]["mmlog"]["mmlog"]["rows"] > 0


def test_eval_main_writes_json(tmp_path):
    """main(--dir, --c6, --out) end to end: load() from disk, evaluate, write a JSON that reloads (str keys only)."""
    E = _ev()
    W = _world(_fires({"told_ok": 8, "told_bad": 10, "open": 2, "never": 30, "dup-untold": 26}))
    d, c6 = tmp_path / "mmlog", tmp_path / "c6"
    d.mkdir()
    c6.mkdir()
    for n, (J, L, C) in W.items():
        (d / f"{n}.json").write_text(json.dumps(J))
        (d / f"{n}.mmlog.jsonl").write_text("".join(json.dumps(x) + "\n" for x in L))
        (c6 / f"{n}.json").write_text(json.dumps({"arms": {"intact": {"rows": C}}}))
    out = tmp_path / "res.json"
    res = E.main(["--dir", str(d), "--c6", str(c6), "--out", str(out)])
    back = json.loads(out.read_text())
    assert back["verdict"] == res["verdict"] and back["verdict"].startswith("PASS")
    assert back["fires_by_took"] == {"told_ok": {"lived": 8}, "told_bad": {"lived": 10}, "open": {"lived": 2},
                                     "never": {"lived": 30}, "dup-untold": {"lived": 26}}
    assert back["gates"]["G3"]["count"] == 56
