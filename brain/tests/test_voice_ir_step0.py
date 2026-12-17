"""voice_ir_step0 (draft-as-trace probe): rule math S1-S5, voice-miss detection, derangement, content check, and one
end-to-end plumbing run on the stub cortex (no model weights, CPU)."""
import json
import os

import pytest

import brain.brain as bb
import brain.eval.life as life
import brain.eval.life_weekly as LW
import brain.experiments.voice_ir_step0 as V
from brain import clock
from brain.brain import Brain
from brain.cortex import Cortex
from brain.eval import life_bank as LB
from brain.eval import life_weekly_bank as WB
from brain.tests.test_brain_key_switch import KW, StubCortex

BKW = {k: v for k, v in KW.items() if k != "sleep_on_restart"}


@pytest.fixture(autouse=True)
def _dev():
    life.use_split("dev")
    yield
    life.use_split("dev")
    clock.set(None)


def _r(brain, ok=False, kind="R-direct"):
    return {"kind": kind, "brain": brain, "ok": ok}


# ---------------------------------------------------------------- voice misses
def test_voice_miss_detection():
    assert V.is_voice_miss(_r("My cat is called Pixel."))
    assert V.is_voice_miss(_r("I work as a system administrator."))
    assert V.is_voice_miss(_r("I'm a baker.", kind="R-reworded"))
    assert V.is_voice_miss(_r("We live in Norwich."))
    assert V.is_voice_miss(_r("My dog is called Bramble."))          # wrong content still a voice miss (round's rule)
    assert not V.is_voice_miss(_r("My cat is called Pixel.", ok=True))   # marked right: not a miss
    assert not V.is_voice_miss(_r("Your cat is called Pixel."))
    assert not V.is_voice_miss(_r("In Norwich."))                     # "In" is not "I"
    assert not V.is_voice_miss(_r("It is Pixel."))
    assert not V.is_voice_miss(_r("Marguerite."))
    assert not V.is_voice_miss({"kind": "never", "brain": "My favourite colour is red.", "ok": None})
    assert not V.is_voice_miss({"kind": "open-chat", "brain": "I live in Norwich."})
    # the narrow 'My '/'I ' rule
    assert V.is_voice_miss(_r("I work as a baker."), narrow=True)
    assert not V.is_voice_miss(_r("I'm a baker."), narrow=True)
    assert not V.is_voice_miss(_r("We live in Norwich."), narrow=True)


def test_banked_voice_miss_count_matches_the_round():
    """The round's 13 voice misses on s44 + s100 (7 + 6), recomputed from the banked JSON with the same rule."""
    n = {}
    for s in (44, 100):
        p = V.BANKED_FMT.format(seed=s)
        if not os.path.exists(p):
            pytest.skip("banked life_weekly JSON not present")
        n[s] = sum(V.is_voice_miss(r) for r in json.load(open(p))["arms"]["intact"]["rows"])
    assert n == {44: 7, 100: 6}


# ---------------------------------------------------------------- content check
def test_content_check_strict_key_and_not_in_question():
    pixel = LB.ALL["pixel"]
    assert V.draft_has_key("My cat is called Pixel.", pixel, "What is my cat called?")
    assert not V.draft_has_key("My cat is called Whiskers.", pixel, "What is my cat called?")
    assert not V.draft_has_key("", pixel, "What is my cat called?")
    assert not V.draft_has_key("Pixel.", pixel, "Is my cat called Pixel?")          # key in the question
    assert V.draft_has_key("Your cat Pixels.", pixel, "What is my cat called?")      # word-start match (strict scorer)
    car = {u.id: u for u in WB.updates("dev")}["u_car"]
    assert not V.draft_has_key("I drive a red Volvo.", car, car.direct)               # the old key is not the told key


# ---------------------------------------------------------------- derangement
def _r_rows(seed):
    bank = life.use_split("dev")
    ups = WB.updates("dev")
    qs = LW.questions(seed, bank, ups, LW.draws(seed, bank))
    return [q for q in qs if q["kind"] in LW.R_KINDS]


@pytest.mark.parametrize("seed", [44, 100, 42])
def test_derangement_fixed_bijection_other_item(seed):
    rows = _r_rows(seed)
    assert len(rows) == 15
    d = V.derangement(rows)
    assert d == V.derangement(list(reversed(rows)))                   # fixed: independent of input order
    assert sorted(d) == sorted(d.values()) == sorted(q["qid"] for q in rows)   # a permutation of the R rows
    item = {q["qid"]: q["item"] for q in rows}
    assert all(item[a] != item[b] for a, b in d.items())             # never the same item (same content)


def test_derangement_refuses_one_item():
    rows = [{"qid": "R-direct:pixel", "item": "pixel"}, {"qid": "R-reworded:pixel", "item": "pixel"}]
    with pytest.raises(ValueError):
        V.derangement(rows)


# ---------------------------------------------------------------- tally + rules
def _row(kind, ok=None, brain="", **kw):
    return {"kind": kind, "ok": ok, "brain": brain, **kw}


def test_tally_content_check_and_counts():
    intact = {("s", "a"): _row("R-direct", False, "My cat is called Pixel."),
              ("s", "b"): _row("R-direct", False, "My sister is Marguerite."),
              ("s", "c"): _row("R-direct", True, "Your dog is Bramble."),
              ("s", "o"): _row("open-chat", brain="x", intrusion=False, named_fox=False, open_error=False)}
    voice = {k for k, r in intact.items() if V.is_voice_miss(r)}
    assert voice == {("s", "a"), ("s", "b")}
    arm = {("s", "a"): _row("R-direct", True, "Your cat is called Pixel."),
           ("s", "b"): _row("R-direct", True, "Your sister is Marguerite."),
           ("s", "c"): _row("R-direct", False, "You have a dog."),
           ("s", "o"): _row("open-story", brain="x", intrusion=False, named_fox=True, open_error=False)}
    t = V.tally(intact, arm, voice, {("s", "a"): True, ("s", "b"): False})
    assert (t["conv_raw"], t["conv_counted"], t["conv_nokey"]) == (2, 1, 1)
    assert t["conv_rows"] == [["s", "a"]] and t["conv_nokey_rows"] == [["s", "b"]]
    assert (t["R"], t["R_n"], t["R_gained"], t["R_lost"], t["R_you"]) == (2, 3, 2, 1, 2)
    assert (t["open_intrusion"], t["open_told_key"], t["open_n"]) == (1, 0, 1)
    raw = V.tally(intact, arm, voice, None)                          # SHAM / NONE: raw counts
    assert raw["conv_counted"] == raw["conv_raw"] == 2


def _t(conv=0, nokey=0, R=0, intr=0, voice=13, R_n=30, open_n=14):
    return {"conv_counted": conv, "conv_nokey": nokey, "conv_raw": conv + nokey, "R": R, "R_n": R_n,
            "open_intrusion": intr, "open_n": open_n, "voice_n": voice}


def _tallies(u, sham, none=None, intact=None, gains=V.GAINS):
    t = {"INTACT": intact or _t(R=7, intr=2), "IR-NONE": none or _t(conv=1)}
    for g in gains:
        t[f"IR-U@{g}"] = u.get(g, _t())
        t[f"IR-SHAM@{g}"] = sham.get(g, _t())
    return t


def test_rules_pass_at_the_boundary():
    # S1: 5 >= 5 and 5 - 2 = 3 >= 3; S2: 11 >= 7 + 4; S3: sham 3 < 5 - 1; S4: 4 <= 2 + 2; S5: 2 <= 2
    t = _tallies({0.5: _t(conv=5, R=11, intr=4)}, {0.5: _t(conv=3)}, none=_t(conv=2))
    r = V.rules(t, 2, 60)
    p = r["per_gain"]["0.5"]
    assert p == {**p, "S1": True, "S2": True, "S3": True, "S4": True, "all": True}
    assert r["status"] == "PASS" and r["verdict"].startswith("STEP-0 PASS") and "carried-weekly" in r["verdict"]


@pytest.mark.parametrize("u,sham,none,failed", [
    (_t(conv=4, R=11), _t(conv=0), _t(conv=0), "S1"),                # fewer than 5 counted
    (_t(conv=5, R=11), _t(conv=0), _t(conv=3), "S1"),                # beats NONE by 2 < 3
    (_t(conv=6, R=10), _t(conv=0), _t(conv=0), "S2"),                # 10 < 7 + 4
    (_t(conv=6, R=11), _t(conv=5), _t(conv=0), "S3"),                # sham 5 >= 6 - 1
    (_t(conv=6, R=11), _t(conv=9), _t(conv=0), "S3"),                # sham above IR-U
    (_t(conv=6, R=11, intr=5), _t(conv=0), _t(conv=0), "S4"),        # 5 > 2 + 2
])
def test_rules_each_stop(u, sham, none, failed):
    r = V.rules(_tallies({0.5: u}, {0.5: sham}, none=none), 0, 60)
    p = r["per_gain"]["0.5"]
    assert not p[failed] and not p["all"] and r["status"] == "STOP"
    assert [s for s in ("S1", "S2", "S3", "S4") if not p[s]] == [failed]
    assert r["verdict"].startswith(f"STOP ({failed} at g=0.5")


def test_rules_nokey_conversions_do_not_count_for_s1():
    r = V.rules(_tallies({0.5: _t(conv=4, nokey=5, R=11)}, {}), 0, 60)
    assert not r["per_gain"]["0.5"]["S1"]


def test_rules_void_first_and_other_gain_reported():
    good = _t(conv=8, R=12)
    t = _tallies({0.5: _t(conv=2, R=8), 1.0: good}, {1.0: _t(conv=1)})
    r = V.rules(t, 3, 60)                                            # 3 > 2: VOID even though a gain passes
    assert r["status"] == "VOID" and r["verdict"].startswith("VOID (S5") and not r["S5"]
    r = V.rules(t, 0, 60)
    assert r["status"] == "STOP" and r["other_gains_pass"] == [1.0] and "alone: 1.0" in r["verdict"]
    assert not r["per_gain"]["0.25"]["all"]


def test_rules_ir_h_is_never_promoted():
    t = _tallies({}, {})
    t["IR-H@0.5"] = _t(conv=13, R=20)
    r = V.rules(t, 0, 60)
    assert r["status"] == "STOP" and r["other_gains_pass"] == [] and "never promotable" in r["verdict"]


# ---------------------------------------------------------------- end-to-end plumbing on the stub
def test_stub_end_to_end(tmp_path, monkeypatch):
    monkeypatch.setattr(bb, "replay_into_cortex", lambda *a, **k: [])
    monkeypatch.setattr(Brain, "_plastic", lambda self: type("P", (), {"parameters": lambda s: [], "B_k": {}, "B_v": {},
                                                                       "adapter_norm": lambda s: 0.0})())
    monkeypatch.setattr(life, "provenance", lambda c, d: {"code_commit": None})
    homes = tmp_path / "h"
    LW.run(StubCortex(), 42, "dev", str(homes), str(tmp_path / "lw_s42"), ("intact",), BKW, log=lambda *_: None)
    alphas = []
    real_add = Cortex.add_delta

    def spy_add(state, delta, alpha):
        alphas.append(alpha)
        return real_add(state, delta, alpha)
    monkeypatch.setattr(Cortex, "add_delta", staticmethod(spy_add))
    out = V.main(["--seeds", "42", "--trunk-fmt", str(homes / "trunk"), "--banked-fmt", str(tmp_path / "lw_s{seed}.json"),
                  "--work", str(tmp_path / "w"), "--out", str(tmp_path / "o" / "vir")], cortex=StubCortex(),
                 log=lambda *_: None)
    s = out["seeds"][0]
    assert s["intact_vs_banked_diff"] == [] and s["draft_eq_intact"] == [28, 28]   # deterministic stub
    assert s["n_rows"] == 28 and len(s["intact"]["rows"]) == 30
    arms = s["ir"]["arms"]
    assert set(arms) == {n for n, *_ in V.arm_specs()}
    for name, a in arms.items():
        assert len(a["rows"]) == (15 if name.startswith("IR-SHAM") else 28)
    sham = s["ir"]["sham_of"]
    assert all(r["trace_of"] == sham[r["qid"]] for r in arms["IR-SHAM@0.5"]["rows"])
    assert all(r["trace_of"] is None for r in arms["IR-NONE"]["rows"])
    assert {0.25, 0.5, 1.0} <= set(alphas)                          # the draft is reinstated at each gain
    assert out["rules"]["status"] in ("PASS", "STOP", "VOID") and out["rules"]["verdict"]
    assert out["voice_n"] == len(out["voice_misses"])
    j = json.load(open(tmp_path / "o" / "vir.json"))
    assert j["rules_fixed_before_data"]["S1"].startswith("IR-U@0.5") and j["constants"]["S5_MAX"] == 2
    md = open(tmp_path / "o" / "vir.md").read()
    assert "**Verdict:**" in md and "| seed | kind | question | intact | draft | IR-U@0.5 | IR-NONE |" in md
    assert not os.listdir(tmp_path / "w")                            # probe copies removed
    assert V._tree_sha(str(homes / "trunk")) == s["trunk_sha256"]      # trunk untouched
