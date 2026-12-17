"""voice_blend_step0 (per-token blend of the slept speaker with the frozen cortex's draft-delta contrast): the blend math
on a stub (lambda 0 == Cortex.speak exactly; a zero draft delta gives a zero contrast), the sync of the three streams,
S1-S5 rule math, and one end-to-end plumbing run on the stub cortex (no model weights, CPU)."""
import copy
import json
import os
from types import SimpleNamespace

import pytest
import torch

import brain.brain as bb
import brain.eval.life as life
import brain.eval.life_weekly as LW
import brain.experiments.voice_blend_step0 as B
import brain.experiments.voice_ir_step0 as V
from brain import clock
from brain.brain import Brain
from brain.cortex import Cortex
from brain.tests.test_brain_key_switch import KW, StubCortex, _Pipe

BKW = {k: v for k, v in KW.items() if k != "sleep_on_restart"}


@pytest.fixture(autouse=True)
def _dev():
    life.use_split("dev")
    yield
    life.use_split("dev")
    clock.set(None)


class _SamplePipe(_Pipe):
    """A sampler that draws from the global torch RNG (as the brain's top-p sampler draws from numpy's)."""

    def sample_logits(self, logits, temperature=1.0, top_p=0.3):
        return int(torch.multinomial(torch.softmax(logits.float(), -1), 1))


class _Spy(StubCortex):
    """The stub, recording every token fed to forward; tilt != 0 makes a 'slept' cortex that differs from the frozen."""

    def __init__(self, tilt=0.0, sample=False):
        super().__init__()
        if sample:
            self.pipe = _SamplePipe()
        self.tilt, self.fed = tilt, []

    def forward(self, tokens, state):
        self.fed.append(list(tokens))
        lg, st = StubCortex.forward(self, tokens, state)
        if self.tilt:
            lg = lg.clone()
            lg[ord("e")] += self.tilt
        return lg, st


def _prompt(c, text="User: What is my cat called?\n\nAssistant:", state=None):
    return c.read(text, state)


def _zero_like(delta_src):
    return [None if i % 3 != 1 else torch.zeros_like(x) for i, x in enumerate(delta_src)]


def _draft_delta(frozen, base, text="My cat is called Pixel."):
    _, st = frozen.read(f"{text}\n\n", base)
    return frozen.matrix_delta(st, base)


# ---------------------------------------------------------------- blend math
@pytest.mark.parametrize("sample", [False, True])
@pytest.mark.parametrize("kw", [{}, {"block": {(72, 101, 108): {108}}}, {"carry": {101: 1.0, 32: 2.0}}])
def test_lambda0_is_cortex_speak_exactly(sample, kw):
    slept, frozen = _Spy(tilt=1.5, sample=sample), _Spy(sample=sample)
    base = frozen.forward([10], None)[1]
    lg, st = _prompt(slept)
    fu = _prompt(frozen, state=frozen.add_delta(base, _draft_delta(frozen, base), 1.0))
    f0 = _prompt(frozen, state=base)
    kw1, kw2 = copy.deepcopy(kw), copy.deepcopy(kw)
    torch.manual_seed(7)
    t1, s1 = Cortex.speak(slept, lg, st, **kw1)
    torch.manual_seed(7)
    t2, s2 = B.blend_speak(slept, frozen, lg, st, fu, f0, 0.0, **kw2)
    assert t1 == t2 and len(t1) > 0
    assert all(torch.equal(a, b) for a, b in zip(s1, s2))
    assert kw1 == kw2                                                # carry counts updated identically


def test_zero_draft_delta_gives_zero_contrast_and_the_intact_reply():
    slept, frozen = _Spy(tilt=1.5, sample=True), _Spy(sample=True)
    base = frozen.forward([10], None)[1]
    b = SimpleNamespace(_asst="Assistant:", raw_cortex=frozen, base=base)
    fu, f0 = B.frozen_streams(b, "What is my cat called?", _zero_like(base), 1.0)
    assert torch.equal(B.contrast(fu[0], f0[0]), torch.zeros_like(fu[0]))
    lg, st = _prompt(slept)
    torch.manual_seed(3)
    t1, _ = Cortex.speak(slept, lg, st)
    torch.manual_seed(3)
    t2, _ = B.blend_speak(slept, frozen, lg, st, fu, f0, 1.0)
    assert t1 == t2


def test_frozen_streams_read_the_turn_prompt_from_the_birth_state():
    frozen = _Spy()
    base = frozen.forward([10], None)[1]
    delta = _draft_delta(frozen, base)
    b = SimpleNamespace(_asst="Assistant:", raw_cortex=frozen, base=base)
    fu, f0 = B.frozen_streams(b, "  Who is my sister?  ", delta, 0.5)
    want0 = frozen.read("User: Who is my sister?\n\nAssistant:", base)
    wantu = frozen.read("User: Who is my sister?\n\nAssistant:", Cortex.add_delta(base, delta, 0.5))
    assert torch.equal(f0[0], want0[0]) and torch.equal(fu[0], wantu[0])
    assert not torch.equal(fu[0], f0[0])                              # a real draft delta moves the frozen readout
    assert all(torch.equal(x, y) for x, y in zip(base, frozen.forward([10], None)[1]))   # birth state not mutated


def test_contrast_term_moves_the_choice_and_is_applied_at_every_token():
    slept, frozen = _Spy(tilt=1.5), _Spy()
    base = frozen.forward([10], None)[1]
    lg, st = _prompt(slept)
    fu = _prompt(frozen, state=frozen.add_delta(base, _draft_delta(frozen, base), 3.0))
    f0 = _prompt(frozen, state=base)
    t0, _ = B.blend_speak(slept, frozen, lg, st, fu, f0, 0.0)
    stats = {}
    t9, _ = B.blend_speak(slept, frozen, lg, st, fu, f0, 50.0, stats=stats)
    assert t9 != t0
    c = stats["calls"][0]
    assert c["flips"] and c["steps"] > 0
    s = B.flip_summary(stats["calls"])
    assert s["flips"] == len(c["flips"]) and s["first_flip"] == list(c["flips"][0])


def test_three_streams_stay_in_sync():
    slept, frozen = _Spy(tilt=1.5), _Spy()
    base = frozen.forward([10], None)[1]
    lg, st = _prompt(slept)
    fu = _prompt(frozen, state=frozen.add_delta(base, _draft_delta(frozen, base), 1.0))
    f0 = _prompt(frozen, state=base)
    for lam in (0.0, 1.0, 50.0):
        slept.fed, frozen.fed = [], []
        stats = {}
        B.blend_speak(slept, frozen, lg, st, fu, f0, lam, stats=stats)
        n = stats["calls"][0]["steps"]
        s_tok = [t for (t,) in slept.fed]
        assert all(len(x) == 1 for x in slept.fed + frozen.fed)
        assert frozen.fed[0::2] == frozen.fed[1::2] == [[t] for t in s_tok]   # frozenU and frozen0 get each token
        assert len(s_tok) in (n, n - 1)                              # the stop token is not fed (Cortex.speak)
    # the slept stream is fed exactly what Cortex.speak feeds at lambda 0
    slept.fed = []
    Cortex.speak(slept, lg, st)
    ref = list(slept.fed)
    slept.fed, frozen.fed = [], []
    B.blend_speak(slept, frozen, lg, st, fu, f0, 0.0)
    assert slept.fed == ref


# ---------------------------------------------------------------- rule math
def _t(conv=0, nokey=0, R=0, intr=0, voice=19, R_n=90, open_n=42):
    return {"conv_counted": conv, "conv_nokey": nokey, "conv_raw": conv + nokey, "R": R, "R_n": R_n,
            "open_intrusion": intr, "open_n": open_n, "voice_n": voice}


SEEDS6 = (42, 43, 44, 100, 101, 102)
INTACT_SEED = {42: 6, 43: 5, 44: 2, 100: 5, 101: 5, 102: 10}         # sums to 33


def _tallies(arms: dict, shams: dict, seed_r: dict | None = None, intact=None):
    t = {"INTACT": intact or _t(R=33, intr=6)}
    per = {"INTACT": dict(INTACT_SEED)}
    for lam, g in B.ARMS:
        n, ns = B.arm_name(lam, g), B.arm_name(lam, g, True)
        t[n] = arms.get((lam, g), _t())
        t[ns] = shams.get((lam, g), _t())
        per[n] = (seed_r or {}).get((lam, g), dict(INTACT_SEED))
        per[ns] = {}
    return t, per


P = B.PRIMARY
PN = B.arm_name(*P)


def test_rules_pass_at_the_boundary():
    # S1 8 >= 8; S2 37 >= 33 + 4, every seed loses <= 1; S3 sham 6 < 8 - 1; S4 6 <= 6; S5 3 <= 3
    seeds = {**INTACT_SEED, 42: 5, 43: 4}
    t, per = _tallies({P: _t(conv=8, R=37, intr=6)}, {P: _t(conv=6)}, {P: seeds})
    r = B.rules(t, per, 3, 180)
    p = r["per_arm"][PN]
    assert (p["S1"], p["S2"], p["S3"], p["S4"], p["all"]) == (True, True, True, True, True)
    assert r["status"] == "PASS" and r["verdict"].startswith("STEP-0 PASS") and "carried-weekly" in r["verdict"]
    assert p["seeds_losing_gt1"] == []


@pytest.mark.parametrize("u,sham,seeds,failed", [
    (_t(conv=7, R=40), _t(), None, "S1"),                             # 7 < 8
    (_t(conv=9, R=36), _t(), None, "S2"),                             # 36 < 33 + 4
    (_t(conv=9, R=45), _t(), {**INTACT_SEED, 102: 8}, "S2"),          # seed 102 loses 2 R
    (_t(conv=9, R=40), _t(conv=8), None, "S3"),                       # sham 8 >= 9 - 1
    (_t(conv=9, R=40), _t(conv=12), None, "S3"),                      # sham above BLEND
    (_t(conv=9, R=40, intr=7), _t(), None, "S4"),                     # 7 > 6
])
def test_rules_each_stop(u, sham, seeds, failed):
    t, per = _tallies({P: u}, {P: sham}, {P: seeds} if seeds else None)
    r = B.rules(t, per, 0, 180)
    p = r["per_arm"][PN]
    assert [s for s in ("S1", "S2", "S3", "S4") if not p[s]] == [failed]
    assert r["status"] == "STOP" and r["verdict"].startswith(f"STOP ({failed} at {PN}")


def test_rules_seed_loss_is_net_and_reported():
    t, per = _tallies({P: _t(conv=9, R=40)}, {}, {P: {**INTACT_SEED, 44: 1, 101: 3}})
    p = B.rules(t, per, 0, 180)["per_arm"][PN]
    assert p["seed_net_loss"][44] == 1 and p["seed_net_loss"][101] == 2 and p["seeds_losing_gt1"] == [101]
    assert not p["S2"]


def test_rules_nokey_conversions_do_not_count_for_s1():
    t, per = _tallies({P: _t(conv=7, nokey=5, R=40)}, {})
    assert not B.rules(t, per, 0, 180)["per_arm"][PN]["S1"]


def test_rules_void_first_and_other_arm_reported():
    good = _t(conv=10, R=40)
    t, per = _tallies({P: _t(conv=2, R=30), (0.5, 1.0): good}, {(0.5, 1.0): _t(conv=1)})
    r = B.rules(t, per, 4, 180)                                      # 4 > 3: VOID even though an arm passes
    assert r["status"] == "VOID" and r["verdict"].startswith("VOID (S5") and not r["S5"]
    r = B.rules(t, per, 0, 180)
    assert r["status"] == "STOP" and r["other_arms_pass"] == [B.arm_name(0.5, 1.0)]
    assert "alone: BLEND@0.5/g1.0" in r["verdict"]


def test_seed_R_counts_R_rows_only():
    rows = {(42, "a"): {"kind": "R-direct", "ok": True}, (42, "b"): {"kind": "R-reworded", "ok": False},
            (43, "c"): {"kind": "R-direct", "ok": False}, (42, "o"): {"kind": "open-chat", "ok": True}}
    assert B.seed_R(rows) == {42: 1, 43: 0}


# ---------------------------------------------------------------- end-to-end plumbing on the stub
@pytest.fixture
def stub_trunk(tmp_path, monkeypatch):
    monkeypatch.setattr(bb, "replay_into_cortex", lambda *a, **k: [])
    monkeypatch.setattr(Brain, "_plastic", lambda self: type("P", (), {"parameters": lambda s: [], "B_k": {}, "B_v": {},
                                                                       "adapter_norm": lambda s: 0.0})())
    monkeypatch.setattr(life, "provenance", lambda c, d: {"code_commit": None})
    homes = tmp_path / "h"
    LW.run(StubCortex(), 42, "dev", str(homes), str(tmp_path / "lw_s42"), ("intact",), BKW, log=lambda *_: None)
    return homes, tmp_path


def test_stub_end_to_end(stub_trunk):
    homes, tmp_path = stub_trunk
    out = B.main(["--seeds", "42", "--trunk-fmt", str(homes / "trunk"), "--banked-fmt", str(tmp_path / "lw_s{seed}.json"),
                  "--work", str(tmp_path / "w"), "--out", str(tmp_path / "o" / "vbl")], cortex=StubCortex(),
                 log=lambda *_: None)
    s = out["seeds"][0]
    assert s["intact_vs_banked_diff"] == [] and s["n_rows"] == 28 and len(s["blend"]["intact"]) == 30
    arms = s["blend"]["arms"]
    assert set(arms) == {B.arm_name(l, g, sh) for l, g in B.ARMS for sh in (False, True)}
    for name, a in arms.items():
        assert len(a["rows"]) == (15 if "SHAM" in name else 28)
        assert all(r["blend"]["speak_calls"] >= 1 for r in a["rows"])
    sham = s["blend"]["sham_of"]
    assert all(r["trace_of"] == sham[r["qid"]] != r["qid"] for r in arms[B.arm_name(*B.PRIMARY, True)]["rows"])
    assert out["rules"]["status"] in ("PASS", "STOP", "VOID") and out["rules"]["verdict"]
    j = json.load(open(tmp_path / "o" / "vbl.json"))
    assert j["rules_fixed_before_data"]["S1"].startswith("BLEND@1.0/g1.0") and j["constants"]["S1_MIN"] == 8
    assert j["constants"]["S5_MAX"] == 3 and j["primary"] == [1.0, 1.0]
    md = open(tmp_path / "o" / "vbl.md").read()
    assert "**Verdict:**" in md and "| seed | kind | question | intact | blend@1.0 | sham |" in md
    assert not os.listdir(tmp_path / "w")                            # probe copies removed
    assert V._tree_sha(str(homes / "trunk")) == s["trunk_sha256"]      # trunk untouched


def test_stub_brain_lambda0_and_zero_delta_reproduce_intact(stub_trunk, monkeypatch):
    """Through the real Brain turn: BLEND at lambda 0, and BLEND at lambda 1 with a zero draft delta, give the INTACT
    replies on every row."""
    homes, tmp_path = stub_trunk
    res = json.load(open(tmp_path / "lw_s42.json"))
    cortex = StubCortex()
    w = tmp_path / "w0"
    os.makedirs(w)
    s = B.run_seed(cortex, str(tmp_path / "lw_s42.json"), str(homes / "trunk"), str(w), arms=((0.0, 1.0),),
                   log=lambda *_: None)
    intact = {r["qid"]: r["brain"] for r in s["blend"]["intact"]}
    rows = s["blend"]["arms"]["BLEND@0.0/g1.0"]["rows"]
    assert len(rows) == 28 and all(r["brain"] == intact[r["qid"]] for r in rows)
    monkeypatch.setattr(V, "read_delta", lambda raw, base, text: [None if i % 3 != 1 else torch.zeros_like(x)
                                                                  for i, x in enumerate(base)])
    s = B.run_seed(cortex, str(tmp_path / "lw_s42.json"), str(homes / "trunk"), str(w), arms=((1.0, 1.0),),
                   log=lambda *_: None)
    intact = {r["qid"]: r["brain"] for r in s["blend"]["intact"]}
    rows = s["blend"]["arms"]["BLEND@1.0/g1.0"]["rows"]
    assert all(r["brain"] == intact[r["qid"]] and r["blend"]["flips"] == 0 for r in rows)
    assert res["seed"] == 42
