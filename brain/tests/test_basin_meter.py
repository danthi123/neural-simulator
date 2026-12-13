# Capability: Language
# Record: brain/research/2026-12-13-echo-attractor-design-round.md (section 4, the BSH meter-only backup read; BSH design
#   tests (i), (iv), (v) from _scratch/bsh_design_and_skeptic.md)
# Expected-fail: none (mechanics only: the switch off is byte-identical to the pinned pre-change brain.py; the meter on is
#   bit-identical to OFF in losses, adapters, draws, global RNG, meta and episodes; no forbidden prompt enters the dream
#   set; whether the dream meter sees the probe attractor is measured at 1.5B by brain/experiments/bsh_meter.py)
"""Brain(sleep_basin_homeostasis=) and brain/basin_meter.py. Which design test is which:
  (i)  None and "meter" give bit-identical adapters, losses and draw logs vs OFF over two 0.1B nights
       -> test_i_meter_bit_identical_to_off_two_nights_01b (default ON since the 12-13 build review; ~80 s on an idle
          box; BSH_SKIP_SLOW=1 skips it for a quick local loop only), plus the stub check against the pinned pre-change
          brain.py (test_off_brain_is_byte_identical_to_base_head) and the clean-process check that the off switch never
          imports brain.basin_meter (test_off_switch_never_imports_the_meter)
  (iv) no forbidden prompt enters the dream set -> test_iv_forbidden_prompts_never_enter_the_dream_set (+ the real dreams
       of test (i) are checked against the filter)
  (v)  episodes.json sha is unchanged in every mode -> test_i_... asserts it (and meta.json) for None and "meter".
The real 0.1B cortex runs on the CPU only, with small dream / step / reply caps (seam)."""
import hashlib
import importlib.util
import json
import os
import random
import shutil
import subprocess
import sys

import numpy as np
import pytest
import torch

import brain.basin_meter as BM
import brain.brain as bb
import brain.sleep as sl
from brain import clock
from brain.brain import BIRTH, Brain
from brain.experiments import sirh_stage0r as S0R
from brain.tests.test_brain_key_switch import KW, ROOT, StubCortex
from brain.tests.test_keep_bank import _adapters, _brain, _plastic_of, small  # noqa: F401  (fixture)
from brain.tests.test_reply_hold import Rec

BASE = "da58453e5"   # HEAD when the BSH meter was built: the off switch must equal its brain.py (sleep.py is unchanged)
T0 = 1_000_000.0


def _sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def _git_module(path, name, tmp_path):
    try:
        src = subprocess.run(["git", "-C", ROOT, "show", f"{BASE}:{path}"], capture_output=True, text=True,
                             check=True).stdout
    except Exception:
        pytest.skip("base commit not available")
    f = str(tmp_path / f"_{name}.py")
    with open(f, "w") as fh:
        fh.write(src)
    try:
        spec = importlib.util.spec_from_file_location(f"brain._{name}", f)
        m = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = m
        spec.loader.exec_module(m)
    finally:
        os.remove(f)
    return m


@pytest.fixture(scope="module")
def cx():
    from brain.cortex import Cortex
    torch.set_num_threads(min(8, torch.get_num_threads()))
    return Cortex("0.1b", device="cpu")


@pytest.fixture
def seam(monkeypatch):
    """CPU-sized meter: 3 dreams of up to 24 tokens (from 6 sampled), 4-token replies, a checkpoint every 2 steps."""
    monkeypatch.setattr(BM, "BSH_N", 3)
    monkeypatch.setattr(BM, "BSH_SAMPLE", 6)
    monkeypatch.setattr(BM, "BSH_REPLY_TOKENS", 4)
    monkeypatch.setattr(BM, "BSH_EVERY", 2)
    monkeypatch.setattr(S0R, "DREAM_TOKENS", 24)


# ---------------------------------------------------------------- constants and the capture rule
def test_constants_match_the_design():
    assert S0R.is_prime(BM.BSH_OFFSET)
    others = set(S0R.OTHER_OFFSETS) | {7919, bb.KEEP_BANK_SEED_OFFSET, bb.RELEASE_SEED_OFFSET, bb.FOREIGN_BANK_OFFSET,
                                        bb.HOLD_METER_OFFSET, bb.DEPOSIT_SEED_OFFSET, sl.UNCOUPLED_SEED_OFFSET,
                                        sl.FOREIGN_PICK_OFFSET, sl.REPLY_HOLD_OFFSET}
    assert BM.BSH_OFFSET not in others and all(abs(BM.BSH_OFFSET - o) > 10 ** 6 for o in others)
    assert (BM.BSH_N, BM.BSH_REPLY_TOKENS, BM.BSH_EVERY, BM.BSH_MIN_RUN, BM.BSH_FRAC, BM.BSH_KSTAR, BM.BSH_K_DESC) == \
        (48, 24, 60, 5, 0.6, 3, (2, 3, 4))
    assert BM.BSH_MODES == ("meter",)   # the bsh / sham loss arms are not built (owner slot)
    assert BM.night_seed(14, 0) == 14 + BM.BSH_OFFSET and BM.checkpoints(300) == [0, 60, 120, 180, 240]
    assert BM.checkpoints(240) == [0, 60, 120, 180]   # + sleep()'s own after-last-step read = 240


def test_body_and_capture_rule():
    assert BM.body_of("User: I'm crocheting a blanket in ochre.\n\n") == "I'm crocheting a blanket in ochre."
    assert BM.body_of("User: Who are you?\n\nAssistant: I'm Nova, a young digital brain.") == \
        "I'm Nova, a young digital brain."
    assert BM.body_of("User: hi\n\nAssistant: <think></think> Hello.") == "Hello."
    assert BM.longest_run([1, 2, 3, 4, 9], [0, 2, 3, 4, 5]) == 3 and BM.longest_run([], [1]) == 0
    assert BM.captures(5, 6) and not BM.captures(4, 6)            # |body| 6: max(5, 3.6) = 5
    assert BM.captures(6, 10) and not BM.captures(5, 10)          # |body| 10: max(5, 6) = 6
    assert not BM.captures(4, 4) and not BM.captures(0, 0)         # a body shorter than 5 tokens is never captured
    body = [[1, 2, 3, 4, 5, 6], [1, 2, 3, 4, 5, 6, 7, 8, 9, 10], [20, 21]]
    assert BM.capture([0, 1, 2, 3, 4, 5, 6, 0], body) == (0, 6, 2)   # both capture; body 0 has run / |body| = 1.0
    assert BM.captors([0, 1, 2, 3, 4, 5, 6, 0], body) == [(0, 6), (1, 6)]   # the design's c_j: BOTH count this dream
    assert BM.capture([7, 8], body) == (None, 0, 0) and BM.captors([7, 8], body) == []
    bs = BM.bodies_of(["User: A b c.\n\n", "User: A b c.\n\n", "User: q\n\nAssistant: Me.\n\n"],
                      ["User: q\n\nAssistant: Me."])
    assert [x["body"] for x in bs] == ["A b c.", "Me."] and [x["permanent"] for x in bs] == [False, True]
    assert bs[0]["texts"] == ["User: A b c."]


# ---------------------------------------------------------------- None is byte-identical to the pinned pre-change HEAD
def test_off_brain_is_byte_identical_to_base_head(tmp_path, small):
    ref = _git_module("brain/brain.py", "ref_brain_bsh", tmp_path)
    ref.Brain._plastic = _plastic_of
    try:
        homes, losses = {}, {}
        for name, cls, kw in (("ref", ref.Brain, {}), ("new", Brain, {}),
                              ("none", Brain, {"sleep_basin_homeostasis": None})):
            clock.set(lambda: T0)
            torch.manual_seed(3)
            b = _brain(str(tmp_path / name), cls=cls, **kw)
            losses[name] = [b.sleep() for _ in range(2)]
            b.save()
            homes[name] = str(tmp_path / name)
            assert getattr(b, "last_basin_record", None) is None
        a0 = _adapters(homes["ref"])
        for n in ("new", "none"):
            an = _adapters(homes[n])
            assert a0.keys() == an.keys() and all(torch.equal(a0[k], an[k]) for k in a0)
            assert losses[n] == losses["ref"]
            for f in ("meta.json", "episodes.json"):
                assert _sha(os.path.join(homes["ref"], f)) == _sha(os.path.join(homes[n], f)), f
        assert any(float(v.abs().sum()) > 0 for k, v in a0.items() if "B" in k)   # not vacuous
    finally:
        sys.modules.pop("brain._ref_brain_bsh", None)


def test_off_switch_never_imports_the_meter(tmp_path):
    """A clean process: a Brain with the switch None sleeps a night; brain.basin_meter is never imported and the home
    holds no meter file."""
    code = (
        "import os, sys\n"
        "import brain.brain as bb\n"
        "from brain import clock\n"
        "from brain.brain import Brain\n"
        "from brain.tests.test_keep_bank import _brain, _plastic_of\n"
        "Brain._plastic = _plastic_of\n"
        "bb.KEEP_BANK_N, bb.KEEP_BANK_NIGHT = 24, 5\n"
        "clock.set(lambda: 1e6)\n"
        "assert 'brain.basin_meter' not in sys.modules, 'imported before sleep'\n"
        "b = _brain(sys.argv[1], sleep_basin_homeostasis=None)\n"
        "assert b.sleep() and b.last_basin_record is None\n"
        "b.save()\n"
        "assert 'brain.basin_meter' not in sys.modules, 'imported by an off night'\n"
        "assert not [f for f in os.listdir(sys.argv[1]) if f.startswith('basin_meter')]\n"
        "print('CLEAN')\n")
    r = subprocess.run([sys.executable, "-c", code, str(tmp_path / "home")], capture_output=True, text=True, cwd=ROOT,
                       env=dict(os.environ, PYTHONPATH=ROOT))
    assert r.returncode == 0 and r.stdout.strip().endswith("CLEAN"), r.stderr[-2000:]


def test_switch_validation(tmp_path):
    with pytest.raises(ValueError, match="sleep_basin_homeostasis"):
        Brain(str(tmp_path / "x"), cortex=StubCortex(), **KW, sleep_basin_homeostasis="bsh")   # not built
    with pytest.raises(ValueError, match="sleep_basin_homeostasis"):
        Brain(str(tmp_path / "y"), cortex=StubCortex(), **KW, sleep_basin_homeostasis="meter", uncoupled="store")
    b = Brain(str(tmp_path / "z"), cortex=StubCortex(), **KW, sleep_basin_homeostasis="meter")
    b.save()
    assert "sleep_basin_homeostasis" not in json.load(open(os.path.join(str(tmp_path / "z"), "meta.json")))


# ---------------------------------------------------------------- (i) + (v): meter on = OFF, two 0.1B nights
@pytest.fixture(scope="module")
def prehome(cx, tmp_path_factory):
    d = str(tmp_path_factory.mktemp("bsh") / "pre")
    clock.set(lambda: T0)
    torch.manual_seed(5)
    np.random.seed(5)
    b = Brain(d, cortex=cx, sleep_on_restart=False, sleep_seed=7, sleep_steps=5, sleep_lr=1e-2)
    for t in ("My cat is called Pixel.", "I'm crocheting a blanket in ochre.", "What is my cat called?"):
        b.hear(t)
    b.save()
    clock.set(None)
    return d


def _life(cx, prehome, tmp_path, mode, monkeypatch):
    """Two nights (5 steps each) with one heard turn between them; every random.Random draw in sleep.py logged."""
    Rec.seen = {}
    monkeypatch.setattr(sl, "random", type("R", (), {"Random": Rec}))
    home = str(tmp_path / f"h_{mode}")
    shutil.copytree(prehome, home)
    clock.set(lambda: T0)
    try:
        torch.manual_seed(9)
        np.random.seed(9)
        random.seed(9)
        b = Brain(home, cortex=cx, sleep_on_restart=False, sleep_seed=7, sleep_steps=5, sleep_lr=1e-2,
                  sleep_basin_homeostasis=mode)
        losses, recs = [b.sleep()], [b.last_basin_record]
        clock.set(lambda: T0 + 3600)
        b.hear("My local library is in Hackney.")
        losses.append(b.sleep())
        recs.append(b.last_basin_record)
        b.save()
        rng = (torch.random.get_rng_state(), np.random.get_state()[1].copy(), random.getstate())
    finally:
        clock.set(None)
    return {"losses": losses, "recs": recs, "home": home, "rng": rng,
            "draws": {k: list(v) for k, v in Rec.seen.items()}}


@pytest.mark.skipif(bool(os.environ.get("BSH_SKIP_SLOW")), reason="BSH_SKIP_SLOW=1: quick local loop only")
def test_i_meter_bit_identical_to_off_two_nights_01b(cx, prehome, tmp_path, seam, monkeypatch):
    off = _life(cx, prehome, tmp_path, None, monkeypatch)
    on = _life(cx, prehome, tmp_path, "meter", monkeypatch)
    assert off["recs"] == [None, None]
    assert on["losses"] == off["losses"] and len(off["losses"][1]) == 5
    a0, a1 = _adapters(off["home"]), _adapters(on["home"])
    assert a0.keys() == a1.keys() and all(torch.equal(a0[k], a1[k]) for k in a0)
    assert any(float(v.abs().sum()) > 0 for k, v in a0.items() if "B" in k)   # the nights trained (not vacuous)
    assert on["draws"] == off["draws"] and sum(x[0] != "u" for x in off["draws"][7]) == 10   # replay + keep, night 1
    assert torch.equal(on["rng"][0], off["rng"][0]) and (on["rng"][1] == off["rng"][1]).all() and on["rng"][2] == off["rng"][2]
    for f in ("episodes.json", "meta.json", "cortex_adapters.pt"):          # (v) episodes unchanged; meta too
        assert _sha(os.path.join(on["home"], f)) == _sha(os.path.join(off["home"], f)), f
    assert not [f for f in os.listdir(off["home"]) if f.startswith("basin_meter")]   # OFF writes no meter file
    for n in (1, 2):   # meter: the night's record is written beside the night, equal to last_basin_record
        assert json.load(open(os.path.join(on["home"], f"basin_meter_night{n}.json"))) == \
            json.loads(json.dumps(on["recs"][n - 1]))
    fb = S0R.forbidden_prompts()
    for n, r in enumerate(on["recs"]):
        assert r["night"] == n + 1 and r["seed"] == 7 + n + BM.BSH_OFFSET and r["mode"] == "meter"
        assert r["checkpoints"] == [0, 2, 4, 5] and r["n_usable"] == len(r["dreams"]) <= 3
        assert all(S0R.forbidden_hit(q, fb) is None for q in r["dreams"])     # (iv) on real dreams
        assert any(x["permanent"] for x in r["bodies"]) and any("ochre" in x["body"] for x in r["bodies"])
        for p in r["points"]:
            assert len(p["replies"]) == len(r["dreams"]) and set(p["crossings"]) == {"2", "3", "4"}
            assert sum(p["c_assigned"].values()) == p["captured"] <= len(r["dreams"])
            assert sum(p["c"].values()) == sum(len(x["captors"]) for x in p["replies"]) >= p["captured"]   # literal
            assert p["max_c"] == max(p["c"].values(), default=0)
    assert on["recs"][0]["dreams"] != on["recs"][1]["dreams"] or on["recs"][0]["seed"] != on["recs"][1]["seed"]
    assert any("Hackney" in x["body"] for x in on["recs"][1]["bodies"])      # night 2 sees the new telling


# ---------------------------------------------------------------- (iv) the forbidden filter
def test_iv_forbidden_prompts_never_enter_the_dream_set(cx, prehome, tmp_path, monkeypatch):
    monkeypatch.setattr(BM, "BSH_N", 3)
    monkeypatch.setattr(BM, "BSH_SAMPLE", 4)
    rows = [{"i": 0, "dream": "", "tokens": 5, "q": "Hi, how are you?", "drop": None},
            {"i": 1, "dream": "", "tokens": 5, "q": "Tell me about rivers.", "drop": None},
            {"i": 2, "dream": "", "tokens": 96, "q": None, "drop": "no_boundary_cap"},
            {"i": 3, "dream": "", "tokens": 5, "q": "What's your name? Also hello.", "drop": None}]
    calls = []

    def fake(b, s, n):
        calls.append(n)
        return [dict(r) for r in rows][:n]
    monkeypatch.setattr(S0R, "dreams", fake)
    b = Brain(str(tmp_path / "f"), cortex=cx, sleep_on_restart=False, sleep_seed=7)
    m = BM.prepare(b, 11)
    assert m["dreams"] == ["Tell me about rivers."] and m["dream_index"] == [1]
    assert m["forbidden_excluded"] == ["Hi, how are you?", "What's your name? Also hello."]
    assert calls == [4, 8] and m["n_usable"] == 1 and m["drop"]["no_boundary_cap"] == 1   # short: one 2x resample


# ---------------------------------------------------------------- a caller's trace (a harness instrument) is kept
def test_wrap_keeps_a_callers_trace_and_the_night(cx, monkeypatch):
    from brain.plastic_cortex import PlasticCortex
    monkeypatch.setattr(BM, "BSH_REPLY_TOKENS", 3)
    monkeypatch.setattr(BM, "BSH_EVERY", 2)
    base = [s.float() for s in cx.read(BIRTH, None)[1]]
    eps = [("User: My cat is called Pixel.\n\n", 1.0), ("User: I drive a red Volvo.\n\n", 0.5)]
    gen = ["User: Hi\n\nAssistant: Hello!\n\n"]
    meter = {"seed": 1, "n_target": 2, "n_sampled": 2, "n_usable": 2, "dreams": ["Tell me a fact.", "Any pets?"],
             "dream_index": [0, 1], "dream_tokens": 24, "forbidden_excluded": [], "drop": {}, "asst": "Assistant:",
             "perm_texts": []}
    res = {}
    for wrapped in (False, True):
        torch.manual_seed(0)
        p = PlasticCortex(cx, rank=4)
        calls = []
        out = {"draws": []}
        trace = ([0, 3], lambda: calls.append(len(calls)) or {"n": len(calls)}, out)
        rec = {}
        fn = BM.wrap(sl.sleep, meter, rec) if wrapped else sl.sleep
        losses = fn(p, base, eps, gen, steps=5, lr=1e-2, kl_weight=3.0, seed=1, trace=trace)
        res[wrapped] = (losses, {k: v.detach().clone() for k, v in p.state_dict().items()}, calls, out, rec)
    (l0, s0, c0, o0, _), (l1, s1, c1, o1, rec) = res[False], res[True]
    assert l0 == l1 and all(torch.equal(s0[k], s1[k]) for k in s0)
    assert c0 == c1 == [0, 1, 2] and [q["step"] for q in o1["points"]] == [0, 3, 5] and o0["points"] == o1["points"]
    assert o0["draws"] == o1["draws"] and len(o1["draws"]) == 5
    assert rec["checkpoints"] == [0, 2, 4, 5] and len(rec["points"][0]["replies"]) == 2
