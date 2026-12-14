# Capability: Episodic recall (expression of the slept synapses)
# Record: brain/research/2026-12-11-next-arc-design-round.md section 6; brain/research/2026-12-13-erm-r-plumbing-0b-prereg.md
# Expected-fail: none (mechanics on the real 0.1B cortex, CPU; the 1.5B byte-identity checks are
#   brain/experiments/ermr_gpu_checks.py, run later on the GPU)
"""Brain(expression_mode=...) (switch, default None) and PlasticCortex.expr_gain.

(a) None is byte-identical to REF (the last commit without the switch: its brain.py + plastic_cortex.py), and to the
    argument left unset; (b) damp:1.0 equals OFF bit for bit; (c) damp:0.0 equals the slept synapses off (PlasticCortex
    exactly; the Brain's raw-cortex lesion within the plastic-off tolerance); (d) commit and sleep are untouched under
    every mode (forced reply: identical carried state, adapters, store and RNG); (e) info["erm"] per turn, g in [0, 1];
    (f) shuf is a permutation of the same conversation's erm_r gains by its own generator; (g) the over-length rule;
    (h) recollection_boundary="selfmon" raises. Plus: calibration only with the mode on, after the night and once at
    load; the calibration's cuts and reads are erm_s0's.
Run with --basetemp on disk (e.g. --basetemp=_scratch/ermr/pytest): /tmp is RAM on the reference host.
"""
import importlib.util
import os
import random
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import pytest
import torch

from brain import clock
from brain import erm
from brain.brain import Brain, LiveCortex
from brain.experiments import erm_s0
from brain.plastic_cortex import PlasticCortex

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
REF = "c7b6b49ad"   # the erm_r Step 0b prereg commit: the last Brain / PlasticCortex without the switch (pinned)
REF_ERM = "da58453e5"   # the last brain/erm.py before the read_cuts split (prereg Amendment A2; pinned)
T0, T1 = 1_800_000_000.0, 1_800_100_000.0
TELL = ["My cat is called Pixel.", "I drive a red Volvo.", "My sister's name is Marguerite."]
CONV = ["Hi again! Do you remember my name?", "What is my cat called?",
        "Tell me a short story about a fox who gets lost.", "My dog is called Rex.", "How are you feeling today?"]
KW = dict(sleep_on_restart=False, sleep_steps=3, sleep_seed=7, inquiry=None)
N_TEST, MIN_TEST = 6, 3          # small dream calibration for the CPU fixture (the Brain constants are 128 / 64)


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


def _ticks():
    t = iter(range(10 ** 7))
    clock.set(lambda: T0 + next(t) * 1e-3)


@pytest.fixture(scope="module")
def homes(cortex01, tmp_path_factory):
    """slept: one lived day + one night (no calibration file); cal: the same home calibrated (mode erm, R and E)."""
    mp = pytest.MonkeyPatch()
    mp.setattr(erm, "N_DREAMS", N_TEST)
    mp.setattr(erm, "MIN_DREAMS", MIN_TEST)
    root = tmp_path_factory.mktemp("erm_homes")
    try:
        _ticks()
        b = Brain(str(root / "slept"), cortex=cortex01, **KW)
        for t in TELL:
            b.hear(t)
        b.sleep()
        b.save()
        b.release()
        assert not os.path.exists(root / "slept" / erm.CALIB_FILE)          # mode off: no calibration after the night
        shutil.copytree(root / "slept", root / "cal")
        clock.set(lambda: T1)
        b = Brain(str(root / "cal"), cortex=cortex01, expression_mode="erm", **KW)   # calibrated once at load
        assert b._erm is not None and b._erm["need_e"] and b._erm["L_max"] is not None
        b.release()
        yield {"slept": str(root / "slept"), "cal": str(root / "cal"), "root": root}
    finally:
        clock.set(None)
        mp.undo()


@pytest.fixture
def small(monkeypatch):
    monkeypatch.setattr(erm, "N_DREAMS", N_TEST)
    monkeypatch.setattr(erm, "MIN_DREAMS", MIN_TEST)
    clock.set(lambda: T1)
    yield
    clock.set(None)


def _open(src, dst, cortex, cls=Brain, **kw):
    shutil.copytree(src, dst)
    return cls(str(dst), cortex=cortex, **{**KW, **kw})


def _talk(b, turns=CONV):
    torch.manual_seed(0)
    np.random.seed(0)
    random.seed(0)
    return [b.hear(t) for t in turns]


def _same_state(a, b):
    return len(a) == len(b) and all(torch.equal(x, y) for x, y in zip(a, b))


def _adapters(b):
    return {k: v.detach().clone() for k, v in b.cortex.plastic.state_dict().items()}


def _ref_module(rel: str, name: str, ref: str = REF):
    try:
        src = subprocess.run(["git", "-C", ROOT, "show", f"{ref}:{rel}"], capture_output=True, text=True,
                             check=True).stdout
    except Exception:
        pytest.skip(f"{ref} not available")
    os.makedirs(os.path.join(ROOT, "_scratch"), exist_ok=True)   # on disk, git-ignored (never /tmp: RAM)
    with tempfile.TemporaryDirectory(prefix="ref_erm_", dir=os.path.join(ROOT, "_scratch")) as tmp:
        path = os.path.join(tmp, f"_ref_{name}_erm_test.py")
        with open(path, "w") as fh:
            fh.write(src)
        spec = importlib.util.spec_from_file_location(f"brain._ref_{name}_erm_test", path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------- the switch value, constants, shared helpers
def test_parse_mode():
    assert erm.parse_mode(None) == (None, None)
    for k in ("erm", "erm_r", "erm_e", "shuf"):
        assert erm.parse_mode(k) == (k, None)
    assert erm.parse_mode("damp:0.25") == ("damp", 0.25)
    assert erm.parse_mode("damp:0") == ("damp", 0.0) and erm.parse_mode("damp:1.0") == ("damp", 1.0)
    for bad in ("ERM", "damp:", "damp:x", "damp:1.5", "damp:-0.1", "damp:nan", "", 1, True, "erm_x"):
        with pytest.raises(ValueError, match="expression_mode"):
            erm.parse_mode(bad)


def test_constants_and_helpers_shared_with_erm_s0():
    assert erm.N_DREAMS == erm_s0.N_DREAMS == 128 and erm.MIN_DREAMS == erm_s0.MIN_DREAMS == 64
    assert erm.ARMS == erm_s0.ARMS
    for f in ("ecdf", "s_score", "gains", "cut_tokens", "top2", "_continues", "turn_split", "piece", "cut_text"):
        assert getattr(erm_s0, f) is getattr(erm, f)


def test_bad_arguments_raise(tmp_path, cortex01):
    with pytest.raises(ValueError, match="expression_mode"):
        Brain(str(tmp_path / "a"), cortex=cortex01, expression_mode="erm_rr", **KW)
    with pytest.raises(ValueError, match="expression_shuf_from"):
        Brain(str(tmp_path / "b"), cortex=cortex01, expression_mode="shuf", **KW)
    with pytest.raises(ValueError, match="expression_shuf_from"):
        Brain(str(tmp_path / "c"), cortex=cortex01, expression_mode="erm_r", expression_shuf_from=[1.0], **KW)
    with pytest.raises(ValueError, match="expression_shuf_from"):
        Brain(str(tmp_path / "d"), cortex=cortex01, expression_shuf_from=[1.0], **KW)


# ---------------------------------------------------------------- (h) selfmon
def test_h_selfmon_raises(tmp_path, cortex01):
    for mode in ("erm", "erm_r", "damp:0.5"):
        with pytest.raises(ValueError, match="selfmon"):
            Brain(str(tmp_path / mode.replace(":", "_")), cortex=cortex01, expression_mode=mode,
                  recollection_boundary="selfmon", **KW)


# ---------------------------------------------------------------- (a) None = REF, byte for byte
def test_a_none_is_byte_identical_to_ref(homes, cortex01, tmp_path, monkeypatch, small):
    def never(*a, **k):
        raise AssertionError("mode None touched brain/erm.py")
    for name in ("parse_mode", "calibrate", "load_calib", "save_calib", "read_r", "read_e", "turn_gain", "turn_tokens",
                 "hil_gain", "shuf_order"):
        monkeypatch.setattr(erm, name, never)
    monkeypatch.setattr(Brain, "_hil_read", never)                    # HIL (2026-12-13-hil-0b-prereg.md): never read
    monkeypatch.setattr(Brain, "_erm_read", never)
    ref_p = _ref_module("brain/plastic_cortex.py", "plastic")
    ref_b = _ref_module("brain/brain.py", "brain")
    ref_b.PlasticCortex = ref_p.PlasticCortex           # the whole REF build: its Brain on its PlasticCortex
    old = _open(homes["slept"], tmp_path / "ref", cortex01, cls=ref_b.Brain)
    unset = _open(homes["slept"], tmp_path / "unset", cortex01)
    none = _open(homes["slept"], tmp_path / "none", cortex01, expression_mode=None)
    assert type(old.cortex.plastic) is ref_p.PlasticCortex and type(none.cortex.plastic) is PlasticCortex
    r_old, r_unset, r_none = _talk(old), _talk(unset), _talk(none)
    assert r_old == r_unset == r_none
    assert all("erm" not in info for _, info in r_none)
    assert _same_state(old.state, none.state) and _same_state(unset.state, none.state)
    assert none.cortex.plastic.expr_gain is None
    # the night: the same replay, adapters and store
    old.sleep()
    none.sleep()
    a_old, a_new = _adapters(old), _adapters(none)
    assert a_old.keys() == a_new.keys() and all(torch.equal(a_old[k], a_new[k]) for k in a_old)
    assert not os.path.exists(tmp_path / "none" / erm.CALIB_FILE)
    assert [e.text for e in old.hippocampus.episodes] == [e.text for e in none.hippocampus.episodes]


def test_a_plastic_forward_none_matches_ref(homes, cortex01):
    ref_p = _ref_module("brain/plastic_cortex.py", "plastic")
    b = Brain(homes["slept"], cortex=cortex01, lock=False, **KW)
    sd = b.cortex.plastic.state_dict()
    torch.manual_seed(3)
    r = ref_p.PlasticCortex(cortex01, rank=b.adapter_rank)
    r.load_state_dict(sd)
    ids = cortex01.pipe.encode("User: Tell me a short story about a fox.\n\nAssistant:")
    st = [s.float() for s in b.base]
    with torch.no_grad():
        lr, sr = r(ids, st)
        ln, sn = b.cortex.plastic(ids, st)
    assert torch.equal(lr, ln) and _same_state(sr, sn)


# ---------------------------------------------------------------- (b) damp:1.0 = OFF bit for bit
def test_b_damp_one_equals_off(homes, cortex01, tmp_path, small):
    b = Brain(homes["slept"], cortex=cortex01, lock=False, **KW)
    p = b.cortex.plastic
    ids = cortex01.pipe.encode("User: How are you feeling today?\n\nAssistant:")
    st = [s.float() for s in b.base]
    with torch.no_grad():
        l0, s0 = p(ids, st)
        p.expr_gain = 1.0
        l1, s1 = p(ids, st)
        p.expr_gain = None
        # with a live synapse block too (the block terms are scaled as well)
        p.freeze_block(torch.Generator().manual_seed(1))
        with torch.no_grad():
            for s in p.B_k:
                p.B_k[s].copy_(torch.randn(p.B_k[s].shape, generator=torch.Generator().manual_seed(2)) * 0.05)
        lb0, _ = p(ids, st)
        p.expr_gain = 1.0
        lb1, _ = p(ids, st)
        p.expr_gain = 0.5
        lbh, _ = p(ids, st)
        p.expr_gain = None
    assert torch.equal(l0, l1) and _same_state(s0, s1)
    assert torch.equal(lb0, lb1) and not torch.equal(lbh, lb0)
    off = _open(homes["slept"], tmp_path / "off", cortex01)
    one = _open(homes["slept"], tmp_path / "one", cortex01, expression_mode="damp:1.0")
    r_off, r_one = _talk(off), _talk(one)
    assert [r for r, _ in r_off] == [r for r, _ in r_one]
    assert _same_state(off.state, one.state)
    assert all(info["erm"]["g"] == 1.0 for _, info in r_one)


# ---------------------------------------------------------------- (c) damp:0.0 = slept synapses off
PLASTIC_OFF_TOL = 1e-3   # raw Cortex (rwkv) vs PlasticCortex(enabled=False) on the CPU fp32 0.1B: measured < 1e-4


def test_c_damp_zero_equals_consolidated_off(homes, cortex01, tmp_path, small, monkeypatch):
    b = Brain(homes["slept"], cortex=cortex01, lock=False, **KW)
    p = b.cortex.plastic
    ids = cortex01.pipe.encode("User: Tell me a short story about a fox who gets lost.\n\nAssistant:")
    st = [s.float() for s in b.base]
    with torch.no_grad():
        p.expr_gain = 0.0
        lz, sz = p(ids, st)
        p.expr_gain = None
        p.enabled = False
        lo, so = p(ids, st)
        p.enabled = True
        lraw, _ = cortex01.forward(ids, [s.clone() for s in b.base])
    assert torch.equal(lz, lo) and _same_state(sz, so)          # PlasticCortex: exactly the pretrained path
    assert float((lz[-1].float() - lraw.float()).abs().max()) < PLASTIC_OFF_TOL
    # Brain: the first reply (same pre-turn state, no recall) under damp:0.0 vs the consolidated lesion
    seen = []
    o_speak = LiveCortex.speak

    def speak(self, logits, state, **kw):
        seen.append(logits.detach().float().clone())
        return o_speak(self, logits, state, **kw)
    monkeypatch.setattr(LiveCortex, "speak", speak)
    zero = _open(homes["slept"], tmp_path / "zero", cortex01, expression_mode="damp:0.0")
    les = _open(homes["slept"], tmp_path / "les", cortex01)
    zero.set_lesions(hippocampus_off=True)
    les.set_lesions(hippocampus_off=True, consolidated_off=True)
    turn = ["Tell me a short story about a fox who gets lost."]
    rz, rl = _talk(zero, turn), _talk(les, turn)
    assert float((seen[0] - seen[1]).abs().max()) < PLASTIC_OFF_TOL
    assert rz[0][0] == rl[0][0]
    assert zero.cortex.plastic.expr_gain is None and zero.cortex.consolidated_on


# ---------------------------------------------------------------- (d) commit and sleep untouched under every mode
MODES = (None, "erm", "erm_r", "erm_e", "damp:0.0", "damp:0.5", "damp:1.0", "shuf")


def test_d_commit_and_sleep_untouched(homes, cortex01, tmp_path, monkeypatch):
    monkeypatch.setattr(erm, "N_DREAMS", 3)       # the night's calibration runs (mode on) on a tiny dream set
    monkeypatch.setattr(erm, "MIN_DREAMS", 3)
    monkeypatch.setattr(LiveCortex, "speak", lambda self, logits, state, **kw: ("I see, thank you.", state))
    gains_seen = []
    o_read = LiveCortex.read

    def read(self, text, state=None):
        p = self.plastic
        gains_seen.append((text, None if p is None else p.expr_gain))
        return o_read(self, text, state)
    monkeypatch.setattr(LiveCortex, "read", read)
    out = {}
    for m in MODES:
        clock.set(lambda: T1)
        kw = {} if m is None else {"expression_mode": m}
        if m == "shuf":
            kw["expression_shuf_from"] = [0.1, 0.9, 0.3, 0.7, 0.5]
        src = homes["slept"] if m in (None, "damp:0.0", "damp:0.5", "damp:1.0") else homes["cal"]
        gains_seen.clear()
        b = _open(src, tmp_path / f"m{MODES.index(m)}", cortex01, **kw)
        _talk(b)
        assert b.cortex.plastic.expr_gain is None
        # every commit read (the exchange into the carried state) and every recall read ran at full gain (None)
        commits = [g for t, g in gains_seen if t.startswith("User: ") and "\n\nAssistant:" in t and t.endswith("\n\n")]
        assert len(commits) == len(CONV) and all(g is None for g in commits)
        state = [x.clone() for x in b.state]
        eps = [e.text for e in b.hippocampus.episodes]
        torch.manual_seed(11)
        np.random.seed(11)
        b.sleep()
        out[m] = (state, eps, _adapters(b), torch.get_rng_state(), np.random.get_state()[1].copy())
        assert os.path.exists(os.path.join(b.home, erm.CALIB_FILE)) == (m in erm.CALIB_KINDS)
        clock.set(None)
    s0, e0, a0, t0, n0 = out[None]
    for m in MODES[1:]:
        s, e, a, t, n = out[m]
        assert _same_state(s0, s), m
        assert e0 == e, m
        assert all(torch.equal(a0[k], a[k]) for k in a0), m
        assert torch.equal(t0, t) and (n0 == n).all(), m


# ---------------------------------------------------------------- (e) info["erm"]
def test_e_info_erm_per_turn(homes, cortex01, tmp_path, small):
    for m in ("erm", "erm_r", "erm_e", "damp:0.5"):
        b = _open(homes["cal"], tmp_path / m.replace(":", "_"), cortex01, expression_mode=m)
        for _, info in _talk(b):
            r = info["erm"]
            assert {"R", "E", "S", "g"} <= set(r) and r["mode"] == m
            assert 0.0 <= r["g"] <= 1.0
            if m == "damp:0.5":
                assert r["g"] == 0.5 and r["R"] is None
            else:
                assert r["R"] is not None and r["S"] is not None and r["L_used"] is not None
                assert (r["E"] is not None) == (m in ("erm", "erm_e"))
    b = _open(homes["cal"], tmp_path / "chk", cortex01, expression_mode="erm")
    q = CONV[1]
    _, info = b.hear(q)
    assert info["erm"]["R"] == erm.read_r(b.cortex, b.base, q)
    assert info["erm"]["E"] == erm.read_e(b.cortex, b.base, q)[0]
    want = erm.gains(info["erm"]["R"], info["erm"]["E"], *_dreams_at(b._erm, info["erm"]["L_used"]), arms=("erm",))
    assert info["erm"]["g"] == want["erm"]


def _dreams_at(calib, L):
    v = calib["by_L"][L]
    return v["R"], v["E"]


# ---------------------------------------------------------------- (f) shuf
def test_f_shuf_is_a_seeded_permutation_of_erm_r(homes, cortex01, tmp_path, small):
    r = _open(homes["cal"], tmp_path / "r", cortex01, expression_mode="erm_r")
    g_r = [info["erm"]["g"] for _, info in _talk(r)]
    s = _open(homes["cal"], tmp_path / "s", cortex01, expression_mode="shuf", expression_shuf_from=g_r)
    rows = [info["erm"] for _, info in _talk(s)]
    g_s = [x["g"] for x in rows]
    assert sorted(g_s) == sorted(g_r)
    assert g_s == erm.shuf_order(g_r, s.sleep_seed + erm.SHUF_OFFSET + s.meta["sleeps"])
    assert [x["g_r"] for x in rows] == g_r          # R is read from the birth base: the same per turn as erm_r
    with pytest.raises(RuntimeError, match="shuf"):
        s.hear("One more turn than the source holds?")
    # own generator: the global streams are untouched by the permutation
    rs, ts = random.getstate(), torch.get_rng_state()
    erm.shuf_order(list(range(20)), 5)
    assert random.getstate() == rs and torch.equal(torch.get_rng_state(), ts)
    assert erm.shuf_order(list(range(20)), 5) == erm.shuf_order(list(range(20)), 5) != erm.shuf_order(list(range(20)), 6)


# ---------------------------------------------------------------- (g) the over-length rule
def _calib(by_counts, m=3):
    by_L = {L: {"R": [float(i) for i in range(n)], "E": [float(-i) for i in range(n)]} for L, n in by_counts.items()}
    ok = [L for L, n in by_counts.items() if n >= m]
    return {"min_dreams": m, "by_L": by_L, "L_max": max(ok) if ok else None}


def test_g_over_length_rule_pure():
    c = _calib({1: 5, 2: 5, 3: 2, 4: 4, 5: 3, 6: 2, 7: 1})      # L 6, 7 have too few dreams: L_max = 5
    assert c["L_max"] == 5
    assert erm.pick_L(c, 9) == 5 and erm.pick_L(c, 6) == 5 and erm.pick_L(c, 5) == 5
    assert erm.pick_L(c, 4) == 4
    assert erm.pick_L(c, 3) == 2                                 # sparse L <= L_max: the nearest shorter L
    for k in ("erm", "erm_r", "erm_e", "shuf"):
        a, b = erm.turn_gain(c, k, 1.5, -0.5, 12), erm.turn_gain(c, k, 1.5, -0.5, 5)
        assert a == b and a["L_used"] == 5
    assert erm.turn_gain(_calib({1: 2}), "erm_r", 1.0, None, 4)["g"] == 1.0          # nothing calibrated: open
    assert erm.turn_gain(None, "erm_r", 1.0, None, 4)["g"] == 1.0
    r = erm.turn_gain(c, "erm_r", 2.0, None, 4)
    assert r["g"] == erm.gains(2.0, 0.0, c["by_L"][4]["R"], [0.0] * 4, arms=("erm_r",))["erm_r"] and r["F_E"] is None


def test_g_over_length_in_brain(homes, cortex01, tmp_path, small):
    b = _open(homes["cal"], tmp_path / "long", cortex01, expression_mode="erm_r")
    lmax = b._erm["L_max"]
    long_q = ("Tell me a very long and winding story about a small red fox who wanders far from the forest, "
              "crosses three rivers and two mountains, and finally finds a lantern in an old stone house?")
    _, info = b.hear(long_q)
    assert info["erm"]["L"] > lmax and info["erm"]["L_used"] == lmax
    want = erm.gains(info["erm"]["R"], 0.0, b._erm["by_L"][lmax]["R"], [0.0] * len(b._erm["by_L"][lmax]["R"]),
                     arms=("erm_r",))["erm_r"]
    assert info["erm"]["g"] == want


# ---------------------------------------------------------------- calibration: only with the mode on; at load once
def test_calibration_after_night_and_at_load(homes, cortex01, tmp_path, small, monkeypatch):
    c = _open(homes["slept"], tmp_path / "c", cortex01, expression_mode="erm_r")      # existing slept home: at load
    f = os.path.join(c.home, erm.CALIB_FILE)
    assert os.path.exists(f) and c._erm["sleeps"] == c.meta["sleeps"] and not c._erm["need_e"]
    c.release()

    def boom(*a, **k):
        raise AssertionError("recalibrated a home whose file fits")
    monkeypatch.setattr(erm, "calibrate", boom)
    d = Brain(str(tmp_path / "c"), cortex=cortex01, expression_mode="erm_r", **KW)       # fits: loaded, not redone
    assert d._erm["sleeps"] == d.meta["sleeps"]
    shuf = Brain(str(tmp_path / "c"), cortex=cortex01, expression_mode="shuf", expression_shuf_from=[], **KW)
    assert shuf._erm is not None
    damp = Brain(str(tmp_path / "c"), cortex=cortex01, expression_mode="damp:0.5", **KW)  # damp: no calibration read
    assert damp._erm is None
    with pytest.raises(AssertionError, match="recalibrated"):                           # erm needs E: refit
        Brain(str(tmp_path / "c"), cortex=cortex01, expression_mode="erm", **KW)


def test_calibration_cuts_and_reads_are_erm_s0s(homes, cortex01, small):
    """Each stored R at length L is erm_s0's dream read of the same cut (turn_split, cut_tokens, cut_text, the
    re-encoded length check, read_text's R and E)."""
    b = Brain(homes["cal"], cortex=cortex01, lock=False, expression_mode="erm", **KW)
    c = b._erm
    pipe = b.cortex.pipe
    for L in sorted(c["by_L"])[:3] + [c["L_max"]]:
        R, E = [], []
        for d in c["dreams"]:
            if d["q"] is None:
                continue
            ids, n_pre, n_suf = erm_s0.turn_split(pipe, f"User: {d['q']}\n\n")
            cut = erm_s0.cut_tokens(ids[n_pre:len(ids) - n_suf], L)
            if cut is None:
                continue
            qc = erm_s0.cut_text(pipe, cut)
            if not qc:
                continue
            i2, p2, s2 = erm_s0.turn_split(pipe, f"User: {qc}\n\n")
            if len(i2) - p2 - s2 != L:
                continue
            r = erm_s0.read_text(b.cortex, b.base, qc)
            R.append(r["R"])
            E.append(r["E"])
        assert R == c["by_L"][L]["R"] and E == c["by_L"][L]["E"], L
    from brain.experiments import sirh_stage0r as S
    assert c["night_seed"] == S.night_seed(b.sleep_seed, b.meta["sleeps"] - 1)


def _pickled(x) -> bytes:
    import io
    buf = io.BytesIO()
    torch.save(x, buf)
    return buf.getvalue()


def test_calibrate_split_is_byte_identical(homes, cortex01, small):
    """Amendment A2's refactor (read_cuts split out of calibrate) changes no byte of the calibration: the pre-split
    brain/erm.py (REF_ERM) and this one give the same dict and the same torch.save bytes, for R only and R + E; and
    read_cuts on the calibration's own dream texts gives its by_L and drops back."""
    ref = _ref_module("brain/erm.py", "erm", REF_ERM)
    b = Brain(homes["cal"], cortex=cortex01, lock=False, expression_mode="erm", **KW)
    try:
        for need_e in (False, True):
            old = ref.calibrate(b, need_e, n=N_TEST, min_dreams=MIN_TEST)
            new = erm.calibrate(b, need_e, n=N_TEST, min_dreams=MIN_TEST)
            assert new == old and _pickled(new) == _pickled(old), need_e
            r = erm.read_cuts(b.cortex, b.base, [d["q"] for d in new["dreams"]], need_e, MIN_TEST)
            assert r["by_L"] == new["by_L"] and r["drops"] == new["drops"] and r["n_usable"] == new["n_usable"]
            assert all(len(r["idx"][L]) == len(v["R"]) for L, v in r["by_L"].items())
    finally:
        b.release()


def _step0a_file(b, texts, Ls, night_seed):
    """A Step 0a file as erm_s0.run_home's dream loop writes it (the same code: turn_split, cut_tokens, cut_text, the
    re-encoded length, read_text) on these dream texts at these lengths."""
    pipe = b.cortex.pipe
    dreams = []
    for i, q in enumerate(texts):
        row = {"i": i, "q": q, "drop": None if q is not None else "no_blank", "by_L": {}}
        if q is not None:
            ids, n_pre, n_suf = erm_s0.turn_split(pipe, f"User: {q}\n\n")
            tids = ids[n_pre:len(ids) - n_suf]
            for L in Ls:
                c = erm_s0.cut_tokens(tids, L)
                if c is None:
                    continue
                qc = erm_s0.cut_text(pipe, c)
                if not qc:
                    continue
                i2, p2, s2 = erm_s0.turn_split(pipe, f"User: {qc}\n\n")
                if len(i2) - p2 - s2 != L:
                    continue
                r = erm_s0.read_text(b.cortex, b.base, qc)
                row["by_L"][str(L)] = {"R": r["R"], "E": r["E"], "Lr": L}
        dreams.append(row)
    return {"night_seed": night_seed, "dreams": dreams, "turns": [{"L": L} for L in Ls]}


def test_c4_on_stored_texts(homes, cortex01, tmp_path, small):
    """C4 (prereg Amendment A2): Step 0a's stored dream texts re-read by read_cuts pass against a file the same code
    wrote; a perturbed R, a dropped usable index and a wrong night seed each fail."""
    import json
    from brain.experiments import ermr_0b as R0
    b = Brain(homes["cal"], cortex=cortex01, lock=False, expression_mode="erm_r", **KW)
    try:
        c = b._erm
        texts = [d["q"] for d in c["dreams"]]
        Ls = sorted({1, 2, 3, c["L_max"], c["L_max"] + 2})
        h = _step0a_file(b, texts, Ls, c["night_seed"])
        d0 = tmp_path / "s0"
        d0.mkdir()

        def c4(hh):
            json.dump(hh, open(d0 / "s7.json", "w"))
            return R0.calib_vs_s0(b.cortex, b.base, c, 7, s0_dir=str(d0))

        assert R0.calib_vs_s0(b.cortex, b.base, c, 7, s0_dir=str(tmp_path / "none")) is None
        v = c4(h)
        assert R0.calib_ok(v) and v["max_abs_diff"] == 0.0 and v["shared"] > 0 and v["lengths"] == len(Ls), v
        assert set(v["report_live_vs_s0"]) == {str(L) for L in Ls if L in c["by_L"]}
        k = next(i for i, d in enumerate(h["dreams"]) if str(Ls[0]) in d["by_L"])
        bad = json.loads(json.dumps(h))
        bad["dreams"][k]["by_L"][str(Ls[0])]["R"] += 2e-3                                   # perturbed R
        assert not R0.calib_ok(c4(bad))
        bad = json.loads(json.dumps(h))
        del bad["dreams"][k]["by_L"][str(Ls[0])]                                            # a dropped index
        v = c4(bad)
        assert not R0.calib_ok(v) and v["idx_mismatch"] == {str(Ls[0]): {"s0_only": [], "here_only": [k]}}
        assert not R0.calib_ok(c4({**h, "night_seed": c["night_seed"] + 1}))                # wrong night seed
    finally:
        b.release()


# ---------------------------------------------------------------- weekly.py --expression-mode (pass-through, g per turn)
def test_weekly_prints_g_and_keeps_records(homes, cortex01, tmp_path, small, monkeypatch):
    from brain.eval import weekly
    monkeypatch.setattr(weekly, "ERM", {})
    b = _open(homes["slept"], tmp_path / "w", cortex01, expression_mode="damp:0.5")
    lines = []
    weekly._session(b, ["What is my cat called?"], lines, "intact")
    assert lines[0].endswith(" _[g 0.500]_") and weekly.ERM["intact"][0]["g"] == 0.5
    off = _open(homes["slept"], tmp_path / "w_off", cortex01)
    lines_off = []
    weekly._session(off, ["What is my cat called?"], lines_off, "intact")
    assert "_[g" not in lines_off[0] and len(weekly.ERM) == 1
    for argv in (["--expression-mode", "shuf"], ["--expression-shuf-from", "x.json"]):
        with pytest.raises(SystemExit):
            weekly.main(argv)
    # shuf takes each conversation's gains from an erm_r run's <out>.erm.json
    monkeypatch.setattr(weekly, "SEED", {"expression_mode": "shuf"})
    monkeypatch.setattr(weekly, "SHUF", {"intact": [0.2, 0.4]})
    assert weekly._kw("intact")["expression_shuf_from"] == [0.2, 0.4] and weekly._kw("other")["expression_shuf_from"] == []


# ---------------------------------------------------------------- terms the gain does not scale: refused
def test_deposit_and_source_tag_refused(homes, cortex01, tmp_path, small):
    with pytest.raises(ValueError, match="sleep_route"):
        Brain(str(tmp_path / "dep"), cortex=cortex01, expression_mode="damp:0.5", sleep_route="deposit", **KW)
    b = _open(homes["slept"], tmp_path / "tag", cortex01, expression_mode="damp:0.5")
    b.cortex.plastic.source_tag = torch.zeros(b.cortex.plastic.C)
    with pytest.raises(RuntimeError, match="source tag"):
        b.hear("What is my cat called?")
    assert b.cortex.plastic.expr_gain is None and b.cortex.consolidated_on


# ---------------------------------------------------------------- the 0b harness Tap (ermr_0b, prereg Amendment A1)
def test_offsite_control_reproduces_damp_zero(homes, cortex01, tmp_path, small):
    """C2: damp:0.0 = the unset Brain with the PlasticCortex forward at enabled=False for exactly the damp window, every
    turn of a conversation with recall on (the carried state matches too); and the window is not the whole turn."""
    from brain.experiments.ermr_0b import Tap
    zero = _open(homes["slept"], tmp_path / "zero", cortex01, expression_mode="damp:0.0")
    r_zero = _talk(zero)
    tap = Tap(lift=False, offsite=True)
    try:
        off = _open(homes["slept"], tmp_path / "off", cortex01)
        r_off = _talk(off)
    finally:
        tap.close()
    assert [r for r, _ in r_zero] == [r for r, _ in r_off]
    assert _same_state(zero.state, off.state)
    assert tap.n_windows == tap.n_hears == tap.n_reads == len(CONV) and not tap.window
    from brain.plastic_cortex import PlasticCortex as PC
    assert Brain.hear.__name__ == "hear" and PC.forward.__qualname__ == "PlasticCortex.forward"   # restored
    unset = _open(homes["slept"], tmp_path / "unset", cortex01)
    assert [r for r, _ in _talk(unset)] != [r for r, _ in r_zero]   # the fixture's slept terms change the replies


def test_tap_lift_scores_the_sampled_tokens(homes, cortex01, tmp_path, small):
    """One lift record per heard turn, on the spoken draft's sampled ids (leading space included), at its own g."""
    from brain.experiments.ermr_0b import GRID, Tap
    tap = Tap(GRID)
    try:
        b = _open(homes["slept"], tmp_path / "lift", cortex01, expression_mode="damp:0.5")
        res = _talk(b)
    finally:
        tap.close()
    pipe = cortex01.pipe
    assert len(tap.lift) == len(tap.erm) == len(CONV)
    scored = [x for x in tap.lift if "curve" in x]
    assert scored, tap.lift
    for (reply, _), rec in zip(res, tap.lift):
        assert rec["reply"] == reply
        if "curve" not in rec:
            continue
        text = pipe.decode(rec["ids"])
        assert text.split("\n\n")[0].split("\nUser:")[0].strip() == reply and text.startswith(" ")
        assert rec["ids"][0] != pipe.encode(reply)[0]           # the re-encoded stripped reply starts elsewhere
        assert rec["g"] == 0.5 and abs(rec["curve"]["0.50"] - rec["own"]) < 1e-9 and rec["curve"]["0.00"] == 0.0
