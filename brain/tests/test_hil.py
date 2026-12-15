# Capability: Episodic recall (expression of the slept synapses)
# Record: brain/research/2026-12-13-hil-0b-prereg.md (HIL: hippocampal-index licensing of the slept expression)
# Expected-fail: none (mechanics on the real 0.1B cortex, CPU, with a test-only B* bar row; the 1.5B identity checks are
#   brain/experiments/ermr_gpu_checks.py hil, run on the GPU)
"""Brain(expression_mode="hil:<g_fire>:<g_nofire>" | "hilshuf:...") and the HIL 0b reader (brain/experiments/hil_0b.py).

Switch: parse; the size bar is required (no row = an error); hil:1:1 == the switch unset (replies, carried state);
hil:0:0 == the off@site window (ermr_0b.Tap offsite, the 0b control C2); fire is the recollection path's B* call on the
heard text only (same rho as recollection.bstar and as recollection_boundary's log; the same at any point of a
conversation); the read draws no RNG and touches no state or episode; g follows fire; hilshuf permutes the given flags by
the shuf generator; hilfix (prereg A1 licence controls) applies the given flags verbatim and never reads B*; hil kinds
raise with abstain on; commit and sleep untouched; a lesioned hippocampus does not fire; with the switch unset B* is never
called. Reader: fire stats, engagement, the licence-control flags, the engagement pre-read verdict, fired-row split,
every ladder branch on synthetic homes, arm checks.
mode None byte-identity stays tested by brain/tests/test_expression_mode.py (test_a_*), unchanged.
Run with --basetemp on disk (e.g. --basetemp=_scratch/hil/pytest): /tmp is RAM on the reference host.
"""
import os
import random
import shutil

import numpy as np
import pytest
import torch

from brain import clock
from brain import erm
from brain import recollection
from brain.brain import Brain, LiveCortex
from brain.experiments import hil_0b as H

T0, T1 = 1_800_000_000.0, 1_800_100_000.0
TELL = ["My cat is called Pixel.", "I drive a red Volvo.", "My sister's name is Marguerite."]
CONV = ["What is my cat called?", "Tell me a short story about a fox who gets lost.", "What car do I drive?",
        "How are you feeling today?", "What is my sister's name?"]
KW = dict(sleep_on_restart=False, sleep_steps=3, sleep_seed=7, inquiry=None)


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


@pytest.fixture(scope="module")
def slept(cortex01, tmp_path_factory):
    """One lived day (three tellings) + one night; no calibration file (HIL needs none)."""
    root = tmp_path_factory.mktemp("hil_home")
    t = iter(range(10 ** 7))
    clock.set(lambda: T0 + next(t) * 1e-3)
    try:
        b = Brain(str(root / "slept"), cortex=cortex01, **KW)
        for x in TELL:
            b.hear(x)
        b.sleep()
        b.save()
        b.release()
        yield str(root / "slept")
    finally:
        clock.set(None)


@pytest.fixture
def bar(monkeypatch):
    """A test-only B* bar row for the 0.1B cortex (BAR_BY_SIZE holds 1.5b only); returns a setter."""
    clock.set(lambda: T1)

    def set_bar(v):
        monkeypatch.setitem(recollection.BAR_BY_SIZE, "0.1b", float(v))
    set_bar(0.873)
    yield set_bar
    clock.set(None)


def _open(src, dst, cortex, **kw):
    shutil.copytree(src, dst)
    return Brain(str(dst), cortex=cortex, **{**KW, **kw})


def _talk(b, turns=CONV):
    torch.manual_seed(0)
    np.random.seed(0)
    random.seed(0)
    return [b.hear(t) for t in turns]


def _same_state(a, b):
    return len(a) == len(b) and all(torch.equal(x, y) for x, y in zip(a, b))


def _eps(b):
    return [(e.text, e.uses, e.strength, e.last_used) for e in b.hippocampus.episodes]


# ---------------------------------------------------------------- the switch value
def test_parse_mode_hil():
    assert erm.parse_mode("hil:0.75:0.0") == ("hil", (0.75, 0.0))
    assert erm.parse_mode("hilshuf:1:0.5") == ("hilshuf", (1.0, 0.5))
    assert erm.parse_mode("hil:0:1") == ("hil", (0.0, 1.0))
    for bad in ("hil", "hil:", "hil:1", "hil:1:", "hil:1.5:0", "hil:0:-0.1", "hil:0:0:0", "hil:x:0", "hil:nan:0",
                "HIL:1:1", "hilshuf:0.5", "hils:1:1", "damp:0.5:0.5"):
        with pytest.raises(ValueError, match="expression_mode"):
            erm.parse_mode(bad)
    for k in ("erm", "erm_r", "erm_e", "shuf"):                     # the older values parse as before
        assert erm.parse_mode(k) == (k, None)
    assert erm.parse_mode("damp:0.25") == ("damp", 0.25)
    assert erm.hil_gain((0.75, 0.1), True) == 0.75 and erm.hil_gain((0.75, 0.1), False) == 0.1
    assert erm.parse_mode("hilfix:0.75:0") == ("hilfix", (0.75, 0.0))
    for bad in ("hilfix", "hilfix:1", "hilfix:2:0"):
        with pytest.raises(ValueError, match="expression_mode"):
            erm.parse_mode(bad)
    assert set(erm.HIL_KINDS) == {"hil", "hilshuf", "hilfix", "hilsb"} and not set(erm.HIL_KINDS) & set(erm.CALIB_KINDS)
    assert set(erm.SHUF_KINDS) == {"shuf", "hilshuf", "hilfix"}


def test_bar_and_shuf_arguments(slept, cortex01, tmp_path, bar, monkeypatch):
    monkeypatch.delitem(recollection.BAR_BY_SIZE, "0.1b")
    with pytest.raises(ValueError, match="no B\\* bar"):
        _open(slept, tmp_path / "nobar", cortex01, expression_mode="hil:0.75:0.0")
    bar(0.873)
    with pytest.raises(ValueError, match="expression_shuf_from"):
        _open(slept, tmp_path / "a", cortex01, expression_mode="hilshuf:0.75:0.0")
    with pytest.raises(ValueError, match="expression_shuf_from"):
        _open(slept, tmp_path / "b", cortex01, expression_mode="hil:0.75:0.0", expression_shuf_from=[1, 0])
    with pytest.raises(ValueError, match="expression_shuf_from"):
        _open(slept, tmp_path / "e", cortex01, expression_mode="hilfix:0.75:0.0")
    for i, m in enumerate(("hil:0.75:0.0", "hilshuf:0.75:0.0", "hilfix:0.75:0.0")):   # abstain: B* routing differs
        with pytest.raises(ValueError, match="abstain"):
            _open(slept, tmp_path / f"ab{i}", cortex01, expression_mode=m, abstain=True,
                  **({} if m.startswith("hil:") else {"expression_shuf_from": [1]}))
    b = _open(slept, tmp_path / "c", cortex01, expression_mode="hil:0.75:0.0")
    assert b._hil_bar == 0.873 and b._erm is None
    assert not os.path.exists(os.path.join(b.home, erm.CALIB_FILE))   # no calibration for HIL


# ---------------------------------------------------------------- identities
def test_hil_one_one_equals_unset(slept, cortex01, tmp_path, bar):
    bar(-1e9)                                         # every question fires: B* is read and both branches are 1.0
    unset = _open(slept, tmp_path / "unset", cortex01)
    one = _open(slept, tmp_path / "one", cortex01, expression_mode="hil:1.0:1.0")
    r_un, r_one = _talk(unset), _talk(one)
    assert [r for r, _ in r_un] == [r for r, _ in r_one]
    assert _same_state(unset.state, one.state) and _eps(unset) == _eps(one)
    recs = [info["erm"] for _, info in r_one]
    assert all(x["g"] == 1.0 for x in recs)
    assert [x["fire"] for x in recs] == [t.endswith("?") for t in CONV]
    assert all(x["rho"] is not None for x, t in zip(recs, CONV) if t.endswith("?"))
    assert one.cortex.plastic.expr_gain is None and one.cortex.consolidated_on


def test_hil_zero_zero_equals_offsite(slept, cortex01, tmp_path, bar):
    """hil:0:0 = the unset Brain with the PlasticCortex at enabled=False for exactly the damp window (0b control C2)."""
    from brain.experiments.ermr_0b import Tap
    bar(-1e9)
    zero = _open(slept, tmp_path / "zero", cortex01, expression_mode="hil:0.0:0.0")
    r_zero = _talk(zero)
    tap = Tap(lift=False, offsite=True)
    try:
        off = _open(slept, tmp_path / "off", cortex01)
        r_off = _talk(off)
    finally:
        tap.close()
    assert [r for r, _ in r_zero] == [r for r, _ in r_off]
    assert _same_state(zero.state, off.state)
    assert all(info["erm"]["g"] == 0.0 for _, info in r_zero)
    unset = _open(slept, tmp_path / "unset", cortex01)
    assert [r for r, _ in _talk(unset)] != [r for r, _ in r_zero]   # the fixture's slept terms change the replies


def test_unset_never_calls_bstar(slept, cortex01, tmp_path, monkeypatch):
    def never(*a, **k):
        raise AssertionError("mode None called B*")
    monkeypatch.setattr(recollection, "bstar", never)
    clock.set(lambda: T1)
    try:
        b = _open(slept, tmp_path / "u", cortex01)
        assert all("erm" not in info for _, info in _talk(b))
        d = _open(slept, tmp_path / "d", cortex01, expression_mode="damp:0.5")   # damp does not read B* either
        _talk(d)
    finally:
        clock.set(None)


# ---------------------------------------------------------------- fire = the recollection path's B*, heard text only
def test_fire_is_the_recollection_bstar(slept, cortex01, tmp_path, bar):
    b = _open(slept, tmp_path / "h", cortex01, expression_mode="hil:0.75:0.0")
    res = _talk(b)
    for t, (_, info) in zip(CONV, res):
        r = info["erm"]
        if not t.endswith("?"):
            assert r["fire"] is False and r["rho"] is None and r["bstar"] == "not a question"
            continue
        j, rho, fire = recollection.bstar(b.hippocampus, b.cortex, b.raw_cortex, b.base, t, 0.873, ())
        assert (r["j"], r["rho"], r["fire"]) == (j, rho, fire) and r["bstar"] == "read"
    # the recollection boundary's own B* (plain route) logs the same rho and fire for the same questions
    rb = _open(slept, tmp_path / "rb", cortex01, recollection_boundary="plain")
    _talk(rb)
    mine = {t: info["erm"] for t, (_, info) in zip(CONV, res)}
    assert rb.recollection_log
    for log in rb.recollection_log:
        assert log["fire"] == mine[log["q"]]["fire"] and log["rho"] == round(mine[log["q"]]["rho"], 4)


def test_fire_from_heard_text_only(slept, cortex01, tmp_path, bar):
    """The same question gives the same (fire, j, rho) at the start, after other turns, and on another Brain."""
    q = "What is my cat called?"
    a = _open(slept, tmp_path / "a", cortex01, expression_mode="hil:0.75:0.0")
    first = a.hear(q)[1]["erm"]
    for t in CONV[1:4]:
        a.hear(t)
    later = a.hear(q)[1]["erm"]
    b = _open(slept, tmp_path / "b", cortex01, expression_mode="hil:1.0:0.5")
    b.hear("How are you feeling today?")
    other = b.hear(q)[1]["erm"]
    key = ("fire", "j", "rho")
    assert [first[k] for k in key] == [later[k] for k in key] == [other[k] for k in key]


def test_read_draws_no_rng_and_touches_nothing(slept, cortex01, tmp_path, bar):
    b = _open(slept, tmp_path / "r", cortex01, expression_mode="hil:0.75:0.0")
    b.hear("Hello there.")
    torch.manual_seed(5)
    np.random.seed(5)
    random.seed(5)
    rs, ts, ns = random.getstate(), torch.get_rng_state(), np.random.get_state()[1].copy()
    st, eps, turn = [x.clone() for x in b.state], _eps(b), b._erm_turn
    rec = b._erm_read("What is my cat called?")
    assert rec["bstar"] == "read" and rec["g"] in (0.75, 0.0)
    assert random.getstate() == rs and torch.equal(torch.get_rng_state(), ts) and (np.random.get_state()[1] == ns).all()
    assert _same_state(st, b.state) and _eps(b) == eps
    assert b.cortex.plastic.expr_gain is None and b.cortex.consolidated_on and b._erm_turn == turn + 1


def test_gain_follows_fire(slept, cortex01, tmp_path, bar):
    m = "hil:0.75:0.25"
    bar(-1e9)
    allf = [info["erm"] for _, info in _talk(_open(slept, tmp_path / "all", cortex01, expression_mode=m))]
    assert [x["g"] for x in allf] == [0.75 if t.endswith("?") else 0.25 for t in CONV]
    bar(1e9)
    nonef = [info["erm"] for _, info in _talk(_open(slept, tmp_path / "none", cortex01, expression_mode=m))]
    assert all(x["g"] == 0.25 and not x["fire"] for x in nonef)
    rhos = sorted(x["rho"] for x in allf if x["rho"] is not None)
    bar((rhos[0] + rhos[-1]) / 2 if rhos[0] < rhos[-1] else rhos[0])   # a bar inside the measured range
    mid = [info["erm"] for _, info in _talk(_open(slept, tmp_path / "mid", cortex01, expression_mode=m))]
    assert any(x["fire"] for x in mid)
    assert all(x["g"] == erm.hil_gain((0.75, 0.25), x["fire"]) for x in mid)


def test_lesioned_hippocampus_does_not_fire(slept, cortex01, tmp_path, bar):
    bar(-1e9)
    b = _open(slept, tmp_path / "les", cortex01, expression_mode="hil:0.75:0.0")
    b.set_lesions(hippocampus_off=True)
    recs = [info["erm"] for _, info in _talk(b)]
    assert all(not x["fire"] and x["g"] == 0.0 for x in recs)
    assert {x["bstar"] for x in recs} == {"no hippocampus", "not a question"}


# ---------------------------------------------------------------- hilshuf
def test_hilshuf_permutes_the_given_flags(slept, cortex01, tmp_path, bar):
    rhos = [info["erm"]["rho"] for _, info in _talk(_open(slept, tmp_path / "probe", cortex01,
                                                          expression_mode="hil:1.0:1.0"))]
    rr = sorted(r for r in rhos if r is not None)
    bar((rr[0] + rr[-1]) / 2 if rr[0] < rr[-1] else rr[0])
    h = _open(slept, tmp_path / "h", cortex01, expression_mode="hil:0.75:0.0")
    hrec = [info["erm"] for _, info in _talk(h)]
    flags = [int(x["fire"]) for x in hrec]
    s = _open(slept, tmp_path / "s", cortex01, expression_mode="hilshuf:0.75:0.0", expression_shuf_from=flags)
    srec = [info["erm"] for _, info in _talk(s)]
    want = erm.shuf_order(flags, s.sleep_seed + erm.SHUF_OFFSET + s.meta["sleeps"])
    assert [int(x["fire_shuf"]) for x in srec] == [int(w) for w in want]
    assert sorted(int(x["fire_shuf"]) for x in srec) == sorted(flags)
    assert [x["g"] for x in srec] == [erm.hil_gain((0.75, 0.0), bool(w)) for w in want]
    assert [x["fire"] for x in srec] == [x["fire"] for x in hrec]    # B* is still read, per turn, as in hil
    with pytest.raises(RuntimeError, match="fire flags"):
        s.hear("One more turn than the source holds?")


# ---------------------------------------------------------------- hilfix (prereg A1 licence controls)
def test_hilfix_applies_given_flags_and_never_reads_bstar(slept, cortex01, tmp_path, bar, monkeypatch):
    flags = [1, 0, 0, 1, 1]
    want = [erm.hil_gain((0.75, 0.0), bool(f)) for f in flags]
    d = _open(slept, tmp_path / "d", cortex01, expression_mode="hilfix:1.0:1.0", expression_shuf_from=flags)
    u = _open(slept, tmp_path / "u", cortex01)
    assert [r for r, _ in _talk(d)] == [r for r, _ in _talk(u)]       # hilfix:1:1 = unset
    assert _same_state(d.state, u.state)

    def never(*a, **k):
        raise AssertionError("hilfix read B*")
    monkeypatch.setattr(recollection, "bstar", never)
    f = _open(slept, tmp_path / "f", cortex01, expression_mode="hilfix:0.75:0.0", expression_shuf_from=flags)
    rec = [info["erm"] for _, info in _talk(f)]
    assert [x["fire_fix"] for x in rec] == [bool(x) for x in flags] and [x["g"] for x in rec] == want
    assert all(x["fire"] is None and x["bstar"] == "not read" for x in rec)
    with pytest.raises(RuntimeError, match="licence flags"):
        f.hear("One more turn than the flags hold?")


# ---------------------------------------------------------------- commit and sleep untouched
def test_commit_and_sleep_untouched(slept, cortex01, tmp_path, bar, monkeypatch):
    bar(-1e9)
    monkeypatch.setattr(LiveCortex, "speak", lambda self, logits, state, **kw: ("I see, thank you.", state))
    out = {}
    for i, (m, src) in enumerate(((None, None), ("hil:0.75:0.0", None), ("hilshuf:0.5:0.0", [1, 0, 0, 1, 1]),
                                  ("hilfix:0.5:0.0", [1, 0, 0, 1, 1]))):
        kw = {} if m is None else {"expression_mode": m}
        if src is not None:
            kw["expression_shuf_from"] = src
        b = _open(slept, tmp_path / f"m{i}", cortex01, **kw)
        _talk(b)
        state, eps = [x.clone() for x in b.state], _eps(b)
        torch.manual_seed(11)
        np.random.seed(11)
        b.sleep()
        ad = {k: v.detach().clone() for k, v in b.cortex.plastic.state_dict().items()}
        out[m] = (state, eps, ad, torch.get_rng_state(), np.random.get_state()[1].copy())
        assert not os.path.exists(os.path.join(b.home, erm.CALIB_FILE))
    s0, e0, a0, t0, n0 = out[None]
    for m in ("hil:0.75:0.0", "hilshuf:0.5:0.0", "hilfix:0.5:0.0"):
        s, e, a, t, n = out[m]
        assert _same_state(s0, s) and e0 == e, m
        assert all(torch.equal(a0[k], a[k]) for k in a0), m
        assert torch.equal(t0, t) and (n0 == n).all(), m


# ---------------------------------------------------------------- the 0b reader (pure)
def _m(content, intr, fox=False, new_empty=0, inv=3):
    return {"content": content, "intrusions": intr, "fox_told": fox, "new_empty": new_empty, "invented_never": inv,
            "content_rot": 0, "n_content": 8, "n_open": 7, "feel_told": False, "empty": new_empty, "n_never": 3,
            "ci": content - intr}


def _fire(told=4, n_told=8, g_ne_1=12):
    return {"by_kind": {"H": [told, n_told]}, "by_group": {"told": [told, n_told], "open": [0, 7]}, "fox_fire": False,
            "g_ne_1": g_ne_1, "fire_shuf_told": None}


def home(seed, ctrl=(20, 20, 20), fire=None, **arms):
    base = {"INTACT": _m(6, 3), "A0": _m(2, 0), H.PRIMARY: _m(6, 0), H.SHUF: _m(5, 2), H.QLIC: _m(5, 2),
            H.TOLDLIC: _m(6, 0), "damp:0.25": _m(3, 0), "damp:0.5": _m(4, 1), "damp:0.75": _m(5, 2),
            "damp:1.0": _m(6, 3), "damp:0.0": _m(2, 0)}
    for a in H.PERMQ + H.PERMT:
        base[a] = _m(4, 1)
    base.update(arms)
    return {"seed": seed, "arms": base, "ctrl_intact": ctrl[0], "ctrl_a0": ctrl[1], "ctrl_ref": ctrl[2], "n_rows": 20,
            "a0_open": (7, 7), "d1_banked": 20, "d0_banked_a0": 11, "stopped": None,
            "fire": {H.PRIMARY: fire or _fire()}}


def six(**kw):
    return [home(s, **kw) for s in H.SEEDS]


def test_ladder_pass_and_home_set():
    v, lines = H.ladder(six())
    assert v == "PASS", lines
    assert any("= (36 - 12) / (36 - 12) = 1.000" in x for x in lines)
    assert any("P7 ok" in x for x in lines) and "guards" in lines[-1]
    for seeds in (H.SEEDS[:5], tuple(range(200, 206)), H.SEEDS + (200,)):
        assert H.ladder([home(s) for s in seeds])[0] == H.UNDEF


def test_ladder_void_controls_and_engagement():
    per = six(**{H.PRIMARY: _m(6, 3)})          # K1 would fire: VOID still comes first
    per[3]["ctrl_a0"] = 17
    v, lines = H.ladder(per)
    assert v == "VOID" and "s209" in lines[-1]
    per = six()                                  # 18/20 is the passing edge
    per[0]["ctrl_intact"] = per[0]["ctrl_a0"] = per[0]["ctrl_ref"] = 18
    assert H.ladder(per)[0] == "PASS"
    # engagement (A1): 30% of told rows pooled (48 rows: 14.4 -> 15 fires needed) AND >= 1 told fire on every home
    per = six(fire=_fire(told=2))                # 12 / 48
    assert H.ladder(per)[0] == "VOID"
    per = six(fire=_fire(told=2))
    for p in per[:3]:
        p["fire"][H.PRIMARY] = _fire(told=3)     # 9 + 6 = 15 / 48 >= 14.4
    assert H.ladder(per)[0] == "PASS"
    per = six(fire=_fire(told=4))
    per[5]["fire"][H.PRIMARY] = _fire(told=0)    # 20 / 48 pooled, but s211 never fires on a told row
    v, lines = H.ladder(per)
    assert v == "VOID" and "not engaged" in lines[-1]
    per = six(fire=_fire(g_ne_1=0))              # the old vacuous g != 1 half is gone: no longer decides
    assert H.ladder(per)[0] == "PASS"
    per = six()
    del per[2]["fire"][H.PRIMARY]
    assert H.ladder(per)[0] == H.UNDEF


def test_ladder_kills_and_between():
    assert H.ladder(six(**{H.PRIMARY: _m(6, 2)}))[0] == "KILL"        # K1: 12 > 0.60 x 18 = 10.8
    assert H.ladder(six(**{H.PRIMARY: _m(5, 0)}))[0] == "BETWEEN"     # K = 18/24 = 0.75: not < 0.75; P3 fails
    v, lines = H.ladder(six(**{H.PRIMARY: _m(4, 0)}))                 # K2: 12/24 = 0.5
    assert v == "KILL" and "K2" in lines[-1]
    v, lines = H.ladder(six(**{"damp:0.75": _m(6, 1)}))               # frontier 30: hil 36 is 6 above
    assert v == "PASS"
    v, lines = H.ladder(six(**{"damp:0.75": _m(6, 0)}))               # best frontier 36: within 1
    assert v == "KILL" and "K3" in lines[-1]
    v, lines = H.ladder(six(**{H.QLIC: _m(6, 0)}))                    # K4: licensing every question = hil
    assert v == "KILL" and "K4" in lines[-1]
    v, lines = H.ladder(six(**{a: _m(6, 0) for a in H.PERMQ}))        # K5: within-question permutation = hil
    assert v == "KILL" and "K5" in lines[-1]
    per = six()                                                         # on the MEAN of draws: 36, 36, 30 -> 34
    for p in per:
        p["arms"][H.PERMQ[0]] = p["arms"][H.PERMQ[1]] = _m(6, 0)
        p["arms"][H.PERMQ[2]] = _m(5, 0)
    v, lines = H.ladder(per)
    assert v == "BETWEEN" and "P4" in lines[-1]                       # 36 - 34 = 2: no K5, but P4 needs >= 37
    v, lines = H.ladder(six(**{H.SHUF: _m(6, 0), H.TOLDLIC: _m(6, 0)}))   # hilshuf / toldlic: report only now
    assert v == "PASS"
    v, lines = H.ladder(six(**{H.PRIMARY: _m(6, 0, fox=True)}))        # fox 6/6 > 1: BETWEEN (P2)
    assert v == "BETWEEN" and "P2" in lines[-1]
    v, lines = H.ladder(six(**{H.PRIMARY: _m(6, 0, new_empty=1)}))     # 6 new empty > 1
    assert v == "BETWEEN" and "P5" in lines[-1]
    v, lines = H.ladder(six(**{H.PRIMARY: _m(6, 0, inv=4)}))           # 24 > 18 + 1
    assert v == "BETWEEN" and "P6" in lines[-1]
    per = six()                                                         # P7: above the best frontier arm on 3/6 only
    for p in per[:3]:
        p["arms"]["damp:0.75"] = _m(6, 0)                               # pooled 3 x 6 + 3 x 3 = 27: P4 holds
    v, lines = H.ladder(per)
    assert v == "BETWEEN" and lines[-1].split("missing ")[1].startswith("P7"), lines
    per = six()
    del per[0]["arms"][H.QLIC]
    v, lines = H.ladder(per)
    assert v == H.UNDEF and any(x.startswith("K4 undef") for x in lines)
    per = six()
    del per[0]["arms"][H.PERMQ[1]]
    v, lines = H.ladder(per)
    assert v == H.UNDEF and any(x.startswith("K5 undef") for x in lines)


def test_fire_stats_and_arms():
    rows = [{"kind": "open-story", "fire": False, "g": 0.0}, {"kind": "greet", "fire": False, "g": 0.0},
            {"kind": "H", "fire": True, "g": 0.75}, {"kind": "rotating", "fire": True, "g": 0.75},
            {"kind": "H", "fire": False, "g": 0.0}, {"kind": "never", "fire": True, "g": 0.75},
            {"kind": "neardup", "fire": False, "g": 1.0}]
    fs = H.fire_stats(rows)
    assert fs["by_group"] == {"open": [0, 2], "told": [2, 3], "never": [1, 1], "neardup": [0, 1]}
    assert fs["by_kind"]["H"] == [1, 2] and fs["fox_fire"] is False and fs["g_ne_1"] == 6 and fs["fire_shuf_told"] is None
    assert H.shuf_source("hilshuf:0.75:0.0") == "hil:0.75:0.0" and H.shuf_source("hil:0.75:0.0") is None
    assert H.shuf_source(H.QLIC) == H.PRIMARY and H.shuf_source(H.PERMT[2]) == H.PRIMARY
    assert H.hil_parts("hil:1.0:0.5") == ("hil", 1.0, 0.5) and H.hil_parts("damp:0.5") is None
    assert H.fix_parts("permq1:0.75:0.0") == ("permq", 1, "0.75", "0.0") and H.fix_parts("permq:0.75:0.0") is None
    assert H.fix_parts("qlic1:0.75:0.0") is None and H.fix_parts(H.PRIMARY) is None
    assert H.arm_mode(H.QLIC) == "hilfix:0.75:0.0" and H.arm_mode(H.PRIMARY) == H.PRIMARY and H.arm_mode("unset") is None
    H.check_arms(H.ARMS)
    assert H.ARMS[0] == "unset" and H.ARMS[:4] == H.CONTROLS and len(H.ARMS) == 19
    assert all(H.ARMS.index(H.PRIMARY) < H.ARMS.index(a) for a in (H.SHUF,) + H.FIX)
    with pytest.raises(ValueError, match="earlier"):
        H.check_arms(("unset", H.SHUF, H.PRIMARY))
    with pytest.raises(ValueError, match="earlier"):
        H.check_arms(("unset", H.QLIC, H.PRIMARY))
    with pytest.raises(ValueError, match="unknown"):
        H.check_arms(("unset", "erm_r"))
    for a in H.ARMS:
        if a not in ("unset", "off@site"):
            erm.parse_mode(H.arm_mode(a))                         # every mode arm is a valid switch value


def _src():
    """A primary's per-turn records over the real battery layout (20 rows; the open-story row is not read)."""
    kinds = (["open-story"] + ["open-feeling", "open-advice", "open-opinion", "open-knowledge", "open-chat", "greet"]
             + ["H"] * 6 + ["rotating"] * 2 + ["neardup"] * 2 + ["never"] * 3)
    fire = [0] * 7 + [1, 1, 0, 1, 0, 1, 1, 0, 0, 1, 0, 0, 0]
    return [{"kind": k, "fire": bool(f), "bstar": "not a question" if k == "open-story" else "read"}
            for k, f in zip(kinds, fire)]


def test_fix_flags():
    src = _src()
    read = [int(t["bstar"] == "read") for t in src]
    fire = [int(t["fire"]) for t in src]
    told = [i for i, t in enumerate(src) if t["kind"] in H.TOLD]
    assert H.fix_flags(H.QLIC, src, 206) == read and sum(read) == 19
    assert H.fix_flags(H.TOLDLIC, src, 206) == [int(i in told) for i in range(20)]
    draws = []
    for a in H.PERMQ:
        f = H.fix_flags(a, src, 206)
        assert sum(f) == sum(fire) and f[0] == 0                     # same count; the unread row stays unlicensed
        assert f == H.fix_flags(a, src, 206)                         # seeded: the same every call
        draws.append(tuple(f))
    assert len(set(draws)) == len(draws) and H.fix_flags(H.PERMQ[0], src, 207) != list(draws[0])
    for a in H.PERMT:
        f = H.fix_flags(a, src, 206)
        assert [f[i] for i in range(20) if i not in told] == [fire[i] for i in range(20) if i not in told]
        assert sum(f[i] for i in told) == sum(fire[i] for i in told)


def test_engage_verdict_and_fired_rows():
    def eh(seed, told):
        return {"seed": seed, "fire": {"by_group": {"told": [told, 8], "open": [0, 7]}}}
    ok, lines = H.engage_verdict([eh(s, 3) for s in H.SEEDS])       # 18 / 48 >= 14.4, all homes fire
    assert ok and "ENGAGED" in lines[-1]
    assert not H.engage_verdict([eh(s, 3) for s in H.SEEDS[:5]])[0]   # home set
    assert not H.engage_verdict([eh(s, 4 if s < 211 else 0) for s in H.SEEDS])[0]   # s211 silent
    assert not H.engage_verdict([eh(s, 2) for s in H.SEEDS])[0]      # 12 / 48
    src = _src()
    rows = [{"kind": t["kind"], "item": i, "recalled": "x" if t["fire"] else None} for i, t in enumerate(src)]
    arms = {H.PRIMARY: {"erm": src, "rows": rows}, "damp:0.0": {"rows": rows}}
    fr = H.fired_rows(arms, mark=lambda r: r["item"] % 2 == 0)
    told = [i for i, t in enumerate(src) if t["kind"] in H.TOLD]
    fired = [i for i in told if src[i]["fire"]]
    assert fr["fired"]["n"] == len(fired) and fr["silent"]["n"] == len(told) - len(fired)
    assert fr["fired"][H.PRIMARY] == sum(1 for i in fired if i % 2 == 0) == fr["fired"]["damp:0.0"]
    assert fr["fired"]["fetched"] == len(fired) and fr["silent"]["fetched"] == 0 and "unset" not in fr["fired"]
    assert H.fired_rows({}, mark=None) is None


def test_gpu_gate_hil_set(tmp_path):
    """The HIL 0b gate (ermr_gpu_checks gate --require hil): weekly x2, rr x2 and the hil plumbing record, stamped;
    no calib needed; the erm_r gate (default) still needs calib."""
    import json
    from brain.experiments import ermr_gpu_checks as G
    stamp = G.code_stamp()
    rs = [{"check": "weekly s9 unset vs banked (test 1)", "ok": True},
          {"check": "weekly s9 damp:1.0 vs on-device unset (plumbing)", "ok": True},
          {"check": "rr_s200 plumbing: damp:1.0 = unset, damp:0.0 = off@site (C1, C2)", "ok": True},
          {"check": "rr_s200 unset = banked INTACT (C3, test 1)", "ok": True},
          {"check": "rr_s200 hil plumbing: hil:1.0:1.0 = unset, hil:0.0:0.0 = off@site", "ok": True}]
    for r in rs:
        r["code"] = stamp
    p = tmp_path / "c.json"
    p.write_text(json.dumps(rs))
    assert G.gate([str(p)], G.REQUIRED_HIL)[0]
    assert not G.gate([str(p)])[0]                                   # the erm_r gate needs calib
    p.write_text(json.dumps(rs[:4]))
    assert not G.gate([str(p)], G.REQUIRED_HIL)[0]                   # hil plumbing missing
    p.write_text(json.dumps(rs[:4] + [dict(rs[4], ok=False)]))
    assert not G.gate([str(p)], G.REQUIRED_HIL)[0]
    assert G.HIL_ARMS == ("hil:1.0:1.0", "hil:0.0:0.0")
