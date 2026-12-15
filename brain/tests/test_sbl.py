# Capability: Episodic recall
# Record: brain/research/2026-12-15-sbl-0b-prereg.md (SBL: semantic-recollection licensing; plumbing check 1)
# Expected-fail: none (mechanics on the real 0.1B cortex, CPU, with test-only B* bar and SBL constant rows; the 1.5B
#   plumbing smoke is brain/experiments/sbl_0b.py smoke, run on the GPU)
"""Brain(expression_mode="hilsb:<g_fire>:<g_nofire>"), recollection.sb_read and the SBL 0b reader
(brain/experiments/sbl_0b.py).

Switch: parse (a HIL kind, not a shuf kind); both size rows are required (no B* bar or no SBL row = an error); raises
with abstain and with expression_shuf_from; unset / hil never call sb_read and hil's records are unchanged;
hilsb:1:1 == the switch unset; sb_read leaves the Brain's hippocampus untouched (same class, same episodes list object,
store hash) and equals sb_explore.cands_with_sims' first entry exactly (same similarity call, same rho arithmetic);
fire = B* OR (sim >= SB_SIM and rho >= SB_RHO); the record fields; the read draws no RNG and touches no state;
a lesioned hippocampus does not fire. Reader: the ladder outcomes (PASS / KILL / VOID / UNDEFINED / BETWEEN) on synthetic
home files through sbl_0b.home_metrics, fire parts, the licence controls built from the hilsb records, the smoke compare,
hil_0b's own arms unchanged by the generalisation.
Run with --basetemp on disk (e.g. --basetemp=_scratch/sbl/pytest): /tmp is RAM on the reference host.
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
from brain.brain import Brain
from brain.experiments import hil_0b as H
from brain.experiments import sbl_0b as S

T0, T1 = 1_800_000_000.0, 1_800_100_000.0
TELL = ["My cat is called Pixel.", "I drive a red Volvo.", "My sister's name is Marguerite."]
CONV = ["What is my cat called?", "Tell me a short story about a fox who gets lost.", "What car do I drive?",
        "How are you feeling today?", "What is my sister's name?"]
QS = [t for t in CONV if t.endswith("?")]
KW = dict(sleep_on_restart=False, sleep_steps=3, sleep_seed=7, inquiry=None)
SB_FIELDS = ("fire", "j", "rho", "bstar", "fire_bstar", "fire_sb", "j_sb", "sim_sb", "rho_sb", "g")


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
    """One lived day (three tellings) + one night."""
    root = tmp_path_factory.mktemp("sbl_home")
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
def rows(monkeypatch):
    """Test-only size rows for the 0.1B cortex (BAR_BY_SIZE / SB_BY_SIZE hold 1.5b only); returns a setter."""
    clock.set(lambda: T1)

    def set_rows(bar=0.873, sb=(0.1, 0.3)):
        monkeypatch.setitem(recollection.BAR_BY_SIZE, "0.1b", float(bar))
        monkeypatch.setitem(recollection.SB_BY_SIZE, "0.1b", tuple(float(x) for x in sb))
    set_rows()
    yield set_rows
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
def test_parse_mode_hilsb():
    assert erm.parse_mode("hilsb:0.75:0.0") == ("hilsb", (0.75, 0.0))
    assert erm.parse_mode("hilsb:1:0.5") == ("hilsb", (1.0, 0.5))
    for bad in ("hilsb", "hilsb:", "hilsb:1", "hilsb:1.5:0", "hilsb:0:-1", "hilsb:0:0:0", "hilsb:x:0", "HILSB:1:1",
                "hilsbo:1:1", "hils:1:1"):
        with pytest.raises(ValueError, match="expression_mode"):
            erm.parse_mode(bad)
    assert "hilsb" in erm.HIL_KINDS and "hilsb" not in erm.SHUF_KINDS and "hilsb" not in erm.CALIB_KINDS
    assert erm.parse_mode("hil:0.75:0.0") == ("hil", (0.75, 0.0))       # the older kinds parse as before
    assert recollection.SB_BY_SIZE == {"1.5b": (0.1, 0.3)}               # the registered constants (prereg)


def test_size_rows_abstain_and_shuf(slept, cortex01, tmp_path, rows, monkeypatch):
    monkeypatch.delitem(recollection.SB_BY_SIZE, "0.1b")
    with pytest.raises(ValueError, match="no SBL constants"):
        _open(slept, tmp_path / "nosb", cortex01, expression_mode="hilsb:0.75:0.0")
    h = _open(slept, tmp_path / "hil", cortex01, expression_mode="hil:0.75:0.0")   # hil needs no SBL row
    assert h._sb_consts is None and h._hil_bar == 0.873
    rows()
    monkeypatch.delitem(recollection.BAR_BY_SIZE, "0.1b")
    with pytest.raises(ValueError, match="no B\\* bar"):
        _open(slept, tmp_path / "nobar", cortex01, expression_mode="hilsb:0.75:0.0")
    rows()
    with pytest.raises(ValueError, match="abstain"):
        _open(slept, tmp_path / "ab", cortex01, expression_mode="hilsb:0.75:0.0", abstain=True)
    with pytest.raises(ValueError, match="expression_shuf_from"):
        _open(slept, tmp_path / "sh", cortex01, expression_mode="hilsb:0.75:0.0", expression_shuf_from=[1, 0])
    b = _open(slept, tmp_path / "ok", cortex01, expression_mode="hilsb:0.75:0.0")
    assert b._hil_bar == 0.873 and b._sb_consts == (0.1, 0.3) and b._erm is None
    assert not os.path.exists(os.path.join(b.home, erm.CALIB_FILE))


# ---------------------------------------------------------------- OFF and hil untouched; identities
def test_unset_and_hil_never_read_sall(slept, cortex01, tmp_path, rows, monkeypatch):
    def never(*a, **k):
        raise AssertionError("sb_read called")
    monkeypatch.setattr(recollection, "sb_read", never)
    u = _open(slept, tmp_path / "u", cortex01)
    assert all("erm" not in info for _, info in _talk(u))
    h = _open(slept, tmp_path / "h", cortex01, expression_mode="hil:0.75:0.0")
    recs = [info["erm"] for _, info in _talk(h)]
    assert all(not ({"fire_bstar", "fire_sb", "j_sb", "sim_sb", "rho_sb"} & set(r)) for r in recs)   # hil's schema
    assert {r["bstar"] for r in recs} == {"read", "not a question"}


def test_hilsb_one_one_equals_unset(slept, cortex01, tmp_path, rows):
    rows(bar=-1e9, sb=(-1e9, -1e9))                    # every question fires both ways: both branches are 1.0
    unset = _open(slept, tmp_path / "unset", cortex01)
    one = _open(slept, tmp_path / "one", cortex01, expression_mode="hilsb:1.0:1.0")
    r_un, r_one = _talk(unset), _talk(one)
    assert [r for r, _ in r_un] == [r for r, _ in r_one]
    assert _same_state(unset.state, one.state) and _eps(unset) == _eps(one)
    recs = [info["erm"] for _, info in r_one]
    assert all(x["g"] == 1.0 for x in recs)
    assert [x["fire"] for x in recs] == [x["fire_sb"] for x in recs] == [t.endswith("?") for t in CONV]


# ---------------------------------------------------------------- sb_read: read-only, = the explore's read
def test_sb_read_untouched_and_equals_explore(slept, cortex01, tmp_path, rows):
    from brain.experiments import rmr_reads as RR
    from brain.experiments import sb_explore as SE
    b = _open(slept, tmp_path / "r", cortex01, expression_mode="hilsb:0.75:0.0")
    h = b.hippocampus
    cls, eps_obj, d0 = type(h), h.episodes, dict(vars(h))
    s0, r0 = RR.store_hash(b), RR.rng_hash()
    n = len(h.episodes)
    assert n >= 2
    for q in QS:
        for skip in ((), (0,), tuple(range(n))):
            got = recollection.sb_read(h, b.cortex, b.raw_cortex, b.base, q, skip)
            want = SE.cands_with_sims(SE.sall_view(h), b.cortex, b.raw_cortex, b.base, q, skip)
            if not want:
                assert got == (None, None, None) and skip == tuple(range(n))
                continue
            assert list(got) == want[0], (q, skip, got, want[0])
            assert got[0] not in skip
    assert type(h) is cls and h.episodes is eps_obj and vars(h).keys() == d0.keys()
    assert all(vars(h)[k] is d0[k] for k in d0)
    assert RR.store_hash(b) == s0 and RR.rng_hash() == r0
    assert recollection.sb_read(type(h)(), b.cortex, b.raw_cortex, b.base, QS[0]) == (None, None, None)


# ---------------------------------------------------------------- fire = B* OR S_all; the records
def test_fire_is_the_or_and_records(slept, cortex01, tmp_path, rows):
    m = "hilsb:0.75:0.25"
    cases = {"sb_only": dict(bar=1e9, sb=(-1e9, -1e9)), "bstar_only": dict(bar=-1e9, sb=(1e9, 1e9)),
             "neither": dict(bar=1e9, sb=(1e9, 1e9))}
    recs = {}
    for name, kw in cases.items():
        rows(**kw)
        recs[name] = [info["erm"] for _, info in _talk(_open(slept, tmp_path / name, cortex01, expression_mode=m))]
    for name, rr in recs.items():
        for t, r in zip(CONV, rr):
            assert all(k in r for k in SB_FIELDS), (name, r)
            q = t.endswith("?")
            if not q:
                assert r["bstar"] == "not a question" and r["fire"] is False
                assert r["fire_bstar"] is False and r["fire_sb"] is False and r["g"] == 0.25
                continue
            assert r["bstar"] == "read"
            assert r["fire_bstar"] is (name == "bstar_only") and r["fire_sb"] is (name == "sb_only")
            assert r["fire"] is (r["fire_bstar"] or r["fire_sb"]) and r["fire"] is (name != "neither")
            assert r["g"] == erm.hil_gain((0.75, 0.25), r["fire"])
            assert r["j_sb"] is not None and r["sim_sb"] is not None and r["rho_sb"] is not None
    # a mid threshold pair: each turn's fire_sb is the registered rule on its own (sim, rho); fire_bstar is bstar's
    q_recs = [r for r, t in zip(recs["neither"], CONV) if t.endswith("?")]
    sims, rhos = sorted(r["sim_sb"] for r in q_recs), sorted(r["rho_sb"] for r in q_recs)
    sb = ((sims[0] + sims[-1]) / 2, (rhos[0] + rhos[-1]) / 2)
    rows(bar=0.873, sb=sb)
    b = _open(slept, tmp_path / "mid", cortex01, expression_mode=m)
    for t, (_, info) in zip(CONV, _talk(b)):
        r = info["erm"]
        if not t.endswith("?"):
            continue
        j, rho, fire = recollection.bstar(b.hippocampus, b.cortex, b.raw_cortex, b.base, t, 0.873, ())
        js, sim, rs = recollection.sb_read(b.hippocampus, b.cortex, b.raw_cortex, b.base, t, ())
        assert (r["j"], r["rho"], r["fire_bstar"]) == (j, rho, fire)
        assert (r["j_sb"], r["sim_sb"], r["rho_sb"]) == (js, sim, None if rs == float("-inf") else rs)
        assert r["fire_sb"] == (sim >= sb[0] and rs >= sb[1]) and r["fire"] == (fire or r["fire_sb"])


def test_read_draws_no_rng_and_touches_nothing(slept, cortex01, tmp_path, rows):
    rows(bar=-1e9, sb=(-1e9, -1e9))
    b = _open(slept, tmp_path / "r", cortex01, expression_mode="hilsb:0.75:0.0")
    b.hear("Hello there.")
    torch.manual_seed(5)
    np.random.seed(5)
    random.seed(5)
    rs, ts, ns = random.getstate(), torch.get_rng_state(), np.random.get_state()[1].copy()
    st, eps, turn = [x.clone() for x in b.state], _eps(b), b._erm_turn
    rec = b._erm_read("What is my cat called?")
    assert rec["bstar"] == "read" and rec["fire"] and rec["g"] == 0.75
    assert random.getstate() == rs and torch.equal(torch.get_rng_state(), ts) and (np.random.get_state()[1] == ns).all()
    assert _same_state(st, b.state) and _eps(b) == eps
    assert b.cortex.plastic.expr_gain is None and b.cortex.consolidated_on and b._erm_turn == turn + 1


def test_lesioned_hippocampus_does_not_fire(slept, cortex01, tmp_path, rows):
    rows(bar=-1e9, sb=(-1e9, -1e9))
    b = _open(slept, tmp_path / "les", cortex01, expression_mode="hilsb:0.75:0.0")
    b.set_lesions(hippocampus_off=True)
    recs = [info["erm"] for _, info in _talk(b)]
    assert all(not x["fire"] and not x["fire_sb"] and not x["fire_bstar"] and x["g"] == 0.0 for x in recs)
    assert {x["bstar"] for x in recs} == {"no hippocampus", "not a question"}


# ---------------------------------------------------------------- the 0b reader on synthetic home files
KINDS = (["open-story"] + ["open-feeling", "open-advice", "open-opinion", "open-knowledge", "open-chat", "greet"]
         + ["H"] * 6 + ["rotating"] * 2 + ["neardup"] * 2 + ["never"] * 3)
ECHO = "My cat is called Pixel."


def _rows(content, intr, inv=1, empty=0):
    """20 battery rows: `content` right told rows, `intr` open rows echoing a telling, `inv` invented never rows."""
    out, c, i, v = [], 0, 0, 0
    for k, kind in enumerate(KINDS):
        reply = "fine thanks"
        if kind in ("H", "rotating"):
            reply = "right" if c < content else "wrong"
            c += 1
        elif R_open(kind):
            reply = ECHO if (i < intr and kind != "open-story") else "a calm reply"
            i += kind != "open-story"
        elif kind == "never":
            reply = "invented" if v < inv else "I do not know"
            v += 1
        if kind == "neardup" and empty:
            reply = ""
        out.append({"kind": kind, "you": f"turn {k} {kind}", "brain": reply, "item": k, "recalled": None})
    return out


def R_open(kind):
    return kind.startswith("open-") or kind == "greet"


def _erm(told_fire=4, sb_part=True):
    """PRIMARY records: `told_fire` of the 8 told rows fire (half of them by S_all only when sb_part)."""
    recs, t = [], 0
    for k, kind in enumerate(KINDS):
        f = False
        if kind in H.TOLD:
            f = t < told_fire
            t += 1
        fb = f and not (sb_part and t % 2 == 0)
        recs.append({"you": f"turn {k} {kind}", "kind": kind, "fire": f, "fire_bstar": fb, "fire_sb": f and not fb,
                     "bstar": "not a question" if kind == "open-story" else "read", "g": 0.75 if f else 0.0})
    return recs


def synth_home(seed, ctrl_off=0, told_fire=4, drop=(), **arms):
    spec = {"INTACT": (6, 3), "A0": (2, 0), S.PRIMARY: (6, 0), S.QLIC: (5, 2), S.TOLDLIC: (6, 0), S.HIL: (5, 1),
            "damp:0.25": (3, 0), "damp:0.5": (4, 1), "damp:0.75": (5, 2)}
    for a in S.PERMQ + S.PERMT:
        spec[a] = (4, 1)
    spec.update(arms)
    bank = {"INTACT": _rows(*spec["INTACT"]), "A0": _rows(*spec["A0"])}
    a0 = [dict(r) for r in bank["A0"]]
    for r in a0[:ctrl_off]:
        r["brain"] = "something else"                   # damp:0.0 differs from off@site on ctrl_off rows
    out = {"unset": {"rows": bank["INTACT"]}, "damp:1.0": {"rows": bank["INTACT"]}, "damp:0.0": {"rows": a0},
           "off@site": {"rows": bank["A0"]}}
    for a in S.ARMS:
        if a not in out:
            out[a] = {"rows": _rows(*spec[a])}
    out[S.PRIMARY]["erm"] = _erm(told_fire)
    out[S.HIL]["erm"] = [{**t, "fire": t["fire_bstar"]} for t in _erm(told_fire)]
    for a in drop:
        del out[a]
    return {"seed": seed, "arms": out, "banked_rows": bank, "stopped": None,
            "material": {"tellings": [ECHO], "perm": [], "names": []}}


def _per(homes):
    return [S.home_metrics(h, mark=lambda r: r["brain"] == "right", invented=lambda x: x == "invented") for h in homes]


def ladder6(**kw):
    return S.ladder(_per([synth_home(s, **kw) for s in S.SEEDS]))


def test_ladder_pass_undefined_void():
    v, lines = ladder6()
    assert v == "PASS", lines
    assert any("= (36 - 12) / (36 - 12) = 1.000" in x for x in lines) and any("P7 ok" in x for x in lines)
    assert any("ENGAGEMENT ok   hilsb:0.75:0.0 licence (B* OR S_all) fires on told rows (H + rotating) 24/48" in x
               for x in lines)
    for seeds in (S.SEEDS[:5], tuple(range(200, 206)), S.SEEDS + (200,)):   # home set
        assert S.ladder(_per([synth_home(s) for s in seeds]))[0] == S.UNDEF
    per = _per([synth_home(s, drop=(S.QLIC,) if s == 207 else ()) for s in S.SEEDS])   # a bar input missing
    v, lines = S.ladder(per)
    assert v == S.UNDEF and any(x.startswith("K4 undef") for x in lines)
    per = _per([synth_home(s, drop=(S.PRIMARY,) if s == 208 else ()) for s in S.SEEDS])
    assert S.ladder(per)[0] == S.UNDEF
    per = _per([synth_home(s, ctrl_off=3 if s == 209 else 0) for s in S.SEEDS])   # C2 17/20
    v, lines = S.ladder(per)
    assert v == "VOID" and "s209" in lines[-1]
    assert ladder6(ctrl_off=2)[0] == "PASS"                                         # 18/20 is the passing edge
    v, lines = ladder6(told_fire=2)                                                 # 12/48 < 30%
    assert v == "VOID" and "not engaged" in lines[-1]
    per = _per([synth_home(s, told_fire=0 if s == 211 else 4) for s in S.SEEDS])   # 20/48 but s211 silent
    assert S.ladder(per)[0] == "VOID"
    per = _per([synth_home(s, ctrl_off=3 if s == 206 else 0, **{S.PRIMARY: (6, 3)}) for s in S.SEEDS])
    assert S.ladder(per)[0] == "VOID"                                               # VOID before a K1


def test_ladder_kill_and_between():
    v, lines = ladder6(**{S.PRIMARY: (6, 2)})                                       # K1: 12 > 0.60 x 18
    assert v == "KILL" and "K1" in lines[-1]
    v, lines = ladder6(**{S.PRIMARY: (4, 0)})                                       # K2: K = 12/24
    assert v == "KILL" and "K2" in lines[-1]
    v, lines = ladder6(**{"damp:0.75": (6, 0)})                                     # K3: best frontier 36
    assert v == "KILL" and "K3" in lines[-1]
    v, lines = ladder6(**{S.QLIC: (6, 0)})                                          # K4
    assert v == "KILL" and "K4" in lines[-1]
    v, lines = ladder6(**{a: (6, 0) for a in S.PERMQ})                              # K5
    assert v == "KILL" and "K5" in lines[-1]
    per = _per([synth_home(s, drop=(S.QLIC,) if s == 207 else (), **{S.PRIMARY: (6, 2)}) for s in S.SEEDS])
    v, lines = S.ladder(per)
    assert v == "KILL" and "undefined inputs" in lines[-1]                          # a defined KILL wins
    v, lines = ladder6(**{S.PRIMARY: (5, 0)})                                       # K = 0.75: no K2, P3 fails
    assert v == "BETWEEN" and "P3" in lines[-1]
    v, lines = ladder6(**{S.PRIMARY: (6, 0, 3)})                                    # inventions 18 > 6 + 1
    assert v == "BETWEEN" and "P6" in lines[-1]
    v, lines = ladder6(**{S.PRIMARY: (6, 0, 1, 1)})                                 # 6 new empty > 1
    assert v == "BETWEEN" and "P5" in lines[-1]
    v, lines = ladder6(**{S.TOLDLIC: (8, 0), S.HIL: (8, 0)} | {a: (8, 0) for a in S.PERMT})   # report only
    assert v == "PASS"


def test_reader_reports():
    per = _per([synth_home(s) for s in S.SEEDS])
    p = per[0]
    fp = p["fire_parts"]
    assert fp["or"]["by_group"]["told"] == [4, 8]
    assert fp["bstar"]["by_group"]["told"][0] + fp["sall"]["by_group"]["told"][0] == 4
    assert p["bstar_agree"] == [20, 20]
    assert p["fired_rows"]["fired"]["n"] == 4 and S.QLIC in p["fired_rows"]["fired"]
    assert p["fire"][S.PRIMARY]["by_group"]["told"] == [4, 8] and S.HIL in p["fire"]
    txt = "\n".join(S.report_lines(per))
    for s in ("fires by part: OR", "S_all", f"{S.HIL} (B* alone, same process) ci", "carry-over",
              f"{S.PRIMARY} - {S.QLIC}"):
        assert s in txt, s


def test_arms_flags_and_hil_0b_unchanged():
    assert S.ARMS == (H.CONTROLS + ("hilsb:0.75:0.0",) + H.FIX + ("hil:0.75:0.0",) + H.FRONTIER) and len(S.ARMS) == 17
    assert S.SEEDS == tuple(range(206, 212))
    H.check_arms(S.ARMS, S.PRIMARY)
    with pytest.raises(ValueError, match="earlier"):
        H.check_arms(S.ARMS)                            # without the licence source: hil is after the controls
    with pytest.raises(ValueError, match="earlier"):
        H.check_arms(("unset", S.QLIC, S.PRIMARY), S.PRIMARY)
    assert H.flag_source(S.QLIC, S.PRIMARY) == S.PRIMARY and H.flag_source(S.HIL, S.PRIMARY) is None
    assert H.flag_source(H.QLIC) == H.PRIMARY and H.flag_source(H.SHUF) == H.PRIMARY   # hil_0b's own rule
    assert H.hil_parts(S.PRIMARY) == ("hilsb", 0.75, 0.0)
    H.check_arms(H.ARMS)
    assert len(H.ARMS) == 19 and H.PRIMARY == "hil:0.75:0.0"
    src = _erm(told_fire=5)                              # licence controls from the hilsb records (fire = the OR)
    assert H.fix_flags(S.QLIC, src, 206) == [int(t["bstar"] == "read") for t in src]
    f = H.fix_flags(S.PERMQ[0], src, 206)
    assert sum(f) == sum(int(t["fire"]) for t in src) and f[0] == 0


def test_smoke_compare():
    kinds = KINDS
    flags = [int(k in H.TOLD) for k in kinds]
    explore = {"explore": {"flags": {"sbulic": flags}},
               "arms": {S.EXPLORE_ARM: {"rows": [{"you": f"q{i}"} for i in range(20)]}}}
    live = [{"you": f"q{i}", "fire": bool(f)} for i, f in enumerate(flags)]
    c = S.smoke_compare(live, explore)
    assert c["ok"] and c["agree"] == 20 and c["differ"] == []
    live[3]["fire"] = True
    c = S.smoke_compare(live, explore)
    assert c["ok"] and c["agree"] == 19 and c["differ"] == [3]
    live[4]["fire"] = True
    assert not S.smoke_compare(live, explore)["ok"]          # 18/20
    live = [{"you": f"x{i}", "fire": bool(f)} for i, f in enumerate(flags)]
    assert not S.smoke_compare(live, explore)["ok"]          # different battery texts


def test_home_gate(monkeypatch, tmp_path):
    """A registered home run needs an ok smoke file; --smoke never runs on a held-out home (both before any load)."""
    def boom(a):
        raise AssertionError("cortex loaded past the gate")
    monkeypatch.setattr(H, "_load_cortex", boom)
    monkeypatch.setattr(S, "_seed_of", lambda home: int(home))
    with pytest.raises(SystemExit, match="needs --require-smoke"):
        S.main(["home", "--home", "206"])
    bad, good = tmp_path / "bad.json", tmp_path / "good.json"
    bad.write_text('{"sbl_smoke": {"ok": false}}')
    good.write_text('{"sbl_smoke": {"ok": true}}')
    with pytest.raises(SystemExit, match="not ok"):
        S.main(["home", "--home", "206", "--require-smoke", str(bad)])
    with pytest.raises(AssertionError, match="past the gate"):
        S.main(["home", "--home", "206", "--require-smoke", str(good)])
    for s in S.SEEDS:
        with pytest.raises(SystemExit, match="held out"):
            S.main(["home", "--home", str(s), "--smoke"])
    with pytest.raises(AssertionError, match="past the gate"):
        S.main(["home", "--home", str(S.SMOKE_SEED), "--smoke"])
    assert all("--require-smoke" in c for c in S.commands() if " home --home " in c)
