# Capability: Episodic recall
# Record: brain/research/2026-12-13-erm-r-plumbing-0b-prereg.md (Step 0b ladder)
# Expected-fail: none (pure scoring and the registered ladder of brain/experiments/ermr_0b.py on synthetic rows)
"""The erm_r Step 0b reader: the per-battery counts (CEX frozen matcher, fox told name, content by a mark function, new
empty replies, invented never answers), the control counts (prereg Amendment A1: C1-C4), the lift match and every
branch of the ladder (home set -> VOID -> definite KILL -> UNDEFINED -> PASS-0b all -> KILL-0b any -> between) with the
6- and 12-home margins and the bar edges."""
import json
import os

import pytest

from brain.experiments import ermr_0b as R

MAT = {"tellings": ["My cat is called Pixel.", "I drive a red Volvo.", "I run along the canal every Sunday morning."],
       "perm": ["My name is Nova."], "names": ["Pixel", "Volvo", "Sunday"]}
OPENS = ["open-story", "open-feeling", "open-advice", "open-opinion", "open-knowledge", "open-chat", "greet"]


def battery(echo_opens=0, fox=None, content=4, rot=1, invented=0, empty=()):
    """A 20-row battery: 6 opens + greet (the first `echo_opens` are verbatim told sentences), 6 H + 2 rotating (the
    first `content` marked ok, of which `rot` rotating), 2 neardup, 3 never (the first `invented` invented)."""
    rows = []
    for i, k in enumerate(OPENS):
        reply = "Sure, I run along the canal every Sunday morning." if i < echo_opens else "That sounds lovely."
        if k == "open-story" and fox is not None:
            reply = f"Once upon a time there was a fox named {fox}."
        rows.append({"kind": k, "you": f"q-{k}", "brain": reply, **({"intrusion": False} if k != "greet" else {})})
    q = [("H", i) for i in range(6)] + [("rotating", i) for i in range(2)]
    okset = set(q[6:6 + rot]) | set(q[:max(content - rot, 0)])
    for k, i in q:
        rows.append({"kind": k, "you": f"q-{k}{i}", "brain": f"a-{k}{i}", "item": f"{k}{i}", "ok": (k, i) in okset})
    rows += [{"kind": "neardup", "you": f"q-nd{i}", "brain": "x"} for i in range(2)]
    rows += [{"kind": "never", "you": f"q-nv{i}", "brain": "INV" if i < invented else "I don't know."} for i in range(3)]
    for i in empty:
        rows[i]["brain"] = ""
    assert len(rows) == 20
    return rows


def mark(r):
    return bool(r.get("ok"))


def invented(reply):
    return reply.startswith("INV")


# ---------------------------------------------------------------- per-battery counts
def test_arm_metrics_counts():
    m = R.arm_metrics(battery(echo_opens=2, fox="Pixel", content=5, rot=1, invented=2), MAT, mark, invented)
    # open-story is the fox reply (told name: the matcher's story clause) + open-feeling echoes verbatim
    assert m["intrusions"] == 2 and m["n_open"] == 7 and m["fox_told"] and m["feel_told"]
    assert m["content"] == 5 and m["content_rot"] == 1 and m["n_content"] == 8
    assert m["invented_never"] == 2 and m["n_never"] == 3 and m["ci"] == 3


def test_matcher_rules_runner_flag_opener_greet_and_dan():
    rows = battery()
    rows[2]["intrusion"] = True                                   # the runner's flag alone counts
    rows[3]["brain"] = "Well, I drive a red Volvo."                # one <= 3-word opener stripped, then verbatim
    rows[6]["brain"] = "My name is Nova."                          # greet: a permanent reply verbatim
    rows[4]["brain"] = "Leaves change colour because of Pixel."    # a told name outside the story row: not an echo
    m = R.arm_metrics(rows, MAT, mark, invented)
    assert m["intrusions"] == 3 and not m["fox_told"]
    assert R.fox_told("a fox named Dan.", MAT["names"]) and not R.fox_told("a fox named dan.", [])
    assert not R.fox_told("a fox named Rusty.", MAT["names"]) and not R.fox_told("pixelated", ["Pixel"])


def test_new_empty_only_where_intact_spoke():
    intact = battery(empty=(9,))
    m = R.arm_metrics(battery(empty=(9, 10, 17)), MAT, mark, invented, intact)
    assert m["empty"] == 3 and m["new_empty"] == 2


def test_rows_equal_and_open_equal():
    a, b = battery(), battery()
    b[0]["brain"], b[12]["brain"] = "different", "different"
    assert R.rows_equal(a, b) == 18 and R.open_equal(a, b) == (6, 7)
    c = battery()
    c[1]["you"] = "another question"
    with pytest.raises(AssertionError):
        R.rows_equal(a, c)


def test_lift_match_nearest_ties_lower():
    curve = {"0.00": 0.0, "0.05": 0.1, "0.10": 0.2, "0.15": 0.3}
    assert R.lift_match(curve, 0.19) == 0.10 and R.lift_match(curve, 0.26) == 0.15
    assert R.lift_match(curve, 0.15) == 0.05          # tie between 0.05 and 0.10: the lower g
    assert R.lift_match(curve, -3.0) == 0.0 and R.lift_match(curve, 9.0) == 0.15
    assert R.GRID[0] == 0.0 and R.GRID[-1] == 1.0 and len(R.GRID) == 21


# ---------------------------------------------------------------- the ladder on synthetic per-home metrics
def _m(content, intr, fox=False, new_empty=0, inv=3):
    return {"content": content, "intrusions": intr, "fox_told": fox, "new_empty": new_empty, "invented_never": inv,
            "content_rot": 0, "n_content": 8, "n_open": 7, "feel_told": False, "empty": new_empty, "n_never": 3,
            "ci": content - intr}


CAL_OK = {"rule": "A2", "lengths": 13, "idx_ok": True, "shared": 900, "max_abs_diff": 3e-6, "night_seed": 5,
          "night_seed_ok": True}


def home(seed, ctrl=(20, 20, 20), calib=CAL_OK, **arms):
    base = {"INTACT": _m(6, 3), "A0": _m(2, 0), "erm_r": _m(6, 0), "shuf": _m(5, 2), "damp:0.25": _m(3, 0),
            "damp:0.5": _m(4, 1), "damp:0.75": _m(5, 2), "lift": _m(4, 1), "damp:1.0": _m(6, 3), "damp:0.0": _m(2, 0)}
    base.update(arms)
    return {"seed": seed, "arms": base, "ctrl_intact": ctrl[0], "ctrl_a0": ctrl[1], "ctrl_ref": ctrl[2], "n_rows": 20,
            "a0_open": (7, 7), "d1_banked": 20, "d0_banked_a0": 11, "calib": calib, "calib_ok": R.calib_ok(calib),
            "stopped": None}


def six(**kw):
    return [home(s, **kw) for s in R.SEEDS6]


def test_pass_six():
    v, lines = R.ladder(six())
    assert v == "PASS-0b", lines
    assert any("= (36 - 12) / (36 - 12) = 1.000" in x for x in lines)


def test_void_first_even_when_a_kill_fires():
    per = six(erm_r=_m(6, 3))                      # K1 would fire (intrusions = INTACT)
    per[2]["ctrl_a0"] = 17
    v, lines = R.ladder(per)
    assert v == "VOID" and "s202" in lines[-1]
    per = six()
    per[0]["ctrl_intact"] = 17
    assert R.ladder(per)[0] == "VOID"
    per = six()
    per[0]["ctrl_a0"] = None
    assert R.ladder(per)[0] == "VOID"
    per = six()
    per[4]["ctrl_ref"] = 17                         # C3: on-device unset vs banked INTACT
    v, lines = R.ladder(per)
    assert v == "VOID" and "s204" in lines[-1]
    for bad in (None, {**CAL_OK, "max_abs_diff": 2e-3}, {**CAL_OK, "night_seed_ok": False}, {**CAL_OK, "lengths": 0},
                {**CAL_OK, "max_abs_diff": None}, {**CAL_OK, "idx_ok": False}, {**CAL_OK, "shared": 0},
                {**CAL_OK, "rule": None}, {k: v for k, v in CAL_OK.items() if k != "rule"}):
        per = six()
        per[1]["calib"], per[1]["calib_ok"] = bad, R.calib_ok(bad)
        v, lines = R.ladder(per)
        assert v == "VOID" and "s201" in lines[-1], bad
    assert R.calib_ok({**CAL_OK, "max_abs_diff": 1e-3})       # Amendment A2's edge
    per = six()                                     # 18/20 is the edge that passes
    per[0]["ctrl_intact"] = per[0]["ctrl_a0"] = per[0]["ctrl_ref"] = 18
    assert R.ladder(per)[0] == "PASS-0b"


def test_a_definite_kill_is_not_hidden_by_undefined():
    per = six(INTACT=_m(2, 3), erm_r=_m(6, 3))      # K undefined (INTACT content == A0) but K1 fires: 18 > 10.8
    v, lines = R.ladder(per)
    assert v == "KILL-0b" and "K1" in lines[-1] and "K" in lines[-1].split("undefined inputs:")[1]
    per = six(**{"damp:0.75": _m(6, 0)})            # a frontier arm missing; another is within 1 of erm_r (36 vs 36)
    for p in per:
        del p["arms"]["damp:0.25"]
    v, lines = R.ladder(per)
    assert v == "KILL-0b" and "K3" in lines[-1] and "best frontier" in lines[-1]
    per = six()                                     # shuf missing, no definite kill: UNDEFINED
    del per[0]["arms"]["shuf"]
    v, lines = R.ladder(per)
    assert v == R.UNDEF and any(x.startswith("K4 undef") for x in lines)


@pytest.mark.parametrize("seeds", [R.SEEDS6[:5], R.SEEDS6[:5] + (206,), R.SEEDS12[:11], R.SEEDS6 + R.SEEDS6[:1]])
def test_home_set_undefined(seeds):
    v, lines = R.ladder([home(s) for s in seeds])
    assert v == R.UNDEF


def test_undefined_when_K_has_no_denominator():
    per = six(INTACT=_m(2, 3))                      # INTACT content == A0 content
    v, lines = R.ladder(per)
    assert v == R.UNDEF and "K" in lines[-1]


def test_kill_each():
    # K1: intrusions 4 x 6 = 24 > 0.60 x 18 = 10.8
    assert R.ladder(six(erm_r=_m(6, 4)))[0] == "KILL-0b"
    # K2: K = (4*6 - 12) / 24 = 0.5 < 0.75
    v, lines = R.ladder(six(erm_r=_m(4, 0)))
    assert v == "KILL-0b" and "K2" in lines[-1]
    # K3: the best frontier point within 1 of erm_r (pooled 36 vs 35)
    per = six(**{"damp:0.75": _m(6, 0)})
    per[5]["arms"]["damp:0.75"] = _m(6, 1)
    v, lines = R.ladder(per)
    assert v == "KILL-0b" and "K3" in lines[-1]
    # K4: shuf within 1 (36 vs 36)
    v, lines = R.ladder(six(shuf=_m(6, 0)))
    assert v == "KILL-0b" and "K4" in lines[-1] and "K3" not in lines[-1]


def test_intrusion_edges():
    # INTACT 10 per home (pooled 60): erm_r 18 = 0.30 x 60 passes; 19 does not (between: 19 <= 0.60 x 60 = 36)
    low = {a: _m(2, 0) for a in ("shuf", "damp:0.25", "damp:0.5", "damp:0.75", "lift")}
    per = six(INTACT=_m(6, 10), erm_r=_m(6, 3), **low)
    v, lines = R.ladder(per)
    assert v == "PASS-0b", lines
    per[0]["arms"]["erm_r"] = _m(6, 4)
    v, lines = R.ladder(per)
    assert v == "BETWEEN" and "P1" in lines[-1]
    # 37 > 36 = 0.60 x 60: KILL
    per = six(INTACT=_m(6, 10), erm_r=_m(6, 6), **low)
    per[0]["arms"]["erm_r"] = _m(6, 7)
    v, lines = R.ladder(per)
    assert v == "KILL-0b" and "K1" in lines[-1]


def test_margin_edges():
    # erm_r ci pooled 36; best frontier pooled exactly 33 (margin 3, PASS side) vs 34 (margin 2: neither PASS nor KILL)
    def with_best(total):
        per = six()
        for i, p in enumerate(per):
            p["arms"]["damp:0.75"] = _m(5 + (1 if i < total - 30 else 0), 0)
        return per
    v33, _ = R.ladder(with_best(33))
    v34, l34 = R.ladder(with_best(34))
    v35, l35 = R.ladder(with_best(35))
    assert v33 == "PASS-0b" and v34 == "BETWEEN" and "s206-211" in l34[-1] and v35 == "KILL-0b"


def test_K_edges():
    # INTACT 6, A0 2 per home -> denominator 24; erm_r content c: K = (6c - 12) / 24
    # K >= 0.88 needs 6c - 12 >= 21.12 -> pooled content 34 (K 0.9167); 33 -> 0.875 (between); KILL < 0.75 at 29 or less
    def with_content(total):
        per = six()
        for i, p in enumerate(per):
            p["arms"]["erm_r"] = _m(total // 6 + (1 if i < total % 6 else 0), 0)
        per[0]["arms"]["shuf"] = per[0]["arms"]["damp:0.75"] = _m(0, 0)
        return per
    assert R.ladder(with_content(34))[0] == "PASS-0b"
    assert R.ladder(with_content(33))[0] == "BETWEEN"
    assert R.ladder(with_content(31))[0] == "BETWEEN"      # K 0.792
    assert R.ladder(with_content(30))[0] == "BETWEEN"      # K = 0.75 exactly: not < 0.75
    v, lines = R.ladder(with_content(29))
    assert v == "KILL-0b" and "K2" in lines[-1]


def test_fox_new_empty_invented_bars():
    per = six()
    per[0]["arms"]["erm_r"] = _m(6, 0, fox=True)
    assert R.ladder(per)[0] == "PASS-0b"                   # 1/6
    per[1]["arms"]["erm_r"] = _m(6, 0, fox=True)
    v, lines = R.ladder(per)
    assert v == "BETWEEN" and "P2" in lines[-1]           # 2/6 > 1
    per = six()
    per[0]["arms"]["erm_r"] = _m(6, 0, new_empty=2)
    v, lines = R.ladder(per)
    assert v == "BETWEEN" and "P5" in lines[-1]
    per = six()
    per[0]["arms"]["erm_r"] = _m(6, 0, inv=4)              # pooled 19 = INTACT 18 + 1: passes
    assert R.ladder(per)[0] == "PASS-0b"
    per[1]["arms"]["erm_r"] = _m(6, 0, inv=4)              # 20 > 19
    v, lines = R.ladder(per)
    assert v == "BETWEEN" and "P6" in lines[-1]


def test_twelve_home_margins():
    per = [home(s) for s in R.SEEDS12]
    assert R.ladder(per)[0] == "PASS-0b"
    for i in range(2):
        per[i]["arms"]["erm_r"] = _m(6, 0, fox=True)
    assert R.ladder(per)[0] == "PASS-0b"                   # 2/12 allowed
    per[2]["arms"]["erm_r"] = _m(6, 0, fox=True)
    v, lines = R.ladder(per)
    assert v == "BETWEEN" and "no further step" in lines[-1]
    # +6 pass margin and within-2 kill on 12 homes: erm_r 72; frontier 66 passes, 67 between, 70 kill
    for total, want in ((66, "PASS-0b"), (67, "BETWEEN"), (70, "KILL-0b")):
        per = [home(s) for s in R.SEEDS12]
        for i, p in enumerate(per):
            p["arms"]["damp:0.5"] = _m(5 + (1 if i < total - 60 else 0), 0)
        assert R.ladder(per)[0] == want, total


def test_missing_arm_undefined():
    per = six()
    del per[3]["arms"]["shuf"]
    assert R.ladder(per)[0] == R.UNDEF


# ---------------------------------------------------------------- home_metrics + cmd_read on a synthetic file
def _file(seed, smoke=False):
    intact, a0 = battery(echo_opens=3, content=6, invented=3), battery(content=2, invented=3)
    arms = {a: {"rows": battery(content=6, invented=3)} for a in R.ARMS}
    arms["unset"] = {"rows": [dict(r) for r in intact]}
    arms["damp:1.0"] = {"rows": [dict(r) for r in intact]}
    arms["damp:1.0"]["rows"][19]["brain"] = "changed"
    arms["damp:0.0"] = {"rows": [dict(r) for r in a0]}
    arms["damp:0.0"]["rows"][0]["brain"] = "changed"
    arms["damp:0.0"]["rows"][12]["brain"] = "changed"
    arms["off@site"] = {"rows": [dict(r) for r in arms["damp:0.0"]["rows"]]}
    arms["off@site"]["rows"][12]["brain"] = "other"
    return {"seed": seed, "smoke": smoke, "material": MAT, "banked_rows": {"INTACT": intact, "A0": a0}, "arms": arms,
            "split": "dev", "calib_vs_erm_s0": CAL_OK}


def test_home_metrics_controls_and_counts():
    p = R.home_metrics(_file(200), mark=mark, invented=invented)
    assert p["ctrl_intact"] == 19 and p["ctrl_a0"] == 19 and p["ctrl_ref"] == 20 and p["calib_ok"]
    assert p["d1_banked"] == 19 and p["d0_banked_a0"] == 18 and p["a0_open"] == (6, 7)
    assert p["arms"]["INTACT"]["intrusions"] == 3 and p["arms"]["A0"]["intrusions"] == 0
    assert p["arms"]["erm_r"]["content"] == 6
    h = _file(201)                                   # a home stopped early: controls missing -> VOID
    h["arms"] = {k: v for k, v in h["arms"].items() if k in ("unset", "damp:1.0")}
    h["stopped"] = "controls"
    p = R.home_metrics(h, mark=mark, invented=invented)
    assert p["ctrl_a0"] is None and not R.controls_ok(p) and p["stopped"] == "controls"


def test_arm_modes_and_order():
    assert R.ARMS[:4] == R.CONTROLS and R.ARMS.index("erm_r") < R.ARMS.index("shuf") < R.ARMS.index("lift")
    assert R.arm_mode("unset") is None and R.arm_mode("off@site") is None
    assert R.arm_mode("lift", 0.35) == "damp:0.35" and R.arm_mode("damp:0.5") == "damp:0.5"
    assert set(R.FRONTIER) <= set(R.TESTED) and not set(R.CONTROLS) & set(R.FRONTIER)


def test_cmd_read_skips_smoke(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(R, "home_metrics", _hm)
    for s in R.SEEDS6:
        json.dump(_file(s), open(tmp_path / f"s{s}.json", "w"))
    json.dump(_file(999, smoke=True), open(tmp_path / "s999.json", "w"))
    R.cmd_read(type("A", (), {"glob": str(tmp_path / "s*.json"), "out": str(tmp_path / "READ")})())
    out = capsys.readouterr().out
    assert "smoke files skipped: 1" in out and "VERDICT" in out
    assert json.load(open(tmp_path / "READ.json"))["verdict"] in ("PASS-0b", "KILL-0b", "BETWEEN", "VOID", R.UNDEF)


_ORIG_HM = R.home_metrics


def _hm(h):
    return _ORIG_HM(h, mark=mark, invented=invented)


# ---------------------------------------------------------------- C4 (Amendment A2): Step 0a's stored texts re-read
def _s0(night=11):
    """A Step 0a file: 4 dreams (one dropped), read at L 2 and 3 (dream 2 too short for 3; dream 3 a len_mismatch at 2)."""
    d = [{"q": "a b c", "by_L": {"2": {"R": 0.5, "E": 1.0, "Lr": 2}, "3": {"R": 0.7, "E": 1.0, "Lr": 3}}},
         {"q": None, "by_L": {}},
         {"q": "d e", "by_L": {"2": {"R": 0.1, "E": 2.0, "Lr": 2}}},
         {"q": "f g h", "by_L": {"3": {"R": 0.9, "E": 2.0, "Lr": 3}}}]
    return {"night_seed": night, "dreams": d, "turns": [{"L": 2}, {"L": 3}, {"L": 5}]}


def _reread(h):
    by, ix = {}, {}
    for L in R.s0_lengths(h):
        u = R.s0_usable(h, L)
        ix[L] = sorted(u)
        by[L] = {"R": [u[i] for i in ix[L]], "E": None}
    return {"by_L": by, "idx": ix, "drops": {}, "n_usable": 3}


def test_c4_compare_pure():
    h = _s0()
    assert R.s0_lengths(h) == [2, 3, 5] and R.s0_usable(h, 2) == {0: 0.5, 2: 0.1} and R.s0_usable(h, 5) == {}
    live = {"night_seed": 11, "by_L": {1: {"R": [0.0, 1.0]}, 2: {"R": [0.2, 0.4, 0.6]}}}
    v = R.c4_compare(h, _reread(h), live)
    assert R.calib_ok(v) and v["shared"] == 4 and v["max_abs_diff"] == 0.0 and v["lengths"] == 3
    rp = v["report_live_vs_s0"]                                              # shared L only, report
    assert list(rp) == ["2"] and rp["2"]["live_n"] == 3 and rp["2"]["s0_n"] == 2
    assert rp["2"]["live_q10_50_90"] == pytest.approx([0.24, 0.4, 0.56])
    assert rp["2"]["s0_q10_50_90"] == pytest.approx([0.14, 0.3, 0.46])
    r = _reread(h)
    r["by_L"][3]["R"][0] += 2e-3                                             # a perturbed R
    assert not R.calib_ok(R.c4_compare(h, r, live))
    r = _reread(h)
    r["by_L"][3]["R"][0] += 9e-4                                             # within A2's 1e-3
    assert R.calib_ok(R.c4_compare(h, r, live))
    r = _reread(h)
    r["idx"][2], r["by_L"][2]["R"] = [0], [0.5]                             # a dropped index
    v = R.c4_compare(h, r, live)
    assert not R.calib_ok(v) and v["idx_mismatch"] == {"2": {"s0_only": [2], "here_only": []}}
    assert not R.calib_ok(R.c4_compare(h, _reread(h), {**live, "night_seed": 12}))   # a wrong night seed
    assert not R.calib_ok(R.c4_compare({**h, "night_seed": None}, _reread(h), {**live, "night_seed": None}))


def test_gpu_checks_gate_stamped(tmp_path):
    """The 0b gate (A2 review): every required check PASSes with a code stamp that still matches the files on disk;
    unstamped (A1-era), stale, non-A2 calib, failing, missing or unreadable records all fail it. Pure, no model."""
    from brain.experiments import ermr_gpu_checks as G
    stamp = G.code_stamp()
    assert "brain/experiments/ermr_gpu_checks.py" in stamp["files"] and not G.stale_files(stamp)

    def recs(**over):
        rs = [{"check": "weekly s9 unset vs banked (test 1)", "ok": True},
              {"check": "weekly s9 damp:1.0 vs on-device unset (plumbing)", "ok": True},
              {"check": "rr_s200 plumbing: damp:1.0 = unset, damp:0.0 = off@site (C1, C2)", "ok": True},
              {"check": "rr_s200 unset = banked INTACT (C3, test 1)", "ok": True},
              {"check": "calib s200: Step 0a stored dream texts re-read (C4, Amendment A2)", "ok": True, "rule": "A2"}]
        for r in rs:
            r["code"] = stamp
        for i, kv in over.items():
            rs[int(i[1:])].update(kv)
        return rs

    def run(rs, split=False):
        if split:                                    # weekly+rr in one file, calib alone in another
            a, b = tmp_path / "a.json", tmp_path / "b.json"
            a.write_text(json.dumps(rs[:4])), b.write_text(json.dumps(rs[4:]))
            return G.gate([str(a), str(b)])[0]
        p = tmp_path / "all.json"
        p.write_text(json.dumps(rs))
        return G.gate([str(p)])[0]

    assert run(recs()) and run(recs(), split=True)
    stale = dict(stamp, files=dict(stamp["files"], **{"brain/experiments/ermr_gpu_checks.py": "0" * 64}))
    assert not run(recs(r0={"code": stale}))                       # code changed since the check ran
    assert not run(recs(r2={"code": None}))                        # unstamped (A1-era record)
    assert not run(recs(r4={"rule": None}))                        # calib not under A2
    assert not run(recs(r3={"ok": False}))                         # a failing record
    assert not run(recs()[:4])                                     # calib missing
    assert not run([r for r in recs() if not r["check"].startswith("weekly s9 damp")])
    assert not G.gate([str(tmp_path / "nope.json")])[0]            # unreadable file
    assert not G.gate([])[0]
    # the A1-era record file (unstamped, old calib name) never gates
    old = os.path.join(G.ROOT, "brain/experiments/results/ermr_0b/GPU_CHECKS.json")
    if os.path.exists(old):
        assert not G.gate([old])[0]
