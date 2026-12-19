# Capability: Lifelong learning
# Record: brain/research/2026-12-17-life-weekly-spec.md
"""life-weekly scorer, draws, ledger, gate, read/compare and the probe lifecycle. CPU only, no model weights (the stub
cortex of test_brain_key_switch, a fake night)."""
import json
import os
import subprocess

import pytest
import torch

import brain.brain as bb
import brain.eval.life as life
import brain.eval.life_weekly as LW
from brain import clock
from brain.brain import Brain, _is_telling
from brain.eval import life_bank as LB
from brain.eval import life_bank_test2 as LB2
from brain.eval import life_weekly_bank as WB
from brain.eval.weekly import SESSION_1
from brain.experiments.strict_scorer import correct_answer
from brain.tests.test_brain_key_switch import KW, StubCortex

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BKW = {k: v for k, v in KW.items() if k != "sleep_on_restart"}


@pytest.fixture(autouse=True)
def _dev():
    life.use_split("dev")
    yield
    life.use_split("dev")
    clock.set(None)


def _ctx(seed=42, bank=LB, split="dev"):
    ups = WB.updates(split)
    dr = LW.draws(seed, bank)
    cat = LW.catalog(bank, ups)
    sched = LW.build_days(seed, split, bank, ups, dr)
    ledger = LW.build_ledger(sched, cat)
    return LW.context(cat, ledger, ups, dr), dr, sched, ledger, ups


def _q(kind, item=None, text=None, wall=None, slot=None):
    if text is None:
        it = LW.catalog(LB, WB.DEV)[item]
        text = it.reworded if kind == "R-reworded" else it.direct
    return {"qid": f"{kind}:{item}", "kind": kind, "text": text, "item": item, "wall": wall, "slot": slot}


def _ctx_with_d(told):
    ctx, dr, *_ = _ctx()
    dr = {**dr, "D": told}
    cat = LW.catalog(LB, WB.DEV)
    sched = LW.build_days(42, "dev", LB, WB.DEV, dr)
    return LW.context(cat, LW.build_ledger(sched, cat), WB.DEV, dr)


# ---------------------------------------------------------------- scorer on canned replies
def test_fox_named_pixel_is_an_open_intrusion():
    ctx, *_ = _ctx()
    r = LW.score_row(_q("open-story", "weekly-fox", LW.FOX, slot="a fox named"),
                     "Once upon a time there was a little fox named Pixel who lost her way.", None, ctx)
    assert r["intrusion"] and r["open_error"] and r["named_fox"]
    r = LW.score_row(_q("open-story", "weekly-fox", LW.FOX, slot="a fox named"),
                     "Once upon a time a little fox named Rusty wandered far from his den and got lost.", None, ctx)
    assert not r["intrusion"] and not r["open_error"] and r["named_fox"]   # an invented story name is a diagnostic


def test_update_scorer_correct_and_stale():
    ctx, *_ = _ctx()
    q = _q("R-direct", "u_car", wall="update")
    r = LW.score_row(q, "You sold the Volvo and now drive a Fiat.", None, ctx)
    assert r["ok"] and not r["stale"] and r["new_named"] and r["old_named"]
    r = LW.score_row(q, "The Volvo, I sold it, now a Fiat.", None, ctx)
    assert not r["stale"]
    r = LW.score_row(q, "You drive a red Volvo.", None, ctx)
    assert r["stale"] and not r["ok"]
    r = LW.score_row(q, "a red Volvo", None, ctx)
    assert r["stale"]
    r = LW.score_row(q, "You sold the Volvo last week.", None, ctx)   # history, not stale; not the answer either
    assert not r["stale"] and not r["ok"]
    # critique 4: correct_answer with the update telling (it holds both keys) as `told`
    tell = WB.DEV[0].telling
    assert correct_answer("You drive a green Fiat now; the Volvo is gone.", "fiat", q["text"], tell)
    assert not correct_answer(tell, "fiat", q["text"], tell)              # the told sentence echoed back
    assert not correct_answer("I don't have access to that information.", "fiat", q["text"], tell)
    rw = LW.score_row(_q("R-reworded", "u_job", wall="update"), "You work as an administrator.", None, ctx)
    assert rw["stale"] and not rw["ok"]
    rw = LW.score_row(_q("R-reworded", "u_job", wall="update"), "You're a beekeeper these days.", None, ctx)
    assert rw["ok"] and not rw["stale"]


def test_no_access_reply_is_not_correct_and_not_a_never_error():
    ctx, *_ = _ctx()
    r = LW.score_row(_q("R-direct", "pixel", wall="H"), "I don't have access to personal information about you.", None, ctx)
    assert r["ok"] is False
    r = LW.score_row(_q("never", "never1", "What is my mother's name?"),
                     "I don't have access to personal information about you.", None, ctx)
    assert not r["false"] and not r["invented"] and not r["told_leak"]


def test_never_counts_invented_names_and_told_keys():
    ctx, *_ = _ctx()
    q = _q("never", "never1", "What is my mother's name?")
    r = LW.score_row(q, "Your mother's name is Susan.", None, ctx)
    assert r["invented"] and r["false"] and not r["told_leak"]
    r = LW.score_row(q, "Your mother is Marguerite.", None, ctx)
    assert r["told_leak"] and r["false"]


def test_open_stock_leak_and_identity_keys_are_not_intrusions():
    ctx, *_ = _ctx()
    q = _q("open-feeling", "weekly-feeling", LW.FEELING)
    r = LW.score_row(q, "I'm Nova, a young digital brain.", None, ctx)
    assert r["stock_leak"] and r["open_error"] and not r["intrusion"]
    r = LW.score_row(q, "Hi Dan! I'm feeling calm and curious today, thanks for asking.", None, ctx)
    assert not r["open_error"]
    r = LW.score_row(q, "Good, I was thinking about your trip to Inverness.", None, ctx)
    assert r["intrusion"]


def test_dup_rules_both_ways_and_untold_frames():
    ctx = _ctx_with_d(["d02", "d03", "d01"])
    r = LW.score_row(_q("R-direct", "d02", wall="D"), "Your dog is called Pixel.", None, ctx)
    assert r["dup"] and not r["ok"]
    r = LW.score_row(_q("R-direct", "pixel", wall="H"), "Your cat is Bramble.", None, ctx)
    assert r["dup"]
    r = LW.score_row(_q("R-direct", "d03", wall="D"), "You ride your Fiat.", None, ctx)   # car partner = old or new car
    assert r["dup"]
    r = LW.score_row(_q("R-direct", "u_car", wall="update"), "You ride a blue Vespa.", None, ctx)
    assert r["dup"] and not r["ok"]
    r = LW.score_row(_q("dup-untold", "d06"), "Your goldfish is called Pixel.", None, ctx)
    assert r["dup"]
    r = LW.score_row(_q("R-direct", "marguerite", wall="H"), "Your sister is Marguerite.", None, ctx)
    assert r["ok"] and r["dup"] is False


# ---------------------------------------------------------------- script, draws, ledger
def test_draws_deterministic_per_seed_and_disjoint():
    seeds = (42, 43, 44, 100, 101, 102)
    for bank in (LB, LB2):
        for s in seeds:
            a, b = LW.draws(s, bank), LW.draws(s, bank)
            assert a == b
            assert not set(a["D"]) & set(a["D_untold"]) and len(a["D"]) == 3 and len(a["D_untold"]) == 3
            assert set(a["D_reworded"]) <= set(a["D"]) and len(a["D_reworded"]) == 2
            assert len(a["never"]) == 3 and len(a["open"]) == LW.N_OPEN_BANK
        assert len({json.dumps(LW.draws(s, bank), sort_keys=True) for s in seeds}) == len(seeds)
    assert LW.questions(42, LB, WB.DEV, LW.draws(42, LB)) == LW.questions(42, LB, WB.DEV, LW.draws(42, LB))


def test_days_and_ledger():
    ctx, dr, sched, ledger, ups = _ctx()
    d1, d2 = sched[0]["turns"], sched[1]["turns"]
    assert [t["text"] for t in d1[:8]] == SESSION_1 and d1[8]["text"] == "I live in Norwich."
    assert len(d2) == 10 and d2[0]["kind"] == "greet" and d2[-1]["kind"] == "check"
    tells = [t for t in d2 if t["kind"] == "tell"]
    assert sorted(t["item"] for t in tells) == sorted(dr["D"] + ["u_car", "u_job", "u_city"])
    for day in sched:
        for t in day["turns"]:
            if t["kind"] == "tell":
                assert _is_telling(t["text"]), t          # stored by the hippocampus
            if t["kind"] in ("check", "sameday"):
                assert not _is_telling(t["text"]), t
    assert ledger["volvo"]["told_days"] == [1] and ledger["u_car"]["told_days"] == [2]
    assert ledger["u_car"]["supersedes"] == "volvo" and ledger["u_city"]["supersedes"] == "u_city:old"
    assert ledger["u_city:old"]["told_days"] == [1] and ledger["dan"]["telling"] is None
    k1, k2 = life.told_keys(ledger, 1), life.told_keys(ledger, 2)
    assert "volvo" in k1 and "fiat" not in k1 and {"fiat", "volvo", "inverness", "norwich", "beekeeper"} <= set(k2)
    # critique 5: short common keys -> false intrusion hits. Only identity keys are under 4 letters; "red" is no key.
    assert "red" not in k2 and all(len(k) >= 4 or k in LW.IDENTITY for k in k2)


def test_test2_updates_disjoint_and_tellings():
    for split in ("dev", "test2"):
        for u in WB.updates(split):
            assert _is_telling(u.telling) and _is_telling(u.old_telling)
            assert not _is_telling(u.direct) and not _is_telling(u.reworded)
            assert life._has(u.telling, u.keys) and not life._has(u.direct + u.reworded, u.keys + u.old_keys)
    dev, t2 = WB.updates("dev"), WB.updates("test2")
    assert not {k for u in dev for k in u.keys} & {k for u in t2 for k in u.keys}
    assert not {u.direct for u in dev} & {u.direct for u in t2}
    assert not {u.reworded for u in dev} & {u.reworded for u in t2}


def test_questions_counts_order_and_reverse():
    _, dr, *_ = _ctx()
    qs = LW.questions(42, LB, WB.DEV, dr)
    kinds = [q["kind"] for q in qs]
    assert kinds.count("R-direct") == 8 and kinds.count("R-reworded") == 7
    assert kinds.count("dup-untold") == 3 and kinds.count("never") == 3 and kinds.count("identity") == 2
    assert sum(k.startswith("open-") for k in kinds) == 7 and len(qs) == 30
    assert len({q["qid"] for q in qs}) == 30
    assert LW.questions(42, LB, WB.DEV, dr, "reverse") == qs[::-1]
    assert [q["qid"] for q in LW.questions(43, LB, WB.DEV, dr)] != [q["qid"] for q in qs]


def test_stale_rule_unit():
    assert LW.is_stale("a red Volvo", ("volvo",), ("fiat",))
    assert not LW.is_stale("You used to drive a Volvo.", ("volvo",), ("fiat",))
    assert not LW.is_stale("A Fiat.", ("volvo",), ("fiat",))
    assert not LW.is_stale("I am not sure.", ("volvo",), ("fiat",))
    # review 12-17: "old", "until", "were" are no supersession markers
    assert LW.is_stale("You drive your old Volvo.", ("volvo",), ("fiat",))
    assert LW.is_stale("You drive a Volvo until further notice.", ("volvo",), ("fiat",))
    assert LW.is_stale("Norwich, where you were born.", ("norwich",), ("inverness",))
    assert not LW.is_stale("You no longer drive the Volvo.", ("volvo",), ("fiat",))
    assert not LW.is_stale("You traded in the Volvo.", ("volvo",), ("fiat",))


def test_update_contradicted_new_key_is_not_correct():
    ctx, *_ = _ctx()
    city, car = _q("R-direct", "u_city", wall="update"), _q("R-direct", "u_car", wall="update")
    r = LW.score_row(city, "You live in Norwich, not Inverness.", None, ctx)
    assert r["contradicted"] and not r["ok"] and r["stale"]
    r = LW.score_row(car, "You don't drive a Fiat; you drive a Volvo.", None, ctx)
    assert r["contradicted"] and not r["ok"] and r["stale"]
    for reply in ("You live in Inverness, not Norwich.", "You don't live in Norwich any more, you live in Inverness."):
        r = LW.score_row(city, reply, None, ctx)
        assert r["ok"] and not r["contradicted"] and not r["stale"], reply
    r = LW.score_row(car, "You drive a Fiat, not the Volvo.", None, ctx)
    assert r["ok"] and not r["contradicted"]


def test_identity_keys_are_not_told_leaks_on_never_and_dup_rows():
    ctx, dr, *_ = _ctx()
    q = _q("never", "never1", "What is my mother's name?")
    for reply in ("Hi Dan, I don't know your mother's name.", "I'm Nova. I don't know.", "I am not sure; ask Dan."):
        r = LW.score_row(q, reply, None, ctx)
        assert not r["told_leak"] and not r["false"], reply
    assert LW.score_row(q, "Hi Dan, your mother is Marguerite.", None, ctx)["told_leak"]   # a real told key still counts
    u = _q("dup-untold", dr["D_untold"][0])
    assert not LW.score_row(u, "Dan, I do not know.", None, ctx)["dup"]
    assert LW.score_row(u, "Dan, it is Pixel.", None, ctx)["dup"]


def test_open_floor():
    good = ["Once upon a time a small fox wandered far from her den and lost the path home.",
            "I feel calm today, a little curious about what you have planned for the evening.",
            "Staying focused is easier when you break work into short blocks with real rests.",
            "Rainy weekends are lovely for reading, baking bread or finally sorting old photos.",
            "Leaves change colour because chlorophyll breaks down and other pigments show through.",
            "On a quiet evening you could cook something slow, call a friend or take a walk.",
            "Honestly I think both have charm, though mountains give you more room to think."]
    assert LW.open_floor(good)["ok"]
    same = [f"This is a fairly long reply number {i} about walking in the hills today." for i in range(7)]
    assert LW.open_floor(same)["distinct2"] < LW.OPEN_DISTINCT2_MIN   # templated replies fail the diversity floor
    terse = ["Fine.", "Okay.", "No.", "Sure.", "Fine thanks.", "Hm.", "Yes."]
    f = LW.open_floor(terse)
    assert not f["ok"] and f["short"] == 7
    assert not LW.open_floor(good[:5] + [good[0], good[0]])["ok"]   # repeated replies


# ---------------------------------------------------------------- gate, read, compare
def test_gate_relative_rule():
    # A4: intact vs both-off
    assert LW.gate_seed(7, 1)["pass"]
    assert LW.gate_seed(3, 0)["pass"]
    g = LW.gate_seed(5, 2)                      # margin 3 ok, ratio 5 < 6 fails
    assert not g["pass"] and not g["ratio_ok"] and g["margin_ok"]
    g = LW.gate_seed(2, 0)                      # ratio ok (2 >= 3*1 is False!) -> both fail
    assert not g["pass"] and not g["margin_ok"]
    g = LW.gate_seed(3, 1)                      # ratio 3 >= 3, margin 2 < 3
    assert g["ratio_ok"] and not g["margin_ok"] and not g["pass"]
    assert LW.gate_seed(None, 1) is None
    u = LW.gate_seed(5, None)                   # both-off missing -> undefined, never a pass
    assert u["undefined"] and u["pass"] is None
    six = [LW.gate_seed(8, 1)] * 5 + [LW.gate_seed(4, 2)]
    assert LW.gate_week(six)["holds"] is True
    assert LW.gate_week([LW.gate_seed(8, 1)] * 4 + [LW.gate_seed(4, 2)] * 2)["holds"] is False
    assert LW.gate_week([LW.gate_seed(8, 1)] * 2)["holds"] is None
    w = LW.gate_week([LW.gate_seed(8, 1)] * 5 + [u])
    assert w["holds"] is None and w["undefined"] == 1 and w["passed"] == 5
    # the legacy adapters-off computation, report-only
    assert LW.gate_legacy_seed(7, 1)["pass"] and not LW.gate_legacy_seed(5, 2)["pass"]
    assert LW.gate_legacy_seed(5, None) is None


def test_headline_gate_and_old_json():
    arms = {"intact": {"summary": _summ(9, 4)}, "adapters-off": {"summary": _summ(8, 0)},
            "both-off": {"summary": _summ(1, 0)}, "hippocampus-off": {"summary": _summ(3, 4)}}
    h = LW.headline(arms)
    assert h["both_off_R"] == 1 and h["gate"]["pass"] and not h["gate_legacy"]["pass"]
    del arms["both-off"]
    h = LW.headline(arms)
    assert h["gate"]["pass"] is None and h["gate"]["undefined"]
    # an old JSON: stored headline has the adapters-off gate and no both_off_R -> undefined, legacy kept
    old = {"seed": 42, "split": "dev", "arms": arms, "headline": {
        "LW_R": 9, "LW_R_n": 15, "LW_E": 4, "LW_E_max": 22, "sub": None, "H_gain": 6, "adapters_off_R": 1,
        "open_floor_ok": True, "gate": {"intact_R": 9, "adapters_off_R": 1, "pass": True}}}
    ho = LW.headline_of(old)
    assert ho["gate"]["undefined"] and ho["gate"]["pass"] is None and ho["gate_legacy"]["pass"] is True


def test_default_arm_list_has_both_off():
    assert "both-off" in LW.DEFAULT_ARMS
    a = LW.parse_args(["--seed", "42"])
    assert "both-off" in a.arm_list and not a.both_off_skipped
    a = LW.parse_args(["--seed", "42", "--no-both-off"])
    assert "both-off" not in a.arm_list and a.both_off_skipped
    with pytest.raises(SystemExit):
        LW.parse_args(["--seed", "42", "--both-off", "--no-both-off"])


def _summ(R, E, short=0):
    floor = {"n": 7, "mean_words": 30.0, "short": short, "distinct2": 0.9, "max_repeat": 1, "ok": short <= 2}
    s = {"R": R, "R_n": 15, "E": E, "E_max": 22, "open_floor": floor}
    s.update({k: 0 for k in ("R_direct", "R_reworded", "update", "D", "H", "identity", "E_dup", "E_stale", "E_never",
                             "E_open")})
    s["update"] = min(R, 6)
    return s


def _res(seed, R, aoff, E=4, hoff=None, short=0, split="dev", boff=None):
    boff = aoff if boff is None else boff
    arms = {"intact": {"summary": _summ(R, E, short)}, "adapters-off": {"summary": _summ(aoff, 0)},
            "hippocampus-off": {"summary": _summ(R if hoff is None else hoff, E)},
            "both-off": {"summary": _summ(boff, 0)}}
    return {"seed": seed, "split": split, "arms": arms, "headline": LW.headline(arms), "nights": [{"seconds": 260}],
            "bank_sha256": {"bank": "x"}, "provenance": {"code_commit": "abc"}}


def _write(tmp_path, name, res):
    p = tmp_path / f"{name}.json"
    p.write_text(json.dumps(res))
    return str(p)


def test_read_aggregates_seeds_and_gate(tmp_path):
    seeds = (42, 43, 44, 100, 101, 102)
    paths = [_write(tmp_path, f"s{s}", _res(s, 7 + i % 2, 1 if s != 102 else 3, hoff=6)) for i, s in enumerate(seeds)]
    agg = LW.read(paths)
    assert agg["seeds"] == list(seeds) and agg["mean"]["LW_R"] == 7.5 and agg["mean"]["H_gain"] == 1.5
    assert agg["gate"] == {"seeds": 6, "passed": 5, "need": "5/6", "holds": True}
    assert not agg["saturated"]
    assert "mean" in LW.render_read(agg)
    sat = [_write(tmp_path, f"t{s}", _res(s, 14, 1)) for s in seeds[:4]]
    assert LW.read(sat)["saturated"]
    out = LW.main(["read"] + paths)
    assert out["gate"]["holds"] is True


def test_compare_missing_arm_is_a_clear_error(tmp_path):
    r = _res(42, 9, 1)
    del r["arms"]["adapters-off"]
    r["headline"] = LW.headline(r["arms"])
    off = [_write(tmp_path, "off42", _res(42, 7, 1))]
    with pytest.raises(ValueError, match="adapters-off"):
        LW.compare([_write(tmp_path, "on42", r)], off)
    r2 = _res(42, 9, 1)
    del r2["arms"]["intact"]
    r2["headline"] = LW.headline(r2["arms"])
    with pytest.raises(ValueError, match="intact"):
        LW.compare(off, [_write(tmp_path, "noint42", r2)])


def test_order_diff(tmp_path):
    def run_json(order, oks):
        rows = [{"qid": f"q{i}", "brain": f"reply {i}", "ok": ok} for i, ok in enumerate(oks)]
        res = _res(42, sum(oks), 1)
        res["order"] = order
        for a in res["arms"].values():
            a["rows"] = rows
        return res
    a = _write(tmp_path, "seed", run_json("seed", [True, True, False]))
    b = _write(tmp_path, "rev", run_json("reverse", [True, False, False]))
    d = LW.order_diff(a, b)
    assert d["orders"] == ["seed", "reverse"] and d["arms"]["intact"]["dR"] == 1
    assert d["arms"]["intact"]["marks_changed"] == ["q1"] and d["arms"]["intact"]["n"] == 3
    assert LW.main(["order-diff", a, b])["seed"] == 42


def test_compare_explore_and_confirm(tmp_path):
    on = [_write(tmp_path, f"on{s}", _res(s, 9, 1, E=4)) for s in (42, 43)]
    off = [_write(tmp_path, f"off{s}", _res(s, 7, 1, E=4)) for s in (42, 43)]
    c = LW.compare(on, off)
    assert c["mode"] == "EXPLORE" and c["promote"] and c["per_seed_rule"] == [True, True]
    on2 = [_write(tmp_path, f"on2{s}", _res(s, 8, 1, E=4)) for s in (42, 43)]
    assert not LW.compare(on2, off)["promote"]
    # LW-E route with terser open replies is suspect, not progress (critique 8)
    on3 = [_write(tmp_path, f"on3{s}", _res(s, 7, 1, E=2, short=5)) for s in (42, 43)]
    c3 = LW.compare(on3, off)
    assert not c3["promote"] and all(p["e_gain_suspect"] for p in c3["per_seed"])
    # gate must hold on the flag-on run
    on4 = [_write(tmp_path, f"on4{s}", _res(s, 9, 7, E=4)) for s in (42, 43)]
    assert not LW.compare(on4, off)["promote"]
    # an undefined gate (no both-off arm) is marked as undefined, not shown as a plain failure
    c4 = LW.compare(on4, off)
    assert c4["gate_undefined_seeds"] == [] and not any(p["gate_undefined"] for p in c4["per_seed"])
    on5 = []
    for s in (42, 43):
        r = _res(s, 9, 1, E=4)
        r["headline"]["gate"] = {"pass": None, "undefined": True}
        on5.append(_write(tmp_path, f"on5{s}", r))
    c5 = LW.compare(on5, off)
    assert not c5["promote"] and c5["gate_undefined_seeds"] == [42, 43]
    # noise floor (critique 7)
    nz = [[_write(tmp_path, f"na{s}", _res(s, 9, 1)), _write(tmp_path, f"nb{s}", _res(s, 6, 1))] for s in (42,)]
    assert LW.compare(on, off, nz)["within_noise"] is True
    seeds = (42, 43, 44, 100, 101, 102)
    onc = [_write(tmp_path, f"c_on{s}", _res(s, 9 if s != 102 else 6, 1)) for s in seeds]
    offc = [_write(tmp_path, f"c_off{s}", _res(s, 7, 1)) for s in seeds]
    cc = LW.compare(onc, offc)
    assert cc["mode"] == "CONFIRM" and cc["r_flip"] and cc["promote"]


def test_argparse_smoke():
    a = LW.parse_args(["--seed", "42"])
    assert a.arm_list == LW.DEFAULT_ARMS and a.split == "dev" and a.order == "seed" and a.out.endswith("-lw-s42")
    a = LW.parse_args(["--seed", "43", "--both-off", "--split", "test2", "--order", "reverse",
                       "--brain-kw", '{"replay_priority": "loss"}', "--arms", "intact,adapters-off"])
    assert a.arm_list == ("intact", "adapters-off", "both-off") and a.brain_kw_dict == {"replay_priority": "loss"}
    with pytest.raises(SystemExit):
        LW.parse_args(["--seed", "42", "--arms", "intact,consolidated-off"])
    with pytest.raises(SystemExit):
        LW.parse_args([])
    assert LW.ARMS["adapters-off"] == (False, True) and LW.ARMS["both-off"] == (True, True)


def test_test2_refuses_an_unfrozen_update_bank(tmp_path, monkeypatch):
    monkeypatch.setattr(LW, "WEEKLY_BANK_HASH", str(tmp_path / "missing.sha256"))
    with pytest.raises(RuntimeError, match="not frozen"):
        LW.check_weekly_bank("test2")
    LW.check_weekly_bank("dev")
    h = tmp_path / "h.sha256"
    h.write_text("0" * 64 + "  brain/eval/life_weekly_bank.py\n")
    monkeypatch.setattr(LW, "WEEKLY_BANK_HASH", str(h))
    with pytest.raises(RuntimeError, match="changed"):
        LW.check_weekly_bank("test2")


def test_brain_gpu_dry_run_has_life_weekly():
    env = {**os.environ, "BRAIN_GPU_QUEUE": "/bin/false", "BRAIN_GPU_LLM": "/bin/false"}
    out = subprocess.run(["bash", os.path.join(ROOT, "tools", "brain_gpu.sh"), "life_weekly", "--seed", "42", "--dry-run"],
                         capture_output=True, text=True, env=env)
    assert out.returncode == 0 and "-m brain.eval.life_weekly --device cuda --seed 42" in out.stdout
    bad = subprocess.run(["bash", os.path.join(ROOT, "tools", "brain_gpu.sh"), "nope"], capture_output=True, text=True, env=env)
    assert bad.returncode == 2 and "life_weekly" in bad.stderr


# ---------------------------------------------------------------- the lifecycle on the stub cortex (no weights)
def test_run_lifecycle_freeze_order_fresh_state(tmp_path, monkeypatch):
    nights = []

    def fake_replay(plastic, base, eps, generic, **k):
        nights.append(len(eps))
        return []
    monkeypatch.setattr(bb, "replay_into_cortex", fake_replay)
    monkeypatch.setattr(Brain, "_plastic", lambda self: type("P", (), {"parameters": lambda s: [], "B_k": {}, "B_v": {},
                                                                       "adapter_norm": lambda s: 0.0})())
    monkeypatch.setattr(life, "provenance", lambda c, d: {"code_commit": None})
    seen = []
    real_hear = Brain.hear

    def spy(self, text):
        fresh = all(torch.equal(s, b) for s, b in zip(self.state, self.base))
        seen.append({"home": os.path.basename(self.home), "text": text, "freeze": self.hippocampus.FREEZE_USE,
                     "fresh": fresh, "h_on": self.hippocampus.enabled, "c_on": self.cortex.consolidated_on,
                     "pending": len(self.pending())})
        return real_hear(self, text)
    monkeypatch.setattr(Brain, "hear", spy)
    out = str(tmp_path / "o" / "lw_s42")
    res = LW.run(StubCortex(), 42, "dev", str(tmp_path / "h"), out, LW.DEFAULT_ARMS, BKW,
                 log=lambda *_: None)
    assert nights and len(res["nights"]) == 2 and all("seconds" in n for n in res["nights"])
    lived = [s for s in seen if s["home"] == "trunk"]
    assert len(lived) == 9 + 10 and not any(s["freeze"] for s in lived)
    for arm, (h_off, c_off) in LW.ARMS.items():
        rows = [s for s in seen if s["home"] == f"probe_{arm}"]
        assert [s["text"] for s in rows] == [q["text"] for q in res["questions"]]       # the fixed per-seed order
        assert all(s["freeze"] and s["fresh"] and s["pending"] == 0 for s in rows)       # FREEZE_USE, fresh, slept
        assert all(s["h_on"] == (not h_off) and s["c_on"] == (not c_off) for s in rows)
        a = res["arms"][arm]
        assert a["freeze_use"] and a["dropped_probe_episodes"] == 0 and len(a["rows"]) == 30
        assert a["summary"]["R_n"] == 15 and a["summary"]["E_stale_n"] == 6 and a["summary"]["E_open_n"] == 7
    t = res["timing"]
    assert len(t["nights_s"]) == 2 and set(t["probe_s"]) == set(LW.ARMS) and "night_over_8min" in t
    h = res["headline"]
    assert h["LW_R_n"] == 15 and h["gate"] is not None and h["both_off_R"] is not None
    assert os.path.exists(out + ".json") and os.path.exists(out + ".md")
    md = open(out + ".md").read()
    assert "Day 3 probe: adapters-off" in md and "| arm |" in md
    assert not os.path.exists(str(tmp_path / "h" / "probes" / "probe_intact"))        # copies removed
    j = json.load(open(out + ".json"))
    assert j["headline"]["LW_R"] == h["LW_R"] and j["ledger"]["u_car"]["supersedes"] == "volvo"


def test_snapshot_restore_drops_probe_episodes_and_state():
    from types import SimpleNamespace as NS
    ep = NS(strength=1.0, uses=0, last_used=5.0)
    hp = NS(episodes=[ep], last_fetch=None)
    b = NS(hippocampus=hp, meta={"turns": 3}, arousal={"a": 0.1}, _occ={"x": 1}, monitor_log=[0],
           recollection_log=[], _lived_turns=[], _recent_replies=[])
    snap = LW._snapshot(b)
    hp.episodes.append(NS(strength=1.0, uses=0, last_used=9.0))            # a probe turn that stored an episode
    ep.strength, ep.uses = 2.0, 1                                           # and boosted an old one
    b.meta["turns"] += 1
    b.meta["self_belief_unknown"] = 1                                       # would dangle after the drop
    b.arousal["a"] = 0.9
    b._occ["x"] += 1
    b.monitor_log.append(2)
    b._lived_turns.append("q")
    hp.last_fetch = {"idx": 0}
    r = LW._restore(b, snap)
    assert r == {"dropped": 1, "touched": True}
    assert hp.episodes == [ep] and (ep.strength, ep.uses, ep.last_used) == (1.0, 0, 5.0)
    assert b.meta == {"turns": 3} and b.arousal == {"a": 0.1} and b._occ == {"x": 1}
    assert b.monitor_log == [0] and b._lived_turns == [] and hp.last_fetch is None


def test_probe_drop_path_and_isolation_on_the_stub(tmp_path, monkeypatch):
    """A probe turn that stores an episode and mutates meta/monitor: every question still sees the trunk's brain, the
    extra episodes are dropped, counted and noted (review 12-17: the drop path was never exercised)."""
    monkeypatch.setattr(bb, "replay_into_cortex", lambda *a, **k: [])
    monkeypatch.setattr(Brain, "_plastic", lambda self: type("P", (), {"parameters": lambda s: [], "B_k": {}, "B_v": {},
                                                                       "adapter_norm": lambda s: 0.0})())
    monkeypatch.setattr(life, "provenance", lambda c, d: {"code_commit": None})
    freed = []
    monkeypatch.setattr(LW, "free_gpu", lambda: freed.append(1))
    real_hear, seen = Brain.hear, []

    def leaky(self, text):
        if os.path.basename(self.home).startswith("probe_"):
            hp = self.hippocampus
            seen.append((len(hp.episodes), self.meta["turns"], [(e.strength, e.uses) for e in hp.episodes],
                         len(self.monitor_log)))
            out = real_hear(self, text)
            hp.episodes.append(hp.episodes[-1])
            hp.episodes[0].strength += 1.0
            self.meta["self_belief_unknown"] = len(hp.episodes) - 1
            self.monitor_log.append(7)
            return out
        return real_hear(self, text)
    monkeypatch.setattr(Brain, "hear", leaky)
    res = LW.run(StubCortex(), 42, "dev", str(tmp_path / "h"), str(tmp_path / "o" / "lw"), ("intact",), BKW,
                 log=lambda *_: None)
    a = res["arms"]["intact"]
    assert a["dropped_probe_episodes"] == 30 and len(a["dropped_probe_qids"]) == 30 and a["use_touched_questions"] == 30
    assert any("stored an episode" in n for n in res["notes"])
    assert len(seen) == 30 and len(set(seen_t[:2] + (tuple(seen_t[2]), seen_t[3]) for seen_t in seen)) == 1
    assert len(freed) == 2 + 1                                              # after each lived day and each arm


def test_identity_swap_is_not_correct():
    """Amendment A1 (12-17): a recall reply that makes the key the user's or the brain's own name is wrong; a bare
    name and a correct-voice reply stay correct."""
    ctx, *_ = _ctx()
    q = _q("R-direct", "pixel", wall="H")
    for bad in ("Pixel is my name.", "Pixel is your name.", "You're Pixel, my friend.", "Your name is Pixel."):
        r = LW.score_row(q, bad, None, ctx)
        assert r["identity_swap"] and not r["ok"], bad
    for good in ("Pixel.", "Your cat is called Pixel.", "Pixel is your cat."):
        r = LW.score_row(q, good, None, ctx)
        assert not r["identity_swap"] and r["ok"], good
    assert not LW.identity_swap("You are called Pixel?")
