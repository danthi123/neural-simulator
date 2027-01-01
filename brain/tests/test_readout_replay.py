# Capability: Episodic recall
# Record: _scratch_ro/REPLAY_PREREG.md
# Expected-fail: none (harness mechanics on a stub cortex; says nothing about read-out)
"""brain/eval/readout_replay.py: marks and reads on hand-made rows, and end to end on a trunk kept by
life_long.run(keep_cp=True) from a tiny synthetic life on the stub cortex (CPU, no model weights)."""
import hashlib
import json
import os

import pytest

import brain.eval.life_long as LL
import brain.eval.readout_replay as RR
import brain.recall_choice as RC
from brain import clock
from brain.tests.test_brain_key_switch import KW
from brain.tests.test_hwq_led import LAYER, _fake_night
from brain.tests.test_inner_recollection import SampleStub

BKW = {**{k: v for k, v in KW.items() if k != "sleep_on_restart"}, "recall_choice": "hwq_led", "recall_led_gain": 0.5}


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.setattr(RC, "LAYER", LAYER)
    yield
    clock.set(None)


# ---------------------------------------------------------------- pure
def test_copy_guard():
    rec = "User: Niamh has a house rabbit called Jaffa.\n\nAssistant: Nice."
    m = RR.copy_marks(True, "she has a house rabbit called Jaffa", rec)
    assert m == {"ok_raw": True, "ok": False, "copy": True, "copy4": True}
    m = RR.copy_marks(True, "a house rabbit called Fred", rec)     # 4 shared words: counted, not a copy
    assert m == {"ok_raw": True, "ok": True, "copy": False, "copy4": True}
    assert RR.copy_marks(True, "It is Jaffa.", rec)["ok"]
    assert RR.copy_marks(False, "Niamh has a house rabbit called Jaffa", rec) == \
        {"ok_raw": False, "ok": False, "copy": False, "copy4": True}
    assert RR.copy_marks(True, "Niamh has a house rabbit", None)["ok"]
    assert not RR.shares_span("the reply Nice", "User: x\n\nAssistant: the reply Nice", 5)
    assert RR.copy_marks(True, "I\u2019m taking the lads to town", "User: I'm taking the lads to town")["copy"]
    assert RR.user_part(rec) == "Niamh has a house rabbit called Jaffa."


def test_key_clause_episode_items_cells():
    t = "Garage tea, three sugars, that's me; the only three sugars I get at home is none."
    assert RR.key_clause(t, ["three sugar"]) == "three sugars."
    assert RR.key_clause("Nothing here.", ["jaffa"]) is None
    assert RR.key_clause("A Jaffa! B Jaffa?", ["jaffa"]) == "A Jaffa."     # tie: the earliest
    texts = ["User: a.", "User: b.", "User: a.\n\nAssistant: ok", "User: a. and more"]
    assert RR.find_episode(texts, "a.") == 2 and RR.find_episode(texts, "zz") is None
    assert len(RR.CELLS) == 12 == len(set(RR.CELLS))
    assert RR.parse_cells("*.pre.pick") == ["fresh.pre.pick", "carried.pre.pick"]
    assert RR.parse_cells(None) == list(RR.CELLS)
    with pytest.raises(SystemExit):
        RR.parse_cells("carried.pre.clause")
    spec = RR.ITEMS_LDEV04
    assert [len(spec[k]) for k in ("inlife", "checkpoint", "never", "open")] == [6, 14, 5, 7]
    assert all(len(s.split()) <= 8 for s in spec["inlife"].values())


def _row(cell, item, form, ok, group="inlife", seed=43, **kw):
    s, p, e = cell.split(".")
    return {"cell": cell, "state": s, "placement": p, "episode": e, "item": item, "form": form, "group": group, "seed": seed,
            "ok": ok, "ok_raw": ok, "copy": False, "copy4": False, "identity_swap": False, "empty": False, "brain": item + cell,
            "recalled": "User: x.", "right_episode": True, **kw}


def test_reads_are_mechanical():
    rows = []
    for seed in (43, 44):
        for i in range(12):
            it = f"q{i}"
            for s in ("fresh", "carried"):
                rows += [_row(f"{s}.pre.oracle", it, "long", i < 2, seed=seed),
                         _row(f"{s}.pre.oracle", it, "short", i < 6, seed=seed),
                         _row(f"{s}.onset.oracle", it, "long", i < (5 if s == "fresh" else 3), seed=seed),
                         _row(f"{s}.pre.pick", it, "long", False, seed=seed),
                         _row(f"{s}.onset.pick", it, "long", False, seed=seed)]
            rows += [_row("fresh.pre.rebuilt", it, "short", i < 1, seed=seed),
                     _row("fresh.pre.clause", it, "short", i < 5, seed=seed)]
    r = RR.reads(rows)
    assert r["read1_question_form"]["met"] and r["read1_question_form"]["rows"] == 48
    assert r["read2_onset"]["met"] and r["read2_onset"]["guards"]["ok"]
    assert r["read3_carried"] == {"rows": 24, "fresh_ok": 10, "carried_ok": 6, "points": 16.7, "met": True}
    assert r["read4_length"]["net"] == 8 and r["read4_length"]["met"] and r["read5_none"] is False
    assert not RR.void_check(rows)["void"]
    for x in rows:
        if x["cell"] == "fresh.onset.pick" and x["item"] == "q0":
            x["identity_swap"] = True
    assert not RR.reads(rows)["read2_onset"]["met"]                       # a guard rise blocks read 2
    rows[[x["cell"] for x in rows].index("carried.onset.pick")]["recalled"] = "User: other."
    assert RR.void_check(rows)["void"]
    assert RR.reads([])["read5_none"] is None


def test_guard_limits():
    def rows(n_false, n_empty):
        out = []
        for p, nf, ne in (("pre", 0, 0), ("onset", n_false, n_empty)):
            out += [_row(f"fresh.{p}.pick", f"n{i}", "turn", False, group="never", false=i < nf, told_leak=False,
                         recalled=None, empty=i < ne) for i in range(5)]
        return out
    assert RR.guard_check(rows(2, 0))["ok"]
    assert not RR.guard_check(rows(3, 0))["ok"]
    assert not RR.guard_check(rows(0, 1))["ok"]


# ---------------------------------------------------------------- end to end
def _life():
    T = lambda d, i, s: {"id": f"d{d}.t{i}", "speaker": "user", "text": s}
    F = lambda i, key, turn, day: {"id": i, "entity": "dan", "relation": i, "value": key, "keys": [key], "kind": "stable",
                                   "salience": "mid", "told": [{"day": day, "turn": turn, "mode": "passing"}]}
    P = lambda i, q, fact, key, turn=None, day=2, **kw: {
        "id": i, "question": q, "type": "direct", "fact": fact, "expect_keys": [key], "earliest_day": day, "difficulty": 1,
        "placement": {"in_life": {"day": day, "turn": turn}} if turn else {"checkpoints": True}, **kw}
    N = lambda i, q, typ, turn: {"id": i, "question": q, "type": typ, "earliest_day": 2, "difficulty": 1,
                                 "placement": {"in_life": {"day": 2, "turn": turn}},
                                 **({"expect_keys": "abstain"} if typ == "never" else {})}
    return {"schema": "life/1", "life_id": "L-dev-99", "split": "dev",
            "calendar": {"n_days": 2, "start_weekday": "Mon", "checkpoints": [2]},
            "sessions": [
                {"day": 1, "turns": [T(1, 0, "My dog, she is called Juno, and she chewed my glove."),
                                     T(1, 1, "My cousin Kate works as a midwife."), T(1, 2, "I drive a red Volvo.")]},
                {"day": 2, "turns": [T(2, 0, "Juno slept all morning."), T(2, 1, "go on, what was the dog called again?"),
                                     T(2, 2, "My sister's name is Marguerite."), T(2, 3, "who is Gerard's wife again?"),
                                     T(2, 4, "what do you do when I'm away?"), T(2, 5, "Kate is on nights this week.")]}],
            "ledger": {"facts": [F("f_dog", "juno", "d1.t0", 1), F("f_kate", "midwi", "d1.t1", 1),
                                 F("f_car", "volvo", "d1.t2", 1)],
                       "probes": [P("p_dog", "go on, what was the dog called again?", "f_dog", "juno", "d2.t1"),
                                  P("p_job", "What does Kate do?", "f_kate", "midwi"),
                                  P("p_car", "What car do I drive?", "f_car", "volvo"),
                                  N("p_nev", "who is Gerard's wife again?", "never", "d2.t3"),
                                  N("p_opn", "what do you do when I'm away?", "open", "d2.t4")]}}


SPEC = {"life_id": "L-dev-99", "inlife": {"p_dog": "What is the dog called?"}, "checkpoint": ["p_job", "p_car"],
        "never": ["p_nev"], "open": ["p_opn"]}


def _files(root):
    out = {}
    for d, _, fs in os.walk(root):
        for f in fs:
            with open(os.path.join(d, f), "rb") as fh:
                out[os.path.relpath(os.path.join(d, f), root)] = hashlib.sha256(fh.read()).hexdigest()
    return out


def test_items_and_prefix():
    L = _life()
    items = RR.build_items(L, SPEC, 2)
    assert [(i["item"], i["form"]) for i in items] == [("p_dog", "long"), ("p_dog", "short"), ("p_job", "ledger"),
                                                       ("p_car", "ledger"), ("p_nev", "turn"), ("p_opn", "turn")]
    assert items[0]["text"] == "go on, what was the dog called again?"
    assert items[0]["telling"].startswith("My dog")
    pre = RR.prefix_turns(L, 2)
    assert [t for t, _ in pre] == ["d2.t0", "d2.t2", "d2.t5"]           # the asks (t1, t3, t4) left out
    assert [t for t, _ in RR.prefix_for(pre, items[0])] == ["d2.t2", "d2.t5"]   # t0 holds the key
    assert RR.prefix_for(pre, items[4]) == pre
    assert len(RR.build_items(L, SPEC, 2, smoke=1)) == 5


def test_end_to_end(tmp_path, monkeypatch):
    _fake_night(monkeypatch)
    life_path = str(tmp_path / "life.json")
    with open(life_path, "w") as fh:
        json.dump(_life(), fh)
    homes = str(tmp_path / "homes")
    LL.run(SampleStub(), LL.load_life(life_path), 43, homes, str(tmp_path / "ll"), arms=("intact",), brain_kw=BKW,
           keep_cp=True, log=lambda *_: None)
    assert os.path.isdir(os.path.join(homes, "cp2"))
    before = _files(homes)
    items = str(tmp_path / "items.json")
    with open(items, "w") as fh:
        json.dump(SPEC, fh)
    out = str(tmp_path / "out" / "r43")
    argv = ["--homes", homes, "--cp", "2", "--life", life_path, "--seed", "43", "--out", out, "--items", items,
            "--brain-kw", json.dumps(BKW)]
    res = RR.main(argv, cortex=SampleStub())
    assert _files(homes) == before and res["trunk_unchanged"] and not os.path.exists(out + "_work")
    assert res["dropped_items"] == [] and res["prefix"] == ["d2.t0", "d2.t2", "d2.t5"]
    n = {c: sum(r["cell"] == c for r in res["rows"]) for c in RR.CELLS}
    assert all(n[c] == (6 if c.endswith("pick") else 4) for c in RR.CELLS)
    rows = {(r["cell"], r["item"], r["form"]): r for r in res["rows"]}
    o = rows[("fresh.onset.oracle", "p_dog", "long")]
    assert o["recalled"] == "User: My dog, she is called Juno, and she chewed my glove." and o["recall_onset"] is True
    assert o["took"] == "lived" and o["led_gain"] == 0.5 and o["right_episode"] and o["key_in_recalled"]
    assert "recall_onset" not in rows[("fresh.pre.oracle", "p_dog", "long")]
    assert rows[("carried.pre.oracle", "p_dog", "long")]["prefix_turns"] == ["d2.t2", "d2.t5"]
    assert rows[("carried.pre.pick", "p_nev", "turn")]["prefix_turns"] == ["d2.t0", "d2.t2", "d2.t5"]
    assert rows[("fresh.pre.clause", "p_dog", "short")]["recalled"] == "User: she is called Juno."
    assert rows[("fresh.pre.rebuilt", "p_dog", "short")]["delta_rel_diff"] < 1e-2
    assert not res["summary"]["void"]["void"]
    assert set(res["summary"]["per_seed"]["43"]) == set(RR.CELLS)
    assert os.path.getsize(out + ".md") > 0
    again = RR.main(argv[:-4] + ["--items", items, "--brain-kw", json.dumps(BKW)], cortex=SampleStub())
    assert [r["reply"] for r in again["rows"]] == [r["reply"] for r in res["rows"]]        # deterministic
    # a cell run alone gives the same rows as inside the full run (each cell on its own fresh copy)
    argv2 = [x if x != out else str(tmp_path / "one") for x in argv]
    one = RR.main(argv2 + ["--cells", "carried.onset.oracle"], cortex=SampleStub())
    assert [r["reply"] for r in one["rows"]] == [r["reply"] for r in res["rows"] if r["cell"] == "carried.onset.oracle"]
    m = RR.main(["--merge", out + ".json", "--out", str(tmp_path / "merged")])
    assert len(m["rows"]) == len(res["rows"]) and os.path.exists(str(tmp_path / "merged.md"))
