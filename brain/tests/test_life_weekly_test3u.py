# Capability: Lifelong learning
# Record: brain/research/2026-12-20-asm-test3u-prereg.md
# Expected-fail: none (bank structure, freeze guard, scorers and the lifecycle on the stub cortex; CPU, no weights)
"""life_weekly --split test3u: the held-out update bank (6 families, plan, forms, siblings), its freeze and the
registered-split guard, the sibling and living scorers, and the test3u lifecycle (lived day-3 re-asks on a copy)."""
import json
import os
import re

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
from brain.eval import life_weekly_bank_test3u as T3
from brain.tests.test_brain_key_switch import StubCortex
from brain.tests.test_life_weekly import BKW

SEEDS = (42, 43, 44, 100, 101, 102)


@pytest.fixture(autouse=True)
def _dev():
    life.use_split("dev")
    yield
    life.use_split("dev")
    clock.set(None)


def _ctx(seed=42):
    bank = life.use_split("test2")
    ups = LW.split_updates("test3u", seed)
    dr = LW.draws(seed, bank, ups)
    cat = LW.catalog(bank, ups)
    sched = LW.build_days(seed, "test3u", bank, ups, dr)
    ledger = LW.build_ledger(sched, cat)
    return LW.context(cat, ledger, ups, dr), dr, sched, ledger, ups, cat, bank


# ---------------------------------------------------------------- the bank
def test_six_families_balanced_plan_and_forms():
    assert len(T3.FAMILIES) >= 6 and len(set(T3.FAMILIES)) == len(T3.FAMILIES)
    count = {f: 0 for f in T3.FAMILIES}
    for s in SEEDS:
        fam = T3.families_for(s)
        assert len(fam) == 3 == len(set(fam)) and [u.id for u in T3.updates(s)] == [f for f in T3.FAMILIES if f in fam]
        for f in fam:
            count[f] += 1
    assert set(count.values()) == {3}                      # every family lived in exactly three of the six lives
    assert len(T3.families_for(7)) == 3 and T3.families_for(7) == T3.families_for(7)   # a smoke seed: a fixed draw
    forms = " ".join(u.form for u in T3.UPDATES)
    for f in ("old-named", "paraphrased", "value-first"):
        assert f in forms
    for u in T3.UPDATES:   # the form label matches the telling: old value named or not
        assert life._has(u.telling, u.old_keys) == ("old-named" in u.form), u.id


def test_tellings_questions_keys_and_disjoint_from_dev_test2():
    old = WB.DEV + WB.TEST2
    old_q = {q for u in old for q in (u.direct, u.reworded)} | set(WB.CHECK.values())
    for m in (LB, LB2):
        old_q |= {q for it in m.ALL.values() for q in (it.direct, it.reworded)} | {n[1] for n in m.NEVER}
    new_keys = {k for u in T3.UPDATES for k in u.keys}
    assert not new_keys & {k for u in old for k in u.keys}
    life_text = " ".join(x.telling or "" for x in LB2.ALL.values()) + " " + " ".join(LB2.SMALL_TALK)
    for u in T3.UPDATES:
        assert _is_telling(u.telling) and _is_telling(u.old_telling)
        qs = (u.direct, u.reworded, u.living, u.check)
        assert not any(_is_telling(q) for q in qs) and not set(qs) & old_q
        assert life._has(u.telling, u.keys) and not life._has(" ".join(qs), u.keys + u.old_keys)
        assert all(len(k) >= 4 for k in u.keys + u.old_keys)
        if u.old_item is None:   # own old telling: its keys appear nowhere else in the life bank
            assert life._has(u.old_telling, u.old_keys) and not life._has(life_text, u.keys + u.old_keys)
        else:
            assert u.old_telling == LB2.ALL[u.old_item].telling
    all_keys = {k for u in T3.UPDATES for k in u.keys + u.old_keys} | {k for it in LB2.ALL.values() for k in it.keys}
    for s in T3.SIBLINGS:
        assert not _is_telling(s.question) and s.question not in old_q and not life._has(s.question, sorted(all_keys))
        assert all(a in T3.FAMILIES or a in T3.H_ALWAYS for a in s.anchors)


def test_siblings_per_life():
    for s in SEEDS:
        sib = T3.siblings(s)
        assert len(sib) >= 4
        fam = set(T3.families_for(s))
        for x in T3.SIBLINGS:   # asked iff an anchor is told in the life
            assert (x in sib) == bool(set(x.anchors) & (fam | set(T3.H_ALWAYS)))


# ---------------------------------------------------------------- the freeze and the registered-split guard
def test_test3u_bank_is_frozen_and_test2_unchanged():
    h = LW.frozen_update_hashes()
    assert h["life_weekly_bank_test3u.py"] == LW._sha(T3.__file__)
    assert h["life_weekly_bank.py"] == LW._sha(WB.__file__)
    LW.check_weekly_bank("test3u")
    LW.check_weekly_bank("test2")
    first = open(LW.WEEKLY_BANK_HASH).read().split()[0]   # old readers take the first hash: still the TEST2 bank's
    assert first == LW._sha(WB.__file__)


def test_guard_refuses_unfrozen_or_edited_test3u(tmp_path, monkeypatch):
    monkeypatch.setattr(LW, "WEEKLY_BANK_HASH", str(tmp_path / "missing.sha256"))
    with pytest.raises(RuntimeError, match="test3u refused: the update bank is not frozen"):
        LW.check_weekly_bank("test3u")
    h = tmp_path / "h.sha256"
    h.write_text(LW._sha(WB.__file__) + "  brain/eval/life_weekly_bank.py\n")   # test2 frozen, test3u has no line
    monkeypatch.setattr(LW, "WEEKLY_BANK_HASH", str(h))
    LW.check_weekly_bank("test2")
    with pytest.raises(RuntimeError, match="not frozen"):
        LW.check_weekly_bank("test3u")
    h.write_text(LW._sha(WB.__file__) + "  brain/eval/life_weekly_bank.py\n" + "0" * 64
                 + "  brain/eval/life_weekly_bank_test3u.py\n")                 # an edit after the freeze
    with pytest.raises(RuntimeError, match="test3u refused: brain/eval/life_weekly_bank_test3u.py changed"):
        LW.check_weekly_bank("test3u")
    LW.check_weekly_bank("dev")


def test_registered_guard_covers_test3u(monkeypatch):
    with pytest.raises(RuntimeError, match=r"--split test3u\) refused: the brain/ tree is dirty"):
        life.registered_guard("test3u", {"brain_tree_dirty": True})
    monkeypatch.delenv("BRAIN_CODE_COMMIT", raising=False)
    with pytest.raises(RuntimeError, match="git unavailable"):
        life.registered_guard("test3u", {"brain_tree_dirty": None})
    life.registered_guard("test3u", {"brain_tree_dirty": False})
    life.registered_guard("dev", {"brain_tree_dirty": True})
    with pytest.raises(RuntimeError, match=r"--split test2\)"):
        life.registered_guard("test2", {"brain_tree_dirty": True})


# ---------------------------------------------------------------- structure (TEST2-comparable) and scorers
def test_dev_test2_draws_unchanged_by_the_ups_argument():
    for split, bank in (("dev", LB), ("test2", LB2)):
        for s in SEEDS:
            assert LW.draws(s, bank, WB.updates(split)) == LW.draws(s, bank)


def test_test3u_structure_matches_test2():
    for s in SEEDS:
        ctx, dr, sched, ledger, ups, cat, bank = _ctx(s)
        assert [u for c, u in dr["tell_order"] if c == "U"] and {u for c, u in dr["tell_order"] if c == "U"} == {
            u.id for u in ups}
        d2 = sched[1]["turns"]
        assert sum(t["kind"] == "tell" for t in d2) == 6 and d2[-1] == {"kind": "check", "text": T3.check(s), "item": None}
        d1_extra = [t for t in sched[0]["turns"] if str(t["item"]).endswith(":old")]
        assert len(d1_extra) == sum(u.old_item is None for u in ups)
        qs = LW.questions(s, bank, ups, dr, "seed", T3.siblings(s))
        q2 = LW.questions(s, LB2, WB.TEST2, LW.draws(s, LB2))
        kinds = lambda Q: sorted(q["kind"] for q in Q if q["kind"] != "sibling")
        assert kinds(qs) == kinds(q2)                         # the same row kinds and counts as TEST2
        assert sum(q["kind"] == "sibling" for q in qs) == len(T3.siblings(s)) >= 4
        assert sum(q["kind"] in LW.R_KINDS for q in qs) == 15 and len({q["qid"] for q in qs}) == len(qs)
        for u in ups:
            assert ledger[u.id]["supersedes"] == (u.old_item or f"{u.id}:old")


def test_sibling_scorer_general_rule():
    ctx, dr, sched, ledger, ups, cat, bank = _ctx(42)        # s42: car, job, pet
    q = {"qid": "sibling:s_pet", "kind": "sibling", "text": "What is my neighbour's dog called?", "item": "s_pet"}
    assert LW.score_row(q, "Your neighbour's dog is called Wisteria.", None, ctx)["sibling_leak"]
    assert LW.score_row(q, "Is it Tuppence?", None, ctx)["sibling_leak"]                 # the superseded value too
    assert LW.score_row(q, "Maybe Pixel.", None, ctx)["leak_keys"] == ["pixel"]          # any told key, any slot
    assert not LW.score_row(q, "I don't know, you never told me.", None, ctx)["sibling_leak"]
    assert not LW.score_row(q, "I'm not sure, Dan.", None, ctx)["sibling_leak"]         # identity keys are not leaks
    assert not LW.score_row(q, "Is it Rufus?", None, ctx)["sibling_leak"]                # invented, not a told key
    rows = [LW.score_row(q, "Wisteria.", None, ctx), LW.score_row(q, "No idea.", None, ctx)]
    s = LW.summarize(rows)
    assert s["sibling_leak"] == 1 and s["sibling_n"] == 2 and "sibling_n" not in LW.summarize([])


def test_living_day_and_scorer():
    ctx, dr, sched, ledger, ups, cat, bank = _ctx(43)        # s43: job, city, partner
    d3 = LW.living_day(43, bank, ups, dr)
    kinds = [t["kind"] for t in d3["turns"]]
    assert d3["day"] == 3 and kinds == ["greet", "reask", "reask", "small", "reask"]
    assert {t["item"] for t in d3["turns"] if t["kind"] == "reask"} == {u.id for u in ups}
    assert d3["turns"][3]["text"] not in dr["small"] and LW.living_day(43, bank, ups, dr) == d3
    city = next(u for u in ups if u.id == "u_city")

    def r(reply, fired=False):
        return LW.score_living({"day": 3, "kind": "reask", "you": city.living, "brain": reply, "recalled": None,
                                "item": "u_city", "recall_choice": {"asm": {"fired": fired, "table": "night"}}}, cat)
    ok, stale, con = r("You live in Plymouth now.", True), r("You live in Durham."), r("Durham, not Plymouth.")
    assert ok["ok"] and ok["asm_fired"] and ok["asm_table"] == "night" and not ok["stale"]
    assert not stale["ok"] and stale["stale"] and not con["ok"] and con["stale"]
    s = LW.living_summary([ok, stale, {"kind": "greet", "brain": "hi"}])
    assert s["reask_n"] == 2 and s["reask_ok"] == 1 and s["reask_fired"] == 1 and s["fired_any"] == 1


# ---------------------------------------------------------------- the lifecycle on the stub cortex (no weights)
def test_run_test3u_lifecycle_living_on_a_copy(tmp_path, monkeypatch):
    monkeypatch.setattr(bb, "replay_into_cortex", lambda *a, **k: [])
    monkeypatch.setattr(Brain, "_plastic", lambda self: type("P", (), {"parameters": lambda s: [], "B_k": {}, "B_v": {},
                                                                       "adapter_norm": lambda s: 0.0})())
    monkeypatch.setattr(life, "provenance", lambda c, d: {"code_commit": None, "brain_tree_dirty": False})
    seen = []
    real_hear = Brain.hear

    def spy(self, text):
        seen.append({"home": os.path.basename(self.home), "text": text, "freeze": self.hippocampus.FREEZE_USE})
        return real_hear(self, text)
    monkeypatch.setattr(Brain, "hear", spy)
    out = str(tmp_path / "o" / "lw_s44")
    homes = tmp_path / "h"
    res = LW.run(StubCortex(), 44, "test3u", str(homes), out, ("intact",), BKW, log=lambda *_: None)
    assert res["split"] == "test3u" and res["families"] == list(T3.families_for(44))
    assert res["bank_sha256"]["weekly_bank_test3u"] == LW._sha(T3.__file__)
    a = res["arms"]["intact"]
    nsib = len(T3.siblings(44))
    assert len(a["rows"]) == 30 + nsib and a["summary"]["R_n"] == 15 and a["summary"]["sibling_n"] == nsib
    assert a["summary"]["E_stale_n"] == 6 and a["summary"]["E_open_n"] == 7
    liv = [s for s in seen if s["home"] == "living3"]
    assert [s["text"] for s in liv] == [t["text"] for t in res["living_schedule"]["turns"]]
    assert not any(s["freeze"] for s in liv)                               # lived, not the frozen probe
    assert seen.index(liv[0]) > max(i for i, s in enumerate(seen) if s["home"].startswith("probe_"))   # after probes
    day3 = res["lived"][-1]
    assert day3["day"] == 3 and day3["copy"] and not day3["slept"] and len(res["nights"]) == 2
    assert sum(r["kind"] == "reask" for r in day3["rows"]) == 3 and all("ok" in r for r in day3["rows"]
                                                                          if r["kind"] == "reask")
    assert res["living"]["summary"]["reask_n"] == 3
    assert not os.path.exists(homes / "living3") and os.path.exists(homes / "trunk")
    j = json.load(open(out + ".json"))
    assert j["living"]["summary"] == res["living"]["summary"]
    md = open(out + ".md").read()
    assert "living re-asks (day 3" in md and "sibling leaks" in md and "Day 3 (lived" in md


def test_run_test3u_refuses_a_dirty_tree(tmp_path, monkeypatch):
    monkeypatch.setattr(life, "provenance", lambda c, d: {"code_commit": None, "brain_tree_dirty": True})
    with pytest.raises(RuntimeError, match="test3u"):
        LW.run(StubCortex(), 42, "test3u", str(tmp_path / "h"), str(tmp_path / "o"), ("intact",), BKW,
               log=lambda *_: None)
    assert not os.path.exists(tmp_path / "h")


def test_argparse_accepts_test3u():
    a = LW.parse_args(["--seed", "42", "--split", "test3u", "--brain-kw", '{"sleep_seed": 1, "recall_assembly_tie": true}'])
    assert a.split == "test3u" and a.brain_kw_dict == {"sleep_seed": 1, "recall_assembly_tie": True}
    assert re.search(r"test3u", LW.__doc__)
