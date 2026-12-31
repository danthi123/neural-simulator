# Capability: Lifelong learning / uncued use (dream nights: identical teacher replies dropped from the bank, risk R1)
# Record: _scratch_dn/STOCK_FIX.md (diagnosis on the seed-42 DV lives), brain/research/2026-12-26-dream-nights-v2-design.md R1
# Expected-fail: none (mechanics on the real 0.1B cortex, CPU)
"""Brain(dream_nights="rebuild_dedup") (a dream_nights mode; "rebuild" and None unchanged).

(a) dedup() keeps the first item per identical reply ids, in order, and counts what it dropped;
(b) "rebuild" is byte-identical to the pinned commit before the mode (adapters, bank bytes, night record);
(c) "rebuild_dedup" on the same seed: the teacher stage is untouched (the record's added / identical share / dreams equal
    "rebuild"'s), the bank is "rebuild"'s bank with the repeats dropped (first kept), counted; a second night drops tonight's
    repeats of older items; an older "rebuild" bank reopened with "rebuild_dedup" is deduplicated (dropped_old);
(d) refusals and the CLI choices.
Run: CPUSIM_REMOTE=0 bash tools/cpusim.sh 6 -- python -m pytest brain/tests/test_dream_dedup.py --basetemp=_scratch/dd_pytest
"""
import json
import os
import sys

import pytest
import torch

import brain as brain_pkg
from brain import clock
from brain import dream_nights as DN
from brain.brain import Brain
from brain.tests.test_carry_state import KW, TELL, _ticks, _talk, _ref_module, cx  # noqa: F401

REF_DN = "d93d7dc29"   # the last commit of brain/dream_nights.py without rebuild_dedup (pinned)
MORE = ["My brother Tomas works at the harbour.", "I started learning the cello last month."]


@pytest.fixture
def tiny(monkeypatch):
    """Night sizes cut for the CPU; 2-token teacher replies so identical replies are common (the mode has work to do)."""
    for mod in (DN,):
        monkeypatch.setattr(mod, "G1_PER_TELLING", 3)
        monkeypatch.setattr(mod, "G2_PER_NIGHT", 4)
        monkeypatch.setattr(mod, "REPLY_TOKENS", 2)


def _bank(b):
    with DN.sleeping():
        return DN.Bank(b.home).load()


def _adapters(b):
    return {k: v.detach().clone() for k, v in b.cortex.plastic.state_dict().items()}


def _slept(tmp_path, tag, cx, mode, turns=TELL):
    _ticks()
    b = Brain(str(tmp_path / tag), cortex=cx, **{**KW, "sleep_steps": 3}, dream_nights=mode)
    _talk(b, turns)
    b.sleep()
    return b


STRIP = ("seconds", "reads", "mode")


def _rec(r):
    return {k: v for k, v in r.items() if k not in STRIP}


# ---------------------------------------------------------------- (a) the unit
def test_dedup_keeps_the_first_of_each_identical_reply():
    its = [{"reply_ids": [1, 2], "reply": "a", "night": 1, "n": 0}, {"reply_ids": [3], "reply": "b", "night": 1, "n": 1},
           {"reply_ids": [1, 2], "reply": "a", "night": 2, "n": 2}, {"reply_ids": [1, 2], "reply": "a", "night": 2, "n": 3},
           {"reply_ids": [3], "reply": "b", "night": 3, "n": 4}, {"reply_ids": [1, 2, 4], "reply": "a!", "night": 3, "n": 5}]
    snap = json.dumps(its)
    kept, rec = DN.dedup(its)
    assert [it["n"] for it in kept] == [0, 1, 5]
    assert rec["dropped"] == 3 and rec["clusters"] == 2
    assert rec["top"] == [{"text": "a", "n": 3, "first_night": 1}, {"text": "b", "n": 2, "first_night": 1}]
    assert json.dumps(its) == snap   # the input is not touched
    assert DN.dedup([]) == ([], {"dropped": 0, "clusters": 0, "top": []})


# ---------------------------------------------------------------- (b) "rebuild" = the pinned commit, byte for byte
def test_rebuild_is_byte_identical_to_ref(cx, tmp_path, monkeypatch, tiny):
    ref = _ref_module("brain/dream_nights.py", "dn_dd", ref=REF_DN)
    for k in ("G1_PER_TELLING", "G2_PER_NIGHT", "REPLY_TOKENS"):
        monkeypatch.setattr(ref, k, getattr(DN, k))
    try:
        cur = _slept(tmp_path, "cur", cx, "rebuild")
        monkeypatch.setattr(brain_pkg, "dream_nights", ref)
        monkeypatch.setitem(sys.modules, "brain.dream_nights", ref)
        old = _slept(tmp_path, "ref", cx, "rebuild")
        assert old.last_dream_record["mode"] == "rebuild" and "dedup" not in cur.last_dream_record
        A, B = _adapters(cur), _adapters(old)
        assert A.keys() == B.keys() and all(torch.equal(A[k], B[k]) for k in A)
        assert open(os.path.join(cur.home, DN.BANK_FILE)).read() == open(os.path.join(old.home, DN.BANK_FILE)).read()
        assert _rec(cur.last_dream_record) == _rec(old.last_dream_record)
        for b in (cur, old):
            b.release()
    finally:
        clock.set(None)


# ---------------------------------------------------------------- (c) "rebuild_dedup" changes the bank as intended
def test_dedup_mode_drops_repeats_and_leaves_the_teacher_stage_alone(cx, tmp_path, tiny):
    try:
        a = _slept(tmp_path, "a", cx, "rebuild")
        d = _slept(tmp_path, "d", cx, "rebuild_dedup")
        ra, rd = a.last_dream_record, d.last_dream_record
        for k in ("added", "teacher_identical_share", "teacher_top_reply", "dreams", "kl_tf_mean", "role_scan", "g1", "g2",
                  "context", "teacher_items"):
            assert ra.get(k) == rd.get(k), k
        ba, bd = _bank(a), _bank(d)
        want, w_rec = DN.dedup(ba)
        assert w_rec["dropped"] > 0, "the 2-token teacher gave no identical replies: the test has nothing to check"
        assert bd == want and len(bd) == len(ba) - w_rec["dropped"]
        assert rd["dedup"] == {"dropped_old": 0, "dropped_new": w_rec["dropped"], "clusters": w_rec["clusters"],
                               "top": w_rec["top"]}
        assert rd["bank_after"] == len(bd) and rd["train"]["n_items"] == len(bd)
        assert len({tuple(it["reply_ids"]) for it in bd}) == len(bd)
        A, D = _adapters(a), _adapters(d)
        assert any(not torch.equal(A[k], D[k]) for k in A)   # trained on a different bank
        # night 2: tonight's repeats of older items go too; the bank stays free of repeats
        _talk(d, MORE)
        d.sleep()
        r2 = d.last_dream_record
        b2 = _bank(d)
        assert r2["dedup"]["dropped_old"] == 0 and len({tuple(it["reply_ids"]) for it in b2}) == len(b2)
        new_ids = [tuple(it["reply_ids"]) for it in b2 if it["night"] == 2]
        assert r2["bank_after"] == len(b2) == len(bd) + len(new_ids)
        assert r2["dedup"]["dropped_new"] == sum(r2["added"].values()) - len(new_ids)
        # an older "rebuild" bank reopened with rebuild_dedup: deduplicated at the next night
        a.save()
        a.release()
        _ticks()
        a2 = Brain(a.home, cortex=cx, **{**KW, "sleep_steps": 3}, dream_nights="rebuild_dedup")
        a2.sleep()   # no new tellings: the bank is only maintained, deduplicated and trained on
        r3 = a2.last_dream_record
        assert r3["dedup"]["dropped_old"] == w_rec["dropped"] and _bank(a2) == want
        for b in (d, a2):
            b.release()
    finally:
        clock.set(None)


# ---------------------------------------------------------------- (d) refusals, CLI
def test_refusals_and_cli_choices(cx, tmp_path):
    for bad in ("dedup", "rebuild-dedup", True):
        with pytest.raises(ValueError, match="dream_nights must be"):
            Brain(str(tmp_path / "x"), cortex=cx, **KW, dream_nights=bad)
    assert DN.check_cfg("rebuild_dedup") == "rebuild_dedup" and DN.DEDUP_MODES == ("rebuild_dedup", "rebuild_contrast") + DN.MIX_MODES
    from brain.eval import life_long
    assert "rebuild_dedup" in life_long.DREAM_MODES
