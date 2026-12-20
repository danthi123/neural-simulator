# Capability: Episodic recall
# Record: brain/research/2026-12-20-asm-test3u-prereg.md (RESULT: the next method acts on the night) and
# brain/research/2026-12-17-update-wall-research-round.md (oracle REPLAY: the new telling x3 moved updates in one night)
# Expected-fail: none (mechanics only: OFF byte-identical vs the previous commit, the start-of-night pair table, the
# newer member's weight x (1 + K), RNG untouched, off-with-reason, the record, the life_weekly pass-through)
"""Brain(sleep_assembly_replay=K) on the stub cortex + a tiny RWKV-7-shaped PlasticCortex (CPU, no model weights)."""
import importlib.util
import io
import os
import subprocess
import sys

import pytest
import torch

import brain.assembly_tie as AT
import brain.brain as bb
import brain.eval.life as life
import brain.eval.life_weekly as LW
import brain.recall_choice as RC
from brain import clock
from brain.brain import Brain
from brain.tests.test_aew_s0 import _stub_plastic_of
from brain.tests.test_assembly_tie import _M
from brain.tests.test_brain_key_switch import KW, ROOT, StubCortex
from brain.tests.test_recall_sup import BKW, DAY1, DAY2, LAYER, STACK, _idx, _live, _ticks

PREV = "03b83334d"   # the commit before sleep_assembly_replay (pinned: OFF compares with the old code)


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    life.use_split("dev")
    monkeypatch.setattr(RC, "LAYER", LAYER)
    yield
    life.use_split("dev")
    clock.set(None)


def _ref_module(rel: str, name: str):
    try:
        src = subprocess.run(["git", "-C", ROOT, "show", f"{PREV}:{rel}"], capture_output=True, text=True,
                             check=True).stdout
    except Exception:
        pytest.skip(f"{PREV} not available")
    path = os.path.join(ROOT, os.path.dirname(rel), f"_ref_{name}_sar_test.py")
    with open(path, "w") as fh:
        fh.write(src)
    try:
        spec = importlib.util.spec_from_file_location(f"brain._ref_{name}_sar_test", path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
    finally:
        os.remove(path)
    return mod


# ---------------------------------------------------------------- OFF: byte-identical to PREV
@pytest.mark.parametrize("kw,new_kw", [
    ({}, {}), ({}, {"sleep_assembly_replay": None}), (STACK, STACK), (STACK, {**STACK, "sleep_assembly_replay": None}),
    ({**STACK, "recall_assembly_tie": True}, {**STACK, "recall_assembly_tie": True, "sleep_assembly_replay": None}),
    # given but no chooser: recorded off, and the night replays as the switch-less brain
    ({"recall_choice": None}, {"recall_choice": None, "sleep_assembly_replay": 2})])
def test_off_byte_identical_to_prev(tmp_path, monkeypatch, kw, new_kw):
    ref = _ref_module("brain/brain.py", "brain")
    ref_rc = _ref_module("brain/recall_choice.py", "recall_choice")
    r_ref = _live(ref, ref_rc, str(tmp_path / "ref"), monkeypatch, **kw)
    r_new = _live(bb, RC, str(tmp_path / "new"), monkeypatch, **new_kw)
    assert r_ref[0] == r_new[0]                                    # replies and info, turn for turn
    assert r_ref[1] == r_new[1]                                    # episodes (strength, uses, times)
    f_ref, f_new = dict(r_ref[2]), dict(r_new[2])
    if kw.get("recall_assembly_tie"):   # the night table stores its wall-clock build_s (assembly_tie.pack): compare the rest
        load = lambda b_: torch.load(io.BytesIO(b_), weights_only=False)
        s_ref, s_new = load(f_ref.pop("recall_stats.pt")), load(f_new.pop("recall_stats.pt"))
        for st in (s_ref, s_new):
            st["assembly"].pop("build_s")
        assert s_ref.keys() == s_new.keys() and repr(s_ref) == repr(s_new)
    assert f_ref == f_new                                          # every (other) file of the saved home, byte for byte
    assert all(torch.equal(a, b) for a, b in zip(r_ref[3], r_new[3]))
    assert torch.equal(r_ref[4], r_new[4])                         # the torch RNG


def test_validation(tmp_path):
    for bad in (0, -1, 1.5, True, "2"):
        with pytest.raises(ValueError, match="sleep_assembly_replay must be None or an int >= 1"):
            Brain(str(tmp_path / f"x{bad!r}"), cortex=StubCortex(), **KW, sleep_assembly_replay=bad)


def test_newer_members_pure():
    tab, asm, _ = AT.pair_table(_M(6, {(1, 4): 0.9, (2, 3): 0.8}), [True] + [False] * 5)
    assert {tuple(sorted(k)) for k in asm} == {(1, 4), (2, 3)}
    created = [0.0, 5.0, 3.0, 3.0, 1.0, 9.0]
    out = AT.newer_members(tab, asm, created)
    assert [(n, o) for n, o, _ in out] == [(1, 4), (3, 2)]        # 1 is newer than 4; 2 / 3 tie -> the later write
    assert all(z >= AT.Z0 for _, _, z in out)


# ---------------------------------------------------------------- ON: the start-of-night table and the boost
_REAL_TM = AT.trace_matrix


def _capture(monkeypatch):
    seen = []

    def fake(plastic, base, eps, generic, **k):
        seen.append([(t, float(w)) for t, w, *_ in eps])
        return [(1.0, 0.0)] * k["steps"]
    monkeypatch.setattr(bb, "replay_into_cortex", fake)
    monkeypatch.setattr(bb.Brain, "_plastic", _stub_plastic_of)
    return seen


def _night(home, monkeypatch, link, **kw):
    """DAY1, a night, DAY2 (the Fiat telling), night 2 (captured). link(b) -> {(i, j): strength} for the trace matrix."""
    seen = _capture(monkeypatch)
    monkeypatch.setattr(AT, "trace_matrix", _REAL_TM)              # night 1: the store's own (stub) completion
    _ticks()
    torch.manual_seed(0)
    b = Brain(home, cortex=StubCortex(), **KW, recall_choice="hwq_led", **kw)
    for t in DAY1:
        b.hear(t)
    b.save()
    b.sleep()
    for t in DAY2:
        b.hear(t)
    lk = link(b)
    monkeypatch.setattr(AT, "trace_matrix", lambda rows, mu: _M(len(rows), lk))
    b.sleep()
    rng = torch.get_rng_state()
    return b, seen[-1], rng


def test_newer_member_weight_x_1_plus_k_and_record(tmp_path, monkeypatch):
    link = lambda b: {(_idx(b, "red Volvo"), _idx(b, "green Fiat")): 0.9}
    b0, off, rng0 = _night(str(tmp_path / "off"), monkeypatch, link)
    b0.release()
    clock.set(None)
    b, on, rng1 = _night(str(tmp_path / "on"), monkeypatch, link, sleep_assembly_replay=2)
    try:
        old, new = _idx(b, "red Volvo"), _idx(b, "green Fiat")
        assert b.hippocampus.episodes[new].created > b.hippocampus.episodes[old].created
        assert [t for t, _ in on] == [t for t, _ in off]
        fiat = f"{b.hippocampus.episodes[new].text}\n\n"
        for (t, w_on), (_, w_off) in zip(on, off):
            assert w_on == (pytest.approx(3 * w_off) if t == fiat else w_off), t   # only the newer member, x (1 + K)
        assert torch.equal(rng0, rng1)                             # the build draws no torch / python replay RNG
        rec = b.last_assembly_replay_record
        assert rec["on"] and rec["K"] == 2 and rec["night"] == 2 and rec["assemblies"] == 1 and rec["pairs"] >= 1
        (row,) = rec["boosted"]
        assert row["idx"] == new and row["partner"] == old and row["text"] == b.hippocampus.episodes[new].text[:60]
        assert row["replayed"] and row["weight_on"] == pytest.approx(3 * row["weight_off"])
        assert row["draws_on"] >= 0 and rec["extra_replay"] == row["draws_on"] - row["draws_off"]
        assert rec["steps"] == KW["sleep_steps"] and "_w_off" not in rec
        assert b._rc.stats.assembly is None                         # SAR does not touch the persisted night table
    finally:
        b.release()


def test_no_assembly_no_change(tmp_path, monkeypatch):
    nolink = lambda b: {}
    b0, off, _ = _night(str(tmp_path / "off"), monkeypatch, nolink)
    b0.release()
    clock.set(None)
    b, on, _ = _night(str(tmp_path / "on"), monkeypatch, nolink, sleep_assembly_replay=3)
    try:
        assert on == off
        rec = b.last_assembly_replay_record
        assert rec["on"] and rec["boosted"] == [] and rec["extra_replay"] == 0
    finally:
        b.release()


def test_with_recall_assembly_tie(tmp_path, monkeypatch):
    link = lambda b: {(_idx(b, "red Volvo"), _idx(b, "green Fiat")): 0.9}
    b, on, _ = _night(str(tmp_path / "on"), monkeypatch, link, sleep_assembly_replay=2, recall_assembly_tie=True)
    try:
        assert b.assembly_tie["nights_built"] == 2 and b.assembly_tie["night"]["assemblies"] == 1   # the end-of-night table
        assert len(b.last_assembly_replay_record["boosted"]) == 1
        texts, perm, _ = AT._store(b.hippocampus.episodes)
        assert b._rc.stats.assembly["key"] == AT.store_key(texts, perm)
    finally:
        b.release()


def test_no_chooser_records_reason(tmp_path, monkeypatch):
    _capture(monkeypatch)
    b = Brain(str(tmp_path / "h"), cortex=StubCortex(), **KW, recall_choice=None, recall_led_gain=None,
              inner_recollection=None, sleep_assembly_replay=2)
    try:
        for t in DAY1[:2]:
            b.hear(t)
        b.sleep()
        rec = b.last_assembly_replay_record
        assert rec["on"] is False and "None" in rec["reason"] and rec["extra_replay"] == 0
    finally:
        b.release()


def test_life_weekly_brain_kw_pass_through(tmp_path, monkeypatch):
    """life_weekly --brain-kw carries the switch into every lived day's Brain; each slept night records its boost."""
    monkeypatch.setattr(bb, "replay_into_cortex", lambda *a, **k: [])
    monkeypatch.setattr(Brain, "_plastic", _stub_plastic_of)
    monkeypatch.setattr(life, "provenance", lambda c, d: {"code_commit": None})
    monkeypatch.setattr(LW, "free_gpu", lambda: None)
    kw = {**BKW, **STACK, "sleep_assembly_replay": 2}
    r = LW.run(StubCortex(), 42, "dev", str(tmp_path / "h"), str(tmp_path / "o" / "h"), ("intact",), kw,
               log=lambda *_: None)
    clock.set(None)
    assert r["brain_kw"]["sleep_assembly_replay"] == 2
    slept = [n for n in r["nights"] if n.get("slept")]
    assert slept and all(n["assembly_replay"]["on"] and n["assembly_replay"]["K"] == 2 for n in slept)
    assert all({"pairs", "assemblies", "boosted", "extra_replay"} <= n["assembly_replay"].keys() for n in slept)
