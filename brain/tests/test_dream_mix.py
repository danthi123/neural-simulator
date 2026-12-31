# Capability: Lifelong learning / uncued use (dream nights with the day's episodes replayed beside the dreams)
# Record: _scratch_dn/DR_DESIGN.md, _scratch_dn/DR_BARS.md
# Expected-fail: none (mechanics on the real 0.1B cortex, CPU)
"""Brain(dream_nights="rebuild_mix" | "rebuild_mix_mask") (dream_nights modes, default OFF).

(a) None, "rebuild" and "rebuild_dedup" are byte-identical to the pinned commit (adapters, bank bytes, night record);
(b) "rebuild_mix" against "rebuild_dedup" on the same seed: same bank bytes, same item and keep draws, different adapters,
    one replay forward per step, the replay list is the plain night's, engagement recorded, bank never read awake; a second
    night carries the record too;
(c) "rebuild_mix_mask": the replay CE covers positions >= onset only; onsets come from HFC's "mask" rule;
(d) offsets distinct, the CLI choices.
Run: CPUSIM_REMOTE=0 bash tools/cpusim.sh 6 -- python -m pytest brain/tests/test_dream_mix.py --basetemp=_scratch/dm_pytest
(also with BRAIN_HOIST_TMIX=0)
"""
import os
import random
import sys

import pytest
import torch
import torch.nn.functional as F

import brain as brain_pkg
from brain import clock
from brain import dream_nights as DN
from brain.brain import Brain
from brain.plastic_cortex import PlasticCortex
from brain.tests.test_carry_state import KW, _ticks, _talk, _ref_module, _two_sessions, cx  # noqa: F401
from brain.tests.test_dream_dedup import MORE, _adapters, _bank, _rec, _slept, tiny  # noqa: F401

REF_MIX = "0c63929d0"   # the last commit without rebuild_mix (pinned)


def test_none_is_byte_identical_to_ref(cx, tmp_path):
    ref_b = _ref_module("brain/brain.py", "brain_mix", ref=REF_MIX)
    out = {tag: _two_sessions(cls, str(tmp_path / tag), cx, {}) for tag, cls in (("ref", ref_b.Brain), ("cur", Brain))}
    r, o = out["ref"], out["cur"]
    assert o["s1"] == r["s1"] and o["s2"] == r["s2"] and o["meta"] == r["meta"] and o["files"] == r["files"]
    assert all(torch.equal(a, c) for a, c in zip(o["state"], r["state"]))
    assert o["adapters"].keys() == r["adapters"].keys() and all(torch.equal(o["adapters"][k], r["adapters"][k])
                                                               for k in r["adapters"])


@pytest.mark.parametrize("mode", ["rebuild", "rebuild_dedup"])
def test_existing_modes_are_byte_identical_to_ref(cx, tmp_path, monkeypatch, tiny, mode):
    ref = _ref_module("brain/dream_nights.py", "dn_mix", ref=REF_MIX)
    for k in ("G1_PER_TELLING", "G2_PER_NIGHT", "REPLY_TOKENS"):
        monkeypatch.setattr(ref, k, getattr(DN, k))
    try:
        cur = _slept(tmp_path, "cur", cx, mode)
        monkeypatch.setattr(brain_pkg, "dream_nights", ref)
        monkeypatch.setitem(sys.modules, "brain.dream_nights", ref)
        old = _slept(tmp_path, "ref", cx, mode)
        assert "mix" not in cur.last_dream_record
        A, B = _adapters(cur), _adapters(old)
        assert A.keys() == B.keys() and all(torch.equal(A[k], B[k]) for k in A)
        assert open(os.path.join(cur.home, DN.BANK_FILE)).read() == open(os.path.join(old.home, DN.BANK_FILE)).read()
        assert _rec(cur.last_dream_record) == _rec(old.last_dream_record)
        for b in (cur, old):
            b.release()
    finally:
        clock.set(None)


def _logged(monkeypatch):
    """Every plastic forward with grad on (the training forwards), as token-id lists."""
    log, orig = [], PlasticCortex.forward

    def fwd(self, tokens, state, *a, **k):
        if torch.is_grad_enabled() and self.enabled:
            log.append(list(tokens))
        return orig(self, tokens, state, *a, **k)
    monkeypatch.setattr(PlasticCortex, "forward", fwd)
    return log


def test_mix_is_dedup_plus_one_replay_term_per_step(cx, tmp_path, monkeypatch, tiny):
    log = _logged(monkeypatch)
    try:
        d = _slept(tmp_path, "d", cx, "rebuild_dedup")
        td = list(log)
        log.clear()
        reads = DN.READS["awake"]
        m = _slept(tmp_path, "m", cx, "rebuild_mix")
        tm = list(log)
        rd, rm = d.last_dream_record, m.last_dream_record
        steps = rm["train"]["steps"]
        assert steps == 3 and len(td) == 2 * steps and len(tm) == 3 * steps
        assert [x for i, x in enumerate(tm) if i % 3 != 2] == td   # the item and keep draws are rebuild_dedup's
        # the replay forwards are the plain night's list, drawn by its own RNG
        eps = DN.mix_replay(m, m._dn_now, "rebuild_mix")["episodes"]
        assert [t for t, _ in eps] == [f"{e.text}\n\n" for e in m.hippocampus.episodes if not e.silent]
        pipe = m.cortex.plastic.cortex.pipe
        rng = random.Random(m.sleep_seed + rm["night"] + DN.REPLAY_OFFSET)
        want = [pipe.encode(eps[rng.choices(range(len(eps)), weights=[max(s, 1e-3) for _, s in eps])[0]][0])
                for _ in range(steps)]
        assert tm[2::3] == want
        assert open(os.path.join(d.home, DN.BANK_FILE)).read() == open(os.path.join(m.home, DN.BANK_FILE)).read()
        assert any(not torch.equal(_adapters(d)[k], v) for k, v in _adapters(m).items())
        mix = rm["mix"]
        assert "mix" not in rd and "mix" not in rm["train"] and rm["mode"] == "rebuild_mix" and mix["mode"] == "rebuild_mix"
        assert mix["n_episodes"] == len(eps) and mix["steps_with_replay"] == steps and mix["replay_ce_last"] > 0
        assert mix["eligible"] == 0 and mix["masked_share"] == 0 and mix["top_drawn"]
        assert rm["dedup"] == rd["dedup"] and rm["train"]["drawn_by_kind"] == rd["train"]["drawn_by_kind"]
        assert DN.READS["awake"] == reads
        _talk(m, MORE)
        m.sleep()
        r2 = m.last_dream_record
        assert r2["mix"]["steps_with_replay"] == r2["train"]["steps"] and r2["mix"]["n_episodes"] > mix["n_episodes"]
        for b in (d, m):
            b.release()
    finally:
        clock.set(None)


def test_mask_ce_covers_only_from_the_onset():
    torch.manual_seed(0)
    ids = [3, 1, 4, 1, 5, 9, 2, 6]
    logits = torch.randn(len(ids), 12, requires_grad=True)
    DN.replay_ce(logits, ids, 5).backward()
    touched = logits.grad.abs().sum(1) > 0
    assert touched.tolist() == [False] * 4 + [True] * 3 + [False]   # rows that predict ids[5:]
    assert torch.equal(DN.replay_ce(logits, ids, None), F.cross_entropy(logits[:-1], torch.tensor(ids[1:])))


def test_mask_mode_uses_the_hfc_onsets(cx, tmp_path, tiny):
    try:
        b = _slept(tmp_path, "k", cx, "rebuild_mix_mask")
        mix = b.last_dream_record["mix"]
        assert b._frame_bind is None   # HFC itself stays off
        rp = DN.mix_replay(b, b._dn_now, "rebuild_mix_mask")
        eps = b._night_episodes()
        f_eps, rows = b._frame_bind_episodes(rp["episodes"], eps, mode="mask")
        assert rp["onsets"] == [x[2] for x in f_eps] and all(x[4] is None for x in f_eps)
        assert all(o is None for o, e in zip(rp["onsets"], eps) if e.permanent)
        assert mix["mode"] == "rebuild_mix_mask" and mix["eligible"] == sum(o is not None for o in rp["onsets"]) > 0
        assert mix["steps_with_replay"] == b.last_dream_record["train"]["steps"]
        assert 0 <= mix["masked_share"] <= 1
        b.release()
    finally:
        clock.set(None)


def test_offsets_and_cli_choices():
    assert DN.REPLAY_OFFSET == 270000023 and len(set(DN.OFFSETS)) == len(DN.OFFSETS) and DN.MIX_REPLAY_WEIGHT == 1.0
    from brain.eval import life_long
    for mode in DN.MODES:
        assert mode in life_long.DREAM_MODES and DN.check_cfg(mode) == mode
