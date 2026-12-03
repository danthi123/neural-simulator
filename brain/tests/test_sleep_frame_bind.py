# Capability: Lifelong learning
# Record: brain/research/2026-12-03-heard-frame-consolidation.md
# Expected-fail: none (mechanics only: off identity vs the pre-HFC sleep, onset mask, hinge zero at the frozen cortex, switch
#   wiring, the hinge changes the night; whether the frame-swapped hinge cuts the told-fact echo is measured on lives, not here)
"""Brain(sleep_frame_bind=) / sleep(frame_bind=) on the differentiable stub plastic of test_keep_bank."""
import json
import random

import numpy as np
import pytest
import torch

import brain.brain as bb
import brain.sleep as sl
from brain import clock
from brain.brain import Brain
from brain.tests.test_brain_key_switch import KW
from brain.tests.test_keep_bank import SampStub, DiffPlastic, _adapters, _brain, small  # noqa: F401  (fixture)
from brain.tests.test_uncoupled import EPS2, _run, _same, _base_sleep_module
import brain.tests.test_uncoupled as tu

PRE_HFC = "287f3a49d"   # the head before HFC: the off switch must equal its sleep.py


def _eps(mode="bind"):
    """EPS2 as HFC 5-tuples on the char-level stub pipe: "User:" = 5 tokens, onset after the frame, tail to the line end."""
    enc = lambda t: [ord(ch) % 128 for ch in t]
    out = []
    for k, (t, s) in enumerate(EPS2):
        ids = enc(t)
        end = t.find("\n\n")
        o = 8 + 2 * k
        pre = None if mode == "mask" else (enc("Assistant:") + ids[5:o] if mode == "bind" else ids[:o])
        out.append((t, s, o, end, pre))
    out.append(("Hello, nothing told here.\n\n", 0.4, None, None, None))   # an ineligible episode: plain replay CE
    return out


def test_off_is_byte_identical_to_pre_hfc_sleep(tmp_path, monkeypatch):
    monkeypatch.setattr(tu, "BASE", PRE_HFC)
    ref = _base_sleep_module(tmp_path)
    l0, s0, _ = _run(EPS2, mod=ref)
    l1, s1, _ = _run(EPS2)
    l2, s2, _ = _run(EPS2, frame_bind=None)
    l3, s3, _ = _run(EPS2, frame_bind=None, frame_bind_out={})
    assert l0 == l1 == l2 == l3 and _same(s0, s1) and _same(s0, s2) and _same(s0, s3)
    t0, t1 = {}, {}
    _run(EPS2, mod=ref, steps=6, trace=((0, 3), lambda: {}, t0))
    _run(EPS2, steps=6, trace=((0, 3), lambda: {}, t1), frame_bind=None)
    assert t0 == t1


def test_off_brain_is_byte_identical_to_pre_hfc_brain(tmp_path, small, monkeypatch):
    """Brain() and Brain(sleep_frame_bind=None) equal each other and the pre-HFC brain.py's night (adapters + losses)."""
    import importlib.util
    import os
    import subprocess
    import sys
    from brain.tests.test_brain_key_switch import ROOT
    from brain.tests.test_keep_bank import _plastic_of
    try:
        src = subprocess.run(["git", "-C", ROOT, "show", f"{PRE_HFC}:brain/brain.py"], capture_output=True, text=True,
                             check=True).stdout
    except Exception:
        pytest.skip("base commit not available")
    path = str(tmp_path / "_ref_brain_pre_hfc.py")
    with open(path, "w") as fh:
        fh.write(src)
    try:
        spec = importlib.util.spec_from_file_location("brain._ref_brain_pre_hfc", path)
        ref = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = ref
        spec.loader.exec_module(ref)
    finally:
        os.remove(path)
    ref.Brain._plastic = _plastic_of
    homes, losses = {}, {}
    for name, cls, kw in (("ref", ref.Brain, {}), ("new", Brain, {}), ("none", Brain, {"sleep_frame_bind": None})):
        clock.set(lambda: 1e9)
        torch.manual_seed(3)
        b = _brain(str(tmp_path / name), cls=cls, **kw)
        losses[name] = [b.sleep(steps=8) for _ in range(2)]
        b.save()
        homes[name] = str(tmp_path / name)
        assert "sleep_frame_bind" not in json.load(open(str(tmp_path / name / "meta.json")))
    assert losses["ref"] == losses["new"] == losses["none"]
    assert _same(_adapters(homes["ref"]), _adapters(homes["new"])) and _same(_adapters(homes["ref"]), _adapters(homes["none"]))


def test_mask_gives_zero_gradient_from_tokens_before_the_onset():
    """One step; the replay forward's logits keep their grad: rows predicting tokens before the onset get exactly 0,
    the rows from onset-1 on (predicting ids[onset:]) do not; the replay term equals the CE on that slice."""
    seen = []

    class Rec(DiffPlastic):
        def forward(self, ids, base):
            out, st = super().forward(ids, base)
            if torch.is_grad_enabled() and out.requires_grad:
                out.retain_grad()
                seen.append((list(ids), out))
            return out, st

    from brain.tests.test_use_scale import _fake_plastic
    eps = _eps("mask")[:1]   # one episode: the replay draw is fixed
    torch.manual_seed(5)
    p = _fake_plastic(SampStub())
    p.__class__ = Rec
    out = {}
    losses = sl.sleep(p, [torch.zeros(1)], eps, ["Hello there.\n\n"], steps=1, lr=1e-2, kl_weight=3.0, seed=1,
                      frame_bind="mask", frame_bind_out=out)
    ids, logits = seen[0]
    o = eps[0][2]
    g = logits.grad
    assert torch.count_nonzero(g[:o - 1]) == 0
    assert torch.count_nonzero(g[o - 1:-1]) > 0
    want = torch.nn.functional.cross_entropy(logits.detach()[o - 1:-1], torch.tensor(ids[o:]))
    assert abs(losses[0][0] - float(want)) < 1e-6
    assert out["masked_steps"] == 1 and out["n_eligible"] == 1 and "hinge" not in out


def test_hinge_is_zero_when_adapters_equal_the_frozen_cortex():
    """Fresh adapters (B = 0) equal the frozen cortex: the step-0 hinge is exactly 0 in both bind modes, and step 0's
    losses equal the mask night's (the hinge adds nothing there)."""
    lm, _, _ = _run(_eps("mask"), steps=1, frame_bind="mask")
    for mode in ("bind", "bind_user"):
        out = {}
        l1, _, _ = _run(_eps(mode), steps=1, frame_bind=mode, frame_bind_out=out)
        assert out["hinge"][0] in (0.0, None) and l1[0] == lm[0], mode
        out = {}
        _run(_eps(mode), steps=20, frame_bind=mode, frame_bind_out=out)
        assert out["hinge"][0] in (0.0, None)
        assert all(h is None or h >= 0 for h in out["hinge"])


def test_sleep_hinge_mechanics(monkeypatch):
    """The frozen pass runs with adapters off and restores them; the hinge is relu-floored; no RNG is drawn."""
    calls = []
    orig = sl._tail_logp

    def spy(plastic, base, full, first):
        calls.append(plastic.enabled)
        return orig(plastic, base, full, first)
    monkeypatch.setattr(sl, "_tail_logp", spy)
    r0, t0 = random.getstate(), torch.get_rng_state()
    out = {}
    _run(_eps("bind"), steps=6, frame_bind="bind", frame_bind_out=out)
    assert calls and calls[0::2] == [False] * (len(calls) // 2) and calls[1::2] == [True] * (len(calls) // 2)
    assert random.getstate() == r0
    assert out["n_eligible"] == 3 and out["n_episodes"] == 4 and len(out["hinge"]) == 6
    assert set(out) >= {"share_pos_ge64", "share_pos_all", "median_hinge", "grad", "onset_hist", "onsets_on_frame_tokens"}
    del t0


def test_bad_inputs_refused():
    with pytest.raises(ValueError, match="frame_bind"):
        _run(_eps("bind"), frame_bind="yes")
    with pytest.raises(ValueError, match="prefix"):
        _run(_eps("mask"), frame_bind="bind")
    with pytest.raises(ValueError, match="not both"):
        _run(_eps("bind"), frame_bind="bind", uncoupled="store")
    bad = [(t, s, 40, 50, None) for t, s, *_ in _eps("mask")[:1]]
    with pytest.raises(ValueError, match="tail"):
        _run(bad, frame_bind="mask")


def test_bind_and_bind_user_change_the_night_vs_mask_and_mask_vs_off():
    _, s_off, _ = _run(EPS2, steps=12)
    _, s_m, _ = _run(_eps("mask"), steps=12, frame_bind="mask")
    outs, st = {}, {}
    for mode in ("bind", "bind_user"):
        outs[mode] = {}
        _, st[mode], _ = _run(_eps(mode), steps=12, frame_bind=mode, frame_bind_out=outs[mode])
        assert any(h and h > 0 for h in outs[mode]["hinge"]), mode    # the hinge engaged on the stub
        assert not _same(s_m, st[mode]), mode
        assert outs[mode]["grad"] and all(-1.0 <= g["cos"] <= 1.0 for g in outs[mode]["grad"] if g["cos"] is not None)
    assert not _same(st["bind"], st["bind_user"])
    assert not _same(s_off, s_m)


def test_weight_zero_bind_equals_mask():
    """The hinge's only effect is through its weight: u = 0 gives the mask night exactly (the compute still ran)."""
    l0, s0, _ = _run(_eps("mask"), steps=10, frame_bind="mask")
    out = {}
    l1, s1, _ = _run(_eps("bind"), steps=10, frame_bind="bind", frame_bind_weight=0.0, frame_bind_out=out)
    assert l0 == l1 and _same(s0, s1) and len(out["hinge"]) == 10


# ---- Brain wiring ----
def _onsets_after_frame(self, ids_list):
    """The char-level stub's surprisal peak sits on ":" (inside the 5-token "User:" frame; the real tokenizer's frame is
    2 tokens and the rule starts at position 2): a fixed in-line onset stands in for it in the wiring tests."""
    return [8 if len(ids) - 1 > 8 else None for ids in ids_list]


def test_brain_onset_inside_the_frame_is_not_eligible(tmp_path, small):
    b = _brain(str(tmp_path / "f"), sleep_frame_bind="bind")
    eps = [(f"{e.text}\n\n", 1.0) for e in b._night_episodes()]
    f_eps, rows = b._frame_bind_episodes(eps, b._night_episodes())
    assert all(o is None for _, _, o, _, _ in f_eps)
    assert [r["why"] for r in rows].count("onset_in_frame") == 3 and [r["why"] for r in rows].count("not_heard") == 3
    b.release()


def test_brain_switch_validates_records_saves_and_keeps_global_rng(tmp_path, small, monkeypatch):
    monkeypatch.setattr(Brain, "_news_onsets", _onsets_after_frame)
    with pytest.raises(ValueError, match="sleep_frame_bind"):
        _brain(str(tmp_path / "x"), sleep_frame_bind="yes")
    with pytest.raises(ValueError, match="not both"):
        _brain(str(tmp_path / "y"), sleep_frame_bind="bind", uncoupled="store")
    b = _brain(str(tmp_path / "h"), sleep_frame_bind="bind")
    torch.manual_seed(11)
    np.random.seed(11)
    random.seed(11)
    t0, n0, r0 = torch.random.get_rng_state(), np.random.get_state()[1].copy(), random.getstate()
    eps = [(f"{e.text}\n\n", 1.0) for e in b._night_episodes()]
    f_eps, rows = b._frame_bind_episodes(eps, b._night_episodes())
    assert torch.equal(t0, torch.random.get_rng_state()) and (n0 == np.random.get_state()[1]).all()
    assert random.getstate() == r0
    heard = [k for k, e in enumerate(b._night_episodes()) if not e.permanent and e.text.startswith("User: ")]
    assert heard and all(rows[k]["why"] != "not_heard" for k in heard)
    assert all(rows[k]["why"] == "not_heard" for k, e in enumerate(b._night_episodes()) if e.permanent)
    for k, (t, s, o, end, pre) in enumerate(f_eps):
        if o is None:
            continue
        ids = b.cortex.pipe.encode(t)
        assert rows[k]["n_frame"] <= o < end and b.cortex.pipe.decode(ids[:end]) == t[:t.find("\n\n")]   # tail inside the user line
        assert pre == b.cortex.pipe.encode(b._asst) + ids[rows[k]["n_frame"]:o]
    b.sleep(steps=8)
    r = b.last_frame_bind_record
    assert r["mode"] == "bind" and r["night"] == 1 and r["steps"] == 8 and r["speaking_frame"] == b._asst
    assert {"hinge", "share_pos_ge64", "median_hinge", "onset_hist", "onsets_on_frame_tokens", "n_eligible", "grad"} <= set(r)
    b.save()
    assert json.load(open(str(tmp_path / "h" / "meta.json")))["sleep_frame_bind"] == "bind"
    b.release()
    with pytest.raises(ValueError, match="a life keeps one condition"):
        Brain(str(tmp_path / "h"), cortex=SampStub(), **KW, sleep_frame_bind="mask")
    c = Brain(str(tmp_path / "h"), cortex=SampStub(), **KW)
    assert c._frame_bind == "bind"   # a reopened home adopts its saved condition
    c.release()


def test_brain_bind_user_prefix_and_tail_never_hold_the_reply(tmp_path, small, monkeypatch):
    """A whole-exchange heard episode (user line + the brain's reply): the tail ends at the user line, and bind_user's
    prefix is the unchanged "User:" frame + pre-onset tokens."""
    b = _brain(str(tmp_path / "u"), sleep_frame_bind="bind_user")
    seen = []
    monkeypatch.setattr(Brain, "_news_onsets", lambda self, L: seen.extend(L) or _onsets_after_frame(self, L))
    t = "User: My uncle builds wooden boats.\n\nAssistant: That sounds lovely.\n\n"
    eps = [(t, 1.0)]
    ep = type("E", (), {"text": t[:-2], "permanent": False, "source": "other"})()
    f_eps, rows = b._frame_bind_episodes(eps, [ep])
    _, _, o, end, pre = f_eps[0]
    ids = b.cortex.pipe.encode(t)
    assert o == 8 and pre == ids[:o] and end == len(b.cortex.pipe.encode("User: My uncle builds wooden boats."))
    assert "Assistant" not in b.cortex.pipe.decode(ids[o:end])
    assert seen == [ids[:end + 1]]   # the onset is searched on the user line + its separator only
    b.release()


def test_brain_modes_change_adapters_vs_off_and_off_records_nothing(tmp_path, small, monkeypatch):
    monkeypatch.setattr(Brain, "_news_onsets", _onsets_after_frame)
    homes = {}
    for name, kw in (("off", {}), ("mask", {"sleep_frame_bind": "mask"}), ("bind", {"sleep_frame_bind": "bind"}),
                     ("bind_user", {"sleep_frame_bind": "bind_user"})):
        clock.set(lambda: 0.0 + 1e9)
        torch.manual_seed(3)
        b = _brain(str(tmp_path / name), **kw)
        for _ in range(2):
            b.sleep(steps=8)
        assert (b.last_frame_bind_record is None) == (name == "off")
        if kw:
            assert b.last_frame_bind_record["n_eligible"] >= 1, name
        b.save()
        homes[name] = str(tmp_path / name)
    a = {k: _adapters(v) for k, v in homes.items()}
    assert not _same(a["off"], a["mask"])
    assert not _same(a["mask"], a["bind"]) and not _same(a["mask"], a["bind_user"]) and not _same(a["bind"], a["bind_user"])


def test_life_flag_wiring():
    from brain.eval import life
    import inspect
    src = inspect.getsource(life)
    assert '"--sleep-frame-bind"' in src and 'info["frame_bind"]' in src and "saved_fb" in src
    assert bb.FRAME_BIND_WEIGHT == 1.0 and bb.FRAME_BIND_MODES == (None, "mask", "bind", "bind_user")


def test_frame_bind_refuses_sleep_hold(tmp_path, small):
    """Build review 12-03: HFC and MSH are separate conditions (the hold branch would skip the mask)."""
    with pytest.raises(ValueError, match="sleep_hold"):
        _brain(str(tmp_path / "x"), sleep_frame_bind="bind", sleep_hold="msh")
