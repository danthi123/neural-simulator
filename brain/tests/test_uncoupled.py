# Capability: Lifelong learning + cued recall
# Record: brain/research/2026-12-03-uncoupled-reactivation.md (UCD pre-stated read, instrument checks)
# Expected-fail: none (mechanics only: off identity, own RNG, sham, hinge bound, onset rule, read-only diagnostics, switch wiring;
#   whether the hinge binds a value to its cue is measured on lives, not here)
"""Brain(uncoupled=) / sleep(uncoupled=) on the differentiable stub plastic of test_keep_bank."""
import importlib.util
import os
import random
import subprocess
import sys

import pytest
import torch

import brain.brain as bb
import brain.sleep as sl
from brain import clock
from brain.brain import Brain
from brain.tests.test_brain_key_switch import ROOT
from brain.tests.test_keep_bank import SampStub, DiffPlastic, V, _adapters, _brain, small  # noqa: F401  (fixture)
from brain.tests.test_use_scale import _fake_plastic

BASE = "c4e4adea7"   # the head before UCD: the off switch must equal its sleep.py

EPS2 = [("User: My cat is called Pixel.\n\n", 1.0), ("User: I drive a red Volvo.\n\n", 0.5),
        ("User: My sister is Marguerite.\n\n", 0.8)]
EPS3 = [(t, s, 6 + 2 * k) for k, (t, s) in enumerate(EPS2)]


def _run(eps, steps=12, mod=sl, **kw):
    torch.manual_seed(5)
    p = _fake_plastic(SampStub())
    p.__class__ = DiffPlastic
    losses = mod.sleep(p, [torch.zeros(1)], eps, ["Hello there.\n\n"], steps=steps, lr=1e-2, kl_weight=3.0, seed=1, **kw)
    return losses, {k: v.detach().clone() for k, v in p.state_dict().items()}, p


def _same(a, b):
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


def _base_sleep_module(tmp_path):
    try:
        src = subprocess.run(["git", "-C", ROOT, "show", f"{BASE}:brain/sleep.py"], capture_output=True, text=True,
                             check=True).stdout
    except Exception:
        pytest.skip("base commit not available")
    path = str(tmp_path / "_ref_sleep_for_test.py")
    with open(path, "w") as fh:
        fh.write(src)
    try:
        spec = importlib.util.spec_from_file_location("brain._ref_sleep_for_test", path)
        ref = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = ref
        spec.loader.exec_module(ref)
    finally:
        os.remove(path)
    return ref


def test_off_is_byte_identical_to_base_sleep(tmp_path):
    ref = _base_sleep_module(tmp_path)
    l0, s0, _ = _run(EPS2, mod=ref)
    l1, s1, _ = _run(EPS2)
    l2, s2, _ = _run(EPS2, uncoupled=None)
    l3, s3, _ = _run(EPS3, uncoupled=None)   # triples with the switch off are inert
    assert l0 == l1 == l2 == l3 and _same(s0, s1) and _same(s0, s2) and _same(s0, s3)


def test_weight_zero_sham_is_byte_identical_to_off():
    l0, s0, _ = _run(EPS3)
    for mode in ("store", "free"):
        out = {}
        l1, s1, _ = _run(EPS3, uncoupled=mode, uncoupled_weight=0.0, uncoupled_out=out)
        assert l1 == l0 and _same(s0, s1), mode
        assert any(v is not None for v in out["share"])   # the compute ran
        assert any(d and d > 0 for d in out["depression"])   # and the hinge fired (weight 0 only zeroes its pull)


def test_draws_of_replay_keep_and_guard_rngs_are_unchanged(monkeypatch):
    seen = {}

    class Rec(random.Random):
        def __init__(self, seed=None):
            super().__init__(seed)
            seen.setdefault(seed, [])
            self._log = seen[seed]

        def choices(self, *a, **k):
            r = super().choices(*a, **k)
            self._log.append(("c", r[0]))
            return r

        def randrange(self, *a, **k):
            r = super().randrange(*a, **k)
            self._log.append(("r", r))
            return r

    monkeypatch.setattr(sl, "random", type("R", (), {"Random": Rec}))
    _run(EPS3, steps=15, guard=["Guard text.\n\n"])
    off = {k: list(v) for k, v in seen.items()}
    seen.clear()
    _run(EPS3, steps=15, guard=["Guard text.\n\n"], uncoupled="store", uncoupled_weight=1.0, uncoupled_out={})
    assert seen[1] == off[1] and len(seen[1]) == 30        # replay + keep draw sequence, whole night
    assert 1 + 7919 in off and seen[1 + 7919] == off[1 + 7919] and len(seen[1 + 7919]) == 15   # guard RNG really drawn
    assert sl.UNCOUPLED_SEED_OFFSET + 1 in seen and len(seen[sl.UNCOUPLED_SEED_OFFSET + 1]) == 15
    assert sl.UNCOUPLED_SEED_OFFSET not in (104729, 15485863, 7919)


def test_replay_and_keep_losses_equal_off_at_night_1_step_0_and_hinge_exactly_zero():
    l0, _, _ = _run(EPS3)
    out = {}
    l1, _, _ = _run(EPS3, uncoupled="store", uncoupled_out=out)
    assert l1[0] == l0[0]
    assert out["depression"][0] == 0.0 and out["share"][0] == 0.0     # adapters start at B = 0
    assert any(d and d > 0 for d in out["depression"][1:])            # and it engages later on the stub


class _Fake:
    """A plastic stand-in: adapters on shift the logit of each next token by `shift`; counts enabled states."""
    def __init__(self, shift):
        self.enabled, self.shift = True, shift

    def __call__(self, ids, base):
        t = torch.arange(len(ids)).float()[:, None] * 0.37 + torch.arange(V).float()[None, :] * 0.07
        out = torch.sin(t) * 2.0
        if self.enabled:
            for k in range(len(ids) - 1):
                out[k, ids[k + 1]] += self.shift
        return out, None


class _C:
    class pipe:
        encode = staticmethod(lambda t: [90, 91])   # the turn separator is its last token
        decode = staticmethod(lambda ids: "".join(chr(32 + i % 90) for i in ids))


def test_hinge_zero_wherever_logp_not_above_frozen_and_positive_above():
    ids = [[1, 2, 3, 4, 5, 6, 7, 8, 9], [9, 8, 7, 6, 5, 4, 3, 2, 1]]
    for shift, share in ((-5.0, 0.0), (5.0, 1.0)):
        sh, dp, top = [], [], []
        for mode in ("store", "free"):
            h = sl._uncoupled_hinge(_Fake(shift), None, _C, 0, ids, [3, 4], [1.0, 1.0], random.Random(0), mode, sh, dp, top)
            assert (float(h) == 0.0) if shift < 0 else (float(h) > 0.0)
        assert sh == [share, share] and (top == [] if shift < 0 else len(top) > 0)


def test_hinge_tail_construction_and_plastic_enabled_restored_on_exception(monkeypatch):
    ids = [list(range(1, 10)), list(range(20, 30)), list(range(40, 48))]
    on = [3, 4, 2]
    got = []
    monkeypatch.setattr(sl, "_tail_logp", lambda p, b, full, first: (got.append((list(full), first)), torch.zeros(len(full) - first, requires_grad=True))[1])
    for _ in range(20):
        sl._uncoupled_hinge(_Fake(0.0), None, _C, 0, ids, on, [1.0, 1.0, 1.0], random.Random(1), "store", [], [], [])
    assert len(got) == 40
    for k in range(0, 40, 2):
        full, first = got[k]
        j = next(q for q in (1, 2) if full[:first] == ids[q][:on[q]])
        assert j != 0 and first == on[j] and full[first:] == ids[0][3:]
    got.clear()
    sl._uncoupled_hinge(_Fake(0.0), None, _C, 0, ids, on, [1.0, 1.0, 1.0], random.Random(1), "free", [], [], [])
    assert got[0][0] == [91] + ids[0][3:] and got[0][1] == 1   # one fixed separator token, none of i's own cue
    # an exception in the frozen pass leaves plastic.enabled as it was
    monkeypatch.undo()

    class Boom(_Fake):
        def __call__(self, ids, base):
            if not self.enabled:
                raise RuntimeError("boom")
            return super().__call__(ids, base)
    p = Boom(1.0)
    with pytest.raises(RuntimeError):
        sl._uncoupled_hinge(p, None, _C, 0, ids, on, [1.0, 1.0, 1.0], random.Random(1), "free", [], [], [])
    assert p.enabled is True


def test_duplicate_cue_sibling_gets_weight_zero_and_pairs_are_logged():
    ids = [[1, 2, 3, 4, 5, 6], [1, 2, 3, 8, 9, 10], [20, 21, 22, 23, 24, 25]]
    pairs = []
    for s in range(30):
        sl._uncoupled_hinge(_Fake(1.0), None, _C, 0, ids, [3, 3, 3], [1.0, 1.0, 1.0], random.Random(s), "store", [], [], [], pairs)
    assert len(pairs) == 30 and {j for _, j in pairs} == {2}   # sibling 1 shares ids[0][:3]: never drawn


def test_weight_one_changes_adapters_and_losses_vs_off_in_both_modes():
    l0, s0, _ = _run(EPS3)
    for mode in ("store", "free"):
        l1, s1, _ = _run(EPS3, uncoupled=mode, uncoupled_weight=1.0, uncoupled_out={})
        assert not _same(s0, s1) and l1 != l0, mode


def test_hinge_skips_and_counts_when_no_onset_or_no_sibling():
    ids = [[1, 2, 3, 4, 5, 6], [7, 8, 9, 10, 11, 12]]
    sh, dp = [], []
    assert sl._uncoupled_hinge(_Fake(1.0), None, _C, 0, ids, [None, 3], [1.0, 1.0], random.Random(0), "free", sh, dp, []) is None
    assert sl._uncoupled_hinge(_Fake(1.0), None, _C, 0, ids, [3, None], [1.0, 1.0], random.Random(0), "store", sh, dp, []) is None
    assert sh == [None, None] and dp == [None, None]
    out = {}
    _run([(t, s) for t, s in EPS2], uncoupled="store", uncoupled_out=out)   # 2-tuples: no onsets at all
    assert out["n_skipped_steps"] == 12


def test_gradient_diagnostics_are_read_only_and_draw_no_rng():
    out0, out1 = {}, {}
    l0, s0, _ = _run(EPS3, uncoupled="store", uncoupled_out=out0)
    l1, s1, p = _run(EPS3, uncoupled="store", uncoupled_out=out1, trace=((0, 3, 6, 9), lambda: {}, {}))
    assert l0 == l1 and _same(s0, s1)
    assert [g["step"] for g in out1["grad"]] == [0, 3, 6, 9] and out0["grad"] == []
    assert out1["grad"][0]["ratio"] == 0.0 and out1["grad"][0]["cos"] is None
    assert any(g["ratio"] and g["ratio"] > 0 for g in out1["grad"][1:])
    # direct: .grad, the parameters and both RNG states untouched
    torch.manual_seed(2)
    p = _fake_plastic(SampStub())
    p.__class__ = DiffPlastic
    with torch.no_grad():
        p.B_k["0"].add_(0.3)
    params = [q for q in p.parameters() if q.requires_grad]
    logits, _ = p([1, 2, 3, 4, 5], None)
    replay = torch.nn.functional.cross_entropy(logits[:-1], torch.tensor([2, 3, 4, 5]))
    hinge = (logits[:-1].logsumexp(-1)).mean()
    before = [q.detach().clone() for q in params]
    t_state, r_state = torch.get_rng_state(), random.getstate()
    d = sl._grad_diag(params, replay, hinge)
    assert all(q.grad is None for q in params)
    assert all(torch.equal(q, b) for q, b in zip(params, before))
    assert torch.equal(torch.get_rng_state(), t_state) and random.getstate() == r_state
    assert d["ratio"] > 0 and -1.0 <= d["cos"] <= 1.0


# ---- Brain wiring ----
class _Fp:
    """Fake plastic for _news_onsets: row t-1 of the logits predicts token t; surprisal peaks are placed by hand."""
    def __init__(self, hot):
        self.enabled, self.hot = True, hot
        self.seen = []

    def __call__(self, ids, base):
        self.seen.append(self.enabled)
        L = torch.zeros(len(ids), V)
        for t, bits in self.hot.items():
            if t < len(ids):
                L[t - 1, ids[t]] = -bits   # token t is `bits` less likely
        return L, None


def test_news_onset_excludes_positions_below_2_and_the_last_token(tmp_path, small, monkeypatch):
    b = _brain(str(tmp_path / "a"), uncoupled="store")
    ids = list(range(10, 22))
    fp = _Fp({1: 30.0, 3: 5.0, 5: 3.0, len(ids) - 1: 40.0})
    monkeypatch.setattr(Brain, "_plastic", lambda self: fp)
    assert b._news_onsets([ids]) == [3]
    assert fp.seen == [False] and fp.enabled is True            # adapters off during the read, restored after
    assert b._news_onsets([ids[:3], ids[:4], ids[:5]]) == [None, 2, 3]   # none valid / one valid / hot token 3 in range


def test_brain_switch_validates_saves_refuses_midlife_and_records(tmp_path, small, monkeypatch):
    with pytest.raises(ValueError):
        _brain(str(tmp_path / "x"), uncoupled="bad")
    a = _brain(str(tmp_path / "a"))
    la = a.sleep(steps=10)
    assert a.last_uncoupled_record is None
    a.save()
    a.release()
    b = _brain(str(tmp_path / "b"), uncoupled="store")
    lb = b.sleep(steps=70)
    r = b.last_uncoupled_record
    assert r["mode"] == "store" and r["night"] == 1 and len(r["share"]) == 70 and len(r["depression"]) == 70
    assert r["share"][0] == 0.0 and r["depression"][0] == 0.0
    assert len(r["onsets"]) >= 3 and r["n_skipped_episodes"] == 0 and r["onsets"][0]["onset_token"]
    assert set(r["share_summary"]) == {"mean", "median_ge64"} and len(r["top_excess"]) <= 20
    assert [x["step"] for x in r["grad"]] == []   # no trace on
    b.save()
    assert __import__("json").load(open(str(tmp_path / "b" / "meta.json")))["uncoupled"] == "store"
    assert "uncoupled" not in __import__("json").load(open(str(tmp_path / "a" / "meta.json")))
    b.release()
    for home, kw in (("a", {"uncoupled": "store"}), ("b", {"uncoupled": "free"})):
        with pytest.raises(ValueError, match="a life keeps one condition"):
            Brain(str(tmp_path / home), cortex=SampStub(), **__import__("brain.tests.test_brain_key_switch", fromlist=["KW"]).KW, **kw)
    c = Brain(str(tmp_path / "b"), cortex=SampStub(), **__import__("brain.tests.test_brain_key_switch", fromlist=["KW"]).KW)
    assert c._uncoupled == "store"   # a reopened home adopts its saved condition
    c.release()
    assert la != lb


def test_brain_weight_one_nights_change_adapters_vs_off(tmp_path, small):
    homes = {}
    for name, kw in (("off", {}), ("store1", {"uncoupled": "store"})):
        clock.set(lambda: 0.0 + 1e9)
        torch.manual_seed(3)
        b = _brain(str(tmp_path / name), **kw)
        for _ in range(2):
            b.sleep(steps=8)
        b.save()
        homes[name] = str(tmp_path / name)
    assert not _same(_adapters(homes["off"]), _adapters(homes["store1"]))


def test_brain_weight_zero_equals_off_and_free_mode_runs(tmp_path, small, monkeypatch):
    clock.set(lambda: 0.0)
    homes = {}
    monkeypatch.setattr(bb, "UNCOUPLED_WEIGHT", 0.0)
    for name, kw in (("off", {}), ("store0", {"uncoupled": "store"}), ("free0", {"uncoupled": "free"})):
        clock.set(lambda: 0.0 + 1e9)
        torch.manual_seed(3)
        b = _brain(str(tmp_path / name), **kw)
        for _ in range(2):
            b.sleep(steps=8)
        b.save()
        homes[name] = str(tmp_path / name)
        if kw:
            assert b.last_uncoupled_record["mode"] == kw["uncoupled"]
    a0 = _adapters(homes["off"])
    for n in ("store0", "free0"):
        assert _same(a0, _adapters(homes[n])), n


# ---- A2 (12-03): the "foreign" lesion (replaces "free", which failed its smoke) ----
PRE_A2 = "be45ef334"   # the head before the foreign lesion: "store" must equal its sleep.py
FOREIGN = ["User: the weather turned cold", "User: I", "User: shall we talk about trains and old stations today"]


def _ref_module_at(tmp_path, rev, name):
    try:
        src = subprocess.run(["git", "-C", ROOT, "show", f"{rev}:brain/sleep.py"], capture_output=True, text=True,
                             check=True).stdout
    except Exception:
        pytest.skip("base commit not available")
    path = str(tmp_path / f"{name}.py")
    with open(path, "w") as fh:
        fh.write(src)
    try:
        spec = importlib.util.spec_from_file_location(f"brain.{name}", path)
        ref = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = ref
        spec.loader.exec_module(ref)
    finally:
        os.remove(path)
    return ref


def test_store_is_byte_identical_to_the_pre_foreign_build(tmp_path):
    ref = _ref_module_at(tmp_path, PRE_A2, "_ref_sleep_pre_a2")
    o0, o1 = {}, {}
    l0, s0, _ = _run(EPS3, mod=ref, uncoupled="store", uncoupled_out=o0)
    l1, s1, _ = _run(EPS3, uncoupled="store", uncoupled_out=o1)
    assert l0 == l1 and _same(s0, s1)
    assert o0["pairs"] == o1["pairs"] and o0["share"] == o1["share"] and o0["depression"] == o1["depression"]
    assert "shortfall_steps" not in o1


def test_foreign_sham_is_byte_identical_to_off_and_weight_one_changes_it():
    l0, s0, _ = _run(EPS3)
    out = {}
    l1, s1, _ = _run(EPS3, uncoupled="foreign", uncoupled_weight=0.0, uncoupled_out=out, uncoupled_foreign=FOREIGN)
    assert l1 == l0 and _same(s0, s1)
    assert any(d and d > 0 for d in out["depression"])
    l2, s2, _ = _run(EPS3, uncoupled="foreign", uncoupled_weight=1.0, uncoupled_out={}, uncoupled_foreign=FOREIGN)
    assert l2 != l0 and not _same(s0, s2)


def test_foreign_draws_the_same_sibling_stream_as_store():
    os_, of = {}, {}
    _run(EPS3, steps=30, uncoupled="store", uncoupled_weight=0.0, uncoupled_out=os_)
    _run(EPS3, steps=30, uncoupled="foreign", uncoupled_weight=0.0, uncoupled_out=of, uncoupled_foreign=FOREIGN)
    assert [(i, j) for i, j in os_["pairs"]] == [(p[0], p[1]) for p in of["pairs"]]


def test_foreign_cue_is_a_length_matched_piece_of_an_eligible_foreign_text(monkeypatch):
    ids = [list(range(1, 10)), list(range(20, 30)), list(range(40, 48))]
    on = [3, 4, 2]
    f_ids = [[70, 71], [80, 81, 82, 83, 84], [60, 61, 62]]
    got = []
    monkeypatch.setattr(sl, "_tail_logp", lambda p, b, full, first: (got.append((list(full), first)), torch.zeros(len(full) - first, requires_grad=True))[1])
    frng, pairs, short = random.Random(5), [], []
    ref = random.Random(5)
    for _ in range(40):
        sl._uncoupled_hinge(_Fake(0.0), None, _C, 0, ids, on, [1.0, 1.0, 1.0], random.Random(len(pairs)), "foreign",
                            [], [], [], pairs, frng, f_ids, short)
        ref.random()
    assert frng.getstate() == ref.getstate()   # exactly one pick draw per step
    for k, (i, j, fk, clen, onj) in enumerate(pairs):
        full, first = got[2 * k]
        assert j in (1, 2) and onj == on[j] and clen == on[j] == first and len(f_ids[fk]) >= on[j]
        assert full[:first] == f_ids[fk][:on[j]] and full[first:] == ids[0][3:]
        assert not set(full[:first]) & set(sum(ids, []))   # no stored memory's token in the cue
    assert short == []
    # no foreign text long enough: any text, cut at its length, the step counted as a shortfall
    short, pairs = [], []
    sl._uncoupled_hinge(_Fake(0.0), None, _C, 0, ids, [3, 9, 9], [1.0, 1.0, 1.0], random.Random(0), "foreign",
                        [], [], [], pairs, random.Random(1), f_ids, short)
    assert short == [0] and pairs[0][3] == len(f_ids[pairs[0][2]])


def test_foreign_draws_its_pick_on_skipped_steps_too():
    ids = [[1, 2, 3, 4, 5, 6], [7, 8, 9, 10, 11, 12]]
    frng, ref = random.Random(3), random.Random(3)
    sh, pairs = [], []
    assert sl._uncoupled_hinge(_Fake(1.0), None, _C, 0, ids, [None, 3], [1.0, 1.0], random.Random(0), "foreign", sh, [], [],
                               pairs, frng, [[50, 51, 52, 53]], []) is None
    ref.random()
    assert frng.getstate() == ref.getstate() and sh == [None]


def test_sleep_refuses_foreign_without_its_bank_and_a_bank_without_foreign():
    with pytest.raises(ValueError):
        _run(EPS3, uncoupled="foreign", uncoupled_out={})
    with pytest.raises(ValueError):
        _run(EPS3, uncoupled="store", uncoupled_out={}, uncoupled_foreign=FOREIGN)


def test_brain_foreign_samples_its_bank_once_keeps_global_rng_and_refuses_a_slept_home_without_it(tmp_path, small, monkeypatch):
    import json
    import numpy as np
    monkeypatch.setattr(bb, "FOREIGN_BANK_N", 6)
    b = _brain(str(tmp_path / "f"), uncoupled="foreign")
    torch.manual_seed(11)
    np.random.seed(11)
    t0, n0 = torch.random.get_rng_state(), np.random.get_state()[1].copy()
    texts = b._foreign_cues()
    assert torch.equal(t0, torch.random.get_rng_state()) and (n0 == np.random.get_state()[1]).all()
    blob = json.load(open(str(tmp_path / "f" / bb.FOREIGN_FILE)))
    assert blob["texts"] == texts and len(texts) == 6 and all(t.startswith("User:") and not t.endswith("\n\n") for t in texts)
    assert blob["seed"] == b.sleep_seed + bb.FOREIGN_BANK_OFFSET
    b.sleep(steps=12)
    r = b.last_uncoupled_record
    assert r["mode"] == "foreign" and "shortfall_steps" in r and all(len(p) == 5 for p in r["pairs"])
    assert all("permanent" in e for e in r["onsets"])
    b.save()
    b.release()
    os.remove(str(tmp_path / "f" / bb.FOREIGN_FILE))
    c = Brain(str(tmp_path / "f"), cortex=SampStub(),
              **__import__("brain.tests.test_brain_key_switch", fromlist=["KW"]).KW)
    with pytest.raises(ValueError, match="never resampled"):
        c.sleep(steps=4)
    c.release()


def test_brain_store_and_off_write_no_foreign_bank(tmp_path, small):
    for name, kw in (("off", {}), ("store", {"uncoupled": "store"})):
        b = _brain(str(tmp_path / name), **kw)
        b.sleep(steps=6)
        b.save()
        assert not os.path.exists(str(tmp_path / name / bb.FOREIGN_FILE))
        b.release()


def test_foreign_shortfall_is_not_logged_on_a_skipped_step():
    ids = [[1, 2, 3, 4, 5, 6], [7, 8, 9, 10, 11, 12, 13, 14, 15]]
    short, frng, ref = [], random.Random(2), random.Random(2)
    assert sl._uncoupled_hinge(_Fake(1.0), None, _C, 0, ids, [None, 8], [1.0, 1.0], random.Random(0), "foreign", [], [], [],
                               [], frng, [[50, 51]], short) is None
    ref.random()
    assert short == [] and frng.getstate() == ref.getstate()
