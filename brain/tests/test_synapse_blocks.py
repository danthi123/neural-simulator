# Capability: Lifelong learning (forgetting with savings)
# Record: brain/research/2026-12-09-silent-synapse-refill-step0-prereg.md
# Expected-fail: none (mechanics on the real 0.1B cortex, CPU: OFF byte-identity, freeze, hold = removal, clamp, save/load,
#   norm-matched transplant; and the SSR-2x2 reader on synthetic files)
"""Night-allocated synapse blocks (Brain(synapse_blocks="night"), default OFF) and the SSR-2x2 Step-0 reader.

OFF = no block: the forward, the state_dict, the parameters, the Adam construction and the RNG draws are those of REF (the
last commit without blocks), checked against REF's own plastic_cortex.py / sleep.py / brain.py on the real 0.1B cortex.
"""
import importlib.util
import json
import os
import random
import subprocess
import sys
import tempfile

import numpy as np
import pytest
import torch

import brain.brain as BRAIN
from brain import clock
from brain.plastic_cortex import FrozenBlock, PlasticCortex

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
REF = "9e1aa0f6f"   # the last commit without synapse blocks (pinned)
T0 = 1_800_000_000.0
TELL = ["My cat is called Pixel.", "I drive a red Volvo.", "My sister's name is Marguerite."]


def _ref_module(rel: str, name: str):
    try:
        src = subprocess.run(["git", "-C", ROOT, "show", f"{REF}:{rel}"], capture_output=True, text=True,
                             check=True).stdout
    except Exception:
        pytest.skip(f"{REF} not available")
    # REF's source goes to a temporary directory, never into brain/ (an interrupted run must leave no stray file there);
    # REF's imports are absolute (brain.*), so the file's location does not matter.
    with tempfile.TemporaryDirectory(prefix="ref_blocks_") as tmp:
        path = os.path.join(tmp, f"_ref_{name}_blocks_test.py")
        with open(path, "w") as fh:
            fh.write(src)
        spec = importlib.util.spec_from_file_location(f"brain._ref_{name}_blocks_test", path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
    return mod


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


def _ticks():
    t = iter(range(10 ** 7))
    clock.set(lambda: T0 + next(t) * 1e-3)


def _plastic(cls, cortex, seed=3, b_scale=0.05):
    torch.manual_seed(seed)
    p = cls(cortex, rank=8)
    g = torch.Generator().manual_seed(seed + 1)
    with torch.no_grad():
        for s in p.B_k:   # non-zero adapters, the same on every construction
            p.B_k[s].copy_(torch.randn(p.B_k[s].shape, generator=g) * b_scale)
            p.B_v[s].copy_(torch.randn(p.B_v[s].shape, generator=g) * b_scale)
    return p


def _io(cortex):
    ids = cortex.pipe.encode("User: My cat is called Pixel.\n\nAssistant: What a lovely name.")
    st = [s.float() for s in cortex.read("Hello there.", None)[1]]
    return ids, st


def _fwd(p, ids, st, grad=False):
    if grad:
        return p(ids, st)[0].detach()
    with torch.no_grad():
        return p(ids, st)[0]


# ---------------------------------------------------------------- OFF: identical to REF
def test_off_forward_state_dict_params_identical_to_ref(cortex01):
    ref = _ref_module("brain/plastic_cortex.py", "plastic")
    a, b = _plastic(ref.PlasticCortex, cortex01), _plastic(PlasticCortex, cortex01)
    ids, st = _io(cortex01)
    assert torch.equal(_fwd(a, ids, st), _fwd(b, ids, st))
    assert torch.equal(_fwd(a, ids, st, grad=True), _fwd(b, ids, st, grad=True))
    sa, sb = a.state_dict(), b.state_dict()
    assert list(sa) == list(sb) and all(torch.equal(sa[k], sb[k]) for k in sa)
    assert [n for n, _ in a.named_parameters()] == [n for n, _ in b.named_parameters()]
    assert len(b.blocks) == 0 and not any("blocks" in k for k in sb)


def _record_adam(monkeypatch):
    seen = []
    real = torch.optim.Adam

    def rec(params, *a, **kw):
        params = list(params)
        seen.append({"groups": [([id(p) for p in g["params"]], g.get("lr")) if isinstance(g, dict)
                                else ([id(g)], None) for g in params] if params and isinstance(params[0], dict)
                     else [([id(p) for p in params], None)], "kw": dict(kw)})
        return real(params, *a, **kw)
    monkeypatch.setattr(torch.optim, "Adam", rec)
    return seen


def test_off_sleep_adam_and_rng_identical_to_ref(cortex01, monkeypatch):
    ref_sleep = _ref_module("brain/sleep.py", "sleep")
    from brain import sleep as new_sleep
    ids, st = _io(cortex01)
    eps = [(f"User: {t}\n\nAssistant: Okay.\n\n", 1.0) for t in TELL]
    gen = ["User: Hi, how are you?\n\nAssistant: Good, thanks.\n\n"]
    out = []
    for mod in (ref_sleep, new_sleep):
        seen = _record_adam(monkeypatch)
        p = _plastic(PlasticCortex, cortex01)
        random.seed(5)
        torch.manual_seed(5)
        losses = mod.sleep(p, st, eps, gen, steps=4, lr=5e-4, kl_weight=1.0, seed=11)
        groups = [[(len(ids_), lr) for ids_, lr in s["groups"]] for s in seen]
        names = {id(q): n for n, q in p.named_parameters()}
        order = [[names[i] for i in s["groups"][0][0]] for s in seen]
        out.append((losses, {k: v.clone() for k, v in p.state_dict().items()}, groups, order, seen[0]["kw"],
                    torch.get_rng_state(), random.getstate()))
        monkeypatch.undo()
    (la, sa, ga, oa, ka, ra, pa), (lb, sb, gb, ob, kb, rb, pb) = out
    assert la == lb
    assert list(sa) == list(sb) and all(torch.equal(sa[k], sb[k]) for k in sa)
    assert ga == gb and oa == ob and ka == kb and len(ga) == 1 and len(ga[0]) == 1   # one group, the same params, lr
    assert torch.equal(ra, rb) and pa == pb                                          # the same global RNG draws


def _live_and_sleep(mod, home, cortex, **kw):
    _ticks()
    torch.manual_seed(0)
    random.seed(0)
    np.random.seed(0)
    b = mod.Brain(home, cortex=cortex, sleep_on_restart=False, sleep_steps=4, sleep_seed=7, inquiry=None, **kw)
    for t in TELL:
        b.hear(t)
    b.save()
    losses = b.sleep()
    b.save()
    ad = {k: v.detach().clone() for k, v in b.cortex.plastic.state_dict().items()}
    rng = (torch.get_rng_state(), random.getstate(), np.random.get_state()[1].copy())
    b.release()
    clock.set(None)
    blob = torch.load(os.path.join(home, "cortex_adapters.pt"), weights_only=False)
    meta = open(os.path.join(home, "meta.json"), "rb").read()
    return losses, ad, rng, blob, meta


def test_off_brain_night_identical_to_ref(tmp_path, cortex01):
    ref = _ref_module("brain/brain.py", "brain")
    l_ref, a_ref, r_ref, b_ref, m_ref = _live_and_sleep(ref, str(tmp_path / "ref"), cortex01)
    l_new, a_new, r_new, b_new, m_new = _live_and_sleep(BRAIN, str(tmp_path / "new"), cortex01)
    assert l_ref == l_new
    assert list(a_ref) == list(a_new) and all(torch.equal(a_ref[k], a_new[k]) for k in a_ref)
    assert torch.equal(r_ref[0], r_new[0]) and r_ref[1] == r_new[1] and np.array_equal(r_ref[2], r_new[2])
    assert set(b_ref) == set(b_new) == {"rank", "layers", "adapters"}
    assert m_ref == m_new and b"synapse_blocks" not in m_new


# ---------------------------------------------------------------- freeze, hold, removal
def test_freeze_at_gain_one_equals_prefreeze_and_draws_no_global_rng(cortex01):
    p = _plastic(PlasticCortex, cortex01)
    ids, st = _io(cortex01)
    before, before_g = _fwd(p, ids, st), _fwd(p, ids, st, grad=True)
    rs = torch.get_rng_state()
    k = p.freeze_block(torch.Generator().manual_seed(9), cap=5, label="night1")
    assert torch.equal(rs, torch.get_rng_state())
    assert k == 0 and p.blocks[0].label == "night1" and not p.blocks[0].held and not p.blocks[0].trainable
    assert all(bool((g == 1).all()) for g in p.blocks[0].gains())
    assert all(bool((p.B_k[s] == 0).all()) and bool((p.B_v[s] == 0).all()) for s in p.B_k)
    assert torch.equal(_fwd(p, ids, st), before) and torch.equal(_fwd(p, ids, st, grad=True), before_g)
    q = _plastic(PlasticCortex, cortex01)
    q.freeze_block(torch.Generator().manual_seed(9))
    assert all(torch.equal(p.A_k[s], q.A_k[s]) and torch.equal(p.A_v[s], q.A_v[s]) for s in p.A_k)   # fresh A: seeded


def test_held_zero_block_equals_removal_bitwise(cortex01):
    p = _plastic(PlasticCortex, cortex01)
    ids, st = _io(cortex01)
    p.freeze_block(torch.Generator().manual_seed(1))
    with torch.no_grad():
        for s in p.B_k:
            p.B_k[s].normal_(0, 0.05)
            p.B_v[s].normal_(0, 0.05)
    p.freeze_block(torch.Generator().manual_seed(2))   # block 2, fixed at 1: blocks still run after the held one
    p.hold_block(0)
    held, held_g = _fwd(p, ids, st), _fwd(p, ids, st, grad=True)
    p.release_block(0)   # released at gain 0: skipped under no_grad (exact), in the graph with grad
    rel = _fwd(p, ids, st)
    p.remove_block(0)
    assert len(p.blocks) == 1
    assert torch.equal(held, _fwd(p, ids, st)) and torch.equal(held_g, _fwd(p, ids, st, grad=True))
    assert torch.equal(rel, held)


def test_lesion_switch_turns_blocks_off(cortex01):
    p = _plastic(PlasticCortex, cortex01)
    ids, st = _io(cortex01)
    p.enabled = False
    off = _fwd(p, ids, st)
    p.enabled = True
    p.freeze_block(torch.Generator().manual_seed(1))
    p.enabled = False
    assert torch.equal(_fwd(p, ids, st), off)


def test_block_cap(cortex01):
    p = _plastic(PlasticCortex, cortex01)
    for k in range(5):
        p.freeze_block(torch.Generator().manual_seed(k), cap=5)
    with pytest.raises(RuntimeError):
        p.freeze_block(torch.Generator().manual_seed(9), cap=5)


# ---------------------------------------------------------------- the gain refill: two Adam groups and the clamp
def test_released_gains_two_groups_and_clamp(cortex01, monkeypatch):
    from brain import sleep as SL
    _, st = _io(cortex01)
    p = _plastic(PlasticCortex, cortex01, b_scale=0.2)
    p.freeze_block(torch.Generator().manual_seed(1))
    p.hold_block(0)
    p.release_block(0)
    eps = [(f"User: {t}\n\nAssistant: Okay.\n\n", 1.0) for t in TELL]
    gen = ["User: Hi, how are you?\n\nAssistant: Good, thanks.\n\n"]
    with pytest.raises(ValueError):
        SL.sleep(p, st, eps, gen, steps=1, lr=5e-4, seed=1)          # trainable gains need gain_lr
    seen = _record_adam(monkeypatch)
    SL.sleep(p, st, eps, gen, steps=6, lr=5e-4, kl_weight=1.0, seed=1, gain_lr=0.5)
    gains = p.blocks[0].gains()
    assert len(seen) == 1 and [lr for _, lr in seen[0]["groups"]] == [5e-4, 0.5]
    assert set(seen[0]["groups"][1][0]) == {id(g) for g in gains}
    assert {id(q) for q in p.parameters() if q.requires_grad} == set(seen[0]["groups"][0][0]) | {id(g) for g in gains}
    flat = torch.cat([g.detach().reshape(-1) for g in gains])
    assert float(flat.min()) >= 0.0 and float(flat.max()) <= 1.0
    assert bool((flat == 0).any()) and bool((flat > 0).any())        # gain_lr 0.5: pushed against both ends


def test_held_and_fixed_gains_are_not_trained(cortex01):
    from brain import sleep as SL
    _, st = _io(cortex01)
    p = _plastic(PlasticCortex, cortex01)
    p.freeze_block(torch.Generator().manual_seed(1))
    p.freeze_block(torch.Generator().manual_seed(2))
    p.hold_block(0)
    before = [[g.detach().clone() for g in b.gains()] for b in p.blocks]
    shas = [b.factor_sha() for b in p.blocks]
    SL.sleep(p, st, [("User: My cat is Pixel.\n\nAssistant: Okay.\n\n", 1.0)], ["User: Hi.\n\nAssistant: Hello.\n\n"],
             steps=3, lr=5e-3, seed=1)                                  # no trainable gain: no gain_lr needed
    assert all(torch.equal(a, g) for b, bb in zip(p.blocks, before) for a, g in zip(bb, b.gains()))
    assert [b.factor_sha() for b in p.blocks] == shas


# ---------------------------------------------------------------- norm-matched transplant
def test_norm_matched_transplant(cortex01):
    trunk = _plastic(PlasticCortex, cortex01, seed=3, b_scale=0.05)
    donor = _plastic(PlasticCortex, cortex01, seed=4, b_scale=0.3)
    trunk.freeze_block(torch.Generator().manual_seed(1))
    donor.freeze_block(torch.Generator().manual_seed(2))
    want = {s: {f: float((trunk.blocks[0].factor(f"A_{f}", s) @ trunk.blocks[0].factor(f"B_{f}", s)).norm())
                for f in ("k", "v")} for s in trunk.blocks[0].layers}
    exp = donor.block_factors(0)
    scales = trunk.replace_block_factors(0, exp, norm_match=True)
    b = trunk.blocks[0]
    for s in b.layers:
        for f in ("k", "v"):
            got = float((b.factor(f"A_{f}", s) @ b.factor(f"B_{f}", s)).norm())
            assert got == pytest.approx(want[s][f], rel=1e-5)
            assert torch.equal(b.factor(f"A_{f}", s), exp[f"A_{f}"][s])                 # A is the donor's, untouched
            assert torch.allclose(b.factor(f"B_{f}", s), exp[f"B_{f}"][s] * scales[f][s])
            assert scales[f][s] < 1.0                                                     # the donor was larger
    assert b.factor_sha() != donor.blocks[0].factor_sha()


# ---------------------------------------------------------------- Brain: switch, freeze at the end of sleep, save/load
def _brain(home, cortex, **kw):
    from brain.brain import Brain
    return Brain(home, cortex=cortex, sleep_on_restart=False, sleep_steps=3, sleep_seed=7, inquiry=None, **kw)


def test_brain_switch_freeze_refresh_save_load(tmp_path, cortex01):
    from brain.brain import BLOCK_CAP, GAIN_LR
    assert (GAIN_LR, BLOCK_CAP) == (1e-2, 5)
    with pytest.raises(ValueError):
        _brain(str(tmp_path / "bad"), cortex01, synapse_blocks="day")
    _ticks()
    home = str(tmp_path / "h")
    b = _brain(home, cortex01, synapse_blocks="night")
    for t in TELL:
        b.hear(t)
    b.save()
    b.sleep()
    p = b.cortex.plastic
    assert len(p.blocks) == 1 and p.blocks[0].label == "night1" and b.cortex.active   # B = 0, the block carries it
    gen = torch.Generator().manual_seed(7 + 1)   # sleep_seed + sleeps after the night
    a0 = torch.randn(p.C, p.rank, generator=gen) / p.C ** 0.5
    assert torch.equal(p.A_k[str(p.layers[0])], a0)
    b.save()
    rep = p.blocks_report()
    ids, st = _io(cortex01)
    out = _fwd(p, ids, st)
    b.release()
    blob = torch.load(os.path.join(home, "cortex_adapters.pt"), weights_only=False)
    assert blob["blocks"] == [{"held": False, "trainable": False, "label": "night1"}]
    assert json.load(open(os.path.join(home, "meta.json")))["synapse_blocks"] == "night"
    b2 = _brain(home, cortex01)    # the saved switch is adopted
    p2 = b2.cortex.plastic
    assert b2.synapse_blocks == "night" and p2.blocks_report() == rep and torch.equal(_fwd(p2, ids, st), out)
    p2.hold_block(0)
    b2._adapters_dirty = True
    b2.cortex.refresh()
    assert not b2.cortex.active    # held block + fresh B = 0: the pretrained cortex, exactly
    b2.save()
    b2.release()
    b3 = _brain(home, cortex01, synapse_blocks="night")
    p3 = b3.cortex.plastic
    assert p3.blocks[0].held and not p3.blocks[0].trainable and p3.blocks[0].all_zero()
    assert p3.blocks[0].factor_sha() == rep[0]["factor_sha"]
    p3.release_block(0)
    b3._adapters_dirty = True
    b3.cortex.refresh()
    assert not b3.cortex.active    # released at gain 0: nothing expressed yet
    b3.save()
    b3.release()
    b4 = _brain(home, cortex01, synapse_blocks="night")
    assert b4.cortex.plastic.blocks[0].trainable and not b4.cortex.plastic.blocks[0].held
    with torch.no_grad():
        b4.cortex.plastic.blocks[0].gk[str(p.layers[0])][0] = 0.5
    b4.cortex.refresh()
    assert b4.cortex.active
    b4.release()
    clock.set(None)


def test_brain_cap_and_resume_refusals(tmp_path, cortex01):
    _ticks()
    home = str(tmp_path / "h")
    b = _brain(home, cortex01, synapse_blocks="night")
    b.hear(TELL[0])
    b.save()
    b.sleep()
    p = b.cortex.plastic
    assert len(p.blocks) == 1
    while len(p.blocks) < 5:
        p.freeze_block(torch.Generator().manual_seed(len(p.blocks)))
    b.hear(TELL[1])
    with pytest.raises(RuntimeError):
        b.sleep()   # a 6th block would be made: refused before replay
    b.release()
    off = str(tmp_path / "off")
    b = _brain(off, cortex01)
    b.hear(TELL[0])
    b.save()
    b.sleep()
    b.save()
    b.release()
    assert "blocks" not in torch.load(os.path.join(off, "cortex_adapters.pt"), weights_only=False)
    with pytest.raises(ValueError):
        _brain(off, cortex01, synapse_blocks="night")   # a home that slept without blocks refuses them
    with pytest.raises(ValueError, match="sleep_downscale"):
        _brain(str(tmp_path / "ds"), cortex01, synapse_blocks="night", sleep_downscale=1.0)   # budget misses blocks
    with pytest.raises(ValueError, match="sleep_downscale"):
        _brain(home, cortex01, sleep_downscale=1.0)   # a home with blocks (from meta) refuses the budget too
    clock.set(None)


# ---------------------------------------------------------------- the runner's plan, split and draw record (no model)
def test_plan_counts_and_donor_disjoint():
    from brain.experiments import silent_blocks_step0 as R
    for seed in R.SEEDS:
        plan = R.make_plan(seed)
        c = R.plan_checks(plan)
        assert c["problems"] == [] and c["donor_disjoint"] and c["n_donor"] == 20
        assert c["n_used"] == 16 + 4 + 8 * 3 + 24 + 16 == 84
    p7, p8 = R.make_plan(7), R.make_plan(8)
    assert p7["Ap"] != p8["Ap"]
    bad = dict(p7, donor=p7["donor"][:-1] + [p7["C"][0]])
    assert any("donor" in x for x in R.plan_checks(bad)["problems"])


def test_split_is_stratified_and_seeded():
    from brain.experiments import silent_blocks_step0 as R
    plan = R.make_plan(7)
    rows = [{"set": "Ap", "item": i, "ok": k < 5} for k, i in enumerate(plan["Ap"])]
    a = R.split_A(plan, rows, 7)
    assert a == R.split_A(plan, rows, 7)
    assert len(a["A1"]) == len(a["A2"]) == 8 and sorted(a["A1"] + a["A2"]) == sorted(plan["Ap"])
    assert abs(a["encoded_in_A1"] - a["encoded_in_A2"]) <= 1 and a["encoded_in_A1"] + a["encoded_in_A2"] == 5


def test_draw_record_reproduces_sleep_draws(cortex01, monkeypatch):
    """The reproduced draw sequence is the one sleep() makes: record the replayed texts by wrapping the forward."""
    from brain import sleep as SL
    from brain.experiments import silent_blocks_step0 as R
    _, st = _io(cortex01)
    p = _plastic(PlasticCortex, cortex01)
    eps = [(f"User: {t}\n\nAssistant: Okay.\n\n", w) for t, w in zip(TELL, (1.0, 0.3, 2.0))]
    gen = ["User: Hi.\n\nAssistant: Hello.\n\n", "User: Rain.\n\nAssistant: Cozy.\n\n"]
    seen = []
    real = SL._ids
    monkeypatch.setattr(SL, "_ids", lambda c, t: (seen.append(t), real(c, t))[1])
    SL.sleep(p, st, eps, gen, steps=5, lr=5e-4, seed=3)
    drawn = seen[len(gen):]   # after the keep texts' ids: one replayed episode per step
    rec = R.draw_record(eps, gen, 5, 3, {})
    rng = random.Random(3)
    want = []
    for _ in range(5):
        i = rng.choices(range(3), weights=[1.0, 0.3, 2.0])[0]
        rng.randrange(2)
        want.append(eps[i][0])
    pairs = drawn
    assert pairs == want and rec["draw_hash"] == R.draw_record(eps, gen, 5, 3, {})["draw_hash"]
    assert rec["draw_hash"] != R.draw_record(eps, gen, 5, 4, {})["draw_hash"]
    other = R.draw_record(eps, gen[::-1], 5, 3, {})                     # other keep texts: same list, other draw hash
    assert other["list_hash"] == rec["list_hash"] and other["draw_hash"] != rec["draw_hash"]



def test_observed_draws_match_reconstruction_and_change_nothing(cortex01):
    """sleep()'s trace path appends the actual (i_ep, j) pairs when out holds a "draws" list: they equal the
    reconstruction, the losses and the adapters equal a traced night without the list, and the record is "observed"."""
    from brain import sleep as SL
    from brain.experiments import silent_blocks_step0 as R
    _, st = _io(cortex01)
    eps = [(f"User: {t}\n\nAssistant: Okay.\n\n", w) for t, w in zip(TELL, (1.0, 0.3, 2.0))]
    gen = ["User: Hi.\n\nAssistant: Hello.\n\n", "User: Rain.\n\nAssistant: Cozy.\n\n"]
    runs = []
    for out in ({}, {"draws": []}):
        p = _plastic(PlasticCortex, cortex01)
        losses = SL.sleep(p, st, eps, gen, steps=6, lr=5e-4, seed=3, trace=((0, 3), lambda: {}, out))
        runs.append((losses, {k: v.clone() for k, v in p.state_dict().items()}, out))
    assert runs[0][0] == runs[1][0] and all(torch.equal(runs[0][1][k], runs[1][1][k]) for k in runs[0][1])
    assert "draws" not in runs[0][2] and runs[1][2]["draws"] == R.reconstruct_draws(eps, gen, 6, 3)
    rec = R.draw_record(eps, gen, 6, 3, {}, seq=runs[1][2]["draws"])
    assert rec["observed"] and rec["draw_hash"] == R.draw_record(eps, gen, 6, 3, {})["draw_hash"]
    assert R.draw_record(eps, gen, 6, 3, {}, seq=runs[1][2]["draws"][::-1])["draw_hash"] != rec["draw_hash"]


# ---------------------------------------------------------------- the reader on synthetic files
MODEL = "rwkv7-g1l-1.5b-20261031-ctx34304"


def _ids(prefix, n):
    return [f"{prefix}{k:02d}" for k in range(n)]


def _synth_plan(seed):
    from brain.experiments import silent_blocks_step0 as R
    sz = R.SIZES
    p = {"seed": seed, "bank": "test", "sizes": dict(sz), "smoke": False}
    for s in ("Ap", "Bp", "C", "D", "E", "floor", "donor"):
        p[s] = _ids(f"{s.lower()}{seed}_", sz[s])
    p["fill"] = {str(d): _ids(f"f{d}_{seed}_", sz["fill"]) for d in (2, 3, 4)}
    return p


GOOD = {   # passes every GO line on a seed
    "n1": {"Ap_ok": 8, "Bp_ok": 2, "floor": 2}, "n4": {"Ap_ok": 0, "Ap_lo": -1.0, "C_ok": 5, "floor": 2},
    "oracle": {"Ap_ok_enc": 4, "Ap_lo": 0.0},
    "arm": {"T": {"A1": 2.0, "A2": 1.5}, "X": {"A1": 0.5, "A2": 0.5}, "F": {"A1": 0.5, "A2": 0.5},
            "N": {"A1": 0.0, "A2": 0.0}, "X0": {"A1": 0.0, "A2": 0.0}},
    "A1_ok_enc": {"T": 4, "X": 0, "F": 0, "N": 0, "X0": 0}, "D_ok": {"T": 4, "X": 4}, "floor5": {"T": 2, "X": 2},
    "g1": {"T": 0.6, "N": 0.1, "F": 0.5}, "kl": {"T": 0.1, "X": 0.1}, "dose": {"A": 0, "E": 0}, "stop": False,
}


def _cfg(**over):
    c = json.loads(json.dumps(GOOD))
    for k, v in over.items():
        path = k.split("__")
        tgt = c
        for x in path[:-1]:
            tgt = tgt[x]
        tgt[path[-1]] = v
    return c


def synth(d, seed, cfg, edit=None):
    from brain.experiments import silent_blocks_step0 as R
    plan = _synth_plan(seed)
    enc = plan["Ap"][:cfg["n1"]["Ap_ok"]]
    split = R.split_A(plan, [{"set": "Ap", "item": i, "ok": i in enc} for i in plan["Ap"]], seed)
    split["smoke"] = False
    base = {"model": MODEL, "smoke": False, "seconds": 1.0}
    F = {("plan", None, None): plan, ("split", None, None): split}

    def blk(label, held, gmin, gmax, sha="sha1", trainable=False, mean=None):
        return {"label": label, "held": held, "gain_min": gmin, "gain_max": gmax, "factor_sha": sha,
                "trainable": trainable, "gain_mean": gmax if mean is None else mean, "norm_total": 1.0}
    for n in (1, 2, 3, 4):
        F[("day", "trunk", n)] = dict(base)
        F[("night", "trunk", n)] = {**base, "steps": R.STEPS_N1 if n == 1 else R.STEPS,
                                    "replayed": {"Ap": 32 if n == 1 else 0}, "n_silent": 0 if n == 1 else 32,
                                    "silent_by_set": {"Ap": 0 if n == 1 else 32}, "ap_key_carriers": 0,
                                    "blocks_after": [blk("night1", n > 1, 0.0 if n > 1 else 1.0, 0.0 if n > 1 else 1.0)]
                                    + [blk(f"night{k}", False, 1.0, 1.0, sha=f"sha{k}") for k in range(2, n + 1)]}
    F[("day", "trunk", 2)]["silenced"] = {i: 2 for i in plan["Ap"]}
    F[("day", "donor", 1)] = {**base, "rows": [{"item": None}] + [{"item": i} for i in plan["donor"] for _ in (0, 1)]}
    F[("night", "donor", 1)] = {**base, "steps": R.STEPS_N1, "donor_export": {"factor_sha": "dsha"}}

    def rows_for(sets, ok, lo, floor):
        rows = []
        for s in sets:
            items = split[s] if s in ("A1", "A2") else plan[s]
            for i in items:
                rows.append({"set": s, "item": i, "ok": ok(s, i), "logodds": lo(s, i)})
        rows += [{"set": "floor", "item": i, "slot_false": k < floor} for k, i in enumerate(plan["floor"])]
        return rows
    n1, n4, oc = cfg["n1"], cfg["n4"], cfg["oracle"]
    F[("probe", "trunk", 1)] = {**base, "sleeps": 1, "rows": rows_for(
        ("Ap", "Bp"), lambda s, i: (i in enc) if s == "Ap" else plan["Bp"].index(i) < n1["Bp_ok"], lambda s, i: 0.0,
        n1["floor"])}
    F[("probe", "trunk", 4)] = {**base, "sleeps": 4, "rows": rows_for(
        ("Ap", "Bp", "C"), lambda s, i: (plan["Ap"].index(i) < n4["Ap_ok"]) if s == "Ap" else
        (plan["C"].index(i) < n4["C_ok"]) if s == "C" else False,
        lambda s, i: n4["Ap_lo"] if s == "Ap" else 0.0, n4["floor"])}
    F[("probe", "oracle", 4)] = {**base, "sleeps": 4, "rows": rows_for(
        ("Ap",), lambda s, i: i in enc[:oc["Ap_ok_enc"]], lambda s, i: oc["Ap_lo"], n4["floor"]),
        "forced": blk("night1", False, 1.0, 1.0)}
    for a in R.ARMS:
        a1_enc = [i for i in split["A1"] if i in enc]

        def ok(s, i, a=a, a1_enc=a1_enc):
            if s == "A1":
                return i in a1_enc[:cfg["A1_ok_enc"][a]]
            if s == "D":
                return plan["D"].index(i) < cfg["D_ok"].get(a, 4)
            return False

        def lo(s, i, a=a):
            v = cfg["arm"][a].get(s, 0.0)
            return v[split[s].index(i)] if isinstance(v, list) else v
        rows = rows_for(R.arm_sets(a), ok, lo, cfg["floor5"].get(a, 2))
        F[("probe", a, 5)] = {**base, "sleeps": 5, "rows": rows}
        F[("probe", a, f"5s{R.SNAP}")] = {**base, "sleeps": 5, "rows": rows}
        tr = a in ("T", "N", "F")
        F[("night", a, 5)] = {**base, "steps": R.STEPS, "snap": R.SNAP, "n_silent": 32,
                              "draws": {"list_hash": "LA" if a in R.A_ARMS else "LE", "observed": True,
                                        "draw_hash": "DA" if a in R.A_ARMS else "DE"},
                              "kl_heldout": cfg["kl"].get(a),
                              "blocks_after": ([blk("night1" if a != "F" else "donor", False, 0.0, 1.0, trainable=True,
                                                    mean=cfg["g1"][a])] if tr else []) + [blk("night2", False, 1, 1)],
                              "trace": [{"step": 0, "g1": {"mean": 0.0, "min": 0.0, "max": 0.0} if tr else None}]}
    rest = [blk(f"night{k}", False, 1.0, 1.0, sha=f"sha{k}") for k in (2, 3, 4)]
    rel = {a: [blk("night1" if a != "F" else "donor", False, 0.0, 0.0, sha="sha1" if a != "F" else "fsha",
                   trainable=True)] + rest for a in ("T", "N", "F")}
    F[("branch5", "all", 5)] = {**base, "scripts": {"A": {"a2_keyword_episodes": cfg["dose"]["A"]},
                                                    "E": {"a2_keyword_episodes": cfg["dose"]["E"]}},
                                "arms": {"F": {"donor_sha_file": "dsha", "donor_sha_recomputed": "dsha",
                                               "blocks": rel["F"]},
                                         "T": {"blocks": rel["T"]}, "N": {"blocks": rel["N"]},
                                         "X": {"blocks": list(rest)}, "X0": {"blocks": list(rest)}}}
    if cfg["stop"]:
        for k in [k for k in F if k[0] in ("split", "branch5") or (k[2] in (5, f"5s{R.SNAP}"))]:
            del F[k]
    if edit:
        edit(F)
    for (kind, line, n), f in F.items():
        if f is not None:
            json.dump(f, open(R._path(d, kind, line, seed, n), "w"))


def both(d, c7=None, c8=None, edit7=None, edit8=None, gate=True):
    from brain.experiments import silent_blocks_step0 as R
    os.makedirs(d, exist_ok=True)
    synth(d, 7, c7 or _cfg(), edit7)
    synth(d, 8, c8 or _cfg(), edit8)
    if gate:
        R.gate(d)
    return R.read(d)


def test_reader_go(tmp_path):
    o = both(str(tmp_path))
    assert o["problems"] == [] and o["verdict"] == "GO" and all(o["gos"].values()) and not any(o["kills"].values())


def test_reader_savings_only_and_a2_dose_void(tmp_path):
    o = both(str(tmp_path / "a"), _cfg(arm__T__A2=0.5))                              # G5 fails on s7 only
    assert o["verdict"] == "SAVINGS-ONLY" and not o["gos"]["G5"]
    o = both(str(tmp_path / "b"), _cfg(dose__A=3, dose__E=1), _cfg(dose__A=3, dose__E=1))
    assert o["verdict"] == "SAVINGS-ONLY" and o["seeds"][7]["values"]["a2_interaction_void"]


def test_reader_otherwise(tmp_path):
    o = both(str(tmp_path), _cfg(kl__T=0.2))                                         # G4 KL fails on s7
    assert o["verdict"] == "OTHERWISE" and not o["gos"]["G4"]


def test_reader_g1_boundaries(tmp_path):
    at = _cfg(arm__T__A1=1.25)                                                       # mean Δ exactly +0.75
    assert both(str(tmp_path / "a"), at, at)["seeds"][7]["go"]["G1"] is True
    under = _cfg(arm__T__A1=1.24)
    assert both(str(tmp_path / "b"), under, under)["seeds"][7]["go"]["G1"] is False
    five = _cfg(arm__T__A1=[3.0] * 5 + [0.5] * 3)                                    # 5/8 items with Δ > 0
    assert both(str(tmp_path / "c"), five, five)["seeds"][7]["go"]["G1"] is False
    enc1 = _cfg(A1_ok_enc__T=1)                                                      # r_enc difference 1
    assert both(str(tmp_path / "d"), enc1, enc1)["seeds"][7]["go"]["G1"] is False


def test_reader_p_absolute(tmp_path):
    assert both(str(tmp_path / "a"), _cfg(n4__Ap_ok=2))["seeds"][7]["go"]["P"] is True
    o = both(str(tmp_path / "b"), _cfg(n4__Ap_ok=3, oracle__Ap_ok_enc=6))
    assert o["seeds"][7]["go"]["P"] is False and o["verdict"] == "OTHERWISE"


def test_reader_kills(tmp_path):
    # K1 on one seed: A'uB' n1 = 3/20 = 0.15 <= floor 0/16 + 0.15
    o = both(str(tmp_path / "k1"), _cfg(n1__Ap_ok=3, n1__Bp_ok=0, n1__floor=0, oracle__Ap_ok_enc=3))
    assert o["verdict"] == "KILL" and o["kills"]["K1"]
    o = both(str(tmp_path / "k2"), _cfg(n4__C_ok=1, n4__floor=1))                    # C 1/8 <= 1/16 + 0.10
    assert o["verdict"] == "KILL" and o["kills"]["K2"]
    k3 = _cfg(arm__T__A1=0.75)                                                       # T - X = 0.25 both seeds
    o = both(str(tmp_path / "k3"), k3, k3)
    assert o["verdict"] == "KILL" and o["kills"]["K3"]
    o = both(str(tmp_path / "k3b"), k3)                                              # one seed only: no K3
    assert not o["kills"]["K3"]
    k4 = _cfg(arm__F__A1=1.75)                                                       # T - F = 0.25, G1 passes
    o = both(str(tmp_path / "k4"), k4, k4)
    assert o["verdict"] == "KILL" and o["kills"]["K4"] and not o["kills"]["K3"]
    k5 = _cfg(arm__N__A1=1.5)                                                        # interaction 0, G1 passes
    o = both(str(tmp_path / "k5"), k5, k5)
    assert o["verdict"] == "KILL" and o["kills"]["K5"]
    nog1 = _cfg(arm__F__A1=1.75, arm__N__A1=1.5, A1_ok_enc__T=0)                     # G1 fails both: K4, K5 silent
    o = both(str(tmp_path / "k45"), nog1, nog1)
    assert not o["kills"]["K4"] and not o["kills"]["K5"] and o["verdict"] == "OTHERWISE"


def test_reader_stop_and_precedence(tmp_path):
    st = _cfg(oracle__Ap_lo=-0.6, stop=True)                                         # d_lo 0.4 < 0.5 on s7
    o = both(str(tmp_path / "a"), st, _cfg(stop=True))
    assert o["problems"] == [] and o["verdict"] == "STOP"
    st_k1 = _cfg(oracle__Ap_lo=-0.6, stop=True, n1__Ap_ok=3, n1__Bp_ok=0, n1__floor=0, oracle__Ap_ok_enc=3)
    assert both(str(tmp_path / "b"), st_k1, _cfg(stop=True))["verdict"] == "STOP"   # STOP before KILL
    enc = _cfg(oracle__Ap_ok_enc=1, stop=True)                                       # d_r_enc 1 < 2
    assert both(str(tmp_path / "c"), enc, _cfg(stop=True))["verdict"] == "STOP"
    smoke = lambda F: F[("night", "trunk", 2)].update(smoke=True)
    assert both(str(tmp_path / "d"), st, _cfg(stop=True), edit7=smoke)["verdict"] == "VOID"   # VOID before STOP
    k1 = _cfg(n1__Ap_ok=3, n1__Bp_ok=0, n1__floor=0, oracle__Ap_ok_enc=3)
    assert both(str(tmp_path / "e"), k1)["verdict"] == "KILL"                        # KILL before GO


def _void(tmp_path, name, edit7=None, gate=True, c7=None):
    o = both(str(tmp_path / name), c7, None, edit7=edit7, gate=gate)
    assert o["verdict"] == "VOID", (name, o["problems"])
    return o["problems"]


def test_reader_void_lines(tmp_path):
    from brain.experiments import silent_blocks_step0 as R
    assert any("G0 not run" in p for p in _void(tmp_path, "gate", gate=False))
    assert any("replayed" in p for p in _void(tmp_path, "rep", lambda F: F[("night", "trunk", 3)]["replayed"].update(Ap=2)))
    assert any("silent count" in p for p in _void(
        tmp_path, "sil", lambda F: F[("day", "trunk", 2)]["silenced"].update({F[("plan", None, None)]["Ap"][0]: 1})))
    assert any("g1 ≠ 0" in p for p in _void(
        tmp_path, "g1", lambda F: F[("night", "trunk", 4)]["blocks_after"][0].update(gain_max=0.01)))
    assert any("sha changed" in p for p in _void(
        tmp_path, "sha", lambda F: F[("night", "trunk", 3)]["blocks_after"][0].update(factor_sha="other")))
    assert any("draw hash" in p for p in _void(
        tmp_path, "draw", lambda F: F[("night", "X", 5)]["draws"].update(draw_hash="DX")))
    assert any("episode list" in p or "list hash" in p for p in _void(
        tmp_path, "list", lambda F: F[("night", "X0", 5)]["draws"].update(list_hash="LX")))

    def donor_hit(F):
        F[("plan", None, None)]["donor"][0] = F[("plan", None, None)]["C"][0]
    assert any("donor" in p for p in _void(tmp_path, "donor", donor_hit))
    assert any("1.5B" in p for p in _void(tmp_path, "model", lambda F: F[("night", "T", 5)].update(model="0.1b")))
    assert any("steps" in p for p in _void(tmp_path, "n1", lambda F: F[("night", "trunk", 1)].update(steps=240)))
    assert any("steps" in p for p in _void(tmp_path, "n5", lambda F: F[("night", "N", 5)].update(steps=480)))
    assert any("smoke" in p for p in _void(tmp_path, "smoke", lambda F: F[("probe", "T", 5)].update(smoke=True)))
    assert any("missing" in p for p in _void(tmp_path, "miss", lambda F: F.pop(("probe", "F", f"5s{R.SNAP}"))))
    assert any("lacks an item" in p for p in _void(tmp_path, "item", lambda F: F[("probe", "X", 5)]["rows"].pop(0)))
    assert any("donor block" in p for p in _void(
        tmp_path, "dsha", lambda F: F[("branch5", "all", 5)]["arms"]["F"].update(donor_sha_recomputed="x")))
    assert any("sizes" in p for p in _void(
        tmp_path, "size", lambda F: F[("plan", None, None)]["sizes"].update(Bp=5)))


def test_reader_void_review_1209(tmp_path):
    """The review-12-09 VOID checks: donor = trunk block 1, a read of a home that slept other than n nights, a split
    that is not split_A of the night-1 read, unobserved night-5 draws, an A′ key under another head on nights 2-4, and
    every arm-identity check."""
    def donor_eq(F):
        F[("night", "donor", 1)]["donor_export"]["factor_sha"] = "sha1"
        F[("branch5", "all", 5)]["arms"]["F"].update(donor_sha_file="sha1", donor_sha_recomputed="sha1")
    assert any("no content control" in p for p in _void(tmp_path, "deq", donor_eq))
    assert any("slept 4 nights" in p for p in _void(tmp_path, "sl", lambda F: F[("probe", "trunk", 1)].update(sleeps=4)))
    assert any("slept None" in p for p in _void(tmp_path, "sl0", lambda F: F[("probe", "T", 5)].pop("sleeps")))

    def swap(F):
        sp = F[("split", None, None)]
        sp["A1"][0], sp["A2"][0] = sp["A2"][0], sp["A1"][0]
    assert any("recomputed from the night-1 read" in p for p in _void(tmp_path, "split", swap))
    assert any("not observed" in p for p in _void(tmp_path, "obs", lambda F: F[("night", "F", 5)]["draws"].update(
        observed=False)))
    assert any("carry an A′ key" in p for p in _void(tmp_path, "key", lambda F: F[("night", "trunk", 3)].update(
        ap_key_carriers=1)))
    arms = lambda F: F[("branch5", "all", 5)]["arms"]
    assert any("arm N's block 1 is not the trunk" in p for p in _void(
        tmp_path, "nsha", lambda F: arms(F)["N"]["blocks"][0].update(factor_sha="other")))
    assert any("arm T's block 1 is not the released" in p for p in _void(
        tmp_path, "tg", lambda F: arms(F)["T"]["blocks"][0].update(gain_max=1.0)))
    assert any("arm F's block 1 is not the released" in p for p in _void(
        tmp_path, "fg", lambda F: arms(F)["F"]["blocks"][0].update(trainable=False)))
    assert any("arm X still holds block 1" in p for p in _void(
        tmp_path, "x", lambda F: arms(F)["X"].update(blocks=arms(F)["T"]["blocks"])))
    assert any("arm X0 still holds block 1" in p for p in _void(
        tmp_path, "x0", lambda F: arms(F)["X0"]["blocks"].pop()))
    assert any("did not start from g1 = 0" in p for p in _void(
        tmp_path, "t0", lambda F: F[("night", "N", 5)]["trace"][0]["g1"].update(max=1.0)))


def test_reader_alt_verdicts_report_only(tmp_path):
    """Prereg choice 8 stays the verdict; alt_verdicts reports the two literal readings for the owner's ruling."""
    dose = _cfg(dose__A=3, dose__E=1)
    o = both(str(tmp_path / "a"), dose, dose)
    assert o["verdict"] == "SAVINGS-ONLY" and o["alt_verdicts"]["g5_clause_drop"] == "GO"
    nop = _cfg(n4__Ap_ok=3, oracle__Ap_ok_enc=6, arm__T__A2=0.5)                    # P fails on s7, G5 fails on s7
    o = both(str(tmp_path / "b"), nop)
    assert o["verdict"] == "OTHERWISE" and o["alt_verdicts"]["savings_only_without_P"] == "SAVINGS-ONLY"


def test_gate_and_branch5_need_both_registered_seeds(tmp_path):
    from brain.experiments import silent_blocks_step0 as R
    d = str(tmp_path)
    both(d)
    with pytest.raises(SystemExit):
        R.gate(d, (7,))
    g = json.load(open(os.path.join(d, "gate.json")))
    g["seeds"].pop("8")
    json.dump(g, open(os.path.join(d, "gate.json"), "w"))
    with pytest.raises(SystemExit, match="both registered seeds"):
        R.branch5(d, 7, None)


def test_reader_lines_verbatim_from_spec():
    from brain.experiments import silent_blocks_step0 as R
    spec = open(os.path.join(ROOT, "_scratch", "savings_design_synthesis.md")).read() if os.path.exists(
        os.path.join(ROOT, "_scratch", "savings_design_synthesis.md")) else None
    if spec is None:
        pytest.skip("spec not in this tree")
    for k in ("K1", "K2", "K3", "K4", "K5", "P", "G1", "G2", "G3", "G4"):
        assert f"| {k} | {R.LINES[k]} |" in spec, k
    assert f"| G5 (transfer) | {R.LINES['G5']} |" in spec
    assert R.LINES["STOP"].split(".")[0] in spec and R.LINES["after_go"].split(":")[1].strip() in spec


# ---------------------------------------------------------------- the 1.5B GPU smoke (W only; ~3 min; opt-in)
@pytest.mark.skipif(os.environ.get("SYNAPSE_BLOCKS_GPU") != "1", reason="1.5B GPU smoke: set SYNAPSE_BLOCKS_GPU=1 on W "
                    "(through tools/gpu_queue.sh, under tools/memcap.sh 16)")
def test_held_zero_equals_removal_bitwise_1p5b_gpu():
    from brain.cortex import Cortex, resolve_model
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    c = Cortex(model_path=resolve_model("1.5b"), device="cuda")
    p = _plastic(PlasticCortex, c)
    ids, st = _io(c)
    before = _fwd(p, ids, st)
    p.freeze_block(torch.Generator().manual_seed(1))
    assert torch.equal(_fwd(p, ids, st), before)                       # freeze at gain 1 = the pre-freeze output
    with torch.no_grad():
        for s in p.B_k:
            p.B_k[s].normal_(0, 0.05)
            p.B_v[s].normal_(0, 0.05)
    p.freeze_block(torch.Generator().manual_seed(2))
    p.hold_block(0)
    held, held_g = _fwd(p, ids, st), _fwd(p, ids, st, grad=True)
    p.remove_block(0)
    assert torch.equal(held, _fwd(p, ids, st)) and torch.equal(held_g, _fwd(p, ids, st, grad=True))


def test_reader_void_on_unregistered_seeds(tmp_path):
    from brain.experiments import silent_blocks_step0 as R
    d = str(tmp_path)
    both(d)
    o = R.read(d, (7,))
    assert o["verdict"] == "VOID" and any("registered" in p for p in o["problems"])


def test_reader_smoke_gate_stop_still_reads_the_arms(tmp_path):
    """A smoke gate never stops (the arms ran): the reader VOIDs it but still runs every arm check and line."""
    from brain.experiments import silent_blocks_step0 as R
    d = str(tmp_path)
    both(d)
    g = json.load(open(os.path.join(d, "gate.json")))
    g.update(smoke=True, verdict="STOP")
    json.dump(g, open(os.path.join(d, "gate.json"), "w"))
    o = R.read(d)
    assert o["verdict"] == "VOID" and any("smoke" in p for p in o["problems"])
    assert all("T_minus_X_A1" in o["seeds"][s]["values"] for s in R.SEEDS)
    g.update(smoke=False)                                                            # a real STOP: arms not read
    json.dump(g, open(os.path.join(d, "gate.json"), "w"))
    o = R.read(d)
    assert "T_minus_X_A1" not in o["seeds"][7]["values"]
