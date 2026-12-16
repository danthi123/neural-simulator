# Capability: Episodic recall
# Record: brain/research/2026-12-16-acs2-step0-prereg.md (section 9 item 5: the slept-gate build tests)
# Expected-fail: none (mechanics on the real 0.1B cortex, CPU: OFF byte-identity against the pre-build commit, force_one
#   bitwise, the gate inputs against their formulas, FRAME's override, draw logs, negatives, Adam groups, save / load,
#   refusals, offsets)
"""ACS-2 slept gate (Brain(slept_gate=...), default OFF), CPU, 0.1B.

OFF = no gate: the forward, the state_dict, the parameters, the RNG draws, two nights' losses, the adapters and the saved
files equal those of REF (the prereg commit, the last commit without the gate), checked against REF's own
plastic_cortex.py / sleep.py / brain.py."""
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
from brain import sleep as SL
from brain.plastic_cortex import GATE_B0, GATE_FEATURE, SLEPT_GATE_MODES, PlasticCortex

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
REF = "a43c1f534"   # the prereg commit: the last commit without the slept gate (pinned)
T0 = 1_800_000_000.0
TELL = ["My cat is called Pixel.", "I drive a red Volvo.", "My sister's name is Marguerite."]
ASK = ["What is my cat called?", "How are you today?", "Tell me a joke."]
DAY2 = ["I had porridge for breakfast.", "What car do I drive?", "Can you tell me a story?"]
GEN = ["User: Hi, how are you?\n\nAssistant: Good, thanks.\n\n"]


def _ref_module(rel: str, name: str):
    try:
        src = subprocess.run(["git", "-C", ROOT, "show", f"{REF}:{rel}"], capture_output=True, text=True,
                             check=True).stdout
    except Exception:
        pytest.skip(f"{REF} not available")
    with tempfile.TemporaryDirectory(prefix="ref_sg_") as tmp:   # never into brain/
        path = os.path.join(tmp, f"_ref_{name}_sg_test.py")
        with open(path, "w") as fh:
            fh.write(src)
        spec = importlib.util.spec_from_file_location(f"brain._ref_{name}_sg_test", path)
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


@pytest.fixture(scope="module")
def refs():
    return {"plastic": _ref_module("brain/plastic_cortex.py", "plastic"),
            "sleep": _ref_module("brain/sleep.py", "sleep"), "brain": _ref_module("brain/brain.py", "brain")}


def _ticks():
    t = iter(range(10 ** 7))
    clock.set(lambda: T0 + next(t) * 1e-3)


def _io(cortex):
    ids = cortex.pipe.encode("User: My cat is called Pixel.\n\nAssistant: What a lovely name.")
    st = [s.float() for s in cortex.read("Hello there.", None)[1]]
    return ids, st


def _fill(d, seed, scale=0.05):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for s in d:
            d[s].copy_(torch.randn(d[s].shape, generator=g) * scale)


def _fwd(p, ids, st, grad=False):
    if grad:
        lg, s = p(ids, st)
        return lg.detach(), [x.detach() for x in s]
    with torch.no_grad():
        return p(ids, st)


def _same(a, b):
    return torch.equal(a[0], b[0]) and all(torch.equal(x, y) for x, y in zip(a[1], b[1]))


def _slept(cortex, seed=3):
    torch.manual_seed(seed)
    p = PlasticCortex(cortex, rank=8)
    _fill(p.B_k, 1)
    _fill(p.B_v, 2)
    return p


def _capture_u(p):
    """Wrap the gate's gate() to record (layer, U) as passed in (not detached by the wrapper)."""
    seen = []
    orig = p.slept_gate.gate

    def wrapped(s, U):
        seen.append((s, U))
        return orig(s, U)
    p.slept_gate.gate = wrapped
    return seen


# ================================================================ OFF: identical to REF
def test_off_plastic_identical_to_ref(cortex01, refs):
    torch.manual_seed(3)
    a = refs["plastic"].PlasticCortex(cortex01, rank=8)
    ra = torch.get_rng_state()
    torch.manual_seed(3)
    b = PlasticCortex(cortex01, rank=8)
    assert torch.equal(ra, torch.get_rng_state())
    for p in (a, b):
        _fill(p.B_k, 1)
        _fill(p.B_v, 2)
    ids, st = _io(cortex01)
    assert _same(_fwd(a, ids, st), _fwd(b, ids, st))
    assert _same(_fwd(a, ids, st, grad=True), _fwd(b, ids, st, grad=True))
    sa, sb = a.state_dict(), b.state_dict()
    assert list(sa) == list(sb) and all(torch.equal(sa[k], sb[k]) for k in sa)
    assert [n for n, _ in a.named_parameters()] == [n for n, _ in b.named_parameters()]
    assert b.slept_gate is None and not any("slept_gate" in k for k in sb)


def test_off_sleep_identical_to_ref(cortex01, refs):
    ids, st = _io(cortex01)
    eps = [(f"User: {t}\n\n", 1.0) for t in TELL]
    out = []
    for mod in (refs["sleep"], SL):
        torch.manual_seed(3)
        p = PlasticCortex(cortex01, rank=8)
        random.seed(0)
        losses = mod.sleep(p, st, eps, GEN, steps=3, lr=5e-3, seed=11)
        out.append((losses, {k: v.clone() for k, v in p.state_dict().items()}, torch.get_rng_state(), random.getstate()))
    (la, sa, ra, pa), (lb, sb, rb, pb) = out
    assert la == lb and list(sa) == list(sb) and all(torch.equal(sa[k], sb[k]) for k in sa)
    assert torch.equal(ra, rb) and pa == pb


def _two_nights(mod, home, cortex, plastic_mod=None, sleep_mod=None, **kw):
    if plastic_mod is not None:   # REF's brain with REF's plastic cortex and sleep (the whole pre-build path)
        mod.PlasticCortex, mod.deposit_map, mod.replay_into_cortex = (plastic_mod.PlasticCortex, plastic_mod.deposit_map,
                                                                      sleep_mod.sleep)
    _ticks()
    torch.manual_seed(0)
    random.seed(0)
    np.random.seed(0)
    b = mod.Brain(home, cortex=cortex, sleep_on_restart=False, sleep_steps=4, sleep_seed=7, inquiry=None, **kw)
    losses = []
    for day in (TELL + ASK, DAY2):
        for t in day:
            b.hear(t)
        b.save()
        losses.append(b.sleep())
        b.save()
    ad = {k: v.detach().clone() for k, v in b.cortex.plastic.state_dict().items()}
    rng = (torch.get_rng_state(), random.getstate(), np.random.get_state()[1].copy())
    b.release()
    clock.set(None)
    blob = torch.load(os.path.join(home, "cortex_adapters.pt"), weights_only=False)
    files = {f: open(os.path.join(home, f), "rb").read() for f in ("meta.json", "episodes.json")}
    return losses, ad, rng, blob, files, sorted(os.listdir(home))


def test_off_brain_two_nights_identical_to_ref(tmp_path, cortex01, refs):
    r = _two_nights(refs["brain"], str(tmp_path / "ref"), cortex01, refs["plastic"], refs["sleep"])
    n = _two_nights(BRAIN, str(tmp_path / "new"), cortex01)
    assert r[0] == n[0] and len(n[0]) == 2 and all(n[0])                           # losses, both nights
    assert list(r[1]) == list(n[1]) and all(torch.equal(r[1][k], n[1][k]) for k in r[1])   # adapters, keys
    assert torch.equal(r[2][0], n[2][0]) and r[2][1] == n[2][1] and np.array_equal(r[2][2], n[2][2])
    assert set(r[3]) == set(n[3]) == {"rank", "layers", "adapters"}
    assert list(r[3]["adapters"]) == list(n[3]["adapters"])
    assert all(torch.equal(r[3]["adapters"][k], n[3]["adapters"][k]) for k in r[3]["adapters"])
    assert r[4] == n[4] and b"slept_gate" not in n[4]["meta.json"]
    assert r[5] == n[5] and BRAIN.LIVED_FILE not in n[5]
    assert not any(f.startswith("slept_gate_night") for f in n[5])


# ================================================================ the gate's forward
def test_force_one_equals_ungated_bitwise(cortex01):
    ids, st = _io(cortex01)
    p = _slept(cortex01)
    ref_ng, ref_g = _fwd(p, ids, st), _fwd(p, ids, st, grad=True)
    for f in ("wkv", "hist", "bow", "hid"):
        p.attach_gate(f, 5)
        p.slept_gate.force_one = True
        assert _same(_fwd(p, ids, st), ref_ng), f
        assert _same(_fwd(p, ids, st, grad=True), ref_g), f
        p.slept_gate.force_one = False
        assert not _same(_fwd(p, ids, st), ref_ng), f      # the real gate (0.982 at init) changes the output
        p.slept_gate, p.gate_feature = None, None
    p.enabled = False
    lo = _fwd(p, ids, st)
    p.attach_gate("wkv", 5)
    assert _same(_fwd(p, ids, st), lo)                      # the lesion: the pretrained cortex exactly, gate or not


def test_initial_gate_value_and_shapes(cortex01):
    p = _slept(cortex01)
    sg = p.attach_gate("wkv", 5)
    assert set(sg.q) == set(sg.W) == set(sg.b) == {str(i) for i in p.layers}
    assert tuple(sg.q["0"].shape) == (p.H, p.N) and tuple(sg.W["0"].shape) == (p.C, 16)
    assert bool((sg.W["0"] == 0).all()) and bool((sg.b["0"] == GATE_B0).all())
    g = torch.Generator().manual_seed(5)
    assert torch.equal(sg.q["0"], torch.randn(p.H, p.N, generator=g) / p.N ** 0.5)   # layer order, own generator
    ids, st = _io(cortex01)
    p.gate_tap = []
    _fwd(p, ids, st)
    gk = p.gate_tap[0][1]
    assert gk.shape == (len(ids), 8) and torch.allclose(gk, torch.full_like(gk, torch.sigmoid(torch.tensor(4.0))))
    assert len(p.gate_tap) == p.L
    p.gate_tap = None


def test_wkv_u_equals_explicit_state_times_q(cortex01):
    ids, st = _io(cortex01)
    p = _slept(cortex01)
    sg = p.attach_gate("wkv", 5)
    _fill(sg.W, 9, 0.01)
    seen = _capture_u(p)
    _fwd(p, ids, st)
    U = {int(s): u for s, u in seen}
    state = [x.clone() for x in st]
    for t in range(len(ids)):   # token by token: S_t is the carried WKV state after token t's write
        _, state = _fwd(p, ids[t:t + 1], state)
        for l in (0, 5, p.L - 1):
            S = state[3 * l + 1]
            u = (S @ sg.q[str(l)].view(p.H, p.N, 1).float()).view(p.H * p.N)
            assert torch.allclose(U[l][t], u, rtol=1e-4, atol=1e-5), (t, l)


def test_hid_u_is_the_cmix_input(cortex01):
    ids, st = _io(cortex01)
    p = _slept(cortex01)
    p.attach_gate("hid", 5)
    seen = _capture_u(p)
    xs = {}
    orig = type(p)._cmix

    def wrapped(i, x, x_prev, _p=p):
        xs[i] = x
        return orig(_p, i, x, x_prev)
    p._cmix = wrapped
    try:
        p(ids, st)
    finally:
        del p.__dict__["_cmix"]
    for s, u in seen:
        assert torch.equal(u, xs[int(s)]) and not u.requires_grad


def test_hist_and_bow_match_their_formulas(cortex01):
    ids, st = _io(cortex01)
    e = cortex01.model.z["emb.weight"][ids].float()
    T = len(ids)
    for f in ("hist", "bow"):
        p = _slept(cortex01)
        sg = p.attach_gate(f, 5)
        seen = _capture_u(p)
        p(ids, st)
        for s, u in seen:
            assert not u.requires_grad
            if f == "bow":
                want = torch.stack([e[:t + 1].mean(0) for t in range(T)])
            else:
                lam_t = sg.lam(s)
                assert lam_t.dim() == 0
                lam = float(torch.exp(-0.606531 * torch.sigmoid(p.z[f"blocks.{s}.att.w0"].float())).mean())
                assert abs(float(lam_t) - lam) < 1e-6
                want = torch.stack([sum(lam ** (t - k) * (1 - lam) * e[k] for k in range(t + 1)) for t in range(T)])
            assert torch.allclose(u.float(), want, rtol=1e-4, atol=1e-5), (f, s)


def test_u_carries_no_grad(cortex01):
    ids, st = _io(cortex01)
    for f in ("wkv", "hist", "bow", "hid"):
        p = _slept(cortex01)
        sg = p.attach_gate(f, 5)
        seen = _capture_u(p)
        p(ids, st)
        adapters = [q for d in (p.A_k, p.B_k, p.A_v, p.B_v) for q in d.values()]
        for s, u in seen[:3]:
            if f != "wkv":
                assert not u.requires_grad, f
                continue
            gs = torch.autograd.grad(u.sum(), adapters + [sg.q[s]], retain_graph=True, allow_unused=True)
            assert all(g is None for g in gs[:-1])                      # no path into the cortex or its adapters
            assert gs[-1] is not None and float(gs[-1].abs().sum()) > 0   # only the gate's own query


def test_attach_gate_draws_no_global_rng_and_refusals(cortex01):
    p = _slept(cortex01)
    rs = (torch.get_rng_state(), random.getstate(), np.random.get_state()[1].copy())
    p.attach_gate("wkv", 123)
    assert torch.equal(rs[0], torch.get_rng_state()) and rs[1] == random.getstate()
    assert np.array_equal(rs[2], np.random.get_state()[1])
    with pytest.raises(RuntimeError):
        p.attach_gate("wkv", 1)                            # one gate
    with pytest.raises(ValueError):
        _slept(cortex01).attach_gate("rnn", 1)
    q = _slept(cortex01)
    q.expr_gain = 0.5
    with pytest.raises(ValueError):
        q.attach_gate("wkv", 1)
    torch.manual_seed(3)
    d = PlasticCortex(cortex01, deposit_rank=8, deposit_seed=5)
    with pytest.raises(ValueError):
        d.attach_gate("wkv", 1)
    blk = _slept(cortex01)
    blk.freeze_block(torch.Generator().manual_seed(1))
    with pytest.raises(ValueError):
        blk.attach_gate("wkv", 1)


# ================================================================ sleep()
def _eps():
    return [(f"User: {t}\n\n", 1.0) for t in TELL] + [("User: Who are you?\n\nAssistant: I'm Nova.\n\n", 3.0)]


def _sleep_mode(cortex, mode, steps=4, guard=(), donors=None):
    ids, st = _io(cortex)
    p = _slept(cortex)   # a home that already slept (B != 0): the gate has a slept term to gate from step 0
    if mode not in (None, "ungated"):
        p.attach_gate(GATE_FEATURE[mode], 5)
    out = {"draws": []}
    sg_out = {}
    kw = {} if mode is None else {"slept_gate": {"mode": mode, "donors": donors}, "gate_lr": BRAIN.GATE_LR,
                                  "slept_gate_out": sg_out}
    SL.sleep(p, st, _eps(), GEN, steps=steps, lr=5e-3, seed=11, guard=list(guard),
             trace=(set(), lambda: {}, out), **kw)
    return p, out["draws"], sg_out


def test_draw_logs_equal_across_modes(cortex01):
    guard = [("User:", " How are you today?"), ("User:", " Tell me a joke.")]
    base = _sleep_mode(cortex01, None)[1]
    assert len(base) == 4
    assert _sleep_mode(cortex01, None, guard=guard)[1] == base
    for m in SLEPT_GATE_MODES:
        donors = [1, 2, 0, None] if m == "wkv_frame" else None
        assert _sleep_mode(cortex01, m, guard=guard, donors=donors)[1] == base, m


def test_sleep_records_and_two_adam_groups(cortex01, monkeypatch):
    seen = []
    real = torch.optim.Adam
    monkeypatch.setattr(torch.optim, "Adam", lambda params, *a, **kw: (seen.append(params), real(params, *a, **kw))[1])
    guard = [("User:", " How are you today?")]
    p, _, rec = _sleep_mode(cortex01, "wkv", guard=guard)
    groups = seen[-1]
    gate_ids = {id(q) for q in p.slept_gate.parameters()}
    assert len(groups) == 2 and groups[0]["lr"] == 5e-3 and groups[1]["lr"] == BRAIN.GATE_LR == 1e-3
    assert {id(q) for q in groups[1]["params"]} == gate_ids
    assert not gate_ids & {id(q) for q in groups[0]["params"]}
    assert rec["grad_norm"]["0"]["W"] > 0 and rec["grad_norm"]["3"]["W"] > 0  # the gate learns from step 0
    assert rec["grad_norm"]["0"]["q"] == 0.0                                  # W = 0 at step 0: q's gradient is exactly 0
    assert rec["grad_norm"]["3"]["q"] > 0 and rec["W_norm"] > 0 and rec["q_norm"] > 0
    assert [r["step"] for r in rec["reads"]] == [0, 2, 3]
    assert all(set(r) >= {"replay", "negatives", "ordinary", "all_std"} for r in rec["reads"])
    assert rec["reads"][0]["negatives"]["n"] == len(SL._ids(cortex01, " How are you today?"))
    assert rec["guard_pairs"] == 1 and len(rec["guard_kl"]) == 4 and all(v is not None for v in rec["guard_kl"])
    seen.clear()
    _sleep_mode(cortex01, None)
    assert len(seen[-1]) and not isinstance(seen[-1][0], dict)                # OFF: the single-group Adam
    seen.clear()
    _, _, rec_u = _sleep_mode(cortex01, "ungated", guard=guard)
    assert not isinstance(seen[-1][0], dict) and rec_u["reads"] == [] and rec_u["guard_pairs"] == 1


def test_sleep_refusals(cortex01):
    ids, st = _io(cortex01)
    torch.manual_seed(3)
    p = PlasticCortex(cortex01, rank=8)
    p.attach_gate("wkv", 5)
    with pytest.raises(ValueError):   # gate parameters need gate_lr
        SL.sleep(p, st, _eps(), GEN, steps=1, slept_gate={"mode": "wkv", "donors": None})
    with pytest.raises(ValueError):   # a gate attached needs the switch dict
        SL.sleep(p, st, _eps(), GEN, steps=1)
    for bad in ({"reply_hold": {"mode": "sirh"}}, {"uncoupled": "store"}, {"frame_bind": "mask"},
                {"hold": [("a", "b")]}):
        with pytest.raises(ValueError):
            SL.sleep(p, st, _eps(), GEN, steps=1, slept_gate={"mode": "wkv", "donors": None}, gate_lr=1e-3, **bad)
    with pytest.raises(ValueError):   # a fixed point
        SL.sleep(p, st, _eps(), GEN, steps=1, slept_gate={"mode": "wkv_frame", "donors": [0, 2, 1, None]},
                 gate_lr=1e-3)
    with pytest.raises(ValueError):   # "ungated" has no gate module
        SL.sleep(p, st, _eps(), GEN, steps=1, slept_gate={"mode": "ungated", "donors": None}, gate_lr=1e-3)
    torch.manual_seed(3)
    q = PlasticCortex(cortex01, rank=8)
    q.freeze_block(torch.Generator().manual_seed(1))
    q.release_block(0)
    with pytest.raises(ValueError):   # trainable block gains
        SL.sleep(q, st, _eps(), GEN, steps=1, slept_gate={"mode": "ungated", "donors": None}, gain_lr=1e-2)


# ================================================================ Brain
def _brain(home, cortex, **kw):
    return BRAIN.Brain(home, cortex=cortex, sleep_on_restart=False, sleep_steps=4, sleep_seed=7, inquiry=None, **kw)


def _live(b, turns):
    for t in turns:
        b.hear(t)
    b.save()


def test_buffer_holds_heard_text_only_and_persists(tmp_path, cortex01):
    _ticks()
    home = str(tmp_path / "h")
    b = _brain(home, cortex01, slept_gate="ungated")
    _live(b, TELL + ASK)
    assert b._lived_turns == ASK                                   # heard non-tellings only, never the reply
    assert json.load(open(os.path.join(home, BRAIN.LIVED_FILE))) == ASK
    assert json.load(open(os.path.join(home, "meta.json")))["slept_gate"] == "ungated"
    b.release()
    b2 = _brain(home, cortex01, slept_gate="ungated")
    assert b2._lived_turns == ASK                                  # loaded with the switch on
    b2.release()
    b3 = _brain(home, cortex01)                                    # no gated night saved: switching off is allowed
    assert b3._lived_turns == [] and b3.slept_gate is None
    b3.release()
    clock.set(None)


def test_negatives_selection_pairs_and_exclusion(tmp_path, cortex01, monkeypatch):
    from brain.experiments import sirh_stage0r as S0R
    _ticks()
    marks = {"Tell me a joke.": {"fire": True, "pwin": False, "rho": 1.0},
             "How are you today?": {"fire": False, "pwin": True, "rho": 0.1}}
    monkeypatch.setattr(S0R, "select", lambda b, q, bar, night_start_frozen=False: {
        **marks.get(q, {"fire": False, "pwin": False, "rho": 0.0}), "winner": None, "in_U": q not in marks})
    monkeypatch.setattr(BRAIN.Brain, "slept_gate_exclude", frozenset({"What is my cat called?"}))
    b = _brain(str(tmp_path / "h"), cortex01, slept_gate="ungated")
    _live(b, TELL + ASK + ["Why is the sky blue?", "Do you like rain?"])
    b.sleep()
    rec = b.last_slept_gate_record
    neg = rec["negatives"]
    assert neg["n_lived"] == 5 and neg["n_bstar_excluded"] == 1 and neg["n_permanent_excluded"] == 1
    assert neg["n_host_excluded"] == 1 and neg["n_kept"] == 2
    assert neg["kept_texts"] == ["Why is the sky blue?", "Do you like rain?"]
    assert {r["text"]: r["reason"] for r in neg["rows"]} == {
        "What is my cat called?": "host", "How are you today?": "permanent", "Tell me a joke.": "bstar",
        "Why is the sky blue?": "kept", "Do you like rain?": "kept"}
    assert all(r["continuation_source"] == "heard_text" for r in neg["rows"])
    assert rec["guard_pairs"] == 2 and b._lived_turns == []         # the buffer is consumed by the night
    assert rec["engaged"] is False and rec["engagement"]["kept_ge_4"] is False   # 2 < 4 kept
    assert os.path.exists(os.path.join(b.home, "slept_gate_night1.json"))
    b._lived_turns = ["Why is the sky blue?"]
    pairs, r2 = b._slept_gate_negatives([])
    assert pairs == [("User:", " Why is the sky blue?")] and not any("Assistant:" in a + c for a, c in pairs)
    b.release()
    clock.set(None)


def _gated_night(tmp_path, cortex01, monkeypatch, mode, name="h"):
    _ticks()
    monkeypatch.setattr(BRAIN.Brain, "_slept_gate_select_all", True)
    b = _brain(str(tmp_path / name), cortex01, slept_gate=mode)
    _live(b, TELL + ASK + ["Why is the sky blue?", "Do you like rain?"])
    return b


def test_frame_override_only_replay_forward(tmp_path, cortex01, monkeypatch):
    b = _gated_night(tmp_path, cortex01, monkeypatch, "wkv_frame")
    p = b._plastic()
    calls = []
    orig = p.forward

    def fwd(tokens, state=None):   # engagement reads run with gate_tap set: not replay forwards
        calls.append((p.gate_override is not None and p.gate_tap is None, tuple(tokens)))
        return orig(tokens, state)
    p.forward = fwd
    b.sleep(steps=12)   # permanent episodes (strength 3) win most draws: enough steps for non-permanent replays
    del p.__dict__["forward"]
    rec = b.last_slept_gate_record
    donors = rec["donors"]
    perm = [e.permanent for e in b._night_episodes()]
    assert all((d is None) == perm[k] for k, d in enumerate(donors))
    assert all(d != k for k, d in enumerate(donors) if d is not None)                    # no fixed point
    nonp = [k for k in range(len(perm)) if not perm[k]]
    assert [donors[k] for k in nonp] == nonp[1:] + nonp[:1]                              # next non-permanent, cyclic
    over = [t for o, t in calls if o]
    rep = {tuple(b.cortex.pipe.encode(f"{e.text}\n\n")) for e in b._night_episodes()}
    assert over and all(t in rep for t in over)                                          # only replay forwards
    assert rec["override_forwards"] == len(over) == rec["nonpermanent_replay_forwards"] > 0
    assert rec["engagement"]["frame_override"] is True
    assert all("replay_own_input" in r for r in rec["reads"])                            # D read with the donor input
    assert rec["grad_norm"][str(12 - 1)]["q"] > 0
    b.release()
    clock.set(None)


def test_gated_night_save_reopen_and_change_refused(tmp_path, cortex01, monkeypatch):
    b = _gated_night(tmp_path, cortex01, monkeypatch, "wkv")
    b.sleep()
    rec = b.last_slept_gate_record
    assert rec["mode"] == "wkv" and rec["D"] is not None and "i_std" in rec["engagement"]
    assert set(rec["engagement"]) == {"i_std", "ii_gap", "iii_W", "iii_q"}
    b.save()
    p = b.cortex.plastic
    sd = {k: v.clone() for k, v in p.state_dict().items()}
    assert any(k.startswith("slept_gate.W.") for k in sd)
    ids, st = _io(cortex01)
    out = _fwd(p, ids, st)
    home = b.home
    b.release()
    blob = torch.load(os.path.join(home, "cortex_adapters.pt"), weights_only=False)
    assert blob["slept_gate"] == "wkv"
    b2 = _brain(home, cortex01, slept_gate="wkv")
    sd2 = b2.cortex.plastic.state_dict()
    assert list(sd) == list(sd2) and all(torch.equal(sd[k], sd2[k]) for k in sd)
    assert _same(_fwd(b2.cortex.plastic, ids, st), out)
    with torch.no_grad():   # the speaking path runs the gated forward (T = 1 per token carries S_t)
        lg, _ = b2.cortex.forward(ids, [x.clone() for x in st])
    assert torch.equal(lg, out[0][-1])
    b2.release()
    for other in (None, "hist", "ungated", "wkv_frame"):
        with pytest.raises(ValueError):
            _brain(home, cortex01, slept_gate=other)
    clock.set(None)


def test_switch_on_in_a_home_that_slept(tmp_path, cortex01, monkeypatch):
    _ticks()
    home = str(tmp_path / "h")
    b = _brain(home, cortex01)
    _live(b, TELL)
    b.sleep()
    b.save()
    b.release()
    monkeypatch.setattr(BRAIN.Brain, "_slept_gate_select_all", True)
    b2 = _brain(home, cortex01, slept_gate="hist")    # allowed: the gate starts at the next night
    _live(b2, ["My dog is called Rex."] + ASK)
    b2.sleep()
    assert b2.cortex.plastic.gate_feature == "hist" and b2.last_slept_gate_record["night"] == 2
    b2.release()
    clock.set(None)


@pytest.mark.parametrize("kw", [{"synapse_blocks": "night"}, {"sleep_route": "deposit"},
                                {"expression_mode": "damp:0.5"}, {"reply_hold": "sirh"}, {"near_miss": 2},
                                {"sleep_rehearse": True}, {"sleep_hold": "msh"}, {"uncoupled": "store"},
                                {"sleep_frame_bind": "mask"}, {"replay_release": "labile"}, {"sleep_downscale": 1.0},
                                {"sleep_basin_homeostasis": "meter"}])
def test_every_clash_raises(tmp_path, kw):
    with pytest.raises(ValueError, match="slept_gate"):
        BRAIN.Brain(str(tmp_path / "h"), cortex=None, slept_gate="wkv", **kw)


def test_bad_value_raises(tmp_path):
    with pytest.raises(ValueError):
        BRAIN.Brain(str(tmp_path / "h"), cortex=None, slept_gate="gated")


def test_offsets_collide_with_no_live_offset():
    from brain import basin_meter, erm
    from brain.experiments import crl_s0a, sirh_stage0r
    others = {"KEEP_BANK_SEED_OFFSET": BRAIN.KEEP_BANK_SEED_OFFSET, "RELEASE_SEED_OFFSET": BRAIN.RELEASE_SEED_OFFSET,
              "FOREIGN_BANK_OFFSET": BRAIN.FOREIGN_BANK_OFFSET, "HOLD_METER_OFFSET": BRAIN.HOLD_METER_OFFSET,
              "DEPOSIT_SEED_OFFSET": BRAIN.DEPOSIT_SEED_OFFSET, "UNCOUPLED_SEED_OFFSET": SL.UNCOUPLED_SEED_OFFSET,
              "FOREIGN_PICK_OFFSET": SL.FOREIGN_PICK_OFFSET, "REPLY_HOLD_OFFSET": SL.REPLY_HOLD_OFFSET,
              "erm.SHUF_OFFSET": erm.SHUF_OFFSET, "crl.SHAM_OFFSET": crl_s0a.SHAM_OFFSET,
              "crl.SHUF_OFFSET": crl_s0a.SHUF_OFFSET, "crl.TA_OFFSET": crl_s0a.TA_OFFSET, "sleep seed +7919": 7919}
    others.update({f"sirh.OTHER_{i}": v for i, v in enumerate(sirh_stage0r.OTHER_OFFSETS)})
    for name, off in (("GATE_SEED_OFFSET", BRAIN.GATE_SEED_OFFSET), ("UNG2_SEED_OFFSET", BRAIN.UNG2_SEED_OFFSET)):
        assert off not in others.values(), name
    assert BRAIN.GATE_SEED_OFFSET == 179424673 and sirh_stage0r.is_prime(BRAIN.GATE_SEED_OFFSET)
    # the one equal value (basin_meter.BSH_OFFSET, the BSH meter's dream seed) can never be live in the same Brain:
    # slept_gate refuses sleep_basin_homeostasis (test_every_clash_raises)
    assert basin_meter.BSH_OFFSET == BRAIN.GATE_SEED_OFFSET
    assert BRAIN.GATE_LR == 1e-3 and BRAIN.LIVED_FILE == "lived_turns.json" and BRAIN.UNG2_SEED_OFFSET == 1000
    assert SLEPT_GATE_MODES == ("ungated", "wkv", "wkv_frame", "hist", "bow", "hid") and GATE_B0 == 4.0
    assert GATE_FEATURE == {"wkv": "wkv", "wkv_frame": "wkv", "hist": "hist", "bow": "bow", "hid": "hid"}


# ================================================================ review fixes (amendment 1, section 14)
def test_off_sleep_with_guard_identical_to_ref(cortex01, refs):
    """The guard path with the switch off (strings, pairs, triples) is byte-identical to the pre-build code."""
    ids, st = _io(cortex01)
    eps = [(f"User: {t}\n\n", 1.0) for t in TELL]
    guard = ["User: Hello.\n\n", ("User:", " How are you today?"), ("User:", " Hi.", "User: Earlier.\n\n")]
    out = []
    for mod in (refs["sleep"], SL):
        torch.manual_seed(3)
        p = PlasticCortex(cortex01, rank=8)
        losses = mod.sleep(p, st, eps, GEN, steps=3, lr=5e-3, seed=11, guard=list(guard))
        out.append((losses, {k: v.clone() for k, v in p.state_dict().items()}, torch.get_rng_state()))
    (la, sa, ra), (lb, sb, rb) = out
    assert la == lb and all(torch.equal(sa[k], sb[k]) for k in sa) and torch.equal(ra, rb)


def _kl_rows(monkeypatch, cortex, mode, guard):
    rows = []
    real = SL.F.kl_div
    monkeypatch.setattr(SL.F, "kl_div", lambda a, b, **kw: (rows.append(tuple(a.shape)), real(a, b, **kw))[1])
    _sleep_mode(cortex, mode, steps=1, guard=guard)
    monkeypatch.setattr(SL.F, "kl_div", real)
    return rows


def test_negative_hold_covers_only_the_heard_text_predictions(cortex01, monkeypatch):
    heard = " Why is the sky blue today?"
    T = len(SL._ids(cortex01, "User:" + heard))
    n_heard = T - len(SL._ids(cortex01, "User:"))
    guard = [("User:", heard)]
    on = _kl_rows(monkeypatch, cortex01, "ungated", guard)
    off = _kl_rows(monkeypatch, cortex01, None, guard)
    assert on[-1][0] == n_heard and off[-1][0] == n_heard + 1     # the guard term is the last kl_div of the step
    with pytest.raises(ValueError):                                # a gated night takes negative pairs only
        _sleep_mode(cortex01, "ungated", steps=1, guard=["User: a string guard\n\n"])


def test_frame_donor_input_trains_q_only(cortex01):
    ids, st = _io(cortex01)
    d_ids = cortex01.pipe.encode("User: I drive a red Volvo.\n\n")
    p = _slept(cortex01)
    sg = p.attach_gate("wkv", 5)
    ov = SL._frame_donor_override(p, st, ids, d_ids, grad=True)
    assert set(ov) == set(p.layers) and all(u.shape[0] == len(ids) for u in ov.values())
    adapters = [q for d in (p.A_k, p.B_k, p.A_v, p.B_v) for q in d.values()]
    u = ov[p.layers[1]]
    gs = torch.autograd.grad(u.sum(), adapters + [sg.q[str(p.layers[1])]], allow_unused=True)
    assert all(g is None for g in gs[:-1]) and float(gs[-1].abs().sum()) > 0
    assert not any(u.requires_grad for u in SL._frame_donor_override(p, st, ids, d_ids, grad=False).values())
    assert p.gate_u_grad is False and p.gate_u_keep is False and p.last_gate_u is None
    with torch.no_grad():   # same values with and without the graph
        a = SL._frame_donor_override(p, st, ids, d_ids, grad=True)
        b = SL._frame_donor_override(p, st, ids, d_ids, grad=False)
    assert all(torch.equal(a[k], b[k]) for k in a)


def test_frame_donors_skip_sleep_extra_and_refuse_misalignment(tmp_path, cortex01, monkeypatch):
    b = _gated_night(tmp_path, cortex01, monkeypatch, "wkv_frame")
    b.sleep_extra = [("User: an extra replay text.\n\n", 1.0)]
    b.sleep(steps=2)
    donors = b.last_slept_gate_record["donors"]
    n_ep = len(b._night_episodes())
    assert len(donors) == n_ep + 1 and donors[-1] is None and n_ep not in donors
    b.release()
    clock.set(None)
    b = _gated_night(tmp_path, cortex01, monkeypatch, "wkv_frame", name="h2")
    b._replay_priority = "loss"
    monkeypatch.setattr(BRAIN.Brain, "_prioritised_replay",
                        lambda self, pl, eps, now: [(f"{e.text}\n\n", 1.0) for e in reversed(eps)])
    with pytest.raises(RuntimeError):
        b.sleep(steps=2)
    b.release()
    clock.set(None)
