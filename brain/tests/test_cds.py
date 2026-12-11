# Capability: Sleep consolidation
# Record: brain/research/2026-12-10-blurting-write-side-round.md (Pick: CDS)
# Expected-fail: none (mechanics on the real 0.1B cortex, CPU: OFF byte-identity against REF, deposit-only gradient,
#   readout adapters held at zero, no same-position route, save/load; and the Step-0 harness gates on synthetic numbers)
"""CDS, cue-deposit synapses (Brain(sleep_route="deposit"), default OFF).

OFF = no deposit factor: the forward, the state_dict, the parameters, the RNG draws, the night's losses and the saved files
are those of REF (the last commit without CDS), checked against REF's own plastic_cortex.py / brain.py on the 0.1B cortex.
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
import torch.nn.functional as F

import brain.brain as BRAIN
from brain import clock
from brain.plastic_cortex import PlasticCortex, deposit_map

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
REF = "7c50ec751"   # the last commit without CDS (pinned)
T0 = 1_800_000_000.0
TELL = ["My cat is called Pixel.", "I drive a red Volvo.", "My sister's name is Marguerite."]


def _ref_module(rel: str, name: str):
    try:
        src = subprocess.run(["git", "-C", ROOT, "show", f"{REF}:{rel}"], capture_output=True, text=True,
                             check=True).stdout
    except Exception:
        pytest.skip(f"{REF} not available")
    with tempfile.TemporaryDirectory(prefix="ref_cds_") as tmp:   # never into brain/
        path = os.path.join(tmp, f"_ref_{name}_cds_test.py")
        with open(path, "w") as fh:
            fh.write(src)
        spec = importlib.util.spec_from_file_location(f"brain._ref_{name}_cds_test", path)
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


def _io(cortex):
    ids = cortex.pipe.encode("User: My cat is called Pixel.\n\nAssistant: What a lovely name.")
    st = [s.float() for s in cortex.read("Hello there.", None)[1]]
    return ids, st


def _fwd(p, ids, st, grad=False):
    if grad:
        lg, s = p(ids, st)
        return lg.detach(), [x.detach() for x in s]
    with torch.no_grad():
        return p(ids, st)


def _fill(d, seed, scale=0.05):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for s in d:
            d[s].copy_(torch.randn(d[s].shape, generator=g) * scale)


def _same(a, b):
    return torch.equal(a[0], b[0]) and all(torch.equal(x, y) for x, y in zip(a[1], b[1]))


# ---------------------------------------------------------------- OFF: identical to REF
def test_off_plastic_identical_to_ref(cortex01):
    ref = _ref_module("brain/plastic_cortex.py", "plastic")
    torch.manual_seed(3)
    a = ref.PlasticCortex(cortex01, rank=8)
    ra = torch.get_rng_state()
    torch.manual_seed(3)
    b = PlasticCortex(cortex01, rank=8)
    rb = torch.get_rng_state()
    assert torch.equal(ra, rb)
    for p in (a, b):
        _fill(p.B_k, 1)
        _fill(p.B_v, 2)
    ids, st = _io(cortex01)
    assert _same(_fwd(a, ids, st), _fwd(b, ids, st))
    assert _same(_fwd(a, ids, st, grad=True), _fwd(b, ids, st, grad=True))
    sa, sb = a.state_dict(), b.state_dict()
    assert list(sa) == list(sb) and all(torch.equal(sa[k], sb[k]) for k in sa)
    assert [n for n, _ in a.named_parameters()] == [n for n, _ in b.named_parameters()]
    assert b.A_d is None and b.B_d is None and not any(k.startswith(("A_d", "B_d")) for k in sb)
    assert a.adapter_norm() == b.adapter_norm()


def test_deposit_at_zero_equals_off_and_draws_no_global_rng(cortex01):
    torch.manual_seed(3)
    off = PlasticCortex(cortex01)
    r_off = torch.get_rng_state()
    torch.manual_seed(3)
    on = PlasticCortex(cortex01, deposit_rank=32, deposit_seed=5)
    assert torch.equal(r_off, torch.get_rng_state())                                    # A_d: its own generator
    assert all(torch.equal(off.A_k[s], on.A_k[s]) and torch.equal(off.A_v[s], on.A_v[s]) for s in off.A_k)
    g = torch.Generator().manual_seed(5)
    a0 = torch.randn(on.C, 32, generator=g) / on.C ** 0.5
    assert torch.equal(on.A_d["0"], a0) and all(bool((b == 0).all()) for b in on.B_d.values())
    ids, st = _io(cortex01)
    assert _same(_fwd(off, ids, st), _fwd(on, ids, st))                                 # B_d = 0: exactly pretrained
    assert _same(_fwd(off, ids, st, grad=True), _fwd(on, ids, st, grad=True))
    assert on.adapter_norm() == 0.0 and on.deposit_rank == 32
    with pytest.raises(ValueError):
        PlasticCortex(cortex01, deposit_rank=8)                                         # no seed
    with pytest.raises(ValueError):
        PlasticCortex(cortex01, deposit_rank=8, deposit_seed=1, deposit_mode="ffn")


def test_deposit_reaches_later_positions_only(cortex01):
    torch.manual_seed(3)
    off = PlasticCortex(cortex01)
    torch.manual_seed(3)
    on = PlasticCortex(cortex01, deposit_rank=8, deposit_seed=5)
    torch.manual_seed(3)
    bon = PlasticCortex(cortex01, deposit_rank=8, deposit_seed=5, deposit_mode="bonus")
    _fill(on.B_d, 9, 0.2)
    _fill(bon.B_d, 9, 0.2)
    ids, st = _io(cortex01)
    lo, so = _fwd(off, ids, st)
    ln, sn = _fwd(on, ids, st)
    assert torch.equal(ln[0], lo[0])                                  # no same-position route: token 0 is untouched
    assert all(float((ln[t] - lo[t]).abs().max()) > 0 for t in range(1, len(ids)))
    assert not all(torch.equal(x, y) for x, y in zip(sn, so))         # the last token's deposit is in the carried state
    lb, _ = _fwd(bon, ids, st)
    assert float((lb[0] - lo[0]).abs().max()) > 0                     # DEP-BONUS: the full v reaches its own position
    # the carried state: one call == two calls (the deposit of the split token travels in the state)
    k = 7
    l1, s1 = _fwd(on, ids[:k], st)
    l2, _ = _fwd(on, ids[k:], s1)
    assert torch.allclose(torch.cat([l1, l2]), ln, atol=1e-4, rtol=1e-4)
    on.enabled = False                                                # the lesion: the pretrained cortex exactly
    assert _same(_fwd(on, ids, st), (lo, so))


def test_deposit_only_gradient_and_sleep_trains_only_deposit_factors(cortex01, monkeypatch):
    from brain import sleep as SL
    torch.manual_seed(3)
    pc = PlasticCortex(cortex01, deposit_rank=8, deposit_seed=5)
    pc.freeze_readout()
    _fill(pc.B_d, 9, 0.01)
    ids, st = _io(cortex01)
    lg, _ = pc(ids, st)
    F.cross_entropy(lg[:-1], torch.tensor(ids[1:])).backward()
    for n, p in pc.named_parameters():
        if n.startswith(("A_d.", "B_d.")):
            assert p.grad is not None and float(p.grad.abs().sum()) > 0, n
        else:
            assert p.grad is None, n
    torch.manual_seed(3)
    pc = PlasticCortex(cortex01, deposit_rank=8, deposit_seed=5)
    pc.freeze_readout()
    init = {k: v.clone() for k, v in pc.state_dict().items()}
    seen = []
    real = torch.optim.Adam
    monkeypatch.setattr(torch.optim, "Adam", lambda params, *a, **kw: (seen.append(list(params)),
                                                                       real(seen[-1], *a, **kw))[1])
    eps = [(f"User: {t}\n\nAssistant: Okay.\n\n", 1.0) for t in TELL]
    SL.sleep(pc, st, eps, ["User: Hi, how are you?\n\nAssistant: Good, thanks.\n\n"], steps=3, lr=5e-3, seed=11)
    names = {id(q): n for n, q in pc.named_parameters()}
    assert len(seen) == 1 and {names[id(q)].split(".")[0] for q in seen[0]} == {"A_d", "B_d"}
    after = pc.state_dict()
    for k in init:   # channel-mix adapters untouched (B stays 0), the deposit factors moved
        if k.startswith(("A_k", "B_k", "A_v", "B_v")):
            assert torch.equal(init[k], after[k]), k
    assert all(bool((pc.B_k[s] == 0).all()) and bool((pc.B_v[s] == 0).all()) for s in pc.B_k)
    assert any(float(b.abs().sum()) > 0 for b in pc.B_d.values())


def test_deposit_map_bins_and_no_rng(cortex01):
    torch.manual_seed(3)
    pc = PlasticCortex(cortex01, deposit_rank=8, deposit_seed=5)
    _fill(pc.B_d, 9, 0.05)
    _, st = _io(cortex01)
    texts = [f"User: {t}\n\nAssistant: Okay.\n\n" for t in TELL]
    keep = ["User: Hi, how are you?\n\nAssistant: Good, thanks.\n\n"]
    rs = (torch.get_rng_state(), random.getstate(), np.random.get_state()[1].copy())
    m = deposit_map(pc, st, texts, keep)
    assert torch.equal(rs[0], torch.get_rng_state()) and rs[1] == random.getstate()
    assert np.array_equal(rs[2], np.random.get_state()[1])
    assert pc.dv_tap is None and pc.enabled
    pipe = cortex01.pipe
    frame = set.intersection(*(set(pipe.encode(t)) for t in texts))
    assert set(m["frame_ids"]) == frame and pipe.encode("User")[0] in frame
    shares = [m["bins"][b]["share"] for b in ("frame", "keep", "unique")]
    assert abs(sum(shares) - 1.0) < 1e-9 and m["frame_keep_share"] == pytest.approx(shares[0] + shares[1])
    assert m["n_positions"] == sum(len(pipe.encode(t)) for t in texts) == sum(len(r) for r in m["rows"])
    shares_dv = [m["bins"][b]["share_dv"] for b in ("frame", "keep", "unique")]
    assert abs(sum(shares_dv) - 1.0) < 1e-9 and m["frame_keep_share_dv"] == pytest.approx(shares_dv[0] + shares_dv[1])
    # the gated norm is the actual state increment: sqrt(sum over layers and heads of ||dv_h (x) k_h||_F^2)
    ids0 = pipe.encode(texts[0])
    pc.dv_tap = []
    with torch.no_grad():
        pc(ids0, [s.clone() for s in st])
    tap, pc.dv_tap = pc.dv_tap, None
    T, H, N = len(ids0), pc.H, pc.N
    for t in (0, T // 2, T - 1):
        inc = sum(float((dv[t].view(H, N, 1) @ k[t].view(H, 1, N)).float().pow(2).sum()) for _, dv, k in tap)
        dvn = sum(float(dv[t].float().pow(2).sum()) for _, dv, _ in tap)
        assert m["rows"][0][t][1] == pytest.approx(inc ** 0.5, rel=1e-4)
        assert m["rows_dv"][0][t][1] == pytest.approx(dvn ** 0.5, rel=1e-4)
    assert m["rows"][0] != m["rows_dv"][0]
    with pytest.raises(ValueError):
        deposit_map(PlasticCortex(cortex01), st, texts, keep)


# ---------------------------------------------------------------- Brain: OFF byte-identical to REF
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
    rec = getattr(b, "last_deposit_record", None)
    b.release()
    clock.set(None)
    blob = torch.load(os.path.join(home, "cortex_adapters.pt"), weights_only=False)
    files = {f: open(os.path.join(home, f), "rb").read() for f in ("meta.json", "episodes.json")}
    listing = sorted(os.listdir(home)), sorted(os.listdir(os.path.join(home, "episodes")))
    return losses, ad, rng, blob, files, listing, rec


def test_off_brain_night_identical_to_ref(tmp_path, cortex01):
    ref = _ref_module("brain/brain.py", "brain")
    l_ref, a_ref, r_ref, b_ref, f_ref, ls_ref, _ = _live_and_sleep(ref, str(tmp_path / "ref"), cortex01)
    l_new, a_new, r_new, b_new, f_new, ls_new, rec = _live_and_sleep(BRAIN, str(tmp_path / "new"), cortex01)
    assert l_ref == l_new
    assert list(a_ref) == list(a_new) and all(torch.equal(a_ref[k], a_new[k]) for k in a_ref)
    assert torch.equal(r_ref[0], r_new[0]) and r_ref[1] == r_new[1] and np.array_equal(r_ref[2], r_new[2])
    assert set(b_ref) == set(b_new) == {"rank", "layers", "adapters"}
    assert list(b_ref["adapters"]) == list(b_new["adapters"])
    assert all(torch.equal(b_ref["adapters"][k], b_new["adapters"][k]) for k in b_ref["adapters"])
    assert f_ref == f_new and b"sleep_route" not in f_new["meta.json"] and b"deposit_rank" not in f_new["meta.json"]
    assert ls_ref == ls_new
    assert rec is None


# ---------------------------------------------------------------- Brain: the switch
def _brain(home, cortex, **kw):
    return BRAIN.Brain(home, cortex=cortex, sleep_on_restart=False, sleep_steps=3, sleep_seed=7, inquiry=None, **kw)


def test_brain_deposit_night_readout_zero_save_load(tmp_path, cortex01):
    _ticks()
    home = str(tmp_path / "h")
    b = _brain(home, cortex01, sleep_route="deposit")
    for t in TELL:
        b.hear(t)
    b.save()
    p = b._plastic()
    torch.manual_seed(7)
    ref = PlasticCortex(cortex01)   # the readout init Brain._plastic draws (sleep_seed 7)
    g = torch.Generator().manual_seed(7 + BRAIN.DEPOSIT_SEED_OFFSET)
    assert torch.equal(p.A_d["0"], torch.randn(p.C, BRAIN.DEPOSIT_RANK, generator=g) / p.C ** 0.5)
    assert {n for n, q in p.named_parameters() if q.requires_grad} == \
        {n for n, _ in p.named_parameters() if n.startswith(("A_d.", "B_d."))}
    assert not b.cortex.active
    b.sleep()
    assert all(torch.equal(p.A_k[s], ref.A_k[s]) and torch.equal(p.A_v[s], ref.A_v[s]) for s in p.A_k)
    assert all(bool((p.B_k[s] == 0).all()) and bool((p.B_v[s] == 0).all()) for s in p.B_k)   # readout stays zero
    assert any(float(x.abs().sum()) > 0 for x in p.B_d.values()) and b.cortex.active
    rec = b.last_deposit_record
    assert rec["night"] == 1 and rec["route"] == "deposit" and set(rec["bins"]) == {"frame", "keep", "unique"}
    assert 0.0 <= rec["frame_keep_share"] <= 1.0
    b.save()
    ids, st = _io(cortex01)
    out = _fwd(p, ids, st)
    sd = {k: v.clone() for k, v in p.state_dict().items()}
    b.release()
    meta = json.load(open(os.path.join(home, "meta.json")))
    assert meta["sleep_route"] == "deposit" and meta["deposit_rank"] == BRAIN.DEPOSIT_RANK
    blob = torch.load(os.path.join(home, "cortex_adapters.pt"), weights_only=False)
    assert blob["deposit_rank"] == BRAIN.DEPOSIT_RANK and blob["deposit_mode"] == "deposit"
    b2 = _brain(home, cortex01)   # the saved route is adopted
    p2 = b2.cortex.plastic
    assert b2.sleep_route == "deposit" and b2.cortex.active
    sd2 = p2.state_dict()
    assert list(sd) == list(sd2) and all(torch.equal(sd[k], sd2[k]) for k in sd)
    assert _same(_fwd(p2, ids, st), out)
    assert not any(q.requires_grad for d in (p2.A_k, p2.B_k, p2.A_v, p2.B_v) for q in d.values())
    with torch.no_grad():   # the speaking path runs the deposit forward
        lg, _ = b2.cortex.forward(ids, [x.clone() for x in st])
    assert torch.equal(lg, out[0][-1])
    b2.release()
    with pytest.raises(ValueError):   # no mid-life route switch: a deposit home is not reopened as a bonus home
        BRAIN._ALLOW_TEST_ROUTES = True
        try:
            _brain(home, cortex01, sleep_route="deposit_bonus")
        finally:
            BRAIN._ALLOW_TEST_ROUTES = False


def test_brain_refusals(tmp_path, cortex01, monkeypatch):
    with pytest.raises(ValueError):
        _brain(str(tmp_path / "a"), cortex01, sleep_route="readout")
    with pytest.raises(ValueError):
        _brain(str(tmp_path / "b"), cortex01, sleep_route="deposit_bonus")      # test-only route, flag off
    for kw in ({"synapse_blocks": "night"}, {"uncoupled": "store"}, {"sleep_frame_bind": "mask"},
               {"sleep_hold": "msh"}, {"reply_hold": "sirh"}):
        with pytest.raises(ValueError, match="sleep_route"):
            _brain(str(tmp_path / "c"), cortex01, sleep_route="deposit", **kw)
    _ticks()
    home = str(tmp_path / "readout")
    b = _brain(home, cortex01)
    for t in TELL:
        b.hear(t)
    b.save()
    b.sleep()
    b.save()
    b.release()
    with pytest.raises(ValueError):   # a home that slept on the readout route refuses the deposit route
        _brain(home, cortex01, sleep_route="deposit")
    monkeypatch.setattr(BRAIN, "_ALLOW_TEST_ROUTES", True)
    b = _brain(str(tmp_path / "bonus"), cortex01, sleep_route="deposit_bonus")
    assert b._plastic().deposit_mode == "bonus"
    b.release()
    clock.set(None)


# ---------------------------------------------------------------- the Step-0 harness: gate logic on synthetic numbers
def _arm(Lq=1.0, R=0.6, R_my=0.6, R_chat=0.6, gkl=0.01, fk=None, person=None, echo=5):
    return {"Lq": Lq, "R": R, "R_my": R_my, "R_chat": R_chat, "generic_kl": gkl, "frame_keep_share": fk,
            "person": person, "echo": echo, "recall": 6, "Lopen": None, "Lopen_my": None, "Lopen_chat": None}


def _arms(**cds):
    base = {"Lq": 0.8, "R": 0.1, "R_my": 0.1, "R_chat": 0.1, "gkl": 0.011, "fk": 0.3,
            "person": {"share": 0.05, "pos_share": 0.1}}
    base.update(cds)
    return {"NS": _arm(Lq=0.0, R=None, R_my=None, R_chat=None, gkl=0.0), "FFN": _arm(),
            "CDS": _arm(**base), "DEPB": _arm(Lq=0.9, R=0.5), "DOSE": _arm(Lq=0.7, R=0.5, R_my=0.5)}


def test_harness_gates_and_classification():
    from brain.experiments import cds_step0 as H
    v, why, det = H.classify(_arms())
    assert v == "PASS" and det["gates"]["pass"] and det["echo_defined"]
    assert "does not close" in det["DEPB_report"]                                  # 0.5 / 0.6 >= 0.66
    assert H.classify(_arms(R=0.3))[0] == "FAIL"                                   # gate 1 (0.5 x FFN)
    a = _arms()
    a["DOSE"]["R"] = 0.2                                                           # gate 1 vs DOSE: 0.1 > 0.33 x 0.2
    assert H.classify(a)[0] == "FAIL" and H.classify(a)[2]["gates"]["1_R_vs_DOSE"] is False
    a = _arms()
    del a["DOSE"]
    assert H.classify(a)[2]["gates"]["1_R_vs_DOSE"] is None and H.classify(a)[0] == "UNDEFINED"   # cannot be read
    assert H.classify(_arms(gkl=0.0126))[0] == "FAIL"                              # gate 3 (> 1.25 x), with closure
    assert H.classify(_arms(R_my=0.4))[0] == "FAIL"                                # gate 4
    assert H.classify(_arms(fk=0.6))[0] == "FAIL"                                  # gate 5 with closure: not (b)
    assert H.classify(_arms(person={"share": 0.2, "pos_share": 0.1}))[0] == "STOP"  # (c) person tripwire
    assert H.classify(_arms(R_my=0.1, R_chat=0.5))[0] == "STOP"                    # (c) the My half alone closes
    assert H.classify(_arms(Lq=0.2))[0] == "UNDEFINED"                             # (a) < 0.25 x FFN
    assert H.classify(_arms(Lq=0.4))[0] == "EXPECTED-FAIL"                         # (a) < 0.5 with gate 1 passing
    assert H.classify(_arms(gkl=0.02, R=0.5, R_my=0.5, R_chat=0.5))[0] == "KILL"   # (d) damage, no closure
    v, why, _ = H.classify(_arms(R=0.5, R_my=0.5, R_chat=0.5, fk=0.7))             # (b) frame attachment
    assert v == "RESCUE" and "--rescue" in why[0]
    a = _arms(R=0.5, R_my=0.5, R_chat=0.5, fk=0.7)
    a["CDS-KP"] = _arm(Lq=0.8, R=0.1, R_my=0.1, R_chat=0.1, gkl=0.011, fk=0.3)
    assert H.classify(a)[0] == "PASS"
    a["CDS-KP"] = _arm(Lq=0.8, R=0.5, R_my=0.5, R_chat=0.5, gkl=0.011, fk=0.7)
    assert H.classify(a)[0] == "KILL"
    a = _arms()
    a["DEPB"]["R"] = 0.1
    assert "pathway" in H.classify(a)[2]["DEPB_report"]
    a = _arms()
    a["FFN"]["echo"] = 2
    assert not H.classify(a)[2]["echo_defined"]
    assert H.pooled_verdict(["PASS", "PASS"]) == "PASS"
    assert H.pooled_verdict(["PASS", "STOP"]) == "STOP"
    assert H.pooled_verdict(["EXPECTED-FAIL", "FAIL"]) == "FAIL"
    assert H.pooled_verdict(["PASS", "EXPECTED-FAIL"]) == "EXPECTED-FAIL"
    assert H.verdict_line("s7", "PASS", ["every gate"]).startswith("VERDICT s7: PASS")


def test_harness_undefined_reference_never_passes():
    from brain.experiments import cds_step0 as H
    # a DOSE with a near-zero Lq: R_DOSE = Lopen / Lq is huge; gate 1 vs DOSE is UNDEFINED, not True, and no PASS
    a = _arms()
    a["DOSE"] = _arm(Lq=0.01, R=40.0, R_my=40.0, R_chat=40.0)
    v, why, det = H.classify(a)
    assert det["gates"]["1_R_vs_DOSE"] is None and not det["gates"]["pass"] and v == "UNDEFINED"
    for lq in (0.0, -0.1):
        a["DOSE"] = _arm(Lq=lq, R=None, R_my=None, R_chat=None)
        assert H.classify(a)[0] == "UNDEFINED"
    a["DOSE"] = dict(_arm(), steps=0)                                              # k = 0: DOSE is NS
    assert H.classify(a)[2]["gates"]["1_R_vs_DOSE"] is None
    a["DOSE"] = _arm(Lq=0.2, R=0.5, R_my=0.5)                                      # exactly 0.25 x Lq_CDS: defined
    assert H.classify(a)[2]["gates"]["1_R_vs_DOSE"] is True
    # an FFN reference below the floor: gate 1 vs FFN is UNDEFINED too
    a = _arms()
    a["FFN"] = _arm(Lq=0.1)
    assert H.gates(a)["1_R_vs_FFN"] is None
    a["FFN"] = _arm(Lq=0.0, R=None, R_my=None, R_chat=None)
    assert H.classify(a)[0] == "UNDEFINED"
    # (a) branch: gate 1 vs FFN passes, DOSE undefined -> UNDEFINED (no longer EXPECTED-FAIL)
    a = _arms(Lq=0.4)
    a["DOSE"] = _arm(Lq=0.01, R=40.0)
    assert H.classify(a)[0] == "UNDEFINED"
    a = _arms(Lq=0.4)
    a["DOSE"]["R"] = 0.2                                                           # DOSE defined and gate 1 fails
    assert H.classify(a)[0] == "FAIL"


def test_harness_rescue_arm_tripwires():
    from brain.experiments import cds_step0 as H
    base = _arms(R=0.5, R_my=0.5, R_chat=0.5, fk=0.7)
    a = dict(base, **{"CDS-KP": _arm(Lq=0.8, R=0.1, R_my=0.1, R_chat=0.1, gkl=0.011, fk=0.3,
                                     person={"share": 0.9, "pos_share": 0.1})})
    v, why, _ = H.classify(a)
    assert v == "STOP" and "CDS-KP (c) person" in why[0]
    a["CDS-KP"] = _arm(Lq=0.8, R=0.1, R_my=0.1, R_chat=0.5, gkl=0.011, fk=0.3, person={"share": 0.05, "pos_share": 0.1})
    v, why, _ = H.classify(a)
    assert v == "STOP" and "My half" in why[0]
    a["CDS-KP"] = _arm(Lq=0.8, R=0.1, R_my=0.1, R_chat=0.1, gkl=0.011, fk=0.3, person={"share": 0.05, "pos_share": 0.1})
    assert H.classify(a)[0] == "PASS"
    a["CDS-KP"]["R"] = 0.1
    a["DOSE"] = _arm(Lq=0.01, R=40.0)                                              # rescue fails nothing, unreadable
    assert H.classify(a)[0] == "UNDEFINED"


def test_harness_echo_undefined_is_not_reported():
    from brain.experiments import cds_step0 as H
    a = _arms()
    a["FFN"]["echo"], a["CDS"]["echo"] = 2, 7
    rows = H.table(a)
    assert all("UNDEF/24" in r for r in rows[1:]) and "7/24" not in "".join(rows)
    assert "UNDEFINED" in H.echo_line(a)
    a["FFN"]["echo"] = 3
    assert "7/24" in "".join(H.table(a)) and "defined" in H.echo_line(a)


def test_harness_read_skips_undefined_echo(tmp_path, capsys):
    from brain.experiments import cds_step0 as H
    a = _arms()
    a["FFN"]["echo"] = 1
    json.dump({"seed": 7, "steps": 240, "arms": a, "dose": {"k": 100}}, open(tmp_path / "s7.json", "w"))
    H.main(["read", "--glob", str(tmp_path / "s*.json")])
    out = capsys.readouterr().out
    pooled = out.split("== pooled means over seeds")[1]
    assert " echo " not in pooled and "frame_keep_share" in pooled and "UNDEFINED" in out


def test_harness_dose_step_and_answers():
    from brain.experiments import cds_step0 as H
    ffn = [(5.0, 0.0), (4.0, 0.0), (3.0, 0.0), (2.0, 0.0)]
    cds = [(5.0, 0.0), (3.5, 0.0)]
    assert H.dose_step(ffn, cds, 1) == (2, 3.5)
    assert H.dose_step(ffn, cds, 2) == (2, 4.25)                                  # FFN trailing 5, 4.5, 3.5, 2.5
    assert H.dose_step(ffn, [(1.0, 0.0)], 1) == (None, 1.0)
    # only full windows: an easy first draw (losses[0], read at the pretrained parameters) cannot set k = 0
    easy = [(2.9, 0.0)] + [(3.4 - 0.02 * i, 0.0) for i in range(30)]
    slow = [(3.4 - 0.005 * i, 0.0) for i in range(30)]
    k, target = H.dose_step(easy, slow, 12)
    assert k is not None and k >= 11 and H.trailing(easy, 12)[k] <= target
    assert H.trailing(easy, 12)[0] <= target                                        # the old search would take k = 0
    qa = H.answers()
    assert len(qa) == 12 and qa[0] == ("What is my cat called?", "Pixel") and qa[9][1] == "peanut"


def test_harness_read_pools_seeds(tmp_path, capsys):
    from brain.experiments import cds_step0 as H
    for seed, arms in ((7, _arms()), (8, _arms(R=0.3))):
        json.dump({"seed": seed, "steps": 240, "arms": arms, "dose": {"k": 100}}, open(tmp_path / f"s{seed}.json", "w"))
    H.main(["read", "--glob", str(tmp_path / "s*.json"), "--out", str(tmp_path / "read.txt")])
    out = capsys.readouterr().out
    assert "VERDICT s7: PASS" in out and "VERDICT s8: FAIL" in out
    assert "VERDICT pooled (2 seeds; PASS needs every seed): FAIL" in out
    assert open(tmp_path / "read.txt").read().strip().endswith("['PASS', 'FAIL'])")
