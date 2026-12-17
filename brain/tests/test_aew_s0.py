# Capability: Lifelong learning
# Scope: AEW Step 0 harness (brain/experiments/aew_s0.py): the credit hook is a no-op when off (byte-identical night), the centred forward is the plain forward bit for bit, the A-path credit is zeroed along a competitor row, CAB removes the x_s A A^T k^T g term, SHUF is norm-matched and non-competitor, the fixed verdict branches, and no write to a source home
# Record: brain/research/2026-12-17-interference-design-round.md (sections 2 AEW and 3)
# Expected-fail: none (mechanics only; whether centred credit separates siblings at 1.5B is measured on the GPU, not here)
"""CPU only, no model weights: a random tiny RWKV-7-shaped PlasticCortex (test_jlens' shape) through the REAL
brain/sleep.py loop; the stub Brain of test_keep_bank for the disk-copy check; a word pipe for the world."""
import hashlib
import os
import subprocess
import sys
import types

import pytest
import torch

import brain.experiments.aew_s0 as A
import brain.sleep as sl
from brain.plastic_cortex import PlasticCortex
from brain.tests.test_brain_key_switch import KW, ROOT
from brain.tests.test_keep_bank import SampStub, small  # noqa: F401  (fixture)
from brain.tests.test_update_oracle_night import WordPipe

C, H, N, L, V, D, Fh = 8, 2, 4, 3, 41, 4, 16
TEXTS = ["User: My cat is called Pixel.\n\n", "User: My dog is called Bramble.\n\n",
         "User: I drive a red Volvo.\n\n", "User: I live in Norwich.\n\n"]
GEN = ["The weather was mild today.\n\n", "Bread is baked in an oven.\n\n"]


class TinyPipe:
    def encode(self, text):
        return [ord(c) % V for c in text]

    def decode(self, ids):
        return "".join(chr(i + 32) for i in ids)


def _tiny(seed=0):
    g = torch.Generator().manual_seed(seed)
    r = lambda *s: 0.3 * torch.randn(*s, generator=g, dtype=torch.float32)   # noqa: E731
    z = {"emb.weight": r(V, C), "ln_out.weight": 1 + r(C), "ln_out.bias": r(C), "head.weight": r(C, V)}
    for i in range(L):
        a, f, b = f"blocks.{i}.att.", f"blocks.{i}.ffn.", f"blocks.{i}."
        for k in ("x_r", "x_w", "x_k", "x_v", "x_a", "x_g", "a0", "w0", "v0", "k_k", "k_a", "r_k", "ln_x.bias"):
            z[a + k] = r(C)
        z[a + "ln_x.weight"] = 1 + r(C)
        for k in ("receptance.weight", "key.weight", "value.weight", "output.weight"):
            z[a + k] = r(C, C)
        for k in ("w", "a", "g", "v"):
            z[a + f"{k}1"], z[a + f"{k}2"] = r(C, D), r(D, C)
        z[f + "x_k"], z[f + "key.weight"], z[f + "value.weight"] = r(C), r(C, Fh), r(Fh, C)
        for n in ("ln1", "ln2"):
            z[b + n + ".weight"], z[b + n + ".bias"] = 1 + r(C), r(C)
    model = types.SimpleNamespace(z=z, n_head=H, head_size=N, n_embd=C, n_layer=L)
    torch.manual_seed(seed)
    p = PlasticCortex(types.SimpleNamespace(model=model, pipe=TinyPipe()), rank=2, dtype=torch.float32)
    with torch.no_grad():   # slept-like adapters: B != 0, so the A path carries credit
        for d in (p.B_k, p.B_v):
            for prm in d.values():
                prm.copy_(0.2 * torch.randn(prm.shape, generator=g))
    return p


def _base():
    return [torch.zeros(C), torch.zeros(H, N, N), torch.zeros(C)] * L


def _state(p):
    return {k: v.detach().clone() for k, v in p.state_dict().items()}


def _same(a, b):
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


def _sleep(p, steps=8):
    eps = [(t, 1.0 + 0.3 * k) for k, t in enumerate(TEXTS)]
    return sl.sleep(p, _base(), eps, GEN, steps=steps, lr=1e-2, kl_weight=1.0, seed=1)


def _bank(p):
    return A.build_bank(p, _base(), p.cortex.pipe, TEXTS, shuf_seed=7)


# ---------------------------------------------------------------- off = byte-identical, forward unchanged
def test_hook_off_night_is_byte_identical_and_uninstalls():
    p0 = _tiny()
    l0 = _sleep(p0)
    p1 = _tiny()
    bank = _bank(p1)
    assert _same(_state(p1), _state(_tiny()))           # the bank read writes nothing
    with A.CreditHook(p1, "off", bank["specs"]) as hook:
        l1 = _sleep(p1)
    assert l0 == l1 and _same(_state(p0), _state(p1))
    assert len(hook.draws) == 8                        # every replay forward matched a bank episode
    assert "forward" not in p1.__dict__ and "_cmix" not in p1.__dict__
    p2 = _tiny()
    l2 = _sleep(p2)                                     # after exit the class path is back
    assert l2 == l0


@pytest.mark.parametrize("mode", ["ca", "cab", "shuf"])
def test_centred_forward_is_the_plain_forward_bit_for_bit(mode):
    p = _tiny()
    bank = _bank(p)
    ids = p.cortex.pipe.encode(TEXTS[1])
    plain = p(ids, _base())[0]
    with A.CreditHook(p, mode, bank["specs"], bank["pools"], bank["shuf"][0]) as hook:
        cen = p(ids, _base())[0]
    assert torch.equal(plain, cen)
    assert hook.rec["centred_forwards"] == 1 and hook.rec["rows_projected"]["k"] > 0


def test_centred_night_draws_and_step0_loss_equal_off_and_adapters_move():
    p0, p1 = _tiny(), _tiny()
    bank = _bank(p1)
    with A.CreditHook(p0, "off", bank["specs"]) as h0:
        l0 = _sleep(p0)
    with A.CreditHook(p1, "cab", bank["specs"], bank["pools"]) as h1:
        l1 = _sleep(p1)
    assert h0.draws == h1.draws                         # the hook draws no RNG
    assert l0[0] == l1[0]                               # the forward and the loss are unchanged
    assert not _same(_state(p0), _state(p1))            # the credit changed the update


# ---------------------------------------------------------------- the algebra
def _one_competitor_spec(p, bank, ids, row):
    """Every position of ids at layer 0 gets ONE competitor (pool row `row`, w = 1); layers 1+ none."""
    T = len(ids)
    one = (torch.full((T, A.K_COMP), row, dtype=torch.long), torch.cat([torch.ones(T, 1), torch.zeros(T, A.K_COMP - 1)], 1))
    none = (torch.zeros(T, A.K_COMP, dtype=torch.long), torch.zeros(T, A.K_COMP))
    return {tuple(ids): {0: {"k": one, "v": one}, 1: {"k": none, "v": none}, 2: {"k": none, "v": none}}}


def _grads(p, mode, spec, pools, ids):
    p.zero_grad()
    if mode is None:
        p(ids, _base())[0].pow(2).sum().backward()
    else:
        with A.CreditHook(p, mode, spec, pools):
            p(ids, _base())[0].pow(2).sum().backward()
    return {f: getattr(p, f)["0"].grad.detach().clone() for f in ("A_k", "B_k", "A_v", "B_v")}


def test_projection_zeroes_the_A_credit_along_the_competitor_row():
    p = _tiny()
    bank = _bank(p)
    ids = p.cortex.pipe.encode(TEXTS[0])
    row = bank["flat"][(1, 10)]                          # a row of another episode
    spec = _one_competitor_spec(p, bank, ids, row)
    uk, uv = bank["pools"][0]["k"][row], bank["pools"][0]["v"][row]
    g0 = _grads(p, None, spec, bank["pools"], ids)
    for mode in ("ca", "cab"):
        g = _grads(p, mode, spec, bank["pools"], ids)
        for u, f in ((uk, "A_k"), (uv, "A_v")):
            plain = (u @ g0[f]).norm()
            assert plain > 1e-3
            assert (u @ g[f]).norm() <= 1e-5 * plain, (mode, f)
        assert not torch.allclose(g["A_k"], g0["A_k"])


def test_cab_removes_the_sibling_B_term_and_ca_does_not():
    p = _tiny()
    bank = _bank(p)
    ids = p.cortex.pipe.encode(TEXTS[0])
    row = bank["flat"][(1, 10)]
    spec = _one_competitor_spec(p, bank, ids, row)
    uk, uv = bank["pools"][0]["k"][row], bank["pools"][0]["v"][row]
    Ak, Av = p.A_k["0"].detach(), p.A_v["0"].detach()
    g0 = _grads(p, None, spec, bank["pools"], ids)
    gca = _grads(p, "ca", spec, bank["pools"], ids)
    gcab = _grads(p, "cab", spec, bank["pools"], ids)
    for u, Af, Bf in ((uk, Ak, "B_k"), (uv, Av, "B_v")):
        plain = ((u @ Af) @ g0[Bf]).norm()                 # x_s A A^T k^T g
        assert plain > 1e-3
        assert ((u @ Af) @ gca[Bf]).norm() > 0.1 * plain    # CA leaves it (B credit uncentred)
        assert ((u @ Af) @ gcab[Bf]).norm() <= 1e-5 * plain  # CAB removes it


def test_gs_basis_and_removed():
    U = torch.tensor([[[1.0, 0, 0], [1.0, 1.0, 0], [2.0, 2.0, 0]]])
    w = torch.tensor([[1.0, 0.5, 0.25]])
    Q, we = A.gs_basis(U, w)
    assert torch.allclose(Q[0, 0], torch.tensor([1.0, 0, 0])) and torch.allclose(Q[0, 1], torch.tensor([0, 1.0, 0]))
    assert we[0, 2] == 0 and torch.equal(Q[0, 2], torch.zeros(3))     # the dependent row is dropped
    x = torch.tensor([[3.0, 4.0, 5.0]])
    assert torch.allclose(A.removed(x, Q, we), torch.tensor([[3.0, 2.0, 0.0]]))


# ---------------------------------------------------------------- SHUF
def test_shuf_rows_are_non_competitors_of_other_episodes_and_norm_matched():
    p = _tiny()
    bank = _bank(p)
    flat_owner = {v: k for k, v in bank["flat"].items()}
    n_checked = 0
    for e, ep in enumerate(bank["eps"]):
        key = tuple(ep["ids"])
        for l in bank["layers"]:
            for path in ("k", "v"):
                idx, w = bank["specs"][key][l][path]
                for sh in bank["shuf"]:
                    sidx, sw = sh[key][l][path]
                    assert torch.equal(sw, w)
                    for t in range(ep["T"]):
                        n = int((w[t] > 0).sum())
                        comp = set(idx[t, :n].tolist())
                        rnd = set(sidx[t, :n].tolist())
                        assert not comp & rnd
                        assert all(flat_owner[r][0] != e for r in rnd | comp)
                        n_checked += n
    assert n_checked > 0
    assert bank["shuf"][0] is not bank["shuf"][1]
    # removed-credit norm per row equals CAB's (A and B paths), on a real forward's inputs
    key = tuple(bank["eps"][0]["ids"])
    x = bank["pools"][0]["k"][: bank["eps"][0]["T"]].clone()
    x = torch.cat([x, x[-1:]])[: bank["eps"][0]["T"]]
    Ak = p.A_k["0"].detach()
    hc = A.CreditHook(p, "cab", bank["specs"], bank["pools"])
    hs = A.CreditHook(p, "shuf", bank["specs"], bank["pools"], bank["shuf"][1])
    xc, zc = hc.credits(key, 0, "k", x, Ak)
    xs, zs = hs.credits(key, 0, "k", x, Ak)
    z = x @ Ak
    assert torch.allclose((x - xc).norm(dim=-1), (x - xs).norm(dim=-1), atol=1e-5)
    assert torch.allclose((z - zc).norm(dim=-1), (z - zs).norm(dim=-1), atol=1e-5)
    assert not torch.allclose(xc, xs)


def test_matched_leaves_zero_direction_rows():
    x = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    rr = torch.tensor([[0.5, 0.0], [0.0, 1.0]])
    rs = torch.tensor([[0.0, 2.0], [0.0, 0.0]])
    xc, nz = A.matched(x, rr, rs)
    assert torch.allclose(xc[0], torch.tensor([1.0, 1.5])) and torch.equal(xc[1], x[1]) and nz == 1


def test_sgd_swap_builds_sgd_once_and_restores():
    rec = {}
    prm = [torch.nn.Parameter(torch.ones(2))]
    orig = torch.optim.Adam
    with A.sgd_swap(0.3, rec):
        o = torch.optim.Adam(prm, lr=5e-4)
    assert isinstance(o, torch.optim.SGD) and o.param_groups[0]["lr"] == 0.3 and rec["calls"] == 1
    assert torch.optim.Adam is orig
    p = _tiny()
    with A.sgd_swap(0.05, rec):
        _sleep(p, steps=2)
    assert rec["calls"] == 2 and torch.optim.Adam is orig


# ---------------------------------------------------------------- verdicts (synthetic numbers)
def test_cal_verdict_branches():
    v = A.cal_verdict({"42": {"L": 0.10, "B": 0.05}, "43": {"L": 0.30, "B": 0.20}})
    assert v["verdict"] == "PASS" and v["eligible"] == ["42", "43"]
    v = A.cal_verdict({"42": {"L": 0.30, "B": 0.10}, "43": {"L": 0.24, "B": 0.20}})
    assert v["verdict"] == "VOID"
    v = A.cal_verdict({"42": {"L": 0.11, "B": 0.10}, "43": {"L": 0.26, "B": 0.20}})
    assert v["verdict"] == "PASS" and v["eligible"] == ["43"]
    assert A.cal_verdict({"42": {"L": 0.3, "B": 0.1}})["verdict"] == "INCOMPLETE"


def test_geometry_verdict_branches():
    go = {"42": {"sibling": [0.7, 0.6], "update": [0.2, 0.3, 0.5], "value_rows": 10, "value_rows_pos": 9},
          "43": {"sibling": [0.8], "update": [0.1, 0.2, 0.9], "value_rows": 10, "value_rows_pos": 8}}
    v = A.geometry_verdict(go)
    assert v["verdict"] == "GO" and v["checks"] == {"A-1": True, "A-2": True, "A-3": True}
    bad1 = {**go, "43": {**go["43"], "update": [0.85, 0.6, 0.9]}}
    v = A.geometry_verdict(bad1)
    assert v["verdict"] == "STOP-a" and "A-1" in v["failed"] and "A-2" in v["failed"]
    bad3 = {k: {**x, "value_rows_pos": 5} for k, x in go.items()}
    assert A.geometry_verdict(bad3)["failed"] == ["A-3"]
    und = {**go, "43": {**go["43"], "sibling": []}}
    assert A.geometry_verdict(und)["verdict"] == "UNDEFINED"


def _m(t, o, q):
    return {"transfer": t, "own_told": o, "own_q": q}


def test_mini_verdict_branches():
    U = _m(1.0, 2.0, 1.0)
    assert A.mini_verdict({"U": U, "CAB": _m(0.3, 1.6, 0.8), "SHUF": _m(0.9, 1.9, 1.0)})["verdict"] == "GO"
    v = A.mini_verdict({"U": U, "CAB": _m(0.9, 2.0, 1.0), "CAB-SGD": _m(0.2, 1.5, 0.75), "SHUF": _m(0.9, 2, 1),
                        "SHUF-SGD": _m(0.8, 2, 1), "U-SGD": U})
    assert v["verdict"] == "GO" and v["s0b_optimiser"] == "sgd"
    assert v["ratios"]["CAB-SGD"]["denominator"] == "U-SGD" and "vs_adam_U" in v["ratios"]["CAB-SGD"]
    assert A.mini_verdict({"U": U, "CAB": _m(0.3, 1.6, 0.8), "SHUF": _m(0.5, 1.9, 1.0)})["verdict"] == "KILL"
    assert A.mini_verdict({"U": U, "CAB": _m(0.3, 1.6, 0.5), "SHUF": _m(0.9, 2, 1)})["verdict"] == "STOP-capacity"
    assert A.mini_verdict({"U": U, "CAB": _m(0.6, 1.9, 1.0), "SHUF": _m(0.9, 2, 1)})["verdict"] == "STOP"
    assert A.mini_verdict({"U": U, "CAB": _m(0.3, 1.0, 0.9), "SHUF": _m(0.9, 2, 1)})["verdict"] == "STOP"   # OWN-T falls
    assert A.mini_verdict({"U": _m(-0.1, 2.0, 1.0), "CAB": _m(0.3, 1.6, 0.8)})["verdict"] == "UNDEFINED"
    assert A.mini_verdict({"U": U, "CAB": _m(0.3, 1.6, 0.8)})["verdict"] == "INCOMPLETE"
    assert A.mini_verdict({"CAB": _m(0.3, 1.6, 0.8)})["verdict"] == "INCOMPLETE"


def test_mini_verdict_sgd_arms_are_judged_against_u_sgd():
    U = _m(1.0, 2.0, 1.0)
    # the SGD optimiser alone halves transfer: CAB-SGD at 0.35 x Adam U is only 0.7 x U-SGD (no cut), and SHUF-SGD at
    # 0.5 x Adam U is 1.0 x U-SGD (no shrinkage). Against Adam U this would read GO-or-KILL from the optimiser alone.
    m = {"U": U, "CAB": _m(0.9, 2.0, 1.0), "SHUF": _m(0.9, 2, 1), "U-SGD": _m(0.5, 2.0, 1.0),
         "CAB-SGD": _m(0.35, 2.0, 1.0), "SHUF-SGD": _m(0.5, 2.0, 1.0)}
    v = A.mini_verdict(m)
    assert v["verdict"] == "STOP"
    r = v["ratios"]["CAB-SGD"]
    assert abs(r["transfer"] - 0.7) < 1e-9 and abs(r["vs_adam_U"]["transfer"] - 0.35) < 1e-9 and not r["M-1"]
    # a real separation under SGD with the SGD shrinkage control intact -> GO
    m2 = {**m, "CAB-SGD": _m(0.1, 1.8, 0.9)}
    assert A.mini_verdict(m2)["verdict"] == "GO"
    # no U-SGD -> the SGD pair is not judged (CAB alone decides)
    v3 = A.mini_verdict({k: x for k, x in m2.items() if k != "U-SGD"})
    assert v3["verdict"] == "STOP" and "CAB-SGD" not in v3["ratios"] and "U-SGD" in v3["notes"]["CAB-SGD"]
    # an unmatched SGD pick -> the SGD pair is not judged
    v4 = A.mini_verdict(m2, sgd_unmatched="off by 0.9")
    assert v4["verdict"] == "STOP" and "CAB-SGD" not in v4["ratios"]
    # U-SGD's own gain <= 0 -> not judged
    assert "CAB-SGD" not in A.mini_verdict({**m2, "U-SGD": _m(0.5, -0.1, 1.0)})["ratios"]


def test_mini_verdict_negative_transfer_is_not_a_cut():
    U = _m(1.0, 2.0, 1.0)
    v = A.mini_verdict({"U": U, "CAB": _m(-0.8, 1.9, 1.0), "SHUF": _m(0.9, 2, 1)})
    assert v["verdict"] == "STOP" and v["ratios"]["CAB"]["negative_transfer"] and not v["ratios"]["CAB"]["M-1"]
    v = A.mini_verdict({"U": U, "CAB": _m(-0.2, 1.9, 1.0), "SHUF": _m(0.9, 2, 1)})
    assert v["verdict"] == "GO" and v["ratios"]["CAB"]["negative_transfer"]


def test_mini_verdict_void_arm_is_void_not_stop():
    U = _m(1.0, 2.0, 1.0)
    m = {"U": U, "CAB": _m(1.0, 2.0, 1.0), "SHUF": _m(1.0, 2, 1)}   # a dead hook reads like U: would be STOP
    v = A.mini_verdict(m, void={"CAB": ["centred_forwards 0 != replay draws 30"]})
    assert v["verdict"] == "VOID" and "CAB" in v["void_arms"]
    assert A.mini_verdict(m, void={"CA": ["x"]})["verdict"] == "STOP"   # CA is diagnostic, not a verdict arm
    assert A.mini_verdict(m, void={"CAB": []})["verdict"] == "STOP"


def _eng(mode, n=30, cf=None, rk=100, rv=100, ak=1e-7, bk=1e-7, fk=0.3, fv=0.2):
    first = None if mode == "off" else {"a_kept": {"median": ak}, "b_kept": {"median": bk}}
    return {"steps_run": n, "n_draws": n, "centred_forwards": (0 if mode == "off" else n) if cf is None else cf,
            "rows_projected": {"k": rk, "v": rv}, "first": first,
            "removed_frac_sum": {"k": fk * rk, "v": fv * rv}}


def test_engagement_void():
    assert A.engagement_void(_eng("off"), "off", 30) == []
    assert A.engagement_void(_eng("off", n=0), "off", 30)
    assert A.engagement_void(_eng("cab"), "cab", 30) == []
    assert A.engagement_void(_eng("cab", cf=0), "cab", 30)                 # hook never matched a replay forward
    assert A.engagement_void(_eng("cab", rv=0), "cab", 30)                 # no v-path row projected
    assert A.engagement_void(_eng("cab", ak=1.0), "cab", 30)               # projection did not zero the competitor
    assert A.engagement_void(_eng("cab", bk=1.0), "cab", 30)
    assert A.engagement_void(_eng("ca", bk=1.0), "ca", 30) == []           # CA keeps B plain by design
    assert A.engagement_void(_eng("cab", n=29), "cab", 30)
    ref = _eng("cab")
    sh = _eng("shuf", ak=1.0, bk=1.0)                                      # SHUF does not zero the competitor
    assert A.engagement_void(sh, "shuf", 30, ref) == []
    assert A.engagement_void(_eng("shuf", fk=0.1), "shuf", 30, ref)        # removed norm far from CAB's
    assert A.engagement_void(sh, "shuf", 30, None)


def test_pick_sgd_lr():
    pk = A.pick_sgd_lr(1.0, {0.1: 0.2, 0.3: 0.9, 1.0: 3.0, 3.0: float("nan")})
    assert pk["lr"] == 0.3 and not pk["edge"]
    assert A.pick_sgd_lr(1.0, {0.1: -1.0, 0.3: None})["lr"] is None
    assert A.pick_sgd_lr(1.0, {0.1: 0.5, 0.3: 0.1})["edge"]
    assert pk["matched"] and A.sgd_unmatched_reason(pk) is None              # |log 0.9| < log(1/0.7)
    far = A.pick_sgd_lr(1.0, {0.1: 0.2, 0.3: 0.3})
    assert far["lr"] == 0.3 and far["edge"] and not far["matched"] and "edge" in A.sgd_unmatched_reason(far)
    assert A.sgd_unmatched_reason({"lr": None, "why": "none"}) == "none"


# ---------------------------------------------------------------- the world (derived, not hand-typed)
def test_world_items_values_frames_and_pairs():
    w = A.build_world(42)
    assert len(w["day2"]) == 6 and {"u_car", "u_job", "u_city"} <= set(w["day2"])
    assert set(w["day2"]) - {"u_car", "u_job", "u_city"} == set(w["draws"]["D"])
    assert {"pixel", "marguerite", "admin", "volvo", "u_city:old"} <= set(w["told"])
    assert set(w["identity"]) == {"dan", "nova"}
    assert A.value_phrases(w, "admin") == [" system administrator"]
    assert A.value_phrases(w, "u_car") == [" green Fiat"]
    assert A.frame(w, "volvo") == "You drive a" and A.frame(w, "marguerite") == "Your sister's name is"
    _, _, _, U = A._lazy()
    for u in w["ups"]:
        assert A.told_prefix(w, u.id) == U.told_context(u)
        assert A.frame(w, u.id) == U.ORACLE_DEV[u.id]["frame"]
    assert all(w["family"][p["a"]] == w["family"][p["b"]] for p in w["pairs"])   # never paired across families
    assert any(p["kind"] == "sibling" for p in w["pairs"])
    upd = [p for p in w["pairs"] if p["kind"] == "update"]
    assert {frozenset((p["a"], p["b"])) for p in upd} == {frozenset(("volvo", "u_car")), frozenset(("admin", "u_job")),
                                                         frozenset(("u_city:old", "u_city"))}
    for x in w["day2"]:
        assert w["old_of"].get(x) not in A.siblings(w, x) and x not in A.siblings(w, x)


def test_capture_rows_exclude_own_and_old_value_and_count_day1_values():
    w = A.build_world(43)
    pipe = WordPipe()
    rows = A.capture_rows(pipe, w)
    dec = lambda ts: {pipe.decode([t]) for t in ts}   # noqa: E731
    car = [r for r in rows if r["item"] == "u_car"]
    assert len(car) == 2 and all(r["text"].endswith("Assistant: You drive a") for r in car)
    o = dec(car[0]["others"])
    assert not o & {" green", " Fiat", " fiat", " red", " Volvo", " volvo"}
    assert {" Pixel", " system", " Dan", " Nova", " Norwich", " Marguerite"} <= o
    assert dec(car[0]["own"]) == {" green", " Fiat", " fiat"}
    kinds = {r["kind"] for r in rows}
    assert kinds == {"told", "identity", "d_frame"}
    df = [r for r in rows if r["kind"] == "d_frame"]
    assert len(df) == 2 * len(w["untold"]) and all(r["own"] is None for r in df)


def test_value_row_points_at_the_row_before_the_value():
    w = A.build_world(42)
    pipe = WordPipe()
    text = "User: My cat is called Pixel.\n\n"
    ids = pipe.encode(text)
    bank = {"eps": [{"text": text, "ids": ids, "T": len(ids)}]}
    e, t = A.value_row(pipe, w, "pixel", bank)
    assert e == 0 and pipe.decode([ids[t + 1]]) == " Pixel" and pipe.decode([ids[t]]) == " called"


# ---------------------------------------------------------------- disk: never write a source home
def _tree_hash(root):
    h = hashlib.sha256()
    for d, _, fs in sorted(os.walk(root)):
        for f in sorted(fs):
            p = os.path.join(d, f)
            h.update(os.path.relpath(p, root).encode())
            h.update(open(p, "rb").read())
    return h.hexdigest()


def test_brain_copy_never_writes_the_source_home(tmp_path, small):
    from brain.brain import Brain
    src = str(tmp_path / "home")
    b = Brain(src, cortex=SampStub(), **KW)
    for t in ("My cat is called Pixel.", "I drive a red Volvo."):
        b.hear(t)
    b.save()
    b.release()
    before = _tree_hash(src)
    work = str(tmp_path / "work" / "copy")
    kw = {k: v for k, v in KW.items() if k != "sleep_on_restart"}
    with A.brain_copy(src, work, SampStub(), kw, 1_800_000_000.0) as bc:
        assert bc.home == work and bc.pending()
        bc.sleep(steps=2)
        bc.save()
        assert os.path.isdir(work)
    assert not os.path.exists(work)
    assert _tree_hash(src) == before
    with pytest.raises(ValueError, match="overlaps"):
        A.check_disjoint(src, os.path.join(src, "x"))
    with pytest.raises(ValueError, match="overlaps"):
        A.check_disjoint(src, src)


def test_cli_help_and_parse():
    a = A.parse_args(["--stage", "cal", "--seeds", "42", "43"])
    assert a.seeds == [42, 43] and a.stage == "cal" and a.sgd_grid == A.SGD_GRID
    assert A.parse_args(["--seeds", "42,43"]).seeds == [42, 43]
    with pytest.raises(SystemExit):
        A.parse_args(["--n-shuf", "2"])
    r = subprocess.run([sys.executable, "-m", "brain.experiments.aew_s0", "--help"], cwd=ROOT, capture_output=True,
                       text=True, env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
    assert r.returncode == 0 and "--stage" in r.stdout and "--data-root" in r.stdout


# ---------------------------------------------------------------- end to end on a tiny lived life (CPU, no weights)
def _stub_plastic_of(self):
    """Brain._plastic for the stub cortex: a tiny RWKV-7-shaped PlasticCortex with the stub's state layout (2 layers,
    C 8, H 2, N 4) and its 128-symbol pipe, so the real _cmix (and the hook) runs inside Brain.sleep."""
    if self.cortex.plastic is None:
        g = torch.Generator().manual_seed(11)
        r = lambda *s: 0.3 * torch.randn(*s, generator=g, dtype=torch.float32)   # noqa: E731
        Vs, Ls = 128, 2
        z = {"emb.weight": r(Vs, C), "ln_out.weight": 1 + r(C), "ln_out.bias": r(C), "head.weight": r(C, Vs)}
        for i in range(Ls):
            a, f, b = f"blocks.{i}.att.", f"blocks.{i}.ffn.", f"blocks.{i}."
            for k in ("x_r", "x_w", "x_k", "x_v", "x_a", "x_g", "a0", "w0", "v0", "k_k", "k_a", "r_k", "ln_x.bias"):
                z[a + k] = r(C)
            z[a + "ln_x.weight"] = 1 + r(C)
            for k in ("receptance.weight", "key.weight", "value.weight", "output.weight"):
                z[a + k] = r(C, C)
            for k in ("w", "a", "g", "v"):
                z[a + f"{k}1"], z[a + f"{k}2"] = r(C, D), r(D, C)
            z[f + "x_k"], z[f + "key.weight"], z[f + "value.weight"] = r(C), r(C, Fh), r(Fh, C)
            for n in ("ln1", "ln2"):
                z[b + n + ".weight"], z[b + n + ".bias"] = 1 + r(C), r(C)
        model = types.SimpleNamespace(z=z, n_head=H, head_size=N, n_embd=C, n_layer=Ls)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self.sleep_seed)
            self.cortex.plastic = PlasticCortex(types.SimpleNamespace(model=model, pipe=self.raw_cortex.pipe),
                                                rank=self.adapter_rank, dtype=torch.float32)
    return self.cortex.plastic


def _live_tiny(root, seed, loss: bool):
    """pre_night2 / trunk homes of one tiny life (life_weekly's day 1 and 2 turns, the stub cortex)."""
    import shutil
    from brain.brain import Brain
    from brain.eval import life
    from brain.eval import life_weekly as LW
    from brain.eval import life_weekly_bank as WB
    bank = life.use_split("dev")
    ups = WB.updates("dev")
    dr = LW.draws(seed, bank)
    sched = LW.build_days(seed, "dev", bank, ups, dr)
    kw = {**KW, "sleep_seed": seed, **({"replay_priority": "loss"} if loss else {})}
    home = os.path.join(root, f"_live_{seed}_{int(loss)}")
    b = Brain(home, cortex=SampStub(), **kw)
    b.cortex.consolidated_on = False
    for t in sched[0]["turns"]:
        b.hear(t["text"])
    b.sleep()
    for t in sched[1]["turns"]:
        b.hear(t["text"])
    b.save()
    tag = "_lw_rp_loss" if loss else "_uon"
    if not loss:
        shutil.copytree(home, os.path.join(root, f"{tag}_s{seed}", "pre_night2"))
    b.sleep()
    b.save()
    b.release()
    shutil.copytree(home, os.path.join(root, f"{tag}_s{seed}", "trunk"))
    shutil.rmtree(home)


def test_end_to_end_all_stages_on_a_tiny_life(tmp_path, small, monkeypatch):
    import json
    from brain.brain import Brain
    monkeypatch.setattr(Brain, "_plastic", _stub_plastic_of)
    monkeypatch.setattr(A, "MINI_STEPS", 3)
    # the random tiny cortex may give no positive own-told gain; force the grid pick so the SGD arms run (the pure
    # picker is test_pick_sgd_lr)
    monkeypatch.setattr(A, "pick_sgd_lr", lambda own_u, grid: {"lr": 0.1, "grid": grid, "forced_by_test": True,
                                                               "matched": True, "log_mismatch": 0.0, "edge": False})
    root = str(tmp_path / "brain_data")
    for loss in (False, True):
        _live_tiny(root, 43, loss)
    hashes = {d: _tree_hash(os.path.join(root, d)) for d in os.listdir(root)}
    out, work = str(tmp_path / "out"), str(tmp_path / "work")
    bkw = json.dumps({k: v for k, v in KW.items() if k != "sleep_on_restart"})
    v = A.main(["--stage", "all", "--seeds", "43", "--data-root", root, "--work", work, "--out", out,
                "--sgd-grid", "0.1,1.0", "--no-gate", "--brain-kw", bkw, "--lw-json", "nope_{seed}.json"], cortex=SampStub(),
               log=lambda *x: None)
    assert set(v) == {"cal", "a", "aprime"}
    assert {d: _tree_hash(os.path.join(root, d)) for d in os.listdir(root)} == hashes   # sources untouched
    assert not os.path.exists(work)
    cal = json.load(open(os.path.join(out, "aew_s0_cal.json")))
    assert cal["verdict"]["verdict"] in ("PASS", "VOID", "UNDEFINED") and cal["engaged"]["homes_read"] == 2
    geo = json.load(open(os.path.join(out, "aew_s0_a.json")))
    assert geo["seeds"]["43"]["bank_stats"]["rows_with_comp"] > 0
    assert any(p["kind"] == "update" and p["a_val"] is not None for p in geo["seeds"]["43"]["pairs"])
    ap = json.load(open(os.path.join(out, "aew_s0_aprime.json")))
    m = ap["seeds"]["43"]["metrics"]
    assert {"U", "CA", "CAB", "U-SGD", "CAB-SGD", "SHUF", "SHUF-SGD", "SHUF-1", "SHUF-SGD-3"} <= set(m)
    assert all(m[k]["draws_equal_U"] for k in m if k not in ("SHUF", "SHUF-SGD"))
    assert all(m[k]["before_max_diff_vs_U"] == 0.0 for k in m if k not in ("SHUF", "SHUF-SGD"))   # fresh copies
    eng = ap["engaged"]["43"]
    assert eng["U"]["steps_run"] == 3 and eng["U"]["centred_forwards"] == 0 and eng["U"]["n_draws"] == 3
    assert eng["CAB"]["centred_forwards"] == 3 and eng["CAB"]["rows_projected"]["k"] > 0
    assert eng["CAB"]["a_resid_max"]["k"] < 1e-4 and eng["CAB"]["b_resid_max"]["k"] < 1e-4
    assert eng["CA"]["a_resid_max"]["k"] < 1e-4 and eng["CA"]["first_forward"]["b_kept"]["median"] > 0.99
    assert eng["CAB"]["first_forward"]["b_kept"]["max"] < 1e-3 and eng["CA"]["first_forward"]["kcA_term"]["max"] > 0
    assert eng["U-SGD"]["steps_run"] == 3 and eng["U-SGD"]["centred_forwards"] == 0 and eng["U-SGD"]["n_draws"] == 3
    assert ap["void_arms"] == {}, ap["void_arms"]                           # every arm engaged on the tiny life
    assert ap["sgd_pick"]["grid"] and ap["verdict"]["verdict"] in ("GO", "KILL", "STOP", "STOP-capacity", "UNDEFINED")
    assert abs(m["U"]["cos_update_vs_U"] - 1.0) < 1e-6
    for f in ("aew_s0_cal.md", "aew_s0_a.md", "aew_s0_aprime.md"):
        assert "**Verdict:" in open(os.path.join(out, f)).read()


def test_stage_all_stops_per_doc_after_cal_void_or_a_not_go(tmp_path, monkeypatch):
    calls = []
    cal = {"stage": "S0-cal", "seeds": {}, "verdict": {"verdict": "VOID", "rules": {}}, "engaged": {}}
    monkeypatch.setattr(A, "run_cal", lambda *a, **k: dict(cal))
    monkeypatch.setattr(A, "build_seed_bank", lambda *a, **k: calls.append("bank") or ({"stats": {}}, {}))
    monkeypatch.setattr(A, "run_a", lambda *a, **k: calls.append("a") or
                        {"stage": "S0a", "seeds": {}, "verdict": {"verdict": "STOP-a", "rules": {}}, "engaged": {}})
    monkeypatch.setattr(A, "run_aprime", lambda *a, **k: calls.append("aprime") or
                        {"stage": "S0a'", "seeds": {}, "verdict": {"verdict": "STOP", "rules": {}}, "engaged": {}})
    root = str(tmp_path / "bd")
    base = ["--seeds", "43", "--data-root", root, "--work", str(tmp_path / "w"), "--out", str(tmp_path / "o")]
    v = A.main(["--stage", "all", *base], cortex=object(), log=lambda *x: None)
    assert v["cal"] == "VOID" and v["a"].startswith("SKIPPED") and v["aprime"].startswith("SKIPPED") and calls == []
    cal["verdict"] = {"verdict": "PASS", "rules": {}}
    v = A.main(["--stage", "all", *base], cortex=object(), log=lambda *x: None)
    assert v["a"] == "STOP-a" and v["aprime"].startswith("SKIPPED") and "aprime" not in calls
    calls.clear()
    v = A.main(["--stage", "all", "--no-gate", *base], cortex=object(), log=lambda *x: None)
    assert v["aprime"] == "STOP" and "aprime" in calls
    calls.clear()
    v = A.main(["--stage", "aprime", *base], cortex=object(), log=lambda *x: None)   # a single stage is never gated
    assert v == {"aprime": "STOP"}


def test_geo_stage_is_report_only_and_reads_every_pair_kind(tmp_path, small, monkeypatch):
    import json
    from brain.brain import Brain
    monkeypatch.setattr(Brain, "_plastic", _stub_plastic_of)
    root = str(tmp_path / "brain_data")
    for loss in (False, True):
        _live_tiny(root, 43, loss)
    hashes = {d: _tree_hash(os.path.join(root, d)) for d in os.listdir(root)}
    out, work = str(tmp_path / "out"), str(tmp_path / "work")
    bkw = json.dumps({k: v for k, v in KW.items() if k != "sleep_on_restart"})
    v = A.main(["--stage", "geo", "--seeds", "43", "--data-root", root, "--work", work, "--out", out,
                "--brain-kw", bkw], cortex=SampStub(), log=lambda *x: None)
    assert v == {"geo": "REPORT-ONLY"}
    assert {d: _tree_hash(os.path.join(root, d)) for d in os.listdir(root)} == hashes
    g = json.load(open(os.path.join(out, "aew_s0_geo.json")))["seeds"]["43"]
    assert g["summary"]["unrelated"]["n"] > 0 and g["summary"]["update"]["n"] > 0
    for k in ("sibling", "update", "unrelated"):
        c = g["summary"][k]["cos_med"]
        assert c is None or -1.0 <= c <= 1.0
    assert "**Verdict: REPORT-ONLY**" in open(os.path.join(out, "aew_s0_geo.md")).read()
