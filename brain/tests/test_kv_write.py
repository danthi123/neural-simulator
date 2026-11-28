# Capability: Sleep consolidation
# Record: brain/research/2026-11-28-local-rule-research-round.md
# Expected-fail: none (plumbing on a tiny random cortex and synthetic records; no model weights)
"""Key-value write: the readable / injectable forward is PlasticCortex exactly, the closed-form write stores its
requests and spares the keep activity, the search is forward-only, monotone and counted, the night stays inside its
budget and lowers the target's loss, the shams are what they claim, the instrument equals autograd, and the registered
pick / verdict give the exact label with each clause, kill rule and engagement gate failing alone. The engine spec
renders, is DRAFT, and delegates."""
import itertools
import json
import math
import os
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from brain.experiments import kv_write as T
from brain.plastic_cortex import PlasticCortex
from brain.tests.test_source_tag import _Cortex

TEXT = "my cat is Pixel"
EPS = [("User: my cat is Pixel\n\n", 1.0), ("User: my dog is Bolt\n\n", 1.0), ("User: I live in Oslo\n\n", 1.0)]
GEN = ["User: hi\n\nAssistant: yo\n\n", "hello there, how are you"]
FACTS = [("my cat is Pixel", "What is my cat?", "pixel"), ("my dog is Bolt", "What is my dog?", "bolt"),
         ("I live in Oslo", "Where do I live?", "oslo")]


def _pc(noise=0.0, rank=4, layers=None):
    torch.manual_seed(1)
    p = PlasticCortex(_Cortex(), rank=rank, layers=layers)
    if noise:
        with torch.no_grad():
            for d in (p.B_k, p.B_v):
                for v in d.values():
                    v.normal_(0, noise)
    return p


def V(recs):
    """The registered six-seed mode: each seed's facts are a held-out draw."""
    return T.verdict(recs, facts="bank")


def _st(pc):
    return [s.float() for s in pc.zero_state()]


# ------------------------------------------------------------------ mechanism
def test_readable_forward_is_plastic_cortex_exactly_and_injection_reaches_the_output():
    pc = _pc(0.1)
    st, ids = _st(pc), pc.cortex.pipe.encode(TEXT)
    with torch.no_grad():
        ref = pc(ids, st)[0]
        kc = T.adopt_kv(pc)
        assert torch.equal(kc(ids, st)[0], ref)                               # hooks idle: the stock path
        lg, rec = T.read(kc, ids, st, want=True)
        assert torch.equal(lg, ref) and set(rec["h"]) == set(rec["res"]) == set(range(pc.L))
        assert rec["h"][0].shape == (len(ids), 16) and rec["res"][1].shape == (len(ids), pc.C)
        zero = {0: torch.zeros(len(ids), pc.C)}
        assert torch.equal(T.read(kc, ids, st, inj=zero)[0], ref)             # a zero injection changes nothing
        one = T._inj(0, torch.ones(1, pc.C), [2], len(ids))
        lg2 = T.read(kc, ids, st, inj=one)[0]
        assert torch.equal(lg2[:2], ref[:2]) and not torch.allclose(lg2[2:], ref[2:])   # causal: from position 2 on
        kc.enabled = False
        pc.enabled = False
        assert torch.equal(T.read(kc, ids, st, want=True)[0], pc(ids, st)[0])  # lesion path too
    assert kc.rec is None and kc.inj is None


def test_read_refuses_a_grad_enabled_night_forward():
    pc = T.adopt_kv(_pc())
    with pytest.raises(AssertionError, match="no_grad"):
        T.read(pc, pc.cortex.pipe.encode(TEXT), _st(pc))


def test_surprise_target_is_the_pretrained_argmax_and_window_rows():
    pc = T.adopt_kv(_pc(0.3))
    st, ids = _st(pc), pc.cortex.pipe.encode(TEXT)
    c = {"n": 0}
    pc.enabled = True
    tg, = T.surprise_targets(pc, st, [ids], 3, c)
    assert c["n"] == 1 and pc.enabled is True                                 # restored to what it was
    pc.enabled = False
    with torch.no_grad():
        lg = F.log_softmax(pc(ids, st)[0], -1)
    sur = {t: -float(lg[t - 1, ids[t]]) for t in range(1, len(ids))}
    order = sorted(sur, key=lambda t: -sur[t])
    assert [a for a, _ in tg] == order[:3] and tg[0][1] == pytest.approx(sur[order[0]], rel=1e-5)
    (a1, _), = T.surprise_targets(pc, st, [ids], 1)[0]
    assert a1 == order[0]
    only, = T.surprise_targets(pc, st, [ids], 2, allowed=[[order[-1], order[-2]]])
    assert {a for a, _ in only} == {order[-1], order[-2]}                     # targets come from the allowed tokens only
    assert T.window_rows(6, 4) == [2, 3, 4, 5] and T.window_rows(6, 1) == [5] and T.window_rows(2, 4) == [0, 1]
    assert T.union_rows([(6, 0.0), (4, 0.0)], 2) == [2, 3, 4, 5] and T.union_rows([(6, 0.0), (6, 0.0)], 1) == [5]


def test_heard_tokens_are_the_user_turn_only():
    pipe = _Cortex().pipe
    text = "User: my cat\n\nAssistant: ok"
    ids = pipe.encode(text)
    heard = T.heard_tokens(pipe, ids)
    assert heard and all(t < text.index("Assistant") for t in heard) and text.index("cat") in heard
    assert T.heard_tokens(pipe, pipe.encode("no label here")) == list(range(1, len("no label here")))


def test_target_agreement_counts_targets_inside_the_labelled_span():
    pipe = _Cortex().pipe
    texts = ["my cat is Pixel", "my dog is Bolt"]
    ids = [pipe.encode(t) for t in texts]
    px = texts[0].find("Pixel") + 2
    tg = [[(1, 2.0), (px, 1.0)], [(1, 1.0)]]
    assert T.target_agreement(pipe, texts, ids, tg, ["pixel", "bolt"]) == (1, 0)
    assert T.target_agreement(pipe, texts, ids, [[(px, 2.0), (1, 1.0)], [(1, 1.0)]], ["pixel", "bolt"]) == (1, 1)
    assert T.target_agreement(pipe, texts, ids, tg, [None, None]) == (0, 0)


def test_clamp_and_mix():
    U = torch.stack([torch.eye(3)[:2], 2 * torch.eye(3)[1:]])                 # (m=2, W=2, C=3)
    caps = torch.tensor([10.0, 0.5])
    rows = T.mix(torch.tensor([1.0, 0.5], dtype=torch.float64), U, caps)
    assert torch.allclose(rows[0], torch.tensor([1.0, 1.0, 0.0]))             # under its cap: untouched
    assert rows[1].norm().item() == pytest.approx(0.5) and rows[1, 0] == 0    # clamped down, direction kept


# ------------------------------------------------------------------ the closed-form write
def _kvdata(n=5, hid=40, C=6, nk=30, seed=0):
    g = torch.Generator().manual_seed(seed)
    K = torch.randn(n, hid, generator=g).abs()
    R = torch.randn(n, C, generator=g)
    Hk = (torch.randn(nk, 4, generator=g) @ torch.randn(4, hid, generator=g)).abs() + 1.0   # low-rank + a shared mean
    return K, R, Hk


def test_kv_solve_stores_the_requests_and_spares_the_keep_activity():
    K, R, Hk = _kvdata()
    A, B, info = T.kv_solve(K, R, Hk, eps=1e-3, shrink=1e-6, rank=8)
    assert A.shape == (40, 8) and B.shape == (8, 6) and info["n_keys"] == 5 and info["rank_used"] == 5
    assert torch.allclose(K @ A @ B, R, atol=1e-3) and info["request_fit"] > 0.999 and info["rank_energy"] == pytest.approx(1.0)
    keep_small = float((Hk @ A @ B).pow(2).mean())
    A2, B2, _ = T.kv_solve(K, R, Hk, eps=1e3, shrink=1e-6, rank=8)            # huge floor = no decorrelation
    assert torch.allclose(K @ A2 @ B2, R, atol=1e-3)
    assert keep_small < 0.2 * float((Hk @ A2 @ B2).pow(2).mean())             # the covariance protects the keep bank
    assert info["delta_norm"] == pytest.approx(float((A @ B).norm()), rel=1e-4)


def test_kv_solve_matches_the_primal_ridge_solution():
    K, R, Hk = _kvdata(seed=3)
    eps, shrink = 0.05, 0.2
    A, B, _ = T.kv_solve(K, R, Hk, eps=eps, shrink=shrink, rank=8)
    K6, R6, H6 = K.double(), R.double(), Hk.double()
    Cm = H6.T @ H6 / H6.shape[0]
    Cb = Cm + eps * torch.trace(Cm) / 40 * torch.eye(40, dtype=torch.float64)
    lam = shrink * float(torch.diagonal(K6 @ torch.linalg.solve(Cb, K6.T)).mean())
    primal = torch.linalg.solve(K6.T @ K6 + lam * Cb, K6.T @ R6)              # argmin |K d - R|^2 + lam tr(d' Cb d)
    assert torch.allclose((A @ B).double(), primal, atol=1e-5)


def test_kv_solve_shrink_averages_conflicting_requests_and_rank_cut_reports_energy():
    K, R, Hk = _kvdata(n=6)
    K[1] = K[0]                                                               # the same key asked for two values
    A, B, _ = T.kv_solve(K, R, Hk, eps=0.1, shrink=0.1, rank=8)
    got = (K[:1] @ A @ B)[0]
    assert torch.isfinite(A).all() and (got - (R[0] + R[1]) / 2).norm() < 0.2 * (R[0] - R[1]).norm()
    A3, B3, info = T.kv_solve(K, R, Hk, eps=0.1, shrink=0.1, rank=2)          # 5 distinct memories into 2 rank units
    assert A3.shape == (40, 2) and 0 < info["rank_energy"] < 1 and info["rank_used"] == 2
    Az, Bz, iz = T.kv_solve(K, torch.zeros_like(R), Hk, eps=0.1, shrink=0.1, rank=4)
    assert float((Az @ Bz).abs().sum()) == 0 and iz["rank_energy"] == 1.0 and iz["rank_used"] == 0


# ------------------------------------------------------------------ the search
def test_zo_search_is_monotone_counted_and_finds_the_quadratic_minimum():
    target = torch.tensor([1.0, -2.0, 0.5, 0.0, 3.0], dtype=torch.float64)
    calls = {"n": 0}

    def loss(a):
        calls["n"] += 1
        return float(((a - target) ** 2).sum())

    a, cur, trace = T.zo_search(loss, 5, iters=40, n_dir=4, sigma=0.1, gen=torch.Generator().manual_seed(0))
    assert calls["n"] == T.search_cost(40, 4) == 1 + 40 * (8 + 3)
    assert all(y <= x for x, y in zip(trace, trace[1:])) and trace[0] == pytest.approx(float((target ** 2).sum()))
    assert cur < 0.05 * trace[0] and cur == pytest.approx(float(((a - target) ** 2).sum()))
    a0, c0, t0 = T.zo_search(lambda al: 1.0, 3, iters=3, n_dir=2, sigma=0.1, gen=torch.Generator().manual_seed(0))
    assert float(a0.abs().sum()) == 0 and c0 == 1.0 and t0 == [1.0] * 4       # a flat loss never moves alpha
    an, cn, _ = T.zo_search(lambda al: float("nan") if float(al.abs().sum()) else 2.0, 3, iters=2, n_dir=2, sigma=0.1,
                            gen=torch.Generator().manual_seed(0))
    assert float(an.abs().sum()) == 0 and cn == 2.0                           # non-finite probes are never accepted
    a1, c1, t1 = T.zo_search(loss, 5, iters=0, n_dir=4, sigma=0.1, gen=torch.Generator().manual_seed(0), alpha0=target)
    assert c1 == 0.0 and torch.equal(a1, target) and t1 == [0.0]              # starts where it is told to


def test_scan_start_picks_the_best_single_candidate():
    w = torch.tensor([3.0, -1.0, 0.5], dtype=torch.float64)
    a, v = T.scan_start(lambda al: float((al * w).sum()), 3)
    assert a.tolist() == [0.0, 1.0, 0.0] and v == -1.0
    a, v = T.scan_start(lambda al: float("nan"), 3)
    assert a.tolist() == [0.0, 0.0, 0.0] and v == float("inf")


def test_plan_iters_fits_the_budget():
    it, over = T.plan_iters(30720, 12, 3, 3, 8, n_scan=12 * 27)
    assert it == 44 and over == 12 * 5 + 3 * (48 + 3) + 324
    cost = lambda i: over + 12 * 3 * (1 + T.search_cost(i, 8))                # + the "no value" check per search
    assert cost(it) <= 30720 < cost(it + 1)
    assert T.plan_iters(10, 12, 3, 3, 8)[0] == 0
    assert T.BUDGET_MULT == 64 and T.CARRIER_01B == (0, 4, 5) and T.MAX_ITERS == 12 and T.RANK == 48
    assert 324 + 213 + 36 * (1 + T.search_cost(T.MAX_ITERS, 8)) == 8817       # a registered night: about 9000 forwards


# ------------------------------------------------------------------ the instrument
def test_instrument_equals_the_autograd_gradient_through_the_value_path():
    pc = _pc()
    st = _st(pc)
    with torch.no_grad():
        for s in pc.B_v:
            pc.B_v[s].zero_()
    kc = T.adopt_kv(pc)
    ids = [pc.cortex.pipe.encode(t) for t, _ in EPS]
    tg = T.surprise_targets(kc, st, ids, 2)
    inst = T.credit_instrument(kc, st, ids, tg, [0, 1])
    with torch.enable_grad():
        full = sum(F.cross_entropy(pc(i, st)[0][:-1], torch.tensor(i[1:])) for i in ids) / len(ids)
        ans = sum(T._nll(pc(i, st)[0], i, t) for i, t in zip(ids, tg)) / len(ids)
        gf = torch.autograd.grad(full, [pc.B_v["0"], pc.B_v["1"]])
        ga = torch.autograd.grad(ans, [pc.B_v["0"], pc.B_v["1"]])
    for L, f_, a_ in zip((0, 1), gf, ga):                                     # dL/dB = (H A)^T D at B = 0
        HA = inst[L]["H"] @ pc.A_v[str(L)].detach().double()
        assert torch.allclose(HA.T @ inst[L]["full"], f_.double(), atol=1e-6), L
        assert torch.allclose(HA.T @ inst[L]["ans"], a_.double(), atol=1e-6), L
    assert all(p.grad is None for p in pc.parameters())


def test_write_cos_is_one_for_the_descent_direction_and_minus_one_for_ascent():
    pc = _pc(rank=8)                                                          # rank 8 = C: the write can be exact
    st = _st(pc)
    kc = T.adopt_kv(pc)
    ids = [pc.cortex.pipe.encode(t) for t, _ in EPS]
    with torch.no_grad():
        for s in pc.B_v:
            pc.A_v[s].zero_()
            pc.B_v[s].zero_()
    tg = T.surprise_targets(kc, st, ids, 2)
    inst = T.credit_instrument(kc, st, ids, tg, [0, 1])
    z = T.write_cos(kc, inst, [0, 1], "ans")
    assert z["w"] == 0.0 and z["o"] == 0.0                                    # nothing written
    for sign in (1.0, -1.0):
        for L in (0, 1):
            G = inst[L]["H"].T @ inst[L]["ans"]
            U, sv, Vh = torch.linalg.svd(-sign * G, full_matrices=False)
            T.set_write(pc, L, (U * sv).float(), Vh.float())
        c = T.write_cos(kc, inst, [0, 1], "ans")
        assert c["w"] == pytest.approx(sign, abs=1e-4) and c["w_layers"]["0"] == pytest.approx(sign, abs=1e-4)
        assert sign * c["o"] > 0 and set(c["o_layers"]) == {"0", "1"}         # the same sign in output space
    for L in (0, 1):                                                          # a write that makes H delta = -D exactly
        H, D = inst[L]["H"], inst[L]["ans"]
        U, sv, Vh = torch.linalg.svd(torch.linalg.pinv(H) @ (-D), full_matrices=False)
        T.set_write(pc, L, (U * sv).float(), Vh.float())
    c = T.write_cos(kc, inst, [0, 1], "ans")
    assert c["o"] > 0.5 and c["o"] >= c["w"]


# ------------------------------------------------------------------ the night
def _night(value="search", pairing="true", keys="own", window=2, steps=4, seed=0, **kw):
    pc = _pc(layers=[0, 1])
    info = {}
    T.kv_night(pc, _st(pc), EPS, GEN, layers=[0, 1], window=window, value=value, eps=0.1, shrink=0.1, grad_steps=steps,
               seed=seed, pairing=pairing, keys=keys, labels=["pixel", "bolt", "oslo"], info=info, **kw)
    return pc, info


@pytest.mark.parametrize("value", ["context", "search"])
def test_night_is_forward_only_inside_its_budget_and_records_engagement(value):
    pc, e = _night(value)
    assert all(p.grad is None for p in pc.parameters()) and e["backwards"] == 0 and e["night_grad_free"] is True
    assert e["instrument_backwards"] == 2 * 3                                 # the instrument's backprops, counted apart
    assert e["sham_value_dist"] == 0.0 and e["sham_key_dist"] == 0.0 and e["value_pad_rows"] == 0   # not a sham
    assert math.isfinite(e["key_novelty"]) and math.isfinite(e["request_fit"])
    assert e["budget"] == 64 * 2 * 4 == 512 and 0 < e["forwards_used"] <= e["budget"]
    assert e["kind"] == "kv" and e["value"] == value and e["layers"] == [0, 1] and e["rank"] == 4 and e["n_facts"] == 3
    assert e["pairing"] == "true" and e["keys"] == "own" and e["n_fixed"] == 3 and e["own_keep"] is True
    assert e["n_targets"] == 3 and e["n_items"] == 9 and all(len(t) == 3 for t in e["targets"])
    assert all(a < 30 for t in e["targets"] for a in t)    # heard tokens only
    assert len(e["per_layer"]) == 2 and [p["layer"] for p in e["per_layer"]] == [0, 1]
    assert e["per_layer"][0]["n_candidates"] == 2 and e["per_layer"][1]["n_candidates"] == 1
    n_keys = sum(len(T.union_rows([(a, 0) for a in t], 2)) for t in e["targets"])
    n_tok = sum(len(t) for t, _ in EPS)
    assert e["per_layer"][0]["n_keys"] == n_keys                              # the union of the targets' windows
    assert e["per_layer"][0]["keep_tokens"] == sum(len(g) for g in GEN) + n_tok - n_keys   # + the tellings' other positions
    for k in ("ans_nll_start", "ans_nll_end", "replay_start", "replay_end", "cos_grad_answer", "cos_grad_full",
              "cos_out_answer", "cos_out_full", "cos_value", "tell_top1_frac", "target_agree_frac", "target_surprisal"):
        assert math.isfinite(e[k]), k
    assert pc.adapter_norm() > 0 and float(pc.B_k["0"].abs().sum()) == 0      # value path written, key path untouched
    if value == "search":
        assert 1 <= e["search_iters"] <= T.MAX_ITERS and len(e["per_layer"][0]["alpha_abs_mean"]) == 2
        assert e["forwards_used"] > 200                                       # the search is what costs
        sr = e["per_layer"][0]["search"]
        assert len(sr) == 3 and e["search_cells"] == 6 and 0 <= e["search_improved"] <= 6
        for c in sr:                                                          # the scan and the search are told apart
            assert c["final_nll"] <= c["start_nll"] <= c["zero_nll"] and c["start_nll"] <= max(c["scan_nll"], c["zero_nll"])
            assert len(c["alpha"]) == 2 and (c["accepted"] > 0) == (c["final_nll"] < c["start_nll"])
    else:
        assert e["search_iters"] == 0 and e["forwards_used"] < 100 and e["search_cells"] == 0
        assert "search" not in e["per_layer"][0]
    pc2, e2 = _night(value)
    assert e2["ans_nll_end"] == e["ans_nll_end"] and e2["forwards_used"] == e["forwards_used"]   # seeded


def test_night_starts_pretrained_and_the_search_value_lowers_the_target_loss():
    pc, e = _night("search", steps=40)
    assert e["search_iters"] == T.MAX_ITERS                                   # the cap, not the budget, ends the search
    assert e["ans_nll_end"] < e["ans_nll_start"]                              # the write stores (toward) the targets
    assert e["search_improved"] >= 1 and T._kv_engaged({**e, "target_agree_frac": 1.0}, pc.adapter_norm())
    assert e["cos_out_answer"] > 0 and e["cos_value"] > 0                     # and points down the target loss
    lay = e["per_layer"][0]
    assert lay["inj_nll"] < e["ans_nll_start"]                                # the chosen value helps when injected
    _, e0 = _night("search", steps=40, own_keep=False)
    assert e0["per_layer"][0]["keep_tokens"] == sum(len(g) for g in GEN)      # the switch: keep bank only
    pc.enabled = False
    st, ids = _st(pc), pc.cortex.pipe.encode(EPS[0][0])
    with torch.no_grad():
        off = pc(ids, st)[0]
    pc.enabled = True
    with torch.no_grad():
        assert not torch.allclose(pc(ids, st)[0], off)


def test_shams_are_what_they_claim():
    _, e = _night("context")
    pc_s, es = _night("context", pairing="deranged")
    pc_r, er = _night("context", keys="random_tokens")
    assert es["pairing"] == "deranged" and es["n_fixed"] == 0 and es["keys"] == "own"
    assert er["keys"] == "random_tokens" and er["pairing"] == "true" and er["n_fixed"] == 3
    assert pc_s.adapter_norm() > 0 and pc_r.adapter_norm() > 0
    assert es["ans_nll_end"] != e["ans_nll_end"] and er["ans_nll_end"] != e["ans_nll_end"]
    assert er["per_layer"][0]["request_norm"] == pytest.approx(e["per_layer"][0]["request_norm"], rel=1e-5)   # same values
    assert es["per_layer"][0]["request_norm"] > 0
    # the OBSERVED effect of each sham, not its label
    assert es["sham_value_dist"] > 0 and es["sham_key_dist"] == 0.0 and all(p["sham_value_dist"] > 0 for p in es["per_layer"])
    assert er["sham_key_dist"] > 0 and er["sham_value_dist"] == 0.0
    assert es["value_pad_rows"] >= 0 and er["value_pad_rows"] == 0
    for x in (es, er):                                                        # each sham reports its own fit, as kv does
        assert math.isfinite(x["key_novelty"]) and math.isfinite(x["request_fit"]) and x["backwards"] == 0
    assert es["per_layer"][0]["n_keys"] == e["per_layer"][0]["n_keys"] == er["per_layer"][0]["n_keys"]


def test_shuffled_values_fill_every_key_row_and_count_the_repeats(monkeypatch):
    # a derangement that hands a 1-row source to a wider window: no key may be left with a zero request
    seen = {}
    orig = T.kv_solve

    def spy(K, R, Hk, **kw):
        seen.setdefault("R", []).append(R.clone())
        return orig(K, R, Hk, **kw)

    monkeypatch.setattr(T, "kv_solve", spy)
    orig_union, calls = T.union_rows, []

    def uneven(tg, w):                                                        # the first telling gets one eligible row
        calls.append(1)
        rows = orig_union(tg, w)
        return rows[-1:] if len(calls) == 1 else rows

    monkeypatch.setattr(T, "union_rows", uneven)
    _, es = _night("context", pairing="deranged", window=3)
    assert es["value_pad_rows"] > 0
    assert all(float(r.norm()) > 0 for R in seen["R"] for r in R)


def test_grad_value_arm_uses_backprop_and_says_so():
    pc, e = _night("grad")
    assert e["value"] == "grad" and e["backwards"] == 3 * 2 * T.GV_STEPS and e["search_iters"] == 0
    assert e["instrument_backwards"] == 6 and e["search_cells"] == 0
    assert e["cos_value"] > 0                                                 # a backprop value follows the descent direction
    assert e["per_layer"][0]["inj_nll"] < e["ans_nll_start"]
    assert not T._kv_engaged({**e, "budget_mult": 64}, 1.0)                   # a backward pass can never count as kv


def test_night_refuses_layers_outside_the_adapted_ones():
    pc = _pc(layers=[0])
    with pytest.raises(ValueError, match="layers"):
        T.kv_night(pc, _st(pc), EPS, GEN, layers=[0, 1])
    with pytest.raises(ValueError, match="layers"):
        T.kv_night(pc, _st(pc), EPS, GEN, layers=[5])


def test_guard():
    with pytest.raises(SystemExit):
        T.guard({})
    T.guard({"POOL_NODE": "1"})
    T.guard({"BRAIN_ALLOW_W3090": "1"})


# ------------------------------------------------------------------ registered rules
def _eng_kv(pairing="true", keys="own", start=9.0, end=1.0, top=1.0, used=20000, agree=1.0, fixed=None, back=0):
    return {"kind": "kv", "pairing": pairing, "keys": keys, "ans_nll_start": start, "ans_nll_end": end,
            "tell_top1_frac": top, "budget": 30720, "budget_mult": 64, "grad_forwards": 480, "forwards_used": used,
            "target_agree_frac": agree, "n_fixed": (0 if pairing == "deranged" else 12) if fixed is None else fixed,
            "backwards": back, "value": "grad" if back else "search", "night_grad_free": True, "search_improved": 5,
            "search_cells": 36, "sham_value_dist": 0.9 if pairing == "deranged" else 0.0,
            "sham_key_dist": 0.6 if keys == "random_tokens" else 0.0, "cos_grad_answer": 0.4, "cos_grad_full": 0.2, "cos_out_answer": 0.5, "cos_out_full": 0.3,
            "cos_value": 0.2, "replay_start": 3.0, "replay_end": 2.0}


def _arm(recall, g=0.03, h=0.04, false=1, norm=1.0, eng=None, lp=-5.0):
    return {"recall": recall, "false_recall": false, "generic_kl": g, "heldout_kl": h, "adapter_norm": norm,
            "answer_logprob": lp, "answer_log10_rank": 1.0, "answer_top10": 3, "engagement": eng or {}}


def _go():
    S = T.SEEDS
    return {"no_sleep": {s: _arm(1, g=0.0, h=0.0, norm=0.0, eng={"kind": "none"}) for s in S},
            "gradient": {s: _arm(6, eng={"loss_start": 3.0, "loss_end": 0.2}) for s in S},
            "kv": {s: _arm(4, eng=_eng_kv()) for s in S},
            "kv_shuf_value": {s: _arm(1, eng=_eng_kv("deranged", end=9.5)) for s in S},
            "kv_rand_key": {s: _arm(1, eng=_eng_kv(keys="random_tokens", end=8.9)) for s in S},
            "kv_grad_value": {s: _arm(5, eng=_eng_kv(back=900)) for s in S}}


def _set(recs, arm, seeds=T.SEEDS, **kw):
    for s in seeds:
        for k, v in kw.items():
            if k == "eng":
                recs[arm][s]["engagement"].update(v)
            else:
                recs[arm][s][k] = v
    return recs


def test_verdict_go_baseline():
    v = V(_go())
    assert v["verdict"] == "GO-KV" and v["bar"] == 3.0 and all(v["clauses"].values())
    assert v["kv_beats_shuf_value"] == 6 and v["engagement"] == {"core": [], "controls": [], "report": []}
    assert v["instrument"]["cos_grad_answer"] == pytest.approx(0.4) and v["means"]["kv"]["recall"] == 4


def test_same_facts_pass_is_labelled_and_does_not_count():
    v = T.verdict(_go())                                                      # default: the fixed dev facts
    assert v["verdict"] == "GO-KV-SAMEFACTS" and v["facts"] == "fixed" and all(v["clauses"].values())
    assert V(_go())["facts"] == "bank" and V(_go())["observed"]["kv_shuf_value"]["sham_value_dist"] == pytest.approx(0.9)
    assert T.combine("GO-KV-SAMEFACTS", "GO-KV") == T.combine("GO-KV-SAMEFACTS", "GO-KV-SAMEFACTS") == "UNDEFINED"
    assert T.verdict(_set(_go(), "kv", recall=1))["verdict"] == "NEGATIVE"    # a negative is a negative on either
    with pytest.raises(ValueError):
        T.verdict(_go(), facts="other")


def test_context_value_needs_no_search_but_search_does():
    e = _eng_kv()
    assert T._kv_engaged(e, 1.0) and T._kv_engaged({**e, "value": "context", "search_improved": 0}, 1.0)
    assert not T._kv_engaged({**e, "search_improved": 0}, 1.0) and not T._kv_engaged({**e, "night_grad_free": None}, 1.0)


def test_form_gate():
    g = lambda recall, **e: {"recall": recall, "adapter_norm": 1.0, "engagement": {**_eng_kv(back=900), **e}}
    assert T.form_gate(REF, [g(1), g(3)])["verdict"] == "PROCEED"             # bar 2.5: one backprop-value cell reaches it
    f = T.form_gate(REF, [g(1), g(2)])
    assert f["verdict"] == "FORM-LIMIT-DEV" and f["floor"] == 2.5 and f["best_gv_recall"] == 2
    assert T.form_gate(REF, [])["verdict"] == "UNDEFINED-DEV"
    assert T.form_gate(REF, [g(5), g(5, ans_nll_end=9.5)])["verdict"] == "UNDEFINED-DEV"      # a dead reader reads nothing
    assert T.form_gate(REF, [{**g(5), "adapter_norm": 0.0}])["verdict"] == "UNDEFINED-DEV"
    assert T.form_gate({**REF, "gradient": {**REF["gradient"], "recall": 1}}, [g(5)])["verdict"] == "UNDEFINED-DEV"
    assert T.combine("FORM-LIMIT-DEV", "GO-KV") == "GO-KV-PARTIAL" and T.combine("FORM-LIMIT-DEV", "NEGATIVE") == "NEGATIVE"


def test_draw_facts_is_seeded_held_out_and_the_same_for_every_arm():
    from brain.experiments.facts import FACTS as DEV
    from brain.experiments.facts_bank import FACTS48
    dev_keys = {k for _, _, k in DEV}
    assert {r[4][0] for r in FACTS48[:T.N_DEV_FACTS]} == dev_keys            # the first 12 bank rows ARE the dev facts
    draws = {s: T.draw_facts(s, FACTS48) for s in T.SEEDS}
    for s, rows in draws.items():
        assert len(rows) == 12 and len({r[0] for r in rows}) == 12
        assert not {k for r in rows for k in r[4]} & dev_keys                 # no dev fact is ever a verdict fact
        assert T.draw_facts(s, FACTS48) == rows                               # seeded: every arm gets this draw
        assert all(k in st.lower() and k in r[4] for (st, _, k), r in zip(T.fact_triples(rows), rows))
    assert len({tuple(r[0] for r in rows) for rows in draws.values()}) == 6   # six different fact sets
    with pytest.raises(ValueError):
        T.draw_facts(42, FACTS48[:20])


@pytest.mark.parametrize("name, edit, want", [
    ("a", lambda r: _set(r, "kv", recall=2), "NEGATIVE"),
    ("c_generic", lambda r: _set(r, "kv", generic_kl=0.05), "NEGATIVE"),
    ("c_heldout", lambda r: _set(r, "kv", heldout_kl=0.06), "NEGATIVE"),
    ("c_night", lambda r: _set(_set(r, "gradient", generic_kl=1.0), "kv", seeds=(42,), generic_kl=1.2), "NEGATIVE"),
    ("e", lambda r: _set(r, "kv", false_recall=3), "NEGATIVE"),
    ("b_shuf_value", lambda r: _set(r, "kv_shuf_value", seeds=(42, 43), recall=4), "NEGATIVE"),
    ("b_rand_key", lambda r: _set(r, "kv_rand_key", recall=3), "NEGATIVE"),
    ("kill_top1", lambda r: _set(r, "kv", eng={"tell_top1_frac": 0.4}), "KILL"),
])
def test_each_clause_failing_alone_gives_the_exact_verdict(name, edit, want):
    v = V(edit(_go()))
    assert v["verdict"] == want, v
    assert [k for k, ok in v["clauses"].items() if not ok] == [name]


@pytest.mark.parametrize("name, edit", [
    ("no_sleep moved", lambda r: _set(r, "no_sleep", seeds=(42,), adapter_norm=0.1)),
    ("gradient flat", lambda r: _set(r, "gradient", seeds=(43,), eng={"loss_end": 3.5})),
    ("kv zero norm", lambda r: _set(r, "kv", seeds=(44,), adapter_norm=0.0)),
    ("kv target loss up", lambda r: _set(r, "kv", seeds=(44,), eng={"ans_nll_end": 9.5})),
    ("kv over budget", lambda r: _set(r, "kv", seeds=(100,), eng={"forwards_used": 30721})),
    ("kv wrong budget", lambda r: _set(r, "kv", seeds=(100,), eng={"budget": 14400, "budget_mult": 30})),
    ("kv backprop", lambda r: _set(r, "kv", seeds=(101,), eng={"backwards": 1})),
    ("kv sham pairing", lambda r: _set(r, "kv", seeds=(101,), eng={"pairing": "deranged"})),
    ("kv sham keys", lambda r: _set(r, "kv", seeds=(101,), eng={"keys": "random_tokens"})),
    ("kv target rule misses", lambda r: _set(r, "kv", seeds=(102,), eng={"target_agree_frac": 0.75})),
    ("shuf small", lambda r: _set(r, "kv_shuf_value", seeds=(42,), adapter_norm=0.4)),
    ("shuf not deranged", lambda r: _set(r, "kv_shuf_value", seeds=(42,), eng={"n_fixed": 1})),
    ("shuf true pairing", lambda r: _set(r, "kv_shuf_value", seeds=(42,), eng={"pairing": "true"})),
    ("rand own keys", lambda r: _set(r, "kv_rand_key", seeds=(42,), eng={"keys": "own"})),
    ("rand zero", lambda r: _set(r, "kv_rand_key", seeds=(42,), adapter_norm=0.0)),
    ("kv graph in the night", lambda r: _set(r, "kv", seeds=(43,), eng={"night_grad_free": False})),
    ("kv search never beat its start", lambda r: _set(r, "kv", seeds=(43,), eng={"search_improved": 0})),
    ("kv value rule unknown", lambda r: _set(r, "kv", seeds=(43,), eng={"value": "grad"})),
    ("shuf values are the fact's own", lambda r: _set(r, "kv_shuf_value", seeds=(42,), eng={"sham_value_dist": 0.1})),
    ("shuf effect not recorded", lambda r: _set(r, "kv_shuf_value", seeds=(42,), eng={"sham_value_dist": None})),
    ("rand keys are the fact's own", lambda r: _set(r, "kv_rand_key", seeds=(42,), eng={"sham_key_dist": 0.01})),
    ("shuf backprop", lambda r: _set(r, "kv_shuf_value", seeds=(42,), eng={"backwards": 2})),
    ("gradient < 2", lambda r: _set(_set(r, "gradient", recall=1), "kv", recall=4)),
])
def test_each_engagement_gate_alone_is_undefined_not_go(name, edit):
    v = V(edit(_go()))
    assert v["verdict"] == "UNDEFINED" and v["why"], name


def test_a_core_failure_with_a_dead_control_stays_negative():
    r = _set(_set(_go(), "kv", recall=1), "kv_shuf_value", adapter_norm=0.0)
    assert V(r)["verdict"] == "NEGATIVE"


def test_grad_value_is_report_only_and_reads_a_negative():
    assert V(_set(_go(), "kv_grad_value", recall=0, generic_kl=9.0))["verdict"] == "GO-KV"
    assert V(_set(_go(), "kv_grad_value", adapter_norm=0.0))["verdict"] == "GO-KV"
    r = _set(_go(), "kv", recall=1)
    assert V(r)["reading"].startswith("search-limit")
    assert V(_set(r, "kv_grad_value", recall=1))["reading"].startswith("form-limit")
    assert V(_set(r, "kv_grad_value", adapter_norm=0.0))["reading"].startswith("undetermined")


@pytest.mark.parametrize("arm, key", [("kv", "recall"), ("gradient", "heldout_kl"), ("kv_rand_key", "generic_kl"),
                                      ("no_sleep", "false_recall"), ("kv", "adapter_norm")])
def test_any_nonfinite_gated_value_is_undefined(arm, key):
    assert V(_set(_go(), arm, seeds=(43,), **{key: float("nan")}))["verdict"] == "UNDEFINED"


def test_verdict_needs_exactly_the_six_seeds_in_every_arm():
    r = _go()
    del r["kv"][42]
    with pytest.raises(ValueError):
        V(r)
    r = _go()
    del r["kv_grad_value"]
    with pytest.raises(ValueError):
        V(r)


def test_combine_two_scales():
    assert T.combine("GO-KV", "GO-KV") == "GO-KV"
    assert T.combine("GO-KV", "NEGATIVE") == T.combine("KILL", "GO-KV") == "GO-KV-PARTIAL"
    assert T.combine("NEGATIVE", "KILL-DEV") == T.combine("NEGATIVE-DEV", "KILL") == "NEGATIVE"
    for bad in ("UNDEFINED", "UNDEFINED-DEV", "ERROR", "HOLD-DEV", "STOP", None):
        assert T.combine("GO-KV", bad) == "UNDEFINED"


REF = {"no_sleep": {"recall": 0}, "gradient": {"recall": 5, "generic_kl": 0.04, "heldout_kl_dev": 0.05}}


def _row(layers, window, shrink, recall=4, g=0.03, h=0.04, lp=-5.0, norm=1.0, **eng):
    return {"layers": list(layers), "window": window, "shrink": shrink, "recall": recall, "generic_kl": g, "heldout_kl_dev": h,
            "adapter_norm": norm, "answer_logprob": lp, "engagement": {**_eng_kv(), **eng}}


def test_dev_bar_binds_on_half_gradient_or_the_floor():
    assert T.dev_bar(0, 5) == 2.5 and T.dev_bar(1, 3) == 3 and T.dev_bar(0, 12) == 6


def test_dev_pick_rule_ties_and_each_disqualifier_alone():
    A, B = (0, 4, 5), (4, 5)
    p = T.dev_pick(REF, [_row(B, 1, 0.1, recall=3), _row(A, 4, 0.1, recall=5), _row(A, 1, 10.0, recall=5, lp=-6.0)])
    assert p["verdict"] == "PICKED" and p["pick"] == {"layers": [0, 4, 5], "window": 4, "shrink": 0.1} and p["floor"] == 2.5
    tie = [_row(A, 4, 0.1), _row(B, 4, 0.1), _row(B, 1, 0.1), _row(B, 1, 10.0)]
    assert T.dev_pick(REF, tie)["pick"] == {"layers": [4, 5], "window": 1, "shrink": 10.0}   # fewer, smaller, more refusing
    good = _row(B, 1, 0.1, recall=3)
    for bad in (_row(A, 4, 0.1, recall=2), _row(A, 4, 0.1, recall=9, g=0.06), _row(A, 4, 0.1, recall=9, h=0.07),
                _row(A, 4, 0.1, recall=9, norm=0.0), _row(A, 4, 0.1, recall=9, lp=float("nan")),
                _row(A, 4, 0.1, recall=9, ans_nll_end=9.5), _row(A, 4, 0.1, recall=9, forwards_used=40000),
                _row(A, 4, 0.1, recall=9, target_agree_frac=0.5), _row(A, 4, 0.1, recall=9, backwards=3),
                _row(A, 4, 0.1, recall=9, tell_top1_frac=0.4)):
        assert T.dev_pick(REF, [good, bad])["pick"] == {"layers": [4, 5], "window": 1, "shrink": 0.1}
        assert T.dev_pick(REF, [bad])["verdict"] in ("NEGATIVE-DEV", "KILL-DEV")
    assert T.dev_pick(REF, [_row(A, 4, 0.1, tell_top1_frac=0.4), _row(B, 1, 0.1, tell_top1_frac=None)])["verdict"] == "KILL-DEV"
    assert T.dev_pick(REF, [_row(A, 4, 0.1, tell_top1_frac=0.5)])["verdict"] == "PICKED"   # the kill line is 0.5
    assert T.dev_pick(REF, [_row(A, 4, 0.1, recall=1)])["verdict"] == "NEGATIVE-DEV"
    assert T.dev_pick({**REF, "gradient": {**REF["gradient"], "recall": 1}}, [good])["verdict"] == "UNDEFINED-DEV"
    assert T.dev_pick({**REF, "gradient": {**REF["gradient"], "generic_kl": float("nan")}}, [good])["verdict"] == "UNDEFINED-DEV"
    hot = {**REF, "gradient": {**REF["gradient"], "generic_kl": 2.0, "heldout_kl_dev": 2.0}}
    assert T.dev_pick(hot, [_row(B, 1, 0.1, g=1.2)])["verdict"] == "NEGATIVE-DEV"   # the absolute night cap


# ------------------------------------------------------------------ CLI on synthetic units
CFG = dict(layers=[0, 4, 5], window=4, shrink=0.1, value="search", eps=0.1, clamp=1.0, rank=48, n_targets=3, n_dir=8,
           sigma=0.1, max_iters=12, budget_mult=64.0)


def _unit(tag, seed, arm, res, eng=None, model="m.pth", commit="abc", **over):
    cfg = {**CFG, **over}
    if arm == "kv_grad_value":
        cfg["value"] = "grad"                                                 # the backprop arm says so in its unit
    return {"tag": tag, "seed": seed, "arm": arm, "model_id": model, "commit": commit, "prompts_sha256": "p",
            "facts": over.get("facts", "bank" if seed in T.SEEDS else "fixed"),
            **{k: (cfg[k] if arm in T.KV_ARMS else None) for k in T.KV_KEYS}, "engagement": eng or {}, "result": res}


def _write_six(d, recs, **kw):
    os.makedirs(d, exist_ok=True)
    for arm, by in recs.items():
        for s, r in by.items():
            r = dict(r)
            eng = r.pop("engagement")
            T.atomic_write(T.unit_path(d, "six", s, arm), _unit("six", s, arm, r, eng, **kw))


def _pickfile(tmp_path, model="m.pth", commit="abc", **pick):
    p = str(tmp_path / "pick.json")
    T.atomic_write(p, {"verdict": "PICKED", "pick": {**{k: CFG[k] for k in T.PICK_KEYS}, **pick}, "model_id": model,
                       "commit": commit, "kv_config": {k: CFG[k] for k in T.KV_KEYS[3:]}})
    return p


def test_score_cli_go_missing_and_mixed(tmp_path):
    d = str(tmp_path / "six")
    _write_six(d, _go())
    out = str(tmp_path / "v.json")
    T.main(["score", "--dir", d, "--tag", "six", "--out", out, "--pick", _pickfile(tmp_path)])
    v = json.load(open(out))
    assert v["verdict"] == "GO-KV" and v["config"]["layers"] == [0, 4, 5]
    with pytest.raises(SystemExit, match="pick"):
        T.main(["score", "--dir", d, "--tag", "six", "--pick", _pickfile(tmp_path, window=1)])
    with pytest.raises(SystemExit, match="pick"):
        T.main(["score", "--dir", d, "--tag", "six", "--pick", _pickfile(tmp_path, layers=[4, 5])])
    os.remove(T.unit_path(d, "six", 42, "kv_grad_value"))
    with pytest.raises(SystemExit, match="missing units"):
        T.main(["score", "--dir", d, "--tag", "six"])
    d2 = str(tmp_path / "mixed")
    _write_six(d2, _go())
    u = json.load(open(T.unit_path(d2, "six", 43, "kv")))
    u["commit"] = "zzz"
    T.atomic_write(T.unit_path(d2, "six", 43, "kv"), u)
    with pytest.raises(SystemExit, match="commit"):
        T.main(["score", "--dir", d2, "--tag", "six"])
    d4 = str(tmp_path / "samefacts")
    _write_six(d4, _go(), facts="fixed")
    T.main(["score", "--dir", d4, "--tag", "six", "--out", out])
    assert json.load(open(out))["verdict"] == "GO-KV-SAMEFACTS"               # the dev facts on six seeds do not count
    u = json.load(open(T.unit_path(d4, "six", 43, "kv")))
    u["facts"] = "bank"
    T.atomic_write(T.unit_path(d4, "six", 43, "kv"), u)
    with pytest.raises(SystemExit, match="facts"):
        T.main(["score", "--dir", d4, "--tag", "six"])
    d5 = str(tmp_path / "gvvalue")
    _write_six(d5, _go())
    u = json.load(open(T.unit_path(d5, "six", 43, "kv_grad_value")))
    u["value"] = "search"
    T.atomic_write(T.unit_path(d5, "six", 43, "kv_grad_value"), u)
    with pytest.raises(SystemExit, match="grad"):
        T.main(["score", "--dir", d5, "--tag", "six"])
    d3 = str(tmp_path / "mixcfg")
    _write_six(d3, _go())
    u = json.load(open(T.unit_path(d3, "six", 43, "kv_shuf_value")))
    u["shrink"] = 10.0
    T.atomic_write(T.unit_path(d3, "six", 43, "kv_shuf_value"), u)
    with pytest.raises(SystemExit, match="shrink"):
        T.main(["score", "--dir", d3, "--tag", "six"])


BEST = ((4, 5), 1, 1.0)


def _tag(cell):
    return "l{}_w{}_sh{:g}".format("".join(str(x) for x in cell[0]), cell[1], cell[2])


def _write_dev(d, skip=None, killed=False, gv=True):
    os.makedirs(d, exist_ok=True)
    for arm in T.REF_ARMS:
        T.atomic_write(T.unit_path(d, "ref", 7, arm), _unit("ref", 7, arm, {**REF[arm], "answer_logprob": -6.0}))
    for cell in itertools.product(T.DEV_LAYERS, T.DEV_WINDOWS, T.DEV_SHRINKS):
        if cell == skip:
            continue
        tag = _tag(cell)
        r = _row(*cell, recall=5 if cell == BEST else 1, **({"tell_top1_frac": 0.25} if killed else {}))
        eng = r.pop("engagement")
        for k in T.PICK_KEYS:
            r.pop(k)
        T.atomic_write(T.unit_path(d, tag, 7, "kv"), _unit(tag, 7, "kv", r, eng, layers=list(cell[0]), window=cell[1],
                                                           shrink=cell[2]))
    if gv:
        rep_res = {"recall": 6, "generic_kl": 0.02, "heldout_kl_dev": 0.03, "answer_logprob": -2.0, "adapter_norm": 1.0}
        for ly in T.DEV_LAYERS:
            tag = "gv_l{}_w1".format("".join(str(x) for x in ly))
            T.atomic_write(T.unit_path(d, tag, 7, "kv_grad_value"),
                           _unit(tag, 7, "kv_grad_value", rep_res, _eng_kv(back=900), layers=list(ly), window=1, shrink=1.0))
        T.atomic_write(T.unit_path(d, "ctx_l45_w1", 7, "kv"),                 # recall 9 would win if it were a cell
                       _unit("ctx_l45_w1", 7, "kv", {**rep_res, "recall": 9}, _eng_kv(), layers=[4, 5], window=1,
                             shrink=1.0, value="context"))


def test_pick_cli(tmp_path):
    d, out = str(tmp_path / "dev"), str(tmp_path / "pick.json")
    _write_dev(d)
    T.main(["pick", "--dir", d, "--out", out])
    p = json.load(open(out))
    assert p["verdict"] == "PICKED" and p["pick"] == {"layers": [4, 5], "window": 1, "shrink": 1.0} and p["n_rows"] == 12
    assert p["kv_config"] == {k: CFG[k] for k in T.KV_KEYS[3:]} and p["kv_config"]["value"] == "search"
    assert len(p["report"]) == 3 and {r["arm"] for r in p["report"]} == {"kv", "kv_grad_value"}   # ctx never gates
    d2 = str(tmp_path / "dev2")
    _write_dev(d2, killed=True, gv=False)                                     # the report jobs are optional
    T.main(["pick", "--dir", d2, "--out", out])
    assert json.load(open(out))["verdict"] == "KILL-DEV"
    d3 = str(tmp_path / "dev3")
    _write_dev(d3, skip=((0, 4, 5), 1, 0.1))
    with pytest.raises(SystemExit, match="12 registered"):
        T.main(["pick", "--dir", d3])
    d4 = str(tmp_path / "dev4")
    _write_dev(d4)
    os.remove(T.unit_path(d4, "ref", 7, "gradient"))
    with pytest.raises(SystemExit, match="ref units"):
        T.main(["pick", "--dir", d4])
    with pytest.raises(SystemExit, match="12 registered"):                    # another model's layer sets: say so
        T.main(["pick", "--dir", d, "--dev-layers", "1,2;2"])
    T.main(["pick", "--dir", d, "--out", out, "--dev-layers", "0,4,5;4,5"])
    assert json.load(open(out))["dev_layers"] == [[0, 4, 5], [4, 5]]
    with pytest.raises(SystemExit, match="dev-layers"):
        T.main(["pick", "--dir", d, "--dev-layers", ";"])
    fg = str(tmp_path / "form.json")
    T.main(["formgate", "--dir", d, "--out", fg])                             # the cheap first rung reads the same dir
    f = json.load(open(fg))
    assert f["verdict"] == "PROCEED" and f["best_gv_recall"] == 6 and sorted(f["gv_tags"]) == ["gv_l045_w1", "gv_l45_w1"]
    with pytest.raises(SystemExit, match="ref units"):
        T.main(["formgate", "--dir", d4])
    d6 = str(tmp_path / "dev6")
    _write_dev(d6)
    u = json.load(open(T.unit_path(d6, "l45_w1_sh1", 7, "kv")))
    u["facts"] = "bank"
    T.atomic_write(T.unit_path(d6, "l45_w1_sh1", 7, "kv"), u)
    with pytest.raises(SystemExit, match="dev facts"):
        T.main(["pick", "--dir", d6])
    d5 = str(tmp_path / "dev5")
    _write_dev(d5)
    u = json.load(open(T.unit_path(d5, "gv_l45_w1", 7, "kv_grad_value")))
    u["rank"] = 8
    T.atomic_write(T.unit_path(d5, "gv_l45_w1", 7, "kv_grad_value"), u)
    with pytest.raises(SystemExit, match="rank"):
        T.main(["pick", "--dir", d5])


# ------------------------------------------------------------------ run_units on a stub cortex
def _run_args(tmp_path, **kw):
    a = dict(seed=42, arm_list=list(T.ARMS), out_dir=str(tmp_path / "six"), tag="six", model="/x/m.pth", steps=2,
             value="search", window=2, eps=0.1, shrink=0.1, clamp=1.0, rank=4, layer_list=[0, 1], n_targets=3, n_dir=2,
             sigma=0.1, max_iters=12, budget_mult=64.0, kl_weight=1.0, grad_lr=5e-4, device="cpu", pick=None, prompts_sha=T.PROMPTS_SHA256,
             facts="fixed")
    a.update(kw)
    return SimpleNamespace(**a)


def _kw():
    from brain.experiments.mix_night_screen import PROMPTS
    from brain.experiments.sleep_probe import evaluate
    from brain.sleep import sleep
    return dict(PROMPTS=PROMPTS, GENERIC=GEN, build_arm_episodes=lambda s: {"sleep_true": EPS}, evaluate=evaluate,
                sleep=sleep, keys_all=["pixel", "bolt", "oslo"], facts=FACTS, PlasticCortex=PlasticCortex)


def _stub_pick(tmp_path, **kw):
    p = str(tmp_path / "pick.json")
    T.atomic_write(p, {"verdict": "PICKED", "pick": {"layers": [1], "window": 1, "shrink": 10.0}, "model_id": "m.pth",
                       "commit": "abc", "kv_config": {"value": "search", "eps": 0.1, "clamp": 1.0, "rank": 4, "n_targets": 3,
                                                      "n_dir": 2, "sigma": 0.1, "max_iters": 12, "budget_mult": 64.0}, **kw})
    return p


def test_run_units_on_stub_cortex_resume_provenance_and_pick(tmp_path, monkeypatch):
    monkeypatch.setenv("COMMIT", "abc")
    c = _Cortex()
    base = _st(_pc())
    a = _run_args(tmp_path, pick=_stub_pick(tmp_path))
    done = T.run_units(a, c, base, **_kw())
    assert done == list(T.ARMS)
    units = {arm: json.load(open(T.unit_path(a.out_dir, "six", 42, arm))) for arm in T.ARMS}
    for arm, u in units.items():
        assert {"host", "commit", "device", "precision", "model_id", "prompts_sha256", "engagement"} <= set(u), arm
        assert all(k in u["result"] for k in T.GATED + ("heldout_kl_dev", "adapter_norm", "answer_logprob",
                                                        "answer_rank_median")), arm
        assert u["engagement"].get("kind"), arm
    assert (units["kv"]["layers"], units["kv"]["window"], units["kv"]["shrink"]) == ([1], 1, 10.0)   # from the pick
    assert units["gradient"]["value"] is None and units["kv"]["engagement"]["layers"] == [1] and units["kv"]["rank"] == 4
    assert units["no_sleep"]["result"]["adapter_norm"] == 0.0
    assert units["kv_shuf_value"]["engagement"]["pairing"] == "deranged" and units["kv_shuf_value"]["pairing"] == "deranged"
    assert units["kv_rand_key"]["engagement"]["keys"] == "random_tokens"
    assert units["kv_grad_value"]["engagement"]["value"] == "grad" and units["kv_grad_value"]["engagement"]["backwards"] > 0
    assert units["kv_grad_value"]["value"] == "grad" and units["kv"]["value"] == units["kv_rand_key"]["value"] == "search"
    assert all(u["facts"] == "fixed" and u["fact_keys"] == ["pixel", "bolt", "oslo"] for u in units.values())
    assert units["kv"]["engagement"]["night_grad_free"] is True and units["kv"]["engagement"]["instrument_backwards"] == 6
    for arm in ("kv", "kv_shuf_value", "kv_rand_key"):
        e = units[arm]["engagement"]
        assert e["budget"] == 256 and 0 < e["forwards_used"] <= 256 and e["backwards"] == 0, arm
        assert e["target_agree"] in (0, 1, 2, 3) and math.isfinite(e["cos_grad_answer"]), arm
    assert all(math.isfinite(units["gradient"]["engagement"][k]) for k in ("loss_start", "loss_end"))
    T.check_units(list(units.values()), T.read_pick(a.pick))
    assert T.run_units(a, c, base, **_kw()) == []                                     # resume
    with pytest.raises(SystemExit, match="model"):
        T.run_units(_run_args(tmp_path, model="/x/m04.pth", out_dir=str(tmp_path / "o2"), pick=a.pick), c, base, **_kw())
    with pytest.raises(SystemExit, match="rank"):
        T.run_units(_run_args(tmp_path, rank=8, out_dir=str(tmp_path / "o4"), pick=a.pick), c, base, **_kw())
    with pytest.raises(SystemExit, match="value"):
        T.run_units(_run_args(tmp_path, value="context", out_dir=str(tmp_path / "o5"), pick=a.pick), c, base, **_kw())
    monkeypatch.setenv("COMMIT", "zzz")
    with pytest.raises(SystemExit, match="commit"):
        T.run_units(_run_args(tmp_path, out_dir=str(tmp_path / "o3"), pick=a.pick), c, base, **_kw())


BANK = [("x", "x?", "x", "x", ("zzz",))] * 2 + [
    ("my cat is Pixel", "What is my cat?", "Who is my cat?", "-", ("pixel",)),
    ("my dog is Bolt", "What is my dog?", "Who is my dog?", "-", ("bolt",)),
    ("I live in Oslo", "Where do I live?", "Where is my home?", "-", ("oslo", "norway")),
    ("my fish is Finn", "What is my fish?", "Who is my fish?", "-", ("finn",))]


def test_bank_facts_are_a_held_out_draw_shared_by_every_arm(tmp_path, monkeypatch):
    monkeypatch.setenv("COMMIT", "abc")
    monkeypatch.setattr(T, "N_FACTS", 3)
    monkeypatch.setattr(T, "N_DEV_FACTS", 2)
    from brain.experiments.sleep_probe import ask
    asked = []

    def spy_ask(pc, st, q, **kw):
        asked.append(q)
        return ask(pc, st, q, **kw)

    bank = {"rows": BANK, "never_told": ["What is my horse?"], "ask": spy_ask, "told": lambda s: (f"User: {s}\n\n", 1.0)}
    a = _run_args(tmp_path, seed=42, arm_list=["no_sleep", "kv", "kv_shuf_value"], out_dir=str(tmp_path / "bank"), tag="six",
                  value="context", facts="bank")
    T.run_units(a, _Cortex(), _st(_pc()), **{**_kw(), "evaluate": None, "build_arm_episodes": None}, bank=bank)
    us = [json.load(open(T.unit_path(a.out_dir, "six", 42, arm))) for arm in a.arm_list]
    keys = us[0]["fact_keys"]
    assert all(u["facts"] == "bank" and u["fact_keys"] == keys for u in us) and len(keys) == 3 and "zzz" not in keys
    assert set(keys) < {"pixel", "bolt", "oslo", "finn"}
    assert "What is my horse?" in asked and "x?" not in asked                 # read-outs come from the draw
    assert all(k in u["result"] for u in us for k in ("recall", "paraphrase", "false_recall", "generic_kl"))
    assert us[1]["engagement"]["n_facts"] == 3
    with pytest.raises(SystemExit, match="dev seed"):
        T.run_units(_run_args(tmp_path, seed=7, facts="bank", out_dir=str(tmp_path / "b7")), _Cortex(), _st(_pc()),
                    **_kw(), bank=bank)
    with pytest.raises(SystemExit, match="bank"):
        T.run_units(_run_args(tmp_path, facts="bank", out_dir=str(tmp_path / "b8")), _Cortex(), _st(_pc()), **_kw())


def test_real_model_readable_path_equals_plastic_cortex():
    """Opt-in (KV_REAL_MODEL=/path/to/0.1b.pth): the recording / injecting forward is PlasticCortex exactly on the real
    weights, and it records the hidden activity and the residual of every block. The rest of this file is a stub cortex."""
    path = os.environ.get("KV_REAL_MODEL")
    if not path or not os.path.exists(path):
        pytest.skip("set KV_REAL_MODEL to the 0.1B weights")
    from brain.brain import BIRTH
    from brain.cortex import Cortex
    c = Cortex(model_path=path, device="cpu")
    _, base = c.read(BIRTH, None)
    base = [s.float() for s in base]
    pc = PlasticCortex(c, rank=4, layers=[4, 5])
    kc = T.adopt_kv(pc)
    ids = c.pipe.encode("User: My cat is called Pixel.\n\nAssistant: Okay, I'll remember that.\n\n")
    with torch.no_grad():
        ref = pc(ids, base)[0]
        lg, rec = T.read(kc, ids, base, want=True)
        assert torch.allclose(lg, ref, atol=1e-4, rtol=1e-4)
        assert sorted(rec["h"]) == sorted(rec["res"]) == list(range(pc.L)) and rec["res"][0].shape == (len(ids), pc.C)
        zero = {4: torch.zeros(len(ids), pc.C)}
        assert torch.allclose(T.read(kc, ids, base, inj=zero)[0], ref, atol=1e-4, rtol=1e-4)
        tg = T.surprise_targets(kc, base, [ids], 3, allowed=[T.heard_tokens(c.pipe, ids)])[0]
        assert len(tg) == 3 and all(a < len(ids) for a, _ in tg)


def test_dev_seed_never_computes_the_verdict_half(tmp_path, monkeypatch):
    monkeypatch.setenv("COMMIT", "abc")
    a = _run_args(tmp_path, seed=7, arm_list=["no_sleep", "kv"], out_dir=str(tmp_path / "dev"), tag="cell", value="context")
    T.run_units(a, _Cortex(), _st(_pc()), **_kw())
    for arm in ("no_sleep", "kv"):
        r = json.load(open(T.unit_path(a.out_dir, "cell", 7, arm)))["result"]
        assert r["heldout_kl"] is None and math.isfinite(r["heldout_kl_dev"])


def test_run_cli_refuses_without_the_host_guard_and_defaults_are_the_registered_ones(tmp_path, monkeypatch):
    monkeypatch.delenv("POOL_NODE", raising=False)
    monkeypatch.delenv("BRAIN_ALLOW_W3090", raising=False)
    with pytest.raises(SystemExit, match="refuses"):
        T.main(["run", "--model", "m.pth", "--seed", "7", "--tag", "x", "--out-dir", str(tmp_path)])
    with pytest.raises(SystemExit):
        T.main(["run", "--model", "m.pth", "--seed", "7", "--tag", "x", "--out-dir", str(tmp_path), "--value", "grad"])
    assert T.parse_layers("0,4,5") == [0, 4, 5] == list(T.CARRIER_01B)


# ------------------------------------------------------------------ engine spec
def test_engine_spec_renders_is_draft_and_matches_the_harness_grid():
    from tools.engine import core
    a = core.Spec.find("kv_write_01b")
    assert a.status == "DRAFT" and a.todo() is None and a.prereg == "brain/research/2026-11-28-kv-write-prereg-DRAFT.md"
    assert a.model == "rwkv7-g1d-0.1b-20260129-ctx8192.pth" and "{model}" in a.cmd
    assert a.smoke["params"] == "--arms gradient,kv --steps 24 --tag smoke" and a.dev_seed == 7
    assert list(a.seeds) == list(T.SEEDS)
    assert len(a.dev_grid) == 16 and a.dev_grid["ref"] == "--arms no_sleep,gradient --tag ref"
    cells = {(tuple(T.parse_layers(p.split("--layers ")[1].split()[0])), int(p.split("--window ")[1].split()[0]),
              float(p.split("--shrink ")[1].split()[0])) for k, p in a.dev_grid.items() if "--arms kv " in p and "--value" not in p}
    assert cells == set(itertools.product(T.DEV_LAYERS, T.DEV_WINDOWS, T.DEV_SHRINKS))
    assert {k for k in a.dev_grid if k.startswith("l")} == {_tag(c) for c in cells}       # tags as the tests write them
    for k, p in a.dev_grid.items():
        assert p.endswith(f"--tag {k}"), k                                   # one job, one tag, one fresh unit name
    assert {k for k, p in a.dev_grid.items() if "kv_grad_value" in p} == {"gv_l045_w1", "gv_l45_w1"}
    assert a.dev_grid["ctx_l45_w1"].startswith("--arms kv --value context ")
    c = a.render(7, a.dev_grid["ref"], "/o.json", commit="c" * 12, job="ref")
    assert "kv_write_01b/cccccccccccc/ref" in c and "-m brain.experiments.kv_write run" in c
    assert a.memory_gb == 6
    for v in ("GO-KV", "GO-KV-SAMEFACTS", "NEGATIVE", "NEGATIVE-DEV", "KILL", "UNDEFINED", "ERROR", "HOLD-DEV"):
        assert a.next_for(v) is None, v
    ap_defaults = {"value": "search", "window": 1, "eps": 0.1, "shrink": 1.0, "clamp": 1.0, "rank": 48, "layers": "0,4,5",
                   "n_targets": 3, "n_dir": 8, "max_iters": 12, "facts": "fixed"}
    import argparse
    seen = {}
    orig = argparse.ArgumentParser.parse_args

    def grab(self, argv=None):
        ns = orig(self, argv)
        seen.update(vars(ns))
        raise SystemExit(0)

    argparse.ArgumentParser.parse_args = grab
    try:
        with pytest.raises(SystemExit):
            T.main(["run", "--model", "m", "--seed", "7", "--tag", "t", "--out-dir", "/nonexistent"])
    finally:
        argparse.ArgumentParser.parse_args = orig
    assert {k: seen[k] for k in ap_defaults} == ap_defaults and seen["budget_mult"] == 64 and seen["steps"] == 240


def test_engine_pick_and_verdict_delegate_to_the_harness(tmp_path):
    from tools.engine.specs import kv_write as m
    d = tmp_path / "src"
    _write_dev(str(d))
    dev = {"all": {"units": {f: json.load(open(d / f)) for f in os.listdir(d)}}}
    p = m.pick(dev, {"res": str(tmp_path / "res")})
    assert p["params"] == f"--arms {','.join(T.ARMS)} --layers 4,5 --window 1 --shrink 1.0 --facts bank --tag six"
    assert p["harness_pick"]["verdict"] == "PICKED"
    d2 = tmp_path / "src2"
    _write_dev(str(d2), killed=True)
    assert m.pick({"all": {"units": {f: json.load(open(d2 / f)) for f in os.listdir(d2)}}}, {"res": str(tmp_path / "r2")}) is None
    assert json.load(open(tmp_path / "r2" / "harness_pick_dev.json"))["verdict"] == "KILL-DEV"
    s = tmp_path / "six"
    _write_six(str(s), _go(), layers=[4, 5], window=1, shrink=1.0)
    six = {seed: {"units": {f: json.load(open(s / f)) for f in os.listdir(s) if f"_s{seed}_" in f}} for seed in T.SEEDS}
    v = m.verdict(six, {"harness_pick": dict(p["harness_pick"])}, {"res": str(tmp_path / "res")})
    assert v["verdict"] == "GO-KV" and "failed clauses []" in v["summary"]
    del six[42]
    assert m.verdict(six, {"harness_pick": dict(p["harness_pick"])}, {"res": str(tmp_path / "res")})["verdict"] == "ERROR"


# ------------------------------------------------------------------ form-gate engine spec (kv_write_formgate_01b)
def _fg_dev(gv_recalls=(1, 3), grad_recall=5, gv_end=1.0, drop=None, **over):
    """The 3 form-gate dev jobs as engine bundles: {job: {"units": {file: unit}}}."""
    import os.path as op
    dev = {"ref": {"units": {}}}
    for arm in T.REF_ARMS:
        r = {**REF[arm], "answer_logprob": -6.0, **({"recall": grad_recall} if arm == "gradient" else {})}
        dev["ref"]["units"][op.basename(T.unit_path("/x", "ref", 7, arm))] = _unit("ref", 7, arm, r)
    for ly, rc in zip(T.DEV_LAYERS, gv_recalls):
        tag = "gv_l{}_w1".format("".join(str(x) for x in ly))
        u = _unit(tag, 7, "kv_grad_value", {"recall": rc, "generic_kl": 0.02, "heldout_kl_dev": 0.03,
                                             "answer_logprob": -2.0, "adapter_norm": 1.0},
                  _eng_kv(back=900, end=gv_end), **{"layers": list(ly), "window": 1, "shrink": 1.0, **over})
        dev[tag] = {"units": {op.basename(T.unit_path("/x", tag, 7, "kv_grad_value")): u}}
    if drop:
        del dev[drop]
    return dev


def test_formgate_engine_spec_renders_is_draft_and_runs_the_three_gate_jobs():
    from tools.engine import core
    a = core.Spec.find("kv_write_formgate_01b")
    b = core.Spec.find("kv_write_01b")
    assert a.status == "DRAFT" and a.todo() is None and a.prereg == b.prereg and a.model == b.model
    assert "{model}" in a.cmd and a.dev_seed == 7 and a.smoke["params"].startswith("--arms gradient,kv_grad_value ")
    assert set(a.dev_grid) == {"ref", "gv_l045_w1", "gv_l45_w1"}
    for k, p in a.dev_grid.items():
        assert p == b.dev_grid[k], k                                          # the same jobs as the 12-cell spec's
    assert not a.ladder and a.pick == "pick" and a.memory_gb == 6
    for v in ("PROCEED", "FORM-LIMIT-DEV", "UNDEFINED-DEV", "HOLD-DEV", "GO", "ERROR"):
        assert a.next_for(v) is None, v                                      # no chaining from the form gate
    c = a.render(7, a.dev_grid["gv_l45_w1"], "/o.json", commit="c" * 12, job="gv_l45_w1")
    assert "kv_write_formgate_01b/cccccccccccc/gv_l45_w1" in c and "-m brain.experiments.kv_write run" in c


@pytest.mark.parametrize("kw,want", [
    ({}, "PROCEED"),                                                          # bar 2.5, one gv layer set reaches 3
    ({"gv_recalls": (1, 2)}, "FORM-LIMIT-DEV"),
    ({"grad_recall": 1}, "UNDEFINED-DEV"),                                    # harness: dev gradient recall < 2
    ({"gv_end": 9.5}, "UNDEFINED-DEV"),                                       # harness: a gv night that did not engage
    ({"drop": "gv_l45_w1"}, "UNDEFINED-DEV"),                                 # precondition: a job is missing
    ({"facts": "bank"}, "UNDEFINED-DEV"),                                     # precondition: not the dev facts
    ({"shrink": 10.0}, "UNDEFINED-DEV"),                                      # precondition: knob not the registered one
])
def test_formgate_delegate_maps_the_harness_outcome(tmp_path, kw, want):
    from tools.engine.specs import kv_write_formgate as m
    p = m.pick(_fg_dev(**kw), {"res": str(tmp_path), "spec": "kv_write_formgate_01b", "commit": "abc"})
    assert set(p) == {"stop", "form_gate"} and "params" not in p              # never a six-seed stage
    fg = json.load(open(tmp_path / "form_gate.json"))
    assert fg["verdict"] == p["form_gate"]["verdict"] == want and p["stop"].startswith(f"FORM GATE {want}:")
    assert fg["preconditions"] and fg["disabled_processes"]
    if want != "UNDEFINED-DEV":
        assert fg["preconditions_status"] != "UNDEFINED" and fg["harness"]["verdict"] == want
        assert fg["harness"]["floor"] == 2.5
    hook = m.preconditions({"pick": p}, {})
    assert hook and all(n.startswith("form gate: ") for n, _, _ in hook)


def test_formgate_delegate_refusal_and_commit_mismatch_are_undefined(tmp_path):
    from tools.engine.specs import kv_write_formgate as m
    dev = _fg_dev()
    for u in dev["ref"]["units"].values():
        u["arm"] = "kv"                                                       # no ref units: the harness refuses
    assert m.form_gate(dev, {"res": str(tmp_path / "a")})["verdict"] == "UNDEFINED-DEV"
    assert "refused" in json.load(open(tmp_path / "a" / "form_gate.json"))["why"]
    r = m.form_gate(_fg_dev(), {"res": str(tmp_path / "b"), "commit": "zzz999"})
    assert r["verdict"] == "UNDEFINED-DEV" and r["harness"]["verdict"] == "PROCEED"   # units from another commit
    assert m.verdict({}, {}, {})["verdict"] == "ERROR"
