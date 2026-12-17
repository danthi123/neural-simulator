# Capability: Lifelong learning
# Scope: SQ Step 0 harness (brain/experiments/sq_s0.py + the opt-in aew_s0.mini_night / last_logprobs arguments): the instrument keeps absolute log p and logits per row with dlogp = after - before, the told / question split, the sibling margin M's sign, S_Q on synthetic numbers, every fixed rule branch (R1 / R2 / MIXED / UNDEFINED / VOID / INCOMPLETE; T1 / T2 / T3), the centred credit (forward bit for bit, credit = k - mu on the A path and (k - mu) A on the B path), U-SGD bit for bit the plain SGD night, the adapter-free lived mean, and an end-to-end tiny run of both stages that never writes a source home
# Record: brain/research/2026-12-17-interference-research-round.md (sections 0, 1; Critique 0; refuter order item 1)
# Expected-fail: none (mechanics only; whether SGD or centred credit cuts S_Q at 1.5B is measured on the GPU, not here)
"""CPU only, no model weights: the random tiny RWKV-7-shaped PlasticCortex and stub lives of test_aew_s0 through the
REAL brain/sleep.py loop; a word pipe for the world."""
import json
import math
import os
import subprocess
import sys

import pytest
import torch

import brain.experiments.aew_s0 as A
import brain.experiments.sq_s0 as S
import brain.sleep as sl
from brain.tests.test_aew_s0 import L, TEXTS, _base, _live_tiny, _same, _sleep, _state, _stub_plastic_of, _tiny, \
    _tree_hash
from brain.tests.test_brain_key_switch import KW, ROOT
from brain.tests.test_keep_bank import SampStub, small  # noqa: F401  (fixture)
from brain.tests.test_update_oracle_night import WordPipe


# ---------------------------------------------------------------- instrument
def test_sq_read_lp_is_mini_read_bit_for_bit_and_lg_is_pre_softmax():
    p = _tiny()
    w = A.build_world(42)
    pipe = p.cortex.pipe
    sq = S.sq_read(p, _base(), pipe, w)
    mr = A.mini_read(p, _base(), pipe, w)
    assert set(mr) == set(sq["lp"]) == set(sq["lg"])
    for n in mr:
        for x in w["day2"]:
            assert sq["lp"][n][x] == mr[n][x]                     # the same bits as the ELW read
        for k in mr[n]:
            if k.startswith("old:"):
                assert sq["lp"][n][k] == mr[n][k]
        # lse(logits over S) - lse(log_softmax over S) = log Z, the same for every non-empty set
        diffs = [sq["lg"][n][k] - sq["lp"][n][k] for k in sq["lp"][n] if math.isfinite(sq["lp"][n][k])]
        assert max(diffs) - min(diffs) < 1e-4 and abs(diffs[0]) > 0
    assert p.enabled


def _synthetic_reads(w, pipe, seed=0):
    g = torch.Generator().manual_seed(seed)
    pre = A.mini_prefixes(w)
    keys = list(S.token_sets(pipe, w))
    lp = {n: {k: float(-5 * torch.rand(1, generator=g)) for k in keys} for n in pre}
    lg = {n: {k: float(3 * torch.randn(1, generator=g)) for k in keys} for n in pre}
    return {"lp": lp, "lg": lg}


def test_sq_metrics_rows_present_consistent_and_legacy_agrees():
    w = A.build_world(43)
    pipe = WordPipe()
    b, a = _synthetic_reads(w, pipe, 0), _synthetic_reads(w, pipe, 1)
    m = S.sq_metrics(w, b, a)
    plan = S.read_rows(w)
    assert len(m["rows"]) == len(plan) and {r["kind"] for r in m["rows"]} == set(S.KINDS)
    for r in m["rows"]:
        n, x = r["prefix"], r["x"]
        assert r["lp_before"] == b["lp"][n][x] and r["lp_after"] == a["lp"][n][x]
        assert r["dlogp"] == r["lp_after"] - r["lp_before"]
        assert r["logit_before"] == b["lg"][n][x] and r["dlogit"] == r["logit_after"] - r["logit_before"]
        if r["kind"] == "sib_q":
            assert r["prefix"].startswith(f"q:{r['y']}:") and r["y"] in A.siblings(w, x)
            assert {"M_before", "M_after", "dM"} <= set(r)
        if r["kind"] == "sib_told":
            assert r["prefix"] == f"told:{r['y']}"
    sib_q = [r["dlogp"] for r in m["rows"] if r["kind"] == "sib_q"]
    sib_t = [r["dlogp"] for r in m["rows"] if r["kind"] == "sib_told"]
    own_q = [r["dlogp"] for r in m["rows"] if r["kind"] == "own_q"]
    assert sib_q and sib_t and own_q
    assert abs(m["transfer_sib_q"] - sum(sib_q) / len(sib_q)) < 1e-12
    assert abs(m["transfer_sib_told"] - sum(sib_t) / len(sib_t)) < 1e-12
    assert abs(m["transfer_sib"] - (sum(sib_q) + sum(sib_t)) / (len(sib_q) + len(sib_t))) < 1e-12
    assert m["S_Q"] == (m["transfer_sib_q"] / m["own_q"] if m["own_q"] > 0 else None)
    # the legacy ELW numbers from the same lp: identical definitions
    for k in ("own_told", "own_q", "transfer_sib", "transfer_id", "transfer"):
        assert abs(m["legacy"][k] - m[k]) < 1e-9, k
    lb = m["abs"]["own_q"]["lp_before"]
    assert abs(lb - sum(r["lp_before"] for r in m["rows"] if r["kind"] == "own_q") / len(own_q)) < 1e-12
    assert set(m["items"]) == set(w["day2"]) and "rows" not in S.light(m)


def test_margin_sign_and_undefined():
    lp = {"q:y:direct": {"ex:y|x": -1.0, "ex:x|y": -5.0}}
    assert S.margin(lp, "q:y:direct", "x", "y") == 4.0              # the sibling's own value wins: M > 0
    lp = {"q:y:direct": {"ex:y|x": -6.0, "ex:x|y": -2.0}}
    assert S.margin(lp, "q:y:direct", "x", "y") == -4.0             # captured by the new value: M < 0
    assert S.margin({"q:y:direct": {"ex:y|x": -math.inf, "ex:x|y": -2.0}}, "q:y:direct", "x", "y") is None
    assert S.margin({"q:y:direct": {}}, "q:y:direct", "x", "y") is None


def _row(kind, d, dl=None, mb=None, ma=None, x="a"):
    r = {"x": x, "kind": kind, "prefix": "p", "lp_before": -10.0, "lp_after": -10.0 + d, "dlogp": d,
         "logit_before": 0.0, "logit_after": dl if dl is not None else d, "dlogit": dl if dl is not None else d}
    if kind == "sib_q":
        r.update({"M_before": mb, "M_after": ma, "dM": None if mb is None or ma is None else ma - mb})
    return r


def test_s_q_and_summary_on_synthetic_numbers():
    rows = [_row("own_q", 2.0, 1.0), _row("own_q", 4.0, 3.0), _row("own_told", 5.0),
            _row("sib_q", 1.0, 0.5, 6.0, 4.0), _row("sib_q", 2.0, 1.5, 6.0, 2.0), _row("sib_told", 9.0),
            _row("id_q", 0.5)]
    s = S.summarise_rows(rows)
    assert s["own_q"] == 3.0 and s["transfer_sib_q"] == 1.5 and s["S_Q"] == 0.5
    assert s["own_q_logit"] == 2.0 and s["transfer_sib_q_logit"] == 1.0 and s["S_Q_logit"] == 0.5
    assert s["transfer_sib_told"] == 9.0 and s["transfer_sib"] == 4.0 and s["transfer_id"] == 0.5
    assert s["transfer"] == (1 + 2 + 9 + 0.5) / 4
    assert s["M"]["median_before"] == 6.0 and s["M"]["median_after"] == 3.0 and s["M"]["share_after_ge_min"] == 0.5
    assert s["M"]["median_change"] == -3.0 and s["M"]["n"] == 2 and s["M"]["n_undefined"] == 0
    assert s["abs"]["own_q"]["lp_after"] == -7.0
    assert S.s_q(1.0, 0.0) is None and S.s_q(1.0, -2.0) is None and S.s_q(None, 1.0) is None
    assert S.s_q(-0.5, 2.0) == -0.25
    s2 = S.summarise_rows([_row("own_q", 1.0), _row("sib_q", 1.0, None, None, None)])
    assert s2["M"]["n"] == 0 and s2["M"]["n_undefined"] == 1 and s2["M"]["share_after_ge_min"] == 0.0
    assert s2["M"]["share_after_ge_min_defined"] is None
    # an undefined M row stays in T3's denominator and counts as failing
    s3 = S.summarise_rows([_row("sib_q", 1.0, 0.5, 6.0, 4.0), _row("sib_q", 1.0, 0.5, 6.0, 5.0),
                           _row("sib_q", 1.0, 0.5, None, None)])
    assert abs(s3["M"]["share_after_ge_min"] - 2 / 3) < 1e-12 and s3["M"]["share_after_ge_min_defined"] == 1.0
    assert S.summarise_rows([_row("own_q", 1.0)])["M"]["share_after_ge_min"] is None


# ---------------------------------------------------------------- rules (synthetic)
def _a(sq, oq, sql=None):
    return {"S_Q": sq, "own_q": oq, "S_Q_logit": sql}


def _seeds(ent, cen, ce, u=None, n=2, kv=None):
    u = u or _a(1.0, 1.0)
    d = {"U-SGD": u, "ENT-SGD": ent, "CENTRE-SGD": cen, "CENTRE-ENT-SGD": ce}
    if kv is not None:
        d["CENTRE-KV-SGD"] = kv
    return {str(42 + k): dict(d) for k in range(n)}


def test_arms_rules_branches():
    hi = _a(0.9, 1.0)
    v = S.arms_rules(_seeds(_a(0.3, 0.6), hi, hi))
    assert v["verdict"] == "ADAM-ARTIFACT" and v["R1_arms"] == ["ENT-SGD"] and "SGD / centred" in v["next"]
    v = S.arms_rules(_seeds(hi, _a(0.4, 0.5), hi))                 # boundaries inclusive
    assert v["verdict"] == "ADAM-ARTIFACT" and v["R1_arms"] == ["CENTRE-SGD"]
    # S_Q cut but OWN-Q lost: not R1; ENT < 0.75 so not R2 either
    assert S.arms_rules(_seeds(_a(0.3, 0.4), hi, hi))["verdict"] == "MIXED"
    # CENTRE-ENT-SGD alone cutting is not R1 (only ENT-SGD / CENTRE-SGD), and it breaks R2
    assert S.arms_rules(_seeds(hi, hi, _a(0.1, 0.9)))["verdict"] == "MIXED"
    v = S.arms_rules(_seeds(_a(0.8, 1.0), _a(0.75, 1.0), _a(2.0, 1.0)))
    assert v["verdict"] == "KEY-WALL" and v["R2_holds"] and "Method 1" in v["next"] and v["low_own_q"] == []
    # an SGD arm that barely learned still counts toward R2 (as specified) but is flagged, report-only
    v = S.arms_rules(_seeds(_a(0.8, 1.0), _a(0.9, 0.1), hi))
    assert v["verdict"] == "KEY-WALL" and v["low_own_q"] == ["s42 CENTRE-SGD", "s43 CENTRE-SGD"]
    assert "per arm" in v["rules"]["R1"]
    # R1 on one seed only -> MIXED
    per = _seeds(hi, hi, hi)
    per["42"] = {**per["42"], "ENT-SGD": _a(0.2, 0.9)}
    v = S.arms_rules(per)
    assert v["verdict"] == "MIXED" and not v["R1"]["ENT-SGD"]
    # ratios are per seed, against that seed's U-SGD
    per = _seeds(_a(0.3, 1.2), hi, hi, u=_a(1.0, 2.0))
    per["43"] = {**per["43"], "U-SGD": _a(0.5, 2.0), "ENT-SGD": _a(0.15, 1.0)}
    v = S.arms_rules(per)
    assert v["verdict"] == "ADAM-ARTIFACT" and abs(v["ratios"]["43"]["ENT-SGD"]["S_Q_vs_U_SGD"] - 0.3) < 1e-12
    # a reversal passes the cut literally and is flagged
    v = S.arms_rules(_seeds(_a(-0.6, 0.8), hi, hi))
    assert v["verdict"] == "ADAM-ARTIFACT" and v["reversal"] == ["s42 ENT-SGD", "s43 ENT-SGD"]
    # report arms carry ratios, never decide
    v = S.arms_rules(_seeds(hi, hi, hi, kv=_a(0.0, 1.0)))
    assert v["verdict"] == "KEY-WALL" and v["ratios"]["42"]["CENTRE-KV-SGD"]["S_Q_vs_U_SGD"] == 0.0


def test_arms_rules_undefined_void_incomplete():
    hi = _a(0.9, 1.0)
    assert S.arms_rules(_seeds(hi, hi, hi, u=_a(1.0, 0.0)))["verdict"] == "UNDEFINED"
    assert S.arms_rules(_seeds(hi, hi, hi, u=_a(None, 1.0)))["verdict"] == "UNDEFINED"
    assert S.arms_rules(_seeds(hi, hi, hi, u=_a(-0.2, 1.0)))["verdict"] == "UNDEFINED"
    v = S.arms_rules(_seeds(_a(0.3, 0.6), hi, hi), {"U-SGD": ["differs from the plain SGD night"]})
    assert v["verdict"] == "VOID" and "U-SGD" in v["void_arms"]
    assert S.arms_rules(_seeds(_a(0.3, 0.6), hi, hi), {"CENTRE-ENT-SGD": ["x"]})["verdict"] == "VOID"
    assert S.arms_rules(_seeds(_a(0.3, 0.6), hi, hi), {"CENTRE-KV-SGD": ["x"], "U": ["y"], "ENT-SGD": []})["verdict"] \
        == "ADAM-ARTIFACT"
    per = _seeds(hi, hi, hi)
    del per["43"]["CENTRE-SGD"]
    assert S.arms_rules(per)["verdict"] == "INCOMPLETE"
    assert S.arms_rules({})["verdict"] == "INCOMPLETE"
    v = S.arms_rules(_seeds(_a(0.3, 0.6), hi, hi, n=1))
    assert v["verdict"] == "INCOMPLETE" and v["provisional"] == "ADAM-ARTIFACT"
    assert S.arms_rules(_seeds(_a(0.3, 0.6), hi, hi, n=1), min_seeds=1)["verdict"] == "ADAM-ARTIFACT"


def _f(sq, share=None, med=None):
    return {"S_Q": sq, "S_Q_logit": sq, "M": {"share_after_ge_min": share, "median_after": med}}


def _t(u, low, n=2, sgd=None):
    return {str(42 + k): {"U": u, "U-LOWLR": low, **({"U-SGD": sgd} if sgd else {})} for k in range(n)}


def test_traj_rules_branches():
    v = S.traj_rules(_t(_f(0.5, 0.9, 4.0), _f(0.4)))
    assert v["T1"] is True and v["T2"] is False and v["T3"] is True
    assert S.NEXT["T1"] in v["next"] and S.NEXT["T3"] in v["next"] and S.NEXT["T2"] not in v["next"]
    v = S.traj_rules(_t(_f(0.8, 0.79, 2.0), _f(0.8)))
    assert v["T1"] is False and v["T2"] is True and v["T3"] is False and v["next"] == [S.NEXT["T2"]]
    assert S.traj_rules(_t(_f(1.2), _f(0.7)))["T2"] is False        # the low-lr arm outgrows the shared mode
    assert S.traj_rules(_t(_f(1.2), None))["T2"] is None             # low-lr not read: undefined
    assert S.traj_rules(_t(_f(0.6), None))["T2"] is False            # U already below 0.8: T2 cannot hold
    assert S.traj_rules(_t(_f(None), _f(0.9)))["T1"] is None
    assert S.traj_rules(_t(_f(0.3, None), _f(0.9)))["T3"] is None
    per = _t(_f(0.3, 0.9), _f(0.9))
    per["43"] = {**per["43"], "U": _f(0.7, 0.5)}
    v = S.traj_rules(per)
    assert v["T1"] is False and v["T3"] is False                    # both seeds needed
    v = S.traj_rules(_t(_f(0.3), _f(0.9), n=1))
    assert v["T1"] is True and v["provisional"]
    assert S.traj_rules({})["T1"] is None
    v = S.traj_rules(_t(_f(0.3), _f(0.9), sgd=_f(0.2)))
    assert v["S_Q"]["42"]["U-SGD"] == 0.2


def test_traj_points():
    assert S.traj_points(480, S.TRAJ_POINTS) == [30, 60, 120, 240]
    assert S.traj_points(4, (1, 2, 4, 8)) == [1, 2]
    assert S.traj_points(3, (0, 3)) == []


# ---------------------------------------------------------------- centred credit
def _specs(p, m=torch.ones):
    out = {}
    for t in TEXTS:
        ids = p.cortex.pipe.encode(t)
        mm = m(len(ids)) if callable(m) else m
        out[tuple(ids)] = {l: {"k": mm, "v": mm} for l in range(L)}
    return out


def _mu(seed=3, v=False):
    g = torch.Generator().manual_seed(seed)
    return {l: {"k": 0.5 * torch.randn(8, generator=g), "v": (0.5 * torch.randn(16, generator=g) if v else None)}
            for l in range(L)}


def _g(p, hook, ids):
    p.zero_grad()
    with hook:
        p(ids, _base())[0].pow(2).sum().backward()
    return {(f, l): getattr(p, f)[str(l)].grad.detach().clone() for f in ("A_k", "B_k", "A_v", "B_v")
            for l in range(L)}


def test_centred_forward_is_the_plain_forward_bit_for_bit():
    p = _tiny()
    ids = p.cortex.pipe.encode(TEXTS[2])
    plain = p(ids, _base())[0]
    with S.CentreHook(p, _specs(p), _mu(v=True)) as h:
        out = p(ids, _base())[0]
    assert torch.equal(plain, out) and "forward" not in p.__dict__ and "_cmix" not in p.__dict__
    T = len(ids)
    assert h.rec["centred_rows"] == {"k": T * L, "v": T * L} and h.rec["centred_forwards"] == 1
    assert 0 < h.rec["centred_kept_norm_sum"]["k"] / (T * L) and h.rec["centred_shift_sum"]["v"] > 0


def test_centred_credit_is_k_minus_mu_on_A_and_k_minus_mu_times_A_on_B():
    p = _tiny()
    ids = p.cortex.pipe.encode(TEXTS[0])
    T = len(ids)
    sp = _specs(p)
    g_plain = {}
    p.zero_grad()
    p(ids, _base())[0].pow(2).sum().backward()
    g_plain = {(f, l): getattr(p, f)[str(l)].grad.detach().clone() for f in ("A_k", "B_k", "A_v", "B_v")
               for l in range(L)}
    g_none = _g(p, S.CentreHook(p, sp, {}), ids)                       # no mu: the plain credit
    g_zero = _g(p, S.CentreHook(p, sp, {l: {"k": torch.zeros(8), "v": None} for l in range(L)}), ids)
    g_mask = _g(p, A.CreditHook(p, "mask", sp, {}), ids)
    for k in g_plain:
        assert torch.equal(g_none[k], g_mask[k]) and torch.equal(g_zero[k], g_mask[k])
        assert torch.allclose(g_none[k], g_plain[k], atol=1e-6, rtol=1e-5)
    mu = _mu()
    g_mu = _g(p, S.CentreHook(p, sp, mu), ids)
    # A_k: credit (k - mu)^T g = k^T g - mu (sum_t g_t)^T; sum_t g_t from the single-row mask credits (k_t g_t^T)
    rows = A._tap_rows(p, _base(), p.cortex.pipe, [TEXTS[0]])[0]["rows"]
    for l in range(L):
        s = torch.zeros(p.A_k[str(l)].shape[1])
        for t in range(T):
            m = torch.zeros(T)
            m[t] = 1.0
            gt = _g(p, A.CreditHook(p, "mask", _specs(p, m), {}), ids)[("A_k", l)]
            u = rows[l]["k"][t]
            s += u @ gt / (u @ u)
        d = g_mu[("A_k", l)] - g_none[("A_k", l)]
        assert torch.allclose(d, -torch.outer(mu[l]["k"], s), atol=1e-5), l
        # B_k: credit ((k - mu) A)^T g: the change is rank 1 along mu A_k
        dB = g_mu[("B_k", l)] - g_none[("B_k", l)]
        ma = mu[l]["k"] @ p.A_k[str(l)].detach()
        assert dB.abs().max() > 0
        rB = (dB - torch.outer(ma, ma @ dB / (ma @ ma))).abs().max() / dB.abs().max()
        assert rB < 1e-4, (l, float(rB))
        # v path not centred (mu_v None): its credit is the plain one
        assert torch.equal(g_mu[("A_v", l)], g_none[("A_v", l)]) and torch.equal(g_mu[("B_v", l)], g_none[("B_v", l)])
    # the v path centred too (CENTRE-KV): the A_v change is rank 1 along mu_v
    mkv = _mu(v=True)
    g_kv = _g(p, S.CentreHook(p, sp, mkv), ids)
    for l in range(L):
        dv = g_kv[("A_v", l)] - g_none[("A_v", l)]
        mv = mkv[l]["v"]
        rv = (dv - torch.outer(mv, mv @ dv / (mv @ mv))).abs().max() / dv.abs().max()
        assert dv.abs().max() > 0 and rv < 1e-4, (l, float(rv))


def test_centred_night_draws_and_first_loss_equal_U_and_the_update_differs():
    p0, p1 = _tiny(), _tiny()
    sp = _specs(p0)
    with A.CreditHook(p0, "off", sp) as h0:
        l0 = _sleep(p0)
    with S.CentreHook(p1, sp, _mu()) as h1:
        l1 = _sleep(p1)
    assert h0.draws == h1.draws and l0[0] == l1[0] and not _same(_state(p0), _state(p1))
    assert h1.rec["centred_forwards"] == len(h1.draws) == 8


def test_centre_void():
    rec = {"engaged": {"centred_rows": {"k": 60, "v": 0}, "centred_shift_sum": {"k": 30.0, "v": 0.0}}}
    assert S.centre_void(rec, ("k",), 60) == []
    assert S.centre_void(rec, ("k",), 61)
    assert S.centre_void(rec, ("k", "v"), 60)                          # v path never centred
    rec["engaged"]["centred_shift_sum"]["k"] = 0.0                     # mu = 0: the credit did not move
    assert S.centre_void(rec, ("k",), 60)


# ---------------------------------------------------------------- SGD engagement
def test_u_sgd_equals_the_plain_sgd_night_bit_for_bit():
    p0, p1, p2 = _tiny(), _tiny(), _tiny()
    r0, r1 = {}, {}
    with A.sgd_swap(0.1, r0):
        l0 = _sleep(p0)                                             # no hook at all
    with A.CreditHook(p1, "off", _specs(p1)) as h1, A.sgd_swap(0.1, r1):
        l1 = _sleep(p1)
    l2 = _sleep(p2)                                                 # Adam
    assert r0["calls"] == r1["calls"] == 1 and l0 == l1 and _same(_state(p0), _state(p1))
    assert len(h1.draws) == 8 and not _same(_state(p0), _state(p2))


# ---------------------------------------------------------------- the lived stream
def test_lived_mean_is_adapter_free_and_the_row_mean():
    p = _tiny()
    texts = S.lived_texts([("My cat is called Pixel.", "What a lovely name."), ("I live in Norwich.", "Nice.")])
    assert texts[0] == "User: My cat is called Pixel.\n\nAssistant: What a lovely name.\n\n"
    lv = S.lived_mean(p, _base(), p.cortex.pipe, texts)
    assert p.enabled and "_cmix" not in p.__dict__
    assert lv["n_rows"] == sum(len(p.cortex.pipe.encode(t)) for t in texts) and lv["n_texts"] == 2
    q = _tiny()
    with torch.no_grad():                       # B = 0: the adapters add exact zeros, so adapters-on rows = off rows
        for d in (q.B_k, q.B_v):
            for prm in d.values():
                prm.zero_()
    rows = A._tap_rows(q, _base(), q.cortex.pipe, texts)
    for l in range(L):
        k = torch.cat([r["rows"][l]["k"] for r in rows])
        v = torch.cat([r["rows"][l]["v"] for r in rows])
        assert torch.allclose(lv["mu"][l]["k"], k.mean(0), atol=1e-6)
        assert torch.allclose(lv["mu"][l]["v"], v.mean(0), atol=1e-5)
    lv2 = S.lived_mean(q, _base(), q.cortex.pipe, texts)              # other adapters: the same mean (adapters off)
    assert all(torch.equal(lv["mu"][l][x], lv2["mu"][l][x]) for l in range(L) for x in ("k", "v"))


def test_lived_rows(tmp_path):
    f = tmp_path / "u.json"
    f.write_text(json.dumps({"seeds": {"42": {"lived": [
        {"day": 1, "rows": [{"you": "a", "brain": "b"}]}, {"day": 2, "rows": [{"you": "c", "brain": "d"}]},
        {"day": 3, "rows": [{"you": "e", "brain": "f"}]}]}}}))
    assert S.lived_rows(str(f), 42) == [("a", "b"), ("c", "d")]
    with pytest.raises(ValueError, match="no lived"):
        S.lived_rows(str(f), 43)


# ---------------------------------------------------------------- trace (sleep()'s own hook) is read-only
def test_trace_reads_leave_the_night_bit_for_bit():
    w = A.build_world(42)
    p0, p1 = _tiny(), _tiny()
    eps = [(t, 1.0 + 0.3 * k) for k, t in enumerate(TEXTS)]
    l0 = sl.sleep(p0, _base(), eps, ["Bread is baked.\n\n"], steps=6, lr=1e-2, kl_weight=1.0, seed=1)
    out = {}
    tr = ((2, 4), lambda: {"read": S.sq_read(p1, _base(), p1.cortex.pipe, w)}, out)
    l1 = sl.sleep(p1, _base(), eps, ["Bread is baked.\n\n"], steps=6, lr=1e-2, kl_weight=1.0, seed=1, trace=tr)
    assert l0 == l1 and _same(_state(p0), _state(p1))
    assert [x["step"] for x in out["points"]] == [2, 4, 6]
    assert S._read_diff(out["points"][-1]["read"], S.sq_read(p1, _base(), p1.cortex.pipe, w)) == 0.0


# ---------------------------------------------------------------- CLI
def test_cli_help_and_parse():
    a = S.parse_args(["--seeds", "42,43"])
    assert a.seeds == [42, 43] and a.stage == "arms" and a.steps == 30 and a.traj_steps == 480
    assert a.traj_points == S.TRAJ_POINTS and a.sgd_grid == A.SGD_GRID and a.low_lr == 1.25e-4
    assert "_scratch_sq" in a.work and a.out == S.OUT_DEFAULT
    assert S.parse_args(["--stage", "traj", "--sgd-lr", "0.3"]).sgd_lr == 0.3
    with pytest.raises(SystemExit):
        S.parse_args(["--traj-steps", "0"])
    with pytest.raises(SystemExit):
        S.parse_args(["--stage", "x"])
    r = subprocess.run([sys.executable, "-m", "brain.experiments.sq_s0", "--help"], cwd=ROOT, capture_output=True,
                       text=True, env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
    assert r.returncode == 0 and all(f in r.stdout for f in ("--stage", "--traj-steps", "--traj-points", "--lived-json",
                                                               "--sgd-lr", "--data-root"))


# ---------------------------------------------------------------- end to end on a tiny lived life (CPU, no weights)
def _lived_json(path, seed):
    from brain.eval import life
    from brain.eval import life_weekly as LW
    from brain.eval import life_weekly_bank as WB
    bank = life.use_split("dev")
    ups = WB.updates("dev")
    sched = LW.build_days(seed, "dev", bank, ups, LW.draws(seed, bank))
    lived = [{"day": d["day"], "rows": [{"you": t["text"], "brain": "Okay, noted."} for t in d["turns"]]}
             for d in sched[:2]]
    with open(path, "w") as fh:
        json.dump({"seeds": {str(seed): {"lived": lived}}}, fh)


def test_end_to_end_arms_and_traj_on_a_tiny_life_never_write_a_source_home(tmp_path, small, monkeypatch):
    from brain.brain import Brain
    monkeypatch.setattr(Brain, "_plastic", _stub_plastic_of)
    # the random tiny cortex may give no positive own-told gain; force the pick (the pure picker is aew's, tested there)
    monkeypatch.setattr(A, "pick_sgd_lr", lambda own_u, grid: {"lr": 0.1, "grid": grid, "forced_by_test": True,
                                                               "matched": True, "log_mismatch": 0.0, "edge": False})
    root = str(tmp_path / "brain_data")
    _live_tiny(root, 43, False)
    lived = str(tmp_path / "lived.json")
    _lived_json(lived, 43)
    hashes = {d: _tree_hash(os.path.join(root, d)) for d in os.listdir(root)}
    out, work = str(tmp_path / "out"), str(tmp_path / "work")
    bkw = json.dumps({k: v for k, v in KW.items() if k != "sleep_on_restart"})
    common = ["--seeds", "43", "--data-root", root, "--work", work, "--out", out, "--brain-kw", bkw]
    old = A.MINI_STEPS
    v = S.main(["--stage", "arms", "--steps", "3", "--sgd-grid", "0.1,1.0", "--lived-json", lived] + common,
               cortex=SampStub(), log=lambda *x: None)
    assert A.MINI_STEPS == old and not os.path.exists(work)
    assert {d: _tree_hash(os.path.join(root, d)) for d in os.listdir(root)} == hashes   # sources untouched
    res = json.load(open(os.path.join(out, "sq_s0.json")))
    ar = res["arms"]
    assert v["arms"] == ar["rules"]["verdict"] == "INCOMPLETE"          # one seed: provisional only
    assert ar["rules"]["provisional"] in ("ADAM-ARTIFACT", "KEY-WALL", "MIXED") or ar["rules"].get("why")
    sd = ar["seeds"]["43"]
    assert set(sd["metrics"]) == {"U", "U-SGD", "ENT-SGD", "CENTRE-SGD", "CENTRE-ENT-SGD", "CENTRE-KV-SGD"}
    assert set(sd["grid"]) == {"0.1", "1.0"}
    assert sd["bit_exact"]["U_SGD_equals_PLAIN_SGD"] and sd["bit_exact"]["first_last_loss_equal"]
    assert sd["lived"]["matches_home"] and sd["lived"]["n_rows"] > 0 and sd["lived"]["heard_episodes"] > 0
    for arm in ("U-SGD", "CENTRE-SGD", "CENTRE-KV-SGD"):
        assert arm not in sd["void"], sd["void"]
    for arm in ("ENT-SGD", "CENTRE-ENT-SGD"):
        assert all("no located entity row" in x for x in sd["void"].get(arm, [])), sd["void"]
    for arm, e in sd["engaged"].items():
        assert e["steps_run"] == 3 and e["n_draws"] == 3 and e["draws_equal_U"]
        assert sd["metrics"][arm]["before_max_diff_vs_U"] == 0.0
        assert sd["metrics"][arm]["legacy_transfer_sib_diff"] < 1e-9
    ec = sd["engaged"]["CENTRE-SGD"]
    assert ec["centred_rows"]["k"] > 0 and ec["centred_rows"]["v"] == 0 and ec["centred_shift_mean"]["k"] > 0
    assert ec["centred_kept_norm_mean"]["k"] > 0
    assert sd["engaged"]["CENTRE-KV-SGD"]["centred_rows"]["v"] == ec["centred_rows"]["k"]
    assert sd["engaged"]["ENT-SGD"]["sgd_lr"] == 0.1 and sd["engaged"]["U"]["sgd_lr"] is None
    m = sd["metrics"]["U"]
    for r in m["rows"]:
        assert r["dlogp"] == r["lp_after"] - r["lp_before"] and r["dlogit"] == r["logit_after"] - r["logit_before"]
    assert {"S_Q", "S_Q_logit", "M", "abs", "transfer_sib_q", "transfer_sib_told"} <= set(m)
    assert abs(sd["metrics"]["U-SGD"]["cos_update_vs_U_SGD"] - 1.0) < 1e-6
    # stage 2: the trajectory reads the arms stage's lr and merges into the same files
    v2 = S.main(["--stage", "traj", "--traj-steps", "4", "--traj-points", "1,2,4,8"] + common, cortex=SampStub(),
                log=lambda *x: None)
    assert {d: _tree_hash(os.path.join(root, d)) for d in os.listdir(root)} == hashes
    assert not os.path.exists(work) and A.MINI_STEPS == old
    res = json.load(open(os.path.join(out, "sq_s0.json")))
    assert "arms" in res and "traj" in res and res["arms"]["rules"]["verdict"] == "INCOMPLETE"
    tr = res["traj"]
    assert tr["constants"]["sgd_lr"] == 0.1 and tr["constants"]["points"] == [1, 2, 4]
    assert set(v2["traj"]) == {"T1", "T2", "T3"} and tr["void_arms"] == {}, tr["void_arms"]
    ts = tr["seeds"]["43"]
    assert set(ts["arms"]) == {"U", "U-SGD", "U-LOWLR"}
    for arm, a in ts["arms"].items():
        assert [p["step"] for p in a["series"]] == [1, 2, 4] and a["steps_run"] == 4 and a["n_draws"] == 4
        assert a["draws_equal_U"] and a["last_read_vs_after_max_abs"] == 0.0
        assert "rows" in a["series"][-1] and "rows" not in a["series"][0]
    assert ts["arms"]["U-SGD"]["sgd_lr"] == 0.1
    # the low-lr arm really ran at a lower lr: a smaller update than U
    assert ts["arms"]["U-LOWLR"]["update_norm"] < ts["arms"]["U"]["update_norm"]
    md = open(os.path.join(out, "sq_s0.md")).read()
    assert "## Arms" in md and "## Trajectory" in md and "| pooled | U-SGD |" in md and "T1 EARLY-PHASE" in md
