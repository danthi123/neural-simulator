"""CPU tests for the growth-curve yardstick: one stream order for every arm; the incremental trigram counts are exact
and score identically to the batch-fitted trigram; injection probes never occur in the stream or held-out text; the
ring E-trace equals the dense eprop_kp_E trace; a fork never touches the main learner."""
import copy

import numpy as np
import torch

from brain.experiments import faithful_lm_sameday as fl
from brain.experiments import growth_yardstick as gy

D = torch.float64


def _toy(Vv=60, n_train=40_000, seed=0):
    rng = np.random.default_rng(seed)
    i2w = ["w%d" % i for i in range(Vv - 1 - gy.N_NAMES)] + ["<unk>"] + ["<name_%d>" % i for i in range(gy.N_NAMES)]
    for k, w in enumerate(("of", "was", "a") + gy.CITIES[:5] + gy.JOBS[:5]):
        i2w[k] = w
    nw = Vv - 1 - gy.N_NAMES
    return rng.integers(0, nw + 1, n_train).astype(np.int32), rng.integers(0, nw + 1, 5000).astype(np.int32), i2w


def test_stream_order_is_one_layout_for_every_arm(monkeypatch):
    monkeypatch.setattr(gy, "CONTROL_TOKENS", 2000); monkeypatch.setattr(gy, "LATER_TOKENS", 1000)
    tr, ho, i2w = _toy(Vv=gy.N_NAMES + 40)
    a = gy.layout(tr, ho, i2w)
    b = gy.layout(tr.copy(), ho.copy(), list(i2w))
    assert np.array_equal(a["S"], b["S"]) and a["ckpts"] == b["ckpts"]
    c = gy.layout(tr, ho, i2w, max_tokens=8192)                     # a capped (smoke) run streams a PREFIX of it
    assert np.array_equal(a["S"], c["S"]) and c["cap"] == 2
    # the stream is train minus the control tail, shard b is a contiguous slice, windows overlap by one token
    S, T = a["S"], gy.T_WIN
    L = S.shape[1]
    assert np.array_equal(S.reshape(-1), tr[:-2000][:L * S.shape[0]])
    # the KN chunks cover exactly the tokens the windows feed (as targets) up to each checkpoint
    w = a["ckpts"][0][1]
    win_targets = np.concatenate([S[:, k * T + 1:k * T + T + 1] for k in range(w)], 1)
    assert np.array_equal(win_targets, S[:, 1:w * T + 1])
    assert np.array_equal(gy.ngram_keys(S, 0, w * T, 1), S[:, 1:w * T + 1].reshape(-1))


def test_incremental_trigram_counts_are_exact_and_score_like_batch_fit():
    rng = np.random.default_rng(1)
    Vv = 30
    S = rng.integers(0, Vv, (4, 400)).astype(np.int64)
    inc = gy.Counts()
    for lo, hi in ((-1, 50), (50, 51), (51, 200), (200, 399)):
        for o in (1, 2, 3):
            inc.add_keys(o, gy.ngram_keys(S, lo, hi, o, Vv))
    one = gy.Counts()
    for o in (1, 2, 3):
        one.add_keys(o, gy.ngram_keys(S, -1, 399, o, Vv))
    for o in (1, 2, 3):
        assert np.array_equal(inc.k[o], one.k[o]) and np.array_equal(inc.c[o], one.c[o])
    k3, c3 = np.unique(np.concatenate([(r[:-2] * Vv + r[1:-1]) * Vv + r[2:] for r in S]), return_counts=True)
    assert np.array_equal(inc.k[3], k3) and np.array_equal(inc.c[3], c3)
    assert inc.c[1].sum() == S.size                                  # every streamed token is a unigram count
    score_b, lv = fl.fit_discount_trigram(list(S), Vv)
    sc = gy.kn_scorer(inc, Vv)
    a, b, c = (rng.integers(0, Vv, 500) for _ in range(3))
    want = score_b(a, b, c, "kn", lv["L3"].coc_discounts(), lv["L2"]["kn"].coc_discounts(), 0.5)
    assert np.allclose(sc(a, b, c), want, rtol=0, atol=1e-12)
    tot = sum(sc(np.full(Vv, 3), np.full(Vv, 4), np.arange(Vv)))    # normalised
    assert abs(tot - 1.0) < 1e-9


def test_injection_probes_never_in_stream_or_heldout(monkeypatch):
    monkeypatch.setattr(gy, "CONTROL_TOKENS", 2000); monkeypatch.setattr(gy, "LATER_TOKENS", 1000)
    tr, ho, i2w = _toy(Vv=gy.N_NAMES + 40)
    Dd = gy.layout(tr, ho, i2w)
    fx = gy.facts(i2w)
    names = fx["F"][:, 0]
    assert len(set(names.tolist())) == gy.N_NAMES and set(names.tolist()) == set(Dd["names"].tolist())
    for M in (Dd["S"], Dd["heldout"], Dd["control"], Dd["first1M"]):
        assert not np.isin(M, names).any()
    assert set(fx["A"]) | set(fx["B"]) | set(fx["C"]) == set(range(150)) and not set(fx["A"]) & set(fx["B"])
    W = gy.injection_windows(Dd["S"], 3, fx)
    shown = [np.isin(names, x).sum() for x in W]
    seenA = sum(np.isin(names[fx["A"]], x).sum() for x in W)
    seenB = sum(np.isin(names[fx["B"]], x).sum() for x in W)
    seenC = sum(np.isin(names[fx["C"]], x).sum() for x in W)
    assert shown == [100, 50, 50] and seenA == 50 and seenB == 150 and seenC == 0
    for x in W:                                                       # each fact lands intact
        for f in fx["F"][np.isin(names, x)]:
            r, c = np.argwhere(x == f[0])[0]
            assert np.array_equal(x[r, c:c + 6], f)
    P, cols = gy.probe_matrix(fx, Dd["heldout"])
    assert np.array_equal(P[:, cols[0]], fx["F"][:, 2]) and np.array_equal(P[:, cols[1]], fx["F"][:, 5])


def _net(n=6, Vv=10, seed=3):
    net = fl.Net(n, Vv, seed, np.zeros(Vv), "cpu", D)
    with torch.no_grad():
        net.Wout.normal_(0, 0.4); net.Bkp.normal_(0, 0.3)
    return net


def test_ring_trace_equals_dense_trace_when_ring_covers_history():
    T, Bsz = 5, 3
    x = torch.randint(0, 10, (Bsz, 3 * T + 1), generator=torch.Generator().manual_seed(0))
    for K, exact in ((4, True), (1, False)):
        a = _net(); b = copy.deepcopy(a)
        tra = fl.new_traces(a, Bsz)
        trb = {"h": torch.zeros(Bsz, 6, dtype=D), "b": torch.zeros(Bsz, 6, dtype=D), "ring": []}
        for k in range(3):
            xa = x[:, k * T:(k + 1) * T + 1]
            ca = fl.eprop_window(a, "eprop_kp_E", xa, tra)[0]
            cb = gy.eprop_E_window(b, xa, trb, K)
            assert torch.allclose(ca, cb)
        same = all(torch.allclose(getattr(a, p).grad, getattr(b, p).grad, atol=1e-12) for p in ("Ein", "b", "Wout", "c", "Bkp"))
        assert same == exact
        assert b.Wrec.grad is None


def test_fork_is_independent_and_shares_nothing_with_main():
    torch.manual_seed(0)
    for arm in ("bptt", "eprop_kp_E"):
        lr_ = gy.Learner(arm, 8, 0.01, 0.01, 1, "cpu", Vv=gy.N_NAMES + 20, dtype=D)
        x = torch.randint(0, 100, (gy.B_STREAMS, gy.T_WIN + 1))
        lr_.step(x)
        before = {k: getattr(lr_.net, k).detach().clone() for k in ("Ein", "Wout", "Wrec")}
        fk = lr_.fork()
        assert fk.init_E is None and lr_.init_E is not None
        for g in fk.opt.param_groups:
            for p in g["params"]:
                assert any(p is q for q in fk.net.main()) and not any(p is q for q in lr_.net.main())
        for _ in range(3):
            fk.step(x)
        for k, v in before.items():
            assert torch.equal(getattr(lr_.net, k).detach(), v)
        assert not torch.equal(fk.net.Ein.detach(), before["Ein"]) and not torch.equal(fk.net.Wout.detach(), before["Wout"])
        if arm == "eprop_kp_E":
            assert torch.equal(fk.net.Wrec.detach(), before["Wrec"])  # frozen recurrence stays frozen in the fork


def test_slope_per_doubling():
    cps = [{"tokens_exact": 2 ** k, "heldout": 5.0 - 0.1 * k} for k in range(20, 26)]
    assert abs(gy.slope_last3(cps) + 0.1) < 1e-9
