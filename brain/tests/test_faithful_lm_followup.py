"""CPU tests for the faithful-LM follow-up (design Amendment B): the E-only arm freezes W_rec exactly and otherwise
equals eprop_kp; the stronger (discount / Kneser-Ney) trigram is normalised and beats the old interp trigram on dev;
the bar evaluator scores each bar separately."""
import math
from types import SimpleNamespace

import numpy as np
import torch

from brain.experiments import faithful_lm_followup_eval as fu
from brain.experiments import faithful_lm_sameday as fl

D = torch.float64


def _net(n=6, V=10, seed=3):
    net = fl.Net(n, V, seed, np.zeros(V), "cpu", D)
    with torch.no_grad():
        net.Wout.normal_(0, 0.4)
        net.Bkp.normal_(0, 0.3)
    return net


def test_E_only_window_leaves_Wrec_untouched_and_matches_kp_on_E():
    net, T = _net(), 5
    x = torch.randint(0, 10, (3, 2 * T + 1), generator=torch.Generator().manual_seed(0))
    g = {}
    for arm in ("eprop_kp", "eprop_kp_E"):
        tr = fl.new_traces(net, 3)
        for k in range(2):
            fl.eprop_window(net, arm, x[:, k * T:(k + 1) * T + 1], tr)
        g[arm] = (net.Wrec.grad, net.Ein.grad.clone(), net.b.grad.clone(), tr["R"].abs().sum())
    assert g["eprop_kp_E"][0] is None and g["eprop_kp"][0] is not None
    assert torch.equal(g["eprop_kp_E"][1], g["eprop_kp"][1]) and torch.equal(g["eprop_kp_E"][2], g["eprop_kp"][2])
    assert g["eprop_kp_E"][3] == 0                                   # no W_rec trace is even kept


def test_E_only_run_freezes_Wrec_exactly():
    rng = np.random.default_rng(0)
    train = np.tile(rng.integers(0, 10, 37), 40)
    args = SimpleNamespace(n=8, vocab=10, lr=3e-2, wd=0.5, streams=4, window=8)
    e = fl.run_arm("eprop_kp_E", 5, train, {}, np.zeros(10), args, torch.device("cpu"))
    kp = fl.run_arm("eprop_kp", 5, train, {}, np.zeros(10), args, torch.device("cpu"))
    assert e["dWrec"] == 0.0 and e["dEin"] > 0 and kp["dWrec"] > 0 and "cos_Bkp_WoutT" in e


def _zipf_markov(n, V, seed):
    """Synthetic corpus from a sparse second-order source with Zipfian unigrams: n-gram smoothing matters."""
    rng = np.random.default_rng(seed)
    nxt = rng.integers(0, V, (V, V, 3))
    zipf = 1.0 / np.arange(1, V + 1); zipf /= zipf.sum()
    out = [0, 1]
    for _ in range(n):
        out.append(int(nxt[out[-2], out[-1], rng.integers(0, 3)]) if rng.random() < 0.7 else int(rng.choice(V, p=zipf)))
    return np.asarray(out)


def test_discount_trigram_normalised():
    seq = _zipf_markov(20000, 30, 1)
    score, _ = fl.fit_discount_trigram(list(fl.streams(seq, 8)), 30)
    c = np.arange(30)
    for kind in ("abs", "kn"):
        for a, b in ((0, 1), (5, 7), (29, 29)):
            p = score(np.full(30, a), np.full(30, b), c, kind, (0.7, 1.1, 1.4), (0.6, 1.0, 1.5), 0.5)
            assert abs(p.sum() - 1) < 1e-9 and (p > 0).all()


def test_stronger_trigram_beats_old_on_dev():
    V = 40
    seq = _zipf_markov(60000, V, 2)
    train, dev, test = seq[:40000], seq[40000:50000], seq[50000:]
    old = fl.trigram_nll(train, dev, test, V, B=8)
    new = fl.kn_trigram_nll(train, dev, test, V, B=8)
    assert new["dev"] < old["dev"] and new["n_scored_test"] == old["n_scored_test"]
    assert math.isfinite(new["test"])


def _run(arm, seed, test, n=1024, curve=None, dWrec=1.0):
    cv = [{"frac": f, "test": (curve or [test + 0.1 * (4 - i) for i in range(5)])[i]} for i, f in enumerate(fl.CURVE_FRACS)]
    return {"arm": arm, "seed": seed, "n": n, "test": test, "curve": cv, "train_tokens_applied": 3_700_000,
            "dWrec": dWrec, "dEin": 1.0, "nan": False}


def _files(kp=3.10, kpE=3.20, bptt=3.00, kp2=3.05, bptt2=2.95, tri=3.35):
    T = {"test": tri, "dev": 3.4, "old_interp": {"dev": 3.6, "test": 3.5}, "variant": "kn", "form": "x", "D3": 0,
         "D2": 0}
    r1 = [_run(a, s, v, dWrec=(0.0 if a == "eprop_kp_E" else 1.0)) for s in fu.SEEDS_1024
          for a, v in (("bptt", bptt), ("eprop_kp", kp), ("eprop_kp_E", kpE), ("fixed", 3.5))]
    r2 = [_run(a, s, v, n=2048) for s in fu.SEEDS_2048 for a, v in (("bptt", bptt2), ("eprop_kp", kp2))]
    return [{"trigram": T, "meta": {"host": "h"}, "runs": r1}, {"trigram": T, "meta": {"host": "h"}, "runs": r2}]


def test_bars_scored_separately():
    r = fu.score(_files())
    assert r["met"] == {"B1": True, "B2": True, "B3": True, "B4": True}
    assert all(b["verdict"]["status"] == "GO" for b in r["bars"].values()) and r["preconditions"]
    r = fu.score(_files(kpE=3.12))                                   # E-only within 0.05: B1 not met, others are
    assert r["met"]["B1"] is False and r["met"]["B2"] and r["bars"]["B1"]["verdict"]["status"] == "NO-GO"
    r = fu.score(_files(kp=3.30, kpE=3.40))                         # F/G = 0.05/0.35 < 0.5, still beats trigram
    assert r["met"]["B2"] is False and r["met"]["B3"] is True
    r = fu.score(_files(kp2=3.15))                                   # 2048 worse than 1024: B4 not met
    assert r["met"]["B4"] is False
    f = _files(); f[0]["runs"][2]["dWrec"] = 0.5                     # E-only arm moved W_rec: B1 UNDEFINED
    assert fu.score(f)["bars"]["B1"]["verdict"]["status"] == "UNDEFINED"
