"""CPU tests for the growth-search harness (additions to growth_yardstick, the plugin API, the transformer baseline,
the R5 topic shift and the scorer):
  - every OLD arm (eprop_kp_E, bptt, kn) gives the SAME result json (minus wall-clock fields) as the module pinned at
    bd2b5ffbd (the last commit before the harness), end to end through main() on a tiny stream;
  - the two reference plugins reproduce their native arm exactly;
  - the transformer plugin scores before it learns, trains with the 64-token prefix it is evaluated with, forks
    independently;
  - prep_ts: same vocab, OOV -> <unk>, held-out = last whole stories, never in the shift stream;
  - the shift readout runs for nets, plugins and KN; the scorer's leaderboard and breakthrough rule."""
import argparse
import importlib.util
import json
import os
import subprocess
import sys

import numpy as np
import pytest
import torch

from brain.experiments import growth_score as gsc
from brain.experiments import growth_yardstick as gy

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PLUG = os.path.join(ROOT, "_scratch_gs", "plugins")
PIN = "bd2b5ffbd"                                   # last commit that touched growth_yardstick.py before the harness
TIMING = {"secs", "init_secs", "eval_secs", "train_secs", "train_ms_per_Mtok", "secs_per_Mtok"}


def _pinned():
    src = subprocess.run(["git", "show", "%s:brain/experiments/growth_yardstick.py" % PIN], capture_output=True,
                         text=True, cwd=ROOT).stdout
    assert src
    path = os.path.join(os.path.dirname(gy.__file__), "_gy_pinned_%d.py" % os.getpid())
    open(path, "w").write(src)
    try:
        spec = importlib.util.spec_from_file_location("gy_pinned", path)
        mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    finally:
        os.unlink(path)
    return mod


def _toy_data(d, n_train=40_000, Vv=190, seed=0):
    rng = np.random.default_rng(seed)
    i2w = ["w%d" % i for i in range(Vv - 1 - gy.N_NAMES)] + ["<unk>"] + ["<name_%d>" % i for i in range(gy.N_NAMES)]
    for k, w in enumerate(("of", "was", "a", "the", "once", "upon", "time") + gy.CITIES[:5] + gy.JOBS[:5]):
        i2w[k] = w
    nw = Vv - 1 - gy.N_NAMES
    tr = rng.integers(0, nw + 1, n_train).astype(np.int32)
    ho = rng.integers(0, nw + 1, 5000).astype(np.int32)
    p = os.path.join(d, "data.npz")
    np.savez(p, train=tr, heldout=ho, i2w=np.array(i2w))
    json.dump({"sha": "toy"}, open(p + ".json", "w"))
    return p, i2w


def _toy_ts(d, data, i2w, n_words=30_000, seed=1):
    """A tiny TinyStories-like file: stories of known words + some OOV words, split by <|endoftext|>."""
    rng = np.random.default_rng(seed)
    vocab = [w for w in i2w[:30] if not w.startswith("<")] + ["zzoov", "qqoov"]
    stories, tot = [], 0
    while tot < n_words:
        k = int(rng.integers(20, 80))
        stories.append(" ".join(vocab[i] for i in rng.integers(0, len(vocab), k)) + ".")
        tot += k
    txt = os.path.join(d, "ts.txt")
    open(txt, "w").write(" <|endoftext|> ".join(stories))
    out = os.path.join(d, "ts.npz")
    info = gy.prep_ts(data, out, txt, n_heldout=2000)
    return out, txt, stories, info


def _strip(o):
    if isinstance(o, dict):
        return {k: _strip(v) for k, v in o.items() if k not in TIMING}
    if isinstance(o, list):
        return [_strip(v) for v in o]
    return o


def _patch(monkeypatch, *mods):
    """Tiny-stream setting: 2000-token control tail, uptake re-probe one window later (w1M is fixed by the 1M
    constant inside layout, so it is set on the layout's output, identically for every module compared)."""
    for m in mods:
        monkeypatch.setattr(m, "CONTROL_TOKENS", 2000); monkeypatch.setattr(m, "LATER_TOKENS", 4096)
        orig = m.layout

        def lay(*a, _orig=orig, **k):
            D = _orig(*a, **k)
            D["w1M"] = 1
            return D
        monkeypatch.setattr(m, "layout", lay)


def _main(mod, argv, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["gy"] + argv)
    mod.main()


@pytest.mark.parametrize("cmd", [
    ["net", "--arm", "eprop_kp_E", "--n", "8", "--lr", "0.001", "--wd", "0.05"],
    ["net", "--arm", "bptt", "--n", "8", "--lr", "0.0003", "--wd", "0.01"],
    ["net", "--arm", "eprop_kp_E", "--n", "8"],                       # default-lr path in main()
    ["kn"]])
def test_old_arms_unchanged_vs_pinned_module(tmp_path, monkeypatch, cmd):
    head = _pinned()
    _patch(monkeypatch, gy, head)
    data, _ = _toy_data(str(tmp_path))
    res = []
    for mod, tag in ((head, "head"), (gy, "new")):
        out = str(tmp_path / ("%s.json" % tag))
        torch.manual_seed(0)
        _main(mod, cmd + ["--data", data, "--out", out, "--device", "cpu"], monkeypatch)
        r = json.load(open(out))
        r["meta"]["out"] = None
        res.append(r)
    assert set(res[0]["meta"]) == set(res[1]["meta"])                # no new meta keys on an old arm
    assert _strip(res[0]) == _strip(res[1])


def _args(**kw):
    a = dict(arm="eprop_kp_E", n=8, lr=0.001, wd=0.05, seed=1, K=4, tf32=1, fork=1, device="cpu", out=None,
             max_tokens=None, plugin=None, plugin_kw=None, shift_tokens=0, ts=None)
    a.update(kw)
    return argparse.Namespace(**a)


def _D(tmp_path, monkeypatch):
    _patch(monkeypatch, gy)
    data, i2w = _toy_data(str(tmp_path))
    with np.load(data) as z:
        D = gy.layout(z["train"], z["heldout"], i2w)
    return D, gy.facts(i2w), data, i2w


@pytest.mark.parametrize("arm,plugin,lr,wd", [("eprop_kp_E", "eprop_ref.py", 0.001, 0.05),
                                              ("bptt", "bptt_ref.py", 0.0003, 0.01)])
def test_reference_plugins_reproduce_native_arm(tmp_path, monkeypatch, arm, plugin, lr, wd):
    D, fx, _, _ = _D(tmp_path, monkeypatch)
    nat = gy.run_net(D, fx, _args(arm=arm, lr=lr, wd=wd))
    plg = gy.run_net(D, fx, _args(arm="plugin", lr=None, wd=None, plugin=os.path.join(PLUG, plugin),
                                  plugin_kw=json.dumps({"n": 8, "lr": lr, "wd": wd})))
    assert plg["name"] == "ref_%s_n8_lr%g" % (arm, lr)
    assert nat["preq"] == plg["preq"]
    for a, b in zip(nat["checkpoints"], plg["checkpoints"]):
        for k in ("heldout", "control", "first1M", "probes", "dEin", "dWrec"):
            assert a[k] == b[k], k


def _tfm(V=40, seed=0, **kw):
    sys.path.insert(0, PLUG)
    try:
        import tfm
    finally:
        sys.path.remove(PLUG)
    return tfm, tfm.TfmLearner(V, {"size": "tiny", "lr": 3e-3, "warmup": 2, **kw}, seed, "cpu")


def test_tfm_scores_before_learning_with_the_eval_context():
    tfm, L = _tfm()
    g = torch.Generator().manual_seed(0)
    x1, x2 = (torch.randint(0, 40, (4, gy.T_WIN + 1), generator=g) for _ in range(2))
    ce1 = L.step(x1)
    fk = L.fork()
    ctx = torch.cat([x1[:, :-1], x2[:, :-1]], 1)                     # previous window's 64 inputs as prefix
    with torch.no_grad():
        want = torch.nn.functional.cross_entropy(fk.model(ctx, 64).reshape(-1, 40), x2[:, 1:].reshape(-1))
    ce2 = L.step(x2)
    assert torch.allclose(ce2, want, atol=1e-6) and torch.isfinite(ce1)
    # eval_mat on the same 129 tokens (pre-update fork) scores chunk 2 with exactly that context
    M = torch.cat([x1[:, :-1], x2], 1).numpy()
    with torch.no_grad():
        lg1 = fk.model(torch.as_tensor(M[:, :64]), 0)
        nl1 = torch.nn.functional.cross_entropy(lg1.reshape(-1, 40), torch.as_tensor(M[:, 1:65]).reshape(-1), reduction="none").view(4, 64)
    skip = 16
    tot = nl1[:, skip - 1:].double().sum() + want.double() * 4 * 64
    assert abs(fk.eval_mat(M, skip) - float(tot / (4 * (128 - skip + 1)))) < 1e-6


def test_tfm_learns_and_fork_is_independent():
    tfm, L = _tfm(lr=1e-2)
    x = torch.randint(0, 40, (gy.B_STREAMS, gy.T_WIN + 1), generator=torch.Generator().manual_seed(1))
    l0 = float(L.step(x))
    for _ in range(30):
        l = float(L.step(x))
    assert l < l0 - 0.1                                               # a repeated window gets easier
    before = [p.detach().clone() for p in L.model.parameters()]
    fk = L.fork()
    fparams = set(id(p) for p in fk.model.parameters())
    assert all(id(p) in fparams for g in fk.opt.param_groups for p in g["params"])
    assert not any(id(p) in fparams for p in L.model.parameters())
    for _ in range(3):
        fk.step(x)
    assert all(torch.equal(a, b) for a, b in zip(before, L.model.parameters()))
    assert not all(torch.equal(a, b) for a, b in zip(before, fk.model.parameters()))
    assert fk.net.owner is fk and L.net.owner is L
    P = np.tile(np.arange(14) % 40, (150, 1))
    fx = {"A": np.arange(50), "B": np.arange(50, 100), "C": np.arange(100, 150)}
    pr = L.probe(P, (10, 13), fx)
    assert set(pr) == {"A", "B", "C"} and all(np.isfinite(pr[s]["city"]) for s in pr)
    assert abs(L.info()["n_params"] - sum(p.numel() for p in L.model.parameters())) == 0


def test_tfm_sizes():
    tfm, _ = _tfm()
    V = gy.V
    cnt = {}
    for s in ("small", "medium"):
        a = tfm.SIZES[s]; d, Lr = a["d"], a["L"]
        cnt[s] = V * d + 128 * d + Lr * (12 * d * d + 13 * d) + 2 * d + V
    assert 30e6 < cnt["small"] < 38e6 and 85e6 < cnt["medium"] < 95e6
    m = tfm.GPT(V, 512, 8, 8, 128)
    assert sum(p.numel() for p in m.parameters()) == cnt["small"]


def test_prep_ts_same_vocab_oov_unk_heldout_last_stories(tmp_path):
    data, i2w = _toy_data(str(tmp_path))
    out, txt, stories, info = _toy_ts(str(tmp_path), data, i2w)
    w2i = {w: i for i, w in enumerate(i2w)}
    unk = w2i["<unk>"]
    with np.load(out) as z:
        tr, ho = z["train"], z["heldout"]
    allw = np.concatenate([[w2i.get(w, unk) for w in gy.WORD_RE.findall(s)] for s in stories])
    assert np.array_equal(np.concatenate([tr, ho]), allw)            # file order, nothing dropped
    assert len(ho) >= 2000 and info["n_heldout_stories"] >= 1
    k = info["n_stories"] - info["n_heldout_stories"]
    assert len(tr) == sum(len(gy.WORD_RE.findall(s)) for s in stories[:k])   # held-out = whole last stories
    assert (tr == unk).any() and tr.max() < len(i2w)
    names = [w2i["<name_%d>" % i] for i in range(gy.N_NAMES)]
    assert not np.isin(np.concatenate([tr, ho]), names).any()
    TS = gy.ts_layout(out, 3 * 4096)
    assert TS["S"].size <= len(tr) and TS["cap"] == 3 and TS["ckpts"][0] == (0, 0)


def _shift_args(tmp_path, monkeypatch, i2w, data, **kw):
    out, _, _, _ = _toy_ts(str(tmp_path), data, i2w, n_words=20_000)
    monkeypatch.setattr(gy, "SHIFT_CKPTS", (0, 4096, 8192, 20_000))
    monkeypatch.setattr(gy, "TS_PREQ_TOKENS", 4096)
    return _args(shift_tokens=3 * 4096, ts=out, **kw)


def _check_shift(sh):
    assert [c["ts_tokens"] for c in sh["ckpts"]] == [0, 4096, 8192, 3 * 4096]
    assert all(np.isfinite(c["ts_heldout"]) for c in sh["ckpts"])
    assert np.isfinite(sh["retention_loss_heldout"]) and np.isfinite(sh["retention_loss_first1M"])
    assert len(sh["preq"]) == 3


def test_shift_readout_net_plugin_and_kn(tmp_path, monkeypatch):
    D, fx, data, i2w = _D(tmp_path, monkeypatch)
    a = _shift_args(tmp_path, monkeypatch, i2w, data, fork=0)
    r = gy.run_net(D, fx, a)
    _check_shift(r["shift"])
    assert r["shift"]["wt_before"]["heldout"] == r["checkpoints"][-1]["heldout"]
    assert "shift" not in gy.run_net(D, fx, _args(fork=0))
    p = gy.run_net(D, fx, argparse.Namespace(**{**vars(a), "arm": "plugin", "plugin": os.path.join(PLUG, "tfm.py"),
                                                 "plugin_kw": json.dumps({"size": "tiny"})}))
    _check_shift(p["shift"]); assert p["name"] == "tfm_tiny" and np.isfinite(p["checkpoints"][-1]["heldout"])
    k = gy.run_kn(D, fx, a)
    _check_shift(k["shift"])
    assert k["shift"]["ckpts"][-1]["ts_heldout"] < k["shift"]["ckpts"][0]["ts_heldout"]   # counts grow on TS


def test_tfm_through_runner_with_forks(tmp_path, monkeypatch):
    D, fx, _, _ = _D(tmp_path, monkeypatch)
    r = gy.run_net(D, fx, _args(arm="plugin", lr=None, wd=None, plugin=os.path.join(PLUG, "tfm.py"),
                                plugin_kw=json.dumps({"size": "tiny", "lr": 1e-3})))
    c = r["checkpoints"][-1]
    assert set(c["probes"]) == {"pre", "inj", "later"} and c["steps"] == D["cap"] and r["plugin_info"]["n_params"] > 0


# ------------------------------------------------------------------------------------------------ scorer
def _run(name, h, mem=0.0, gain=0.0, ret=0.1, ts=(4.0, 3.5)):
    toks = [m * 1_000_000 for m in (1, 2, 4, 8)] + [15_998_976]
    cps = []
    for t, v in zip(toks, h):
        inj = {s: {"city": 3.0 - (gain if s != "C" else 0), "job": 3.0 - (gain if s != "C" else 0)} for s in "ABC"}
        cps.append({"tokens": t, "tokens_exact": t, "heldout": v, "control": 5.0 + mem, "first1M": 5.0,
                    "probes": {"pre": inj, "inj": inj, "later": inj}})
    return {"name": name, "arm": "plugin", "checkpoints": cps, "train_ms_per_Mtok": 1000.0, "peak_vram_gb": 1.0,
            "shift": {"shift_tokens": 2_000_000, "retention_loss_heldout": ret,
                      "ckpts": [{"ts_tokens": 0, "ts_heldout": 6.0}, {"ts_tokens": 500_000, "ts_heldout": ts[0]},
                                {"ts_tokens": 1_998_848, "ts_heldout": ts[1]}]}}


def test_scorer_slope_and_breakthrough(tmp_path):
    b = tmp_path / "baselines"; b.mkdir(); c = tmp_path / "cand"; c.mkdir()
    runs = {b / "tfm_small.json": _run("tfm_small", [6.0, 5.8, 5.6, 5.4, 5.2]),
            b / "tfm_medium.json": _run("tfm_medium", [6.1, 5.85, 5.6, 5.35, 5.1]),
            b / "kn3.json": {**_run("x", [6.2, 6.0, 5.8, 5.6, 5.4], mem=1.0, gain=1.0), "name": None, "arm": "kn3", "n": None,
                             "secs": 160.0},
            c / "good.json": _run("good", [6.0, 5.8, 5.5, 5.1, 4.7]),
            c / "flat.json": _run("flat", [5.0, 4.95, 4.9, 4.88, 4.86]),
            c / "forgets.json": _run("forgets", [6.0, 5.8, 5.5, 5.1, 4.7], ret=0.5)}
    for p, r in runs.items():
        json.dump(r, open(p, "w"))
    res = gsc.score([str(p) for p in runs], str(tmp_path / "board.md"))
    m = res["good"]["metrics"]
    assert abs(m["slope"] - (-0.4)) < 0.01 and m["h16"] == 4.7 and m["ts2"] == 3.5 and m["ts0.5"] == 4.0
    assert res["tfm_small"]["baseline"] and not res["good"]["baseline"]
    assert res["good"]["breakthrough"] == "YES" and res["good"]["why"] == []   # KN's memory is not the reference
    assert res["flat"]["breakthrough"] == "no" and any("slope" in w for w in res["flat"]["why"])
    assert res["forgets"]["breakthrough"] == "no" and any("ret" in w for w in res["forgets"]["why"])
    md = open(tmp_path / "board.md").read()
    assert "Ts = tfm_small" in md and "[" in md
