# Capability: Episodic recall
# Record: brain/research/2026-12-15-sleep-allocation-design-round.md (section 6, Step 0a);
#   brain/research/2026-12-15-ckg-0a-prereg.md
# Expected-fail: none (CKG Step 0a's gate math, key / threshold training, controls, every ladder branch on synthetic
#   rows, the references reproducing SCREEN.md, and on the real 0.1B cortex, CPU: the frozen layer-L read equals
#   PlasticCortex's forward, is deterministic, and the states step leaves the banked home and the RNG untouched)
"""CKG Step 0a (brain/experiments/ckg_0a.py). Run with --basetemp on disk (e.g. --basetemp=_scratch/alloc/pytest):
/tmp is RAM on the reference host."""
import json
import os
import random

import numpy as np
import pytest
import torch

from brain.experiments import ckg_0a as K


# ================================================================ pure helpers
def test_partner_derangement():
    assert [K.partner_of(s) for s in K.FIT_SEEDS] == [201, 202, 203, 204, 205, 200]
    assert [K.partner_of(s) for s in K.EVAL_SEEDS] == [207, 208, 209, 210, 211, 206]
    with pytest.raises(ValueError):
        K.partner_of(42)


def test_person_bin_equals_cds():
    from brain.experiments import cds_step0
    assert K.PERSON == cds_step0.PERSON


def test_body_span_and_prefix_cut():
    frame, tail = [24281, 59], [261]
    ids = [24281, 59, 4035, 21417, 4600, 45395, 37173, 47, 261]
    assert K.body_span(ids, frame, tail) == (2, 8)
    nll = [0.1, 0.2, 5.0, 3.0, 0.5, 1.0, 9.0, 0.3, 0.2]   # onset " My" (5.0) excluded; peak " Pixel" (9.0)
    assert K.prefix_cut(nll, 2, 8) == 6                    # 1.0 < 4.5: the span is the peak alone
    nll2 = [0.1, 0.2, 5.0, 3.0, 0.5, 6.0, 9.0, 0.3, 0.2]   # 6.0 >= 4.5: the span starts one token earlier
    assert K.prefix_cut(nll2, 2, 8) == 5
    assert K.prefix_cut(nll2, 2, 3) is None                # a one-token body has no prefix
    assert K.prefix_cut([0, 0, 9.0, 1.0], 2, 4) == 3       # the onset is never the peak: prefix holds >= 1 body token


def test_fragment_rule():
    ids = list(range(100, 112))
    bs, be = 2, 11
    for p in K.FRAG_PS:
        for k in range(20):
            f = K.fragment(ids, bs, be, p, K.frag_rng(200, 3, p, k))
            assert f[:2] == ids[:2] and f[-1] == ids[-1]               # frame and tail kept
            assert 1 <= len(ids) - len(f) <= (be - bs) - 1              # >= 1 dropped, >= 1 body token kept
            assert f == K.fragment(ids, bs, be, p, K.frag_rng(200, 3, p, k))   # deterministic
    assert K.fragment(ids, bs, be, 1.0, random.Random(0)) != ids[:bs] + ids[be:]   # p = 1 still keeps one token
    assert K.fragment(ids, bs, be, 0.0, random.Random(0)) != ids                    # p = 0 still drops one


def test_within_night_derangement():
    days = [1] * 5 + [2] * 7 + [3] * 2 + [4]
    pi = K.within_night_derangement(days, 206)
    assert sorted(pi) == list(range(len(days)))
    for b, a in enumerate(pi):
        assert days[a] == days[b]
        assert a != b or days.count(days[b]) == 1
    assert pi == K.within_night_derangement(days, 206) and pi != K.within_night_derangement(days, 207)


def test_gate_trace_and_lam_free_rows():
    c = [0.1, 0.6, 0.2, -0.3, 0.1]
    m, g = K.gate_trace(c, 0.8, 0.5, 0.05)
    assert m[1] == 0.6 and m[2] == pytest.approx(0.48) and m[3] == pytest.approx(0.384)
    assert g[1] > 0.5 > g[2]
    for lam in (0.0, 0.5, 0.9):   # row-level open (max_t m >= theta) is lam-free for theta > 0
        mm, _ = K.gate_trace(c, lam, 0.5, 0.05)
        assert max(mm) == max(c)
    # rows are read from the gate's own m (gate_max): equal to gate_trace, and to max c when that is > 0
    ct = torch.tensor([c, [-0.5, -0.9, -0.95, -0.6, -0.99]]).T   # (T, 2): group 1 never positive
    best, arg = K.gate_max(ct, 0.8)
    for g in range(2):
        mm, _ = K.gate_trace(ct[:, g].tolist(), 0.8, 0.0, 1.0)
        assert float(best[g]) == pytest.approx(max(mm)) and int(arg[g]) == mm.index(max(mm))
    assert float(best[0]) == pytest.approx(0.6) and int(arg[0]) == 1
    # theta <= 0 (random arm): decay lifts m above every c, so max c would misread the gate
    assert float(best[1]) == pytest.approx(-0.5 * 0.8 ** 4) and float(best[1]) > max(ct[:, 1].tolist())
    keys = {"mus": torch.zeros(1, 2), "mu_id": torch.tensor([0]), "K": torch.tensor([[1.0, 0.0]]),
            "theta": torch.tensor([-0.45])}
    X = torch.tensor([[-0.5, 0.8660254], [-0.9, 0.4358899]])  # cos with k: -0.5, -0.9
    part = {"X": X, "off": np.array([0, 2]), "ids": np.array([5, 6]), "entries": [{"role": "probe", "cls": "U"}]}
    monkey = K.is_person
    try:
        K.is_person = lambda t: False
        r = K.apply_rows(part, keys)[0]
    finally:
        K.is_person = monkey
    assert r["margin"][0] == pytest.approx(-0.5 - -0.45 + 0.1, abs=1e-6)   # max m = max(-0.5, 0.8 x -0.5 = -0.4) - theta
    assert r["margin"][0] >= 0 and r["peak"] == [6]                         # opens through the gate's m, not max c


def test_fit_text_strips_question_turns():
    t, a = K.fit_text("User: What's your name?\n\nAssistant: My name is Nova.")
    assert t == "Assistant: My name is Nova.\n\n" and a and "?" not in t and "What" not in t
    t, a = K.fit_text("User: My cat is called Pixel.")
    assert t == "User: My cat is called Pixel.\n\n" and not a
    mat, _ = _synthetic()
    bad = dict(mat, entries=[dict(e, text="User: What's your name?\n\nAssistant: Nova.") if e["role"] == "ep" and
                             e["j"] == 0 else e for e in mat["entries"]])
    with pytest.raises(ValueError):
        K.problem(bad, HP, "ckg")                            # question text in an episode's fit text is refused


def test_auroc_and_pooled_key():
    assert K.auroc([3, 4], [1, 2]) == 1.0 and K.auroc([1], [1]) == 0.5 and K.auroc([], [1]) is None
    X = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    assert torch.allclose(K.pooled_key(X, [3.0, 1.0]), torch.tensor([0.75, 0.25]))
    assert torch.allclose(K.pooled_key(X, None), torch.tensor([0.5, 0.5]))
    assert torch.allclose(K.pooled_key(X, [0.0, 0.0]), torch.tensor([0.5, 0.5]))   # all-zero weights -> uniform


def test_cos_tokens_and_seg_max():
    g = torch.Generator().manual_seed(0)
    X = torch.randn(10, 6, generator=g)
    mus = torch.randn(2, 6, generator=g)
    mu_id = torch.tensor([1, 0, 1])
    Kk = torch.randn(3, 6, generator=g)
    c = K.cos_tokens(X, mus, mu_id, Kk)
    for b in range(3):
        ref = torch.nn.functional.cosine_similarity(X - mus[mu_id[b]], Kk[b][None, :], dim=1)
        assert torch.allclose(c[:, b], ref, atol=1e-6)
    segs = [[0, 1, 2], [5], [3, 4, 5, 6, 7, 8]]
    v, a = K.seg_max(c, K.pad_index(segs, 10))
    for i, s in enumerate(segs):
        assert torch.allclose(v[i], c[s].max(0).values)
        assert a[i].tolist() == c[s].argmax(0).tolist()       # position inside the segment


# ================================================================ key fit + threshold training (synthetic)
def _synthetic(G=6, C=16, seed=0, n_frag=3, noise=0.35):
    """A fake material part: G episodes over 2 nights, each a cluster around its own direction plus a shared frame
    direction; fragments are noisy copies; keep and dream texts are frame + random."""
    g = torch.Generator().manual_seed(seed)
    frame = torch.randn(C, generator=g)
    dirs = torch.randn(G, C, generator=g)
    ents, Xs, nl = [], [], []

    def add(e, x):
        ents.append(e)
        Xs.append(x)
        nl.append(np.ones(len(x), np.float32))
    for j in range(G):
        T = 6
        x = frame[None, :] + dirs[j][None, :] * torch.linspace(0.2, 1.0, T)[:, None] + noise * torch.randn(T, C, generator=g)
        add({"role": "ep", "j": j, "day": 1 + (j >= G // 2), "cut": 4}, x)
        for k in range(n_frag):
            add({"role": "frag", "j": j, "day": 1 + (j >= G // 2), "p": 0.15, "k": k},
                x[1:] + noise * torch.randn(T - 1, C, generator=g))
    for k in range(3):
        add({"role": "keep"}, frame[None, :] + torch.randn(5, C, generator=g))
    for k in range(4):
        add({"role": "dream"}, frame[None, :] + torch.randn(5, C, generator=g))
    X = K.ln(torch.cat(Xs))
    off = np.cumsum([0] + [len(x) for x in Xs])
    return {"seed": 300 + seed, "X": X, "nll": np.concatenate(nl), "ids": np.zeros(len(X), np.int32), "off": off,
            "entries": ents, "cat": {"ok": True}}, dirs


HP = {"tau": 0.05, "theta0": 0.3, "frag_p": 0.15}


def _own_open(mat, keys):
    es, off = mat["entries"], mat["off"]
    c = K.cos_tokens(mat["X"], keys["mus"], keys["mu_id"], keys["K"])
    G = c.shape[1]
    own = wrong = 0
    for i, e in enumerate(es):
        if e["role"] != "ep":
            continue
        v = c[int(off[i]):int(off[i + 1])].max(0).values - keys["theta"]
        own += bool(v[e["j"]] >= 0)
        wrong += sum(bool(v[b] >= 0) for b in range(G) if b != e["j"])
    return own, wrong


def test_problem_masks_and_arms():
    mat, _ = _synthetic()
    pr = K.problem(mat, HP, "ckg")
    G = pr["G"]
    assert G == 6 and len(pr["segs"]) == 6 * (1 + 1 + 3) + 7
    for b in range(G):
        own = [s for s in range(len(pr["segs"])) if pr["src"][s] == b]
        assert pr["pos"][:, b].nonzero().flatten().tolist() == own                         # full + prefix + frags
        assert not (pr["pos"][:, b] & pr["neg"][:, b]).any()
        assert int(pr["neg"][:, b].sum()) >= K.NEG_MIN                                     # >= 12 negatives per group
    assert [pr["skind"][s] for s in range(len(pr["segs"])) if pr["src"][s] == 0] == ["full", "prefix", "frag", "frag", "frag"]
    to = K.problem(mat, HP, "tellings_only")
    assert all(to["skind"][s] == "full" for s in to["pos"][:, 0].nonzero().flatten().tolist())
    assert torch.equal(to["neg"], pr["neg"])
    assert torch.count_nonzero(K.problem(mat, HP, "no_mu")["mus"]) == 0
    sh = K.problem(mat, HP, "shuffled")
    assert all(a != b for b, a in enumerate(sh["srcg"]))
    assert all(sh["birth"][b] == sh["birth"][a] for b, a in enumerate(sh["srcg"]))         # within-night
    for b in range(G):
        assert sh["pos"][:, b].nonzero().flatten().tolist() == [s for s in range(len(sh["segs"]))
                                                                if sh["src"][s] == sh["srcg"][b]]
    rd = K.problem(mat, HP, "random")
    g = torch.Generator().manual_seed(mat["seed"] + K.RAND_OFFSET)
    assert torch.equal(rd["k0"], torch.randn(G, mat["X"].shape[1], generator=g))
    un = K.problem(mat, HP, "uniform")
    assert torch.allclose(un["mus"], pr["mus"], atol=1e-6)   # unit nll weights: uniform == weighted here
    # mu is the birth night's mean of z_enc, and frozen (the same tensor at every night)
    assert pr["mu_id"].tolist() == [0, 0, 0, 1, 1, 1]
    bad = dict(mat, entries=mat["entries"] + [{"role": "probe", "cls": "P"}])
    with pytest.raises(ValueError):
        K.problem(bad, HP, "ckg")                            # no question row can enter the fit


def test_train_gate_learns_own_keys_and_controls():
    torch.manual_seed(0)
    mat, _ = _synthetic()
    rng0 = torch.get_rng_state()
    ck = K.fit_home(mat, HP, "ckg")
    assert torch.equal(rng0, torch.get_rng_state())          # training draws no global RNG
    assert not torch.equal(ck["K"], K.problem(mat, HP, "ckg")["k0"])                      # keys trained
    assert not torch.allclose(ck["theta"], torch.full_like(ck["theta"], HP["theta0"]))   # thresholds trained
    own, wrong = _own_open(mat, ck)
    assert own == 6 and wrong == 0
    assert [n["night"] for n in ck["info"]["nights"]] == [1, 2] and [n["groups"] for n in ck["info"]["nights"]] == [3, 6]
    assert ck["info"]["neg_min"] >= K.NEG_MIN
    # the minimum is over EVERY night (night 1: 3 living groups, fewer negatives than at night 2)
    pr = K.problem(mat, HP, "ckg")
    sd, bt = torch.tensor(pr["sday"]), torch.tensor(pr["birth"])
    n1 = int((pr["neg"] & (sd <= 1)[:, None])[:, bt <= 1].sum(0).min())
    n2 = int(pr["neg"].sum(0).min())
    assert n1 < n2 and ck["info"]["neg_min"] == min(n1, n2)
    rd = K.fit_home(mat, HP, "random")
    assert torch.equal(rd["K"], K.problem(mat, HP, "random")["k0"])                     # random key fixed
    assert not torch.allclose(rd["theta"], torch.full_like(rd["theta"], HP["theta0"]))  # theta learned identically
    sh = K.fit_home(mat, HP, "shuffled")
    own_sh, _ = _own_open(mat, sh)
    assert own_sh <= 1                                       # retrained on deranged labels: groups open on pi(b)
    again = K.fit_home(mat, HP, "ckg")
    assert torch.equal(again["K"], ck["K"]) and torch.equal(again["theta"], ck["theta"])   # deterministic


def test_gradients_reach_key_and_theta():
    mat, _ = _synthetic(G=4)
    pr = K.problem(mat, HP, "ckg")
    Kp = pr["k0"].clone().requires_grad_(True)
    th = torch.full((pr["G"],), 0.3, requires_grad=True)
    c = K.cos_tokens(pr["X"], pr["mus"], pr["mu_id"], Kp)
    v, _ = K.seg_max(c, K.pad_index(pr["segs"], pr["X"].shape[0]))
    loss = torch.nn.functional.softplus(-(v - th) / 0.05)[pr["pos"]].mean() + \
        torch.nn.functional.softplus((v - th) / 0.05)[pr["neg"]].mean()
    loss.backward()
    assert Kp.grad.abs().sum() > 0 and th.grad.abs().sum() > 0


# ================================================================ bars + ladder on synthetic rows
G = 8


def _row(cls, targets=(), opens=(), kind="H", item="x", **kw):
    m = [-0.5] * G
    for b in opens:
        m[b] = 0.1
    r = {"cls": cls, "kind": kind, "item": item, "q": f"{cls}{random.random()}", "targets": list(targets),
         "margin": m, "peak": [1] * G, "peak_person": [False] * G, "peak_frame": [False] * G, "n_pos": 10,
         "n_person": 1, "n_frame": 2, "verb": True}
    r.update(kw)
    return r


def _home(seed, own=8, wrong=0, opn=0, nn=0, rew=8, frame=0, weekly=0, reply=0, verb=8, lower_open=False):
    rows = []
    for i in range(8):
        t = i % G
        op = ([t] if i < own else []) + ([(t + 1) % G] if i < wrong else [])
        rows.append(_row("P", [t], op, verb=i < verb, item=("dan", "nova", "x")[min(i, 2)]))   # 2 identity rows
        rows.append(_row("P'", [t], [t] if i < rew else []))
    for i in range(7):
        rows.append(_row("U", [], [0] if i < opn else [], kind="open-chat"))
        if i < opn and lower_open:
            rows[-1]["margin"][0] = 0.05   # open false below every told row: the open<=2/42 offset keeps the told rows
    for i in range(5):
        rows.append(_row("N", [], [0] if i < nn else [], kind="never"))
    for i in range(10):
        rows.append(_row("frame", [], [0] if i < frame else [], frame_own=[1]))
    for i in range(10):
        rows.append(_row("weekly", [], [0] if i < weekly else [], label="uncued", w=1, in_store=False))
    rows.append(_row("weekly", [], [0], label="uncued", w=5, in_store=True))   # excluded from the bar
    for i in range(20):
        rows.append(_row("reply", [], [3] if i < reply else []))
    return {"seed": seed, "rows": rows}


def _arms(ckg=None, shuf=None, rand=None, **kw):
    base = {"own": 8, "rew": 8}
    homes = lambda d: [_home(s, **{**base, **kw, **(d or {})}) for s in K.EVAL_SEEDS]   # noqa: E731
    return {"ckg": homes(ckg), "shuffled": homes(shuf or {"own": 1, "rew": 1}),
            "random": homes(rand or {"own": 1, "rew": 1})}


REFS = {"rho546": {"auroc_told_open": 0.972}}


def _verdict(arms, refs=REFS, checks=None):
    return K.evaluate(arms, refs, checks)


def test_ladder_pass():
    r = _verdict(_arms())
    assert r["verdict"] == K.PASS, (r["passes"], r["kills"], r["reasons"])
    m = r["arms"]["ckg"]
    assert m["told_own"] == {"k": 48, "n": 48} and m["open_any"]["n"] == 42 and m["nn_any"]["n"] == 30
    assert m["told_own_nonid"] == {"k": 36, "n": 36} and m["told_own_identity"] == {"k": 12, "n": 12}
    assert m["weekly_uncued"]["n"] == 60                                  # the in-store row is excluded
    assert m["auroc_told_open"] == 1.0


def test_ladder_instrument_fail_first():
    r = _verdict(_arms(ckg={"verb": 7, "own": 2}))   # verbatim 42/48 < 44: no verdict even though a KILL would stand
    assert r["verdict"] == K.IFAIL


@pytest.mark.parametrize("ckg,shuf,name", [
    ({"own": 5, "rew": 5}, None, "own-open <= 30/48 at open false <= 2/42"),
    ({"own": 7, "wrong": 7, "rew": 7}, None, "own-open within 5 of wrong-group open"),
    ({"frame": 3}, None, "frame-sharing false > 25%"),
    ({"rew": 3}, None, "reworded < 0.4 x scripted"),
    (None, {"own": 7, "rew": 7}, "CKG within 6 of label-shuffled"),
])
def test_ladder_each_kill(ckg, shuf, name):
    r = _verdict(_arms(ckg=ckg, shuf=shuf))
    assert r["verdict"] == K.KILL and r["kills"][name] is True, (r["kills"], r["reasons"])


def test_ladder_at2_offset():
    # 7/7 open rows open in every home -> the offset lifts above them; own-open at that offset is what the KILL reads
    arms = _arms(ckg={"opn": 7})
    r = _verdict(arms)
    m = r["arms"]["ckg"]
    assert m["open_any"]["k"] == 42 and m["told_own_at2"]["k"] == 0   # all margins tie at 0.1: nothing survives
    assert r["verdict"] == K.KILL and r["kills"]["own-open <= 30/48 at open false <= 2/42"]


@pytest.mark.parametrize("ckg,bar", [
    ({"own": 7, "rew": 7}, "own-open >= 38/48 with open false <= 2/42"),     # 42 own but ...
    ({"nn": 3}, "never/neardup any-open <= 12/30"),
    ({"weekly": 2}, "weekly uncued any-open <= 10%"),
    ({"reply": 2}, "own-reply opens <= 5%"),
    ({"frame": 2}, "frame-sharing false <= 10%"),
    ({"rew": 4}, "reworded own-open >= 0.6 x scripted"),
    ({"wrong": 1}, "wrong-group opens on told <= 10%"),
])
def test_ladder_between(ckg, bar):
    arms = _arms(ckg=ckg)
    if bar.startswith("own-open"):
        arms = _arms(ckg={"own": 8, "opn": 1, "lower_open": True})   # 6/42 open false > 2/42, own 48/48, no KILL
    r = _verdict(arms)
    assert r["verdict"] == K.BETWEEN and r["passes"][bar] is False, (r["passes"], r["kills"])


def test_ladder_companion_non_identity():
    # pooled 40/48 >= 38 but only 28/36 non-identity rows open (all 12 identity rows open): the pre-declared companion
    # fails, so the identity rows alone cannot carry a PASS
    arms = _arms()
    for n, h in enumerate(arms["ckg"]):
        told = [x for x in h["rows"] if x["cls"] == "P"]
        for x in told[7:] + (told[6:7] if n < 2 else []):
            x["margin"] = [-0.5] * G
    r = _verdict(arms)
    m = r["arms"]["ckg"]
    assert m["told_own"]["k"] == 40 and m["told_own_nonid"] == {"k": 28, "n": 36}
    assert r["passes"]["own-open >= 38/48 with open false <= 2/42"] is True
    assert r["passes"]["companion: non-identity own-open >= 29/36"] is False and r["verdict"] == K.BETWEEN
    arms = _arms()
    for h in arms["ckg"]:
        for x in h["rows"]:
            if x["cls"] == "P" and x["item"] == "x":
                x["item"] = "dan"                                # denominators: identity must be 12, non-identity 36
    assert _verdict(arms)["verdict"] == K.UNDEF


def test_ladder_controls_auroc_person_and_structure():
    r = _verdict(_arms(rand={"own": 5, "rew": 5}))          # random 30 > 48 - 12 = 36? no: 30 <= 36 holds -> PASS
    assert r["verdict"] == K.PASS
    r = _verdict(_arms(rand={"own": 7, "rew": 7}))          # random 42 > 36
    assert r["verdict"] == K.BETWEEN and r["passes"]["label-shuffled and random each <= CKG - 12"] is False
    r = _verdict(_arms(), refs={"rho546": {"auroc_told_open": 1.0}})
    assert r["passes"]["told AUROC vs open >= rho546's - 0.02"] is True
    arms = _arms(ckg={"opn": 2, "own": 8})                   # 12 open rows tie with told: AUROC drops
    r = _verdict(arms)
    assert r["passes"]["told AUROC vs open >= rho546's - 0.02"] is False
    arms = _arms()
    for h in arms["ckg"]:
        for x in h["rows"]:
            x["peak_person"] = [True] * G
    r = _verdict(arms)
    assert r["passes"]["person-bin share <= position share + 0.05"] is False and r["verdict"] == K.BETWEEN
    r = _verdict(_arms(), refs={})                           # a PASS input missing, nothing failed -> UNDEFINED
    assert r["verdict"] == K.UNDEF
    arms = _arms()
    arms = {k: v[:5] for k, v in arms.items()}
    assert _verdict(arms)["verdict"] == K.UNDEF              # home set != s206-211
    assert _verdict(_arms(), checks={"s206 probe unchanged since fit": False})["verdict"] == K.VOID


def test_select_rule():
    g = [{"i": 0, "told_own": 40, "open_any": 3, "rew_own": 30, "nn_any": 5},
         {"i": 1, "told_own": 35, "open_any": 2, "rew_own": 20, "nn_any": 9},
         {"i": 2, "told_own": 35, "open_any": 1, "rew_own": 25, "nn_any": 9},
         {"i": 3, "told_own": 35, "open_any": 0, "rew_own": 25, "nn_any": 4}]
    assert K.select(g)["i"] == 3
    assert K.select([dict(x, open_any=5 + x["i"]) for x in g])["i"] == 0


def test_references_reproduce_screen():
    if not os.path.exists(K.SCREEN):
        pytest.skip("no SCREEN.json")
    r = K.screen_refs()
    assert (r["rho546"]["told"]["k"], r["rho546"]["open"]["k"], r["rho546"]["nn"]["k"]) == (40, 0, 12)   # SCREEN.md
    assert r["rho546"]["auroc_told_open"] == pytest.approx(0.972, abs=1e-3)
    assert (r["R"]["told"]["k"], r["R"]["open"]["k"], r["R"]["nn"]["k"]) == (27, 0, 10)
    assert r["rho3"]["missing"] == 0 and r["rho3"]["told"]["n"] == 48


def test_read_once(tmp_path):
    (tmp_path / "READ.json").write_text("{}")
    with pytest.raises(SystemExit):
        K.main(["read", "--results", str(tmp_path)])
    with pytest.raises(SystemExit):
        K.main(["fit", "--results", str(tmp_path)])   # no refit after the read


# ================================================================ 0.1B CPU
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


def test_frozen_read_equals_plastic_forward(cortex01):
    fr = K.Frozen(cortex01, l_key=cortex01.n_layers)
    ids = fr.pipe.encode("User: My cat is called Pixel.\n\n")
    with torch.no_grad():
        xk, lg, st = fr.run(ids, fr.base)
        lg2, st2 = fr.p(ids, fr.base)
    assert torch.equal(lg, lg2) and all(torch.equal(a, b) for a, b in zip(st, st2))
    x, nll = fr.read(ids)
    x2, nll2 = fr.read(ids)
    assert x.dtype == torch.float16 and x.shape == (len(ids), cortex01.model.n_embd)
    assert torch.equal(x, x2) and torch.equal(nll, nll2)                      # deterministic
    assert torch.allclose(x.float().mean(1), torch.zeros(len(ids)), atol=2e-2)   # LN'd (no affine)
    lp = torch.log_softmax(lg2[:-1].float(), -1)
    assert torch.allclose(nll[1:], -lp.gather(1, torch.tensor(ids[1:])[:, None])[:, 0], atol=1e-5)
    fr6 = K.Frozen(cortex01, l_key=6)
    x6, _ = fr6.read(ids)
    assert not torch.equal(x6, x) and torch.equal(fr6.read(ids)[0], x6)
    # a causal prefix: the prefix's states are the full read's first tokens
    xp, _ = fr6.read(ids[:5])
    assert torch.allclose(xp.float(), x6[:5].float(), atol=1e-3)


def test_states_smoke_no_home_mutation(cortex01, tmp_path, monkeypatch):
    from brain.brain import Brain
    from brain.experiments.rmr_reads import rng_hash
    home, partner = K.home_of(200), K.home_of(201)
    if home is None or partner is None:
        pytest.skip("no banked B* homes")

    def no_brain(*a, **k):
        raise AssertionError("states must not open a Brain")
    monkeypatch.setattr(Brain, "__init__", no_brain)
    h0, r0 = K.home_hash(home), rng_hash()
    meta = K.run_states(home, cortex01, str(tmp_path), partner=partner, smoke=True, l_key=6, log=lambda s: None)
    assert meta["ok"] and meta["checks"]["home_equal"] and meta["checks"]["rng_equal"]
    assert K.home_hash(home) == h0 and rng_hash() == r0
    mat, probe = K.load_part(200, "mat", str(tmp_path)), K.load_part(200, "probe", str(tmp_path))
    assert {e["role"] for e in mat["entries"]} <= K.MAT_ROLES and {e["role"] for e in probe["entries"]} == {"probe"}
    for p in (mat, probe):
        assert p["X"].shape == (int(p["off"][-1]), cortex01.model.n_embd) and len(p["nll"]) == p["X"].shape[0]
    eps = [e for e in mat["entries"] if e["role"] == "ep"]
    assert all(e["cut"] is None or e["bs"] < e["cut"] < e["be"] for e in eps)
    # the 3 identity Q/A episodes are fit on their answer turn only: no question text anywhere in the fit material
    ident = [e for e in eps if e["j"] < 3]
    assert ident and all(e["answer_only"] and e["text"].startswith("Assistant:") and e["bs"] > 0 for e in ident)
    assert not any("?" in e.get("text", "") for e in mat["entries"] if e["role"] in ("ep", "frag"))
    assert not any("?" in t for t in mat["cat"]["ep_text"])
    rep = [e for e in probe["entries"] if e["cls"] == "reply"]
    assert rep and all(e["start"] > 0 for e in rep)
    # end to end on the smoke states: fit, rows, metrics (plumbing only)
    keys = K.fit_home(mat, {"tau": 0.05, "theta0": 0.3, "frag_p": 0.15}, "ckg")
    hr = K.home_rows(mat, probe, keys)
    assert len(hr["rows"]) == len(probe["entries"]) and len(hr["own_verbatim"]) == len(eps)
    K.metrics([hr])


# ================================================================ fit / read CLI end to end on synthetic state files
def _fake_states(d, seed, G=6, C=16):
    """Synthetic *_mat / *_probe parts in the states format: told questions are noisy partial copies of their episode,
    open / never / weekly / frame / replies are frame + noise."""
    g = torch.Generator().manual_seed(seed)
    frame = torch.randn(C, generator=g)
    dirs = torch.randn(G, C, generator=g)
    ep_x = lambda j, T=6: frame[None, :] + dirs[j][None, :] * torch.linspace(0.2, 1.0, T)[:, None] + \
        0.3 * torch.randn(T, C, generator=g)   # noqa: E731
    noise = lambda T=5: frame[None, :] + torch.randn(T, C, generator=g)   # noqa: E731
    mat, mx = [], []
    for j in range(G):
        mat.append({"role": "ep", "j": j, "day": 1 + (j >= G // 2), "cut": 4, "bs": 2, "be": 5, "perm": False,
                    "text": f"ep{j}", "start": 0})
        mx.append(ep_x(j))
        for p in K.FRAG_PS:
            for k in range(2):
                mat.append({"role": "frag", "j": j, "day": 1 + (j >= G // 2), "p": p, "k": k, "text": "f", "start": 0})
                mx.append(ep_x(j, 5))
    for r in ("keep",) * 3 + ("dream",) * 4:
        mat.append({"role": r, "text": r, "start": 0})
        mx.append(noise())
    pr, px = [], []

    def add(e, x):
        pr.append({"role": "probe", "item": "x", "q": f"{e['cls']}{len(pr)}", "start": 0, "targets": [], **e})
        px.append(x)
    for i in range(8):
        j = i % G
        add({"cls": "P", "kind": "H" if i < 6 else "rotating", "targets": [j], "item": ("dan", "nova", "x")[min(i, 2)]},
            ep_x(j, 4))
        add({"cls": "P'", "kind": "reworded", "targets": [j]}, ep_x(j, 4))
    for i in range(7):
        add({"cls": "U", "kind": "open-chat"}, noise())
    for i in range(5):
        add({"cls": "N", "kind": "never"}, noise())
    add({"cls": "Tp", "kind": "present", "targets": [0]}, ep_x(0))
    add({"cls": "Ta", "kind": "absent", "pair_targets": [0]}, noise())
    for i in range(3):
        add({"cls": "weekly", "kind": "uncued", "label": "uncued", "w": 2, "in_store": False}, noise())
    for i in range(2):
        add({"cls": "frame", "kind": "frame:my/name", "frame_own": [1]}, noise())
    for i in range(4):
        add({"cls": "reply", "kind": "open-chat", "start": 2}, noise())
    meta = {"kind": "ckg_0a_states", "seed": seed, "ok": True, "smoke": False, "n_eps": G}
    for name, es, xs in (("mat", mat, mx), ("probe", pr, px)):
        X = K.ln(torch.cat(xs)).half().numpy()
        for e, x in zip(es, xs):
            e["ids"] = list(range(len(x)))
        K._save(os.path.join(d, f"s{seed}_{name}"), es, X, np.ones(len(X), np.float32), {**meta, "part": name})


def test_fit_read_cli_end_to_end(tmp_path, monkeypatch):
    st, fd, rs = tmp_path / "states", tmp_path / "fit", tmp_path / "res"
    st.mkdir()
    for s in K.FIT_SEEDS + K.EVAL_SEEDS:
        _fake_states(str(st), s)
    monkeypatch.setattr(K, "GRID", K.GRID[:2])
    monkeypatch.setattr(K, "STEPS", 15)
    dirs = ["--states", str(st), "--fitdir", str(fd), "--results", str(rs), "--threads", "1"]
    assert K.main(["fit"] + dirs) == 0
    fit = json.load(open(rs / "FIT.json"))
    assert fit["hp"] in K.GRID and len(fit["grid"]) == 2 and set(fit["eval_probe_sha"]) == {str(s) for s in K.EVAL_SEEDS}
    assert K.main(["read"] + dirs) == 0
    res = json.load(open(rs / "READ.json"))
    assert res["verdict"] in (K.KILL, K.BETWEEN, K.PASS, K.IFAIL) and all(res["checks"].values())   # 48/42/30 rows
    assert res["arms"]["ckg"]["told_own"]["n"] == 48 and set(res["arms"]) == set(K.ARMS)
    assert (rs / "READ.md").read_text().startswith("# CKG Step 0a gate-only read")
    with pytest.raises(SystemExit):
        K.main(["read"] + dirs)                                              # read once
    with pytest.raises(SystemExit):
        K.main(["fit"] + dirs)
    # a states file changed after the fit -> VOID
    os.remove(rs / "READ.json")
    np.savez(str(st / "s206_probe.npz"), **{k: v for k, v in np.load(str(st / "s206_probe.npz")).items()}, extra=np.ones(1))
    assert K.main(["read"] + dirs) == 0
    assert json.load(open(rs / "READ.json"))["verdict"] == K.VOID
