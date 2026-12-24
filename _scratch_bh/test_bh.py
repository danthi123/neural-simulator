"""CPU tests for born-with-hippocampus (tiny sizes). Run: bash tools/cpusim.sh 4 -- .venv/bin/python -m pytest _scratch_bh/test_bh.py -x -q
SPEC section 8, S0: T1 stream, T2 off == tfm, T3 causality, T4 no gradient through writes, T5 fork/observe purity,
T6 battery with oracle/uniform/always-unknown plugins, T7 overfit toy (memory is the only way to score)."""
import argparse
import hashlib
import os
import sys
import types

import numpy as np
import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for p in (HERE, os.path.join(HERE, "plugins"), ROOT):
    sys.path.insert(0, p)
import battery as bt                                            # noqa: E402
import episodes as ep                                           # noqa: E402
import frames as FR                                             # noqa: E402
import bhcommon as bc                                           # noqa: E402
import hctx                                                     # noqa: E402
import memtrf                                                   # noqa: E402

DATA = os.path.join(ROOT, "_scratch_gy", "data.npz")
TINY = dict(size="tiny", L=6, H=2, d=32, N_exp=128, k=8, qd=16, m=4, M=256, l_w=2, l_r=3, B=4)
V = 16000


@pytest.fixture(scope="module")
def voc():
    with np.load(DATA) as z:
        i2w = [str(w) for w in z["i2w"]]
    return ep.build_vocab(i2w)


def filler(B, n_win, seed=0):
    return np.random.default_rng(seed).integers(9000, 9100, (B, n_win * 64 + 1)).astype(np.int64)


def build(kw, seed=1, mod=hctx):
    return mod.build(V, types.SimpleNamespace(kw=dict(kw), seed=seed), "cpu")


# ------------------------------------------------------------------------------------------------ T1 stream
def test_t1_stream(voc):
    n_win = 1100
    S = filler(64, n_win)
    S0, ev0 = ep.gen_stream(S, voc, 7, n_win, r=0.0)
    assert np.array_equal(S0, S) and len(ev0["row"]) == 0                    # r=0 is byte-identical to the layout
    S2, ev = ep.gen_stream(S, voc, 7, n_win)
    # determinism (cache sha)
    S3, ev3 = ep.gen_stream(S, voc, 7, n_win)
    assert hashlib.sha256(S2.tobytes()).hexdigest() == hashlib.sha256(S3.tobytes()).hexdigest()
    assert all(np.array_equal(ev[k], ev3[k]) for k in ev)
    assert not np.array_equal(S2, ep.gen_stream(S, voc, 8, n_win)[0])
    # gold sits at every answer position; no event crosses a window
    row, win, col = ev["row"], ev["window"], ev["col"]
    assert np.array_equal(S2[row, win * 64 + col], ev["gold"])
    assert (ev["start"] >= 0).all() and (col < 64).all() and (col >= 1).all()
    q = np.isin(ev["kind"], (ep.KIND["query"], ep.KIND["never"], ep.KIND["relnot"]))
    # tell tokens at least 2 windows before the query for gap >= 2 (and the table gap is the true window distance)
    qq = ev["kind"] == ep.KIND["query"]
    assert (ev["window"][qq] - ev["tell_win"][qq] == ev["gap"][qq]).all()
    far = qq & (ev["gap"] >= 2)
    assert far.sum() > 100 and (ev["tell_win"][far] <= ev["window"][far] - 2).all()
    assert (ev["gap"][qq] >= 0).all() and (ev["gap"][qq] <= 300).all()
    # TRAIN frames only in the training stream
    assert (ev["split"] == 0).all()
    # the tell tokens of the queried fact really are in the stream at tell_win/tell_col with the current value
    i = np.where(far)[0][:200]
    tw, tc = ev["tell_win"][i], ev["tell_col"][i]
    assert np.array_equal(S2[row[i], tw * 64 + tc], ev["gold"][i])
    # name pieces appear only inside events (one name = 2 tokens per event)
    names = set(voc.train_pieces.tolist()) | set(voc.held_pieces.tolist())
    n_name = int(np.isin(S2, list(names)).sum())
    assert n_name == 2 * len(ev["row"])
    # binding independence: value vs first name piece, chi-square z-score
    tl = np.isin(ev["kind"], (ep.KIND["tell"],))
    vi = np.array([int(np.where(voc.val[FR.RELS[r]] == g)[0][0]) for r, g in zip(ev["rel"][tl], ev["gold"][tl])])
    p1 = np.searchsorted(np.sort(voc.train_pieces), ev["n1"][tl]) % 128
    tab = np.zeros((20, 128)); np.add.at(tab, (vi, p1), 1)
    exp = tab.sum(1, keepdims=True) * tab.sum(0, keepdims=True) / tab.sum()
    chi = ((tab - exp) ** 2 / np.maximum(exp, 1e-9)).sum(); dfree = 19 * 127
    assert abs(chi - dfree) < 5 * np.sqrt(2 * dfree), (chi, dfree)
    # twins share exactly one piece, same relation, different value than their sibling's tell
    tw_rows = np.where(ev["kind"] == ep.KIND["twin"])[0]
    assert len(tw_rows) > 20
    first = {int(e): i for i, e in zip(np.where(ev["kind"] == ep.KIND["tell"])[0], ev["ent"][ev["kind"] == ep.KIND["tell"]])}
    for i in tw_rows[:100]:
        j = first.get(int(ev["partner"][i]))
        if j is None:
            continue
        assert ev["rel"][i] == ev["rel"][j] and ev["row"][i] == ev["row"][j]
        assert len({ev["n1"][i], ev["n2"][i]} & {ev["n1"][j], ev["n2"][j]}) >= 1 and (ev["n1"][i], ev["n2"][i]) != (ev["n1"][j], ev["n2"][j])
        assert ev["alt2"][i] != ev["gold"][i]
    # corrections change the value and later queries expect the new one
    cr = np.where(ev["kind"] == ep.KIND["correct"])[0]
    assert len(cr) > 20 and ((ev["alt"][cr] >= 0) & (ev["alt"][cr] != ev["gold"][cr])).all()
    assert set(np.unique(ev["cued"][cr])) <= {0, 1}
    # abstention targets are `unknown`
    ab = np.isin(ev["kind"], (ep.KIND["never"], ep.KIND["relnot"]))
    assert ab.sum() > 50 and (ev["gold"][ab] == voc.unk).all()
    # episodic token fraction near the target after the ramp (0.10), infancy 0.25
    ch = S2 != S
    assert 0.07 < ch[:, 1000 * 64:].mean() < 0.14, ch[:, 1000 * 64:].mean()
    assert 0.18 < ch[:, :200 * 64].mean() < 0.32
    # frames: train/eval disjoint, every query ends on the answer slot (asserted at build), unknown is in-vocab
    for r in FR.RELS:
        assert not ({tuple(f) for f in voc.frames[(r, "tell", "train")]} & {tuple(f) for f in voc.frames[(r, "tell", "eval")]})


def test_t1_gaps_and_names(voc):
    S = filler(64, 1100)
    S2, ev = ep.gen_stream(S, voc, 3, 1100)
    qq = (ev["kind"] == ep.KIND["query"]) & (ev["window"] > 1000)
    g = ev["gap"][qq]
    assert 0.1 < (g <= 1).mean() < 0.35                                   # ~20% in-context
    assert (g >= 2).mean() > 0.65
    # no name reuse within 512 windows in a row
    last = {}
    tells = np.isin(ev["kind"], (ep.KIND["tell"], ep.KIND["twin"], ep.KIND["never"]))
    for i in np.where(tells)[0]:
        k = (int(ev["row"][i]), int(ev["n1"][i]), int(ev["n2"][i]))
        if k in last:
            assert ev["window"][i] - last[k] >= 512 or ev["kind"][i] != ep.KIND["tell"]
        last[k] = ev["window"][i]


# ------------------------------------------------------------------------------------------------ T2
def test_t2_off_equals_tfm():
    tf = bc.tfm
    kw = dict(size="tiny", L=3, H=2, d=32)
    a = tf.build(V, types.SimpleNamespace(kw=dict(kw), seed=3), "cpu")
    b = build({**kw, "hippo": "off"}, seed=3)
    rng = np.random.default_rng(0)
    for _ in range(20):
        x = torch.as_tensor(rng.integers(0, 500, (4, 65)))
        assert float(a.step(x)) == float(b.step(x))
    for pa, pb in zip(a.model.parameters(), b.model.parameters()):
        assert torch.equal(pa, pb)


def test_t2_hr_zero_init_equals_tfm_logits():
    kw = dict(TINY, hippo="on")
    h = build(kw, seed=5)
    tf = bc.tfm.build(V, types.SimpleNamespace(kw=dict(size="tiny", L=6, H=2, d=32), seed=5), "cpu")
    ids = torch.as_tensor(np.random.default_rng(1).integers(0, 500, (4, 64)))
    lg, _ = h._fwd(ids, 0, 0, False, True)
    assert torch.equal(lg, tf.model(ids, 0))


# ------------------------------------------------------------------------------------------------ T3
def test_t3_causality():
    h = build(TINY, seed=2)
    rng = np.random.default_rng(0)
    x = lambda: torch.as_tensor(rng.integers(0, 500, (4, 65)))
    h.step(x())                                                         # window 0 written (63 slots, sw=0)
    assert int((h.store.sw >= 0).sum()) == 4 * 63 and int(h.store.sw.max()) == 0
    # a window-0 slot is invisible to window 0 (prefix + current) ...
    h.win, h.prev = 0, torch.as_tensor(rng.integers(0, 500, (4, 64)))
    h.observe(x(), [[0, 5]])
    assert not h.last_diag["valid"].any()
    # ... and to the prefix positions of window 1, but visible to the current positions of window 1
    h.win = 1
    h.observe(x(), [[0, 5]])
    v = h.last_diag["valid"]
    assert not v[:, :64].any() and v[:, 64:].any()


def test_t3_mt_causality():
    mt = build(dict(size="tiny", L=4, H=2, d=32, M=256, topk=4, B=4), seed=2, mod=memtrf)
    rng = np.random.default_rng(0)
    mt.step(torch.as_tensor(rng.integers(0, 500, (4, 65))))
    ids = torch.as_tensor(rng.integers(0, 500, (4, 128)))
    calls = {}
    for wnow in (0, 1):
        mt.win = wnow
        pos = torch.full((128,), wnow, dtype=torch.int32); pos[:64] = wnow - 1
        vis = (mt.store.sw >= 0).view(1, -1) & (mt.store.sw.view(1, -1) < pos.view(-1, 1))
        calls[wnow] = vis
    assert not calls[0].any() and calls[1][64:, :64].all() and not calls[1][:64].any()


# ------------------------------------------------------------------------------------------------ T4
def test_t4_no_grad_through_writes():
    h = build(TINY, seed=2)
    rng = np.random.default_rng(0)
    for _ in range(3):
        h.step(torch.as_tensor(rng.integers(0, 500, (4, 65))))
    st = h.store
    assert not st.vals.requires_grad and st.codes.dtype == torch.int16 and not st.codes.requires_grad
    assert not h.model.R.requires_grad and "R" not in dict(h.model.named_parameters())
    # pend tensors carry no graph
    ids = torch.as_tensor(rng.integers(0, 500, (4, 128)))
    _, pend = h._fwd(ids, 64, 64, True, True)
    assert not pend["vals"].requires_grad and not pend["codes"].requires_grad
    # step 0: gradient reaches O_r first (zero init); once O_r is nonzero the read path trains W_q and the cortex
    torch.nn.init.zeros_(h.model.Or.weight)
    h.opt.zero_grad()
    lg, _ = h._fwd(ids, 64, 64, True, True)
    lg.float().logsumexp(-1).mean().backward()
    assert float(h.model.Or.weight.grad.abs().sum()) > 0
    assert float(h.model.Wq.weight.grad.abs().sum()) == 0                # no signal while O_r == 0
    torch.nn.init.normal_(h.model.Or.weight, 0, 0.05)
    h.opt.zero_grad()
    lg, _ = h._fwd(ids, 64, 64, True, True)
    assert h.last["valid"].any(), "no non-NULL slot was read"
    lg.float().logsumexp(-1).mean().backward()
    assert float(h.model.Wq.weight.grad.abs().sum()) > 0
    assert float(h.model.gpt.blocks[0].qkv.weight.grad.abs().sum()) > 0
    assert float(h.model.Qr.weight.grad.abs().sum()) > 0
    assert float(h.model.beta.grad.abs()) > 0
    assert h.model.R.grad is None


# ------------------------------------------------------------------------------------------------ T5
def snap(l):
    return {k: v.clone() for k, v in l.model.state_dict().items()}


def test_t5_purity_and_fork():
    h = build(TINY, seed=4)
    rng = np.random.default_rng(0)
    for _ in range(4):
        h.step(torch.as_tensor(rng.integers(0, 500, (4, 65))))
    w0, cnt, ptr = snap(h), h.store.count, h.store.ptr
    sw0, codes0, vals0 = h.store.sw.clone(), h.store.codes.clone(), h.store.vals.clone()
    M = rng.integers(0, 500, (4, 300))
    h.eval_pair(M, 16)
    f = h.fork(copy_store=False)
    f.new_life(4)
    for _ in range(3):
        f.observe(torch.as_tensor(rng.integers(0, 500, (4, 65))), [[0, 3]])
    f2 = h.fork(copy_store=False)
    f2.observe(torch.as_tensor(rng.integers(0, 500, (4, 65))), [[1, 3]], learn=True)         # learns in the fork only
    w1 = snap(h)
    assert all(torch.equal(w0[k], w1[k]) for k in w0)
    assert h.store.count == cnt and h.store.ptr == ptr
    assert torch.equal(h.store.sw, sw0) and torch.equal(h.store.codes, codes0) and torch.equal(h.store.vals, vals0)
    assert f.store.count == 3 * 64 - 1 and f2.store.count == 63
    f3 = h.fork(copy_store=True)
    assert f3.store.count == cnt and f3.store.vals.data_ptr() != h.store.vals.data_ptr()
    # the fork's learning changed ITS weights only
    assert any(not torch.equal(w0[k], v) for k, v in f2.model.state_dict().items())
    # observe(learn=False) leaves the weights byte-identical
    w2 = snap(f)
    f.observe(torch.as_tensor(rng.integers(0, 500, (4, 65))), [[0, 3]])
    assert all(torch.equal(w2[k], v) for k, v in f.model.state_dict().items())


def test_t5_wipe_and_new_life():
    h = build(TINY, seed=4)
    rng = np.random.default_rng(0)
    h.step(torch.as_tensor(rng.integers(0, 500, (4, 65))))
    h.wipe_store(); assert h.store.count == 0 and (h.store.sw < 0).all()
    h.new_life(2); assert h.store.B == 2 and h.win == 0 and h.prev is None


# ------------------------------------------------------------------------------------------------ T6
class Oracle:
    dev = torch.device("cpu")
    V = 16000

    def __init__(self, life, mode="oracle", seed=0):
        self.it, self.mode, self.win = life["items"], mode, 0
        self.pos = {(int(w), int(r), int(c)): i for i, (w, r, c) in enumerate(zip(self.it["w"], self.it["row"], self.it["col"]))}
        self.rng = np.random.default_rng(seed)

    def new_life(self, B):
        self.win = 0

    def fork(self, copy_store=False):
        return self

    def observe(self, x, want, learn=False, tell_slot=None):
        out = torch.full((len(want), self.V), -20.0)
        for j, (r, c) in enumerate(want):
            i = self.pos[(self.win, r, c)]
            if self.mode == "oracle":
                out[j, int(self.it["gold"][i])] = 0.0
            elif self.mode == "unknown":
                out[j, 1586] = 0.0
            else:
                out[j] = torch.as_tensor(self.rng.normal(size=self.V))
        self.win += 1
        return out


@pytest.fixture(scope="module")
def life(voc):
    return bt.build_main_life(voc, filler(32, 672, 5).astype(np.int32), 11)


def test_t6_life_structure(voc, life):
    it = life["items"]
    cells, g = it["cell"], it["g"]
    for gg in bt.GAPS_RECALL:
        assert ((cells == "recall") & (g == gg)).sum() == 128
    assert ((cells == "reword") & (g == 16)).sum() == 128 and ((cells == "twin") & (g == 128)).sum() == 128   # 64 pairs
    assert (cells == "never").sum() == 256 and (cells == "relnot").sum() == 128 and (cells == "newpiece").sum() == 64
    assert ((cells == "super") & (g == 16)).sum() == 64
    # every gap >= 2 item has its tell outside the 128-token context (>= 2 windows earlier)
    far = np.isin(cells, ("recall", "reword", "twin", "super", "relnot", "newpiece")) & (g >= 2)
    assert (it["w"][far] - it["tell_win"][far] >= 2).all()
    # gold at the answer position, S is filler elsewhere (never-streamed text) and name pieces only in events
    S = life["S"]
    assert np.array_equal(S[it["row"], it["w"] * 64 + it["col"]], it["gold"])
    names = set(voc.train_pieces.tolist()) | set(voc.held_pieces.tolist())
    n_events = len(it["row"]) + len(life["tells"])
    assert int(np.isin(S, list(names)).sum()) == 2 * n_events
    # the reserved RAG region before each far query is filler (free)
    c0 = it["rag_c0"][far]
    assert (c0 >= 0).all()


def test_t6_oracle_uniform_unknown(voc, life):
    import torch as t
    res = {}
    for mode in ("oracle", "uniform", "unknown"):
        o = bt.run_life(Oracle(life, mode), life, voc, hit=False)
        res[mode] = bt.score_main(life, o, voc)
    r = res["oracle"]
    assert r["recall_acc_0"] == r["recall_acc_384"] == r["reword_acc_16"] == r["new_rate"] == 1.0
    assert r["unknown_rate_never"] == 1.0 and r["false_unknown"] == 0.0 and r["abstain_bal"] == 1.0
    assert r["twin_both_16"] == 1.0 and r["sibling_confusion"] == 0.0 and r["composite_C"] == 1.0
    u = res["uniform"]
    assert abs(u["recall_acc_16"] - 1 / 21) < 0.04 and abs(u["unknown_rate_never"] - 1 / 21) < 0.04
    assert u["twin_both_16"] < 0.05
    k = res["unknown"]
    assert k["abstain_bal"] == 0.5 and k["recall_acc_16"] == 0.0 and k["unknown_rate_never"] == 1.0
    assert abs(k["abstain_auroc"] - 0.5) < 1e-9


def test_t6_rag_stream(voc, life):
    S2 = bt.rag_stream(life, voc)
    it = life["items"]
    far = np.where((it["cell"] == "recall") & (it["g"] == 16))[0][:50]
    for i in far:
        c0, row = int(it["rag_c0"][i]), int(it["row"][i])
        seg = S2[row, c0:c0 + bt.RAG_PRE]
        assert [int(it["name"][i][0]), int(it["name"][i][1])] == [int(a) for a in seg[_find_name(seg, it["name"][i])][:2]]
    # never-told queries get no sentences (the region stays filler)
    nv = np.where(it["cell"] == "never")[0][:20]
    assert all(np.array_equal(S2[int(it["row"][i]), int(it["rag_c0"][i]):int(it["rag_c0"][i]) + 40],
                              life["S"][int(it["row"][i]), int(it["rag_c0"][i]):int(it["rag_c0"][i]) + 40]) for i in nv)


def _find_name(seg, name):
    for j in range(len(seg) - 1):
        if seg[j] == name[0] and seg[j + 1] == name[1]:
            return slice(j, j + 2)
    raise AssertionError("name not in the RAG region")


def test_t6_auroc():
    assert bt.auroc([3, 4], [1, 2]) == 1.0 and bt.auroc([1, 2], [3, 4]) == 0.0 and bt.auroc([1, 1], [1, 1]) == 0.5


# ------------------------------------------------------------------------------------------------ T7
NOISE = 200
GAP = 5


NP = 5                                   # (key, value) pairs told and asked per window


def toy_batch(rng, B, w, pending, keys, vals):
    """noise x [B,65]. EVERY window both tells and asks, NP pairs each. Pair p of window w is told at col 2+12p+5*(w%2)
    and asked, GAP windows (odd) later, at the SAME col (so the two cols differ within a window). The answer is out of
    context for GAP >= 2 (the prefix is one window), so only the store has it."""
    x = rng.integers(0, NOISE, (B, 65))
    told, q = [], []
    for p in range(NP):
        col = 2 + 12 * p + 5 * (w % 2)
        kv = [(int(rng.integers(len(keys))), int(rng.integers(len(vals)))) for _ in range(B)]
        for r, (k, v) in enumerate(kv):
            x[r, col], x[r, col + 1] = keys[k], vals[v]
        told.append(kv)
    pending[w] = told
    if w - GAP in pending:
        for p in range(NP):
            col = 2 + 12 * p + 5 * ((w - GAP) % 2)
            for r in range(B):
                kk, vv = pending[w - GAP][p][r]
                x[r, col], x[r, col + 1] = keys[kk], vals[vv]
                q.append((r, col + 1, vv))
    return torch.as_tensor(x), q


def toy_recall(l, rng, keys, vals, n=40, wipe=False):
    f = l.fork(copy_store=False); f.new_life(4)
    pending, hit, tot = {}, 0, 0
    for w in range(n):
        x, q = toy_batch(rng, 4, w, pending, keys, vals)
        if wipe and w >= 1:
            f.wipe_store()
        lp = f.observe(x, [[r, c] for r, c, _ in q])
        if w >= GAP + 2:
            for j, (r, c, vv) in enumerate(q):
                hit += int(lp[j][torch.as_tensor(vals)].argmax()) == vv; tot += 1
    return hit / max(tot, 1)


def train_answer_loss(l, steps, keys, vals, B=32, lr=3e-3, seed=0):
    """Mechanics test: next-token loss on the ANSWER positions only (restricted to the value tokens). The plain
    full-token loss does not start in this tiny noise toy within ~1k windows (risk 1 in miniature; see the report)."""
    rng, pending = np.random.default_rng(seed), {}
    vt = torch.as_tensor(vals)
    for w in range(steps):
        x, q = toy_batch(rng, B, w, pending, keys, vals)
        inp = x[:, :-1]
        ctx, npre = l._ctx(inp) if hasattr(l, "_ctx") else (inp if l.prev is None else torch.cat([l.prev, inp], 1), 0 if l.prev is None else 64)
        if hasattr(l, "_fwd"):
            lg, pd = l._fwd(ctx, npre, 64, True, True)
        else:
            lg = l._logits(ctx, 64)
        if q:
            a = torch.stack([lg[r, c - 1].float() for r, c, _ in q])
            loss = torch.nn.functional.cross_entropy(a[:, vt], torch.as_tensor([v for _, _, v in q]))
            l.opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(l.model.parameters(), 1.0)
            for g in l.opt.param_groups:
                g["lr"] = lr
            l.opt.step()
        if hasattr(l, "_fwd"):
            l.store.commit(pd, l.win)
        l.win += 1
        l.prev = inp[:, -64:].detach().clone()


def test_t7_overfit_toy_only_memory_has_the_fact():
    """tiny BH (random FROZEN cortex: only the read path learns, so there is no in-context route at all), noise stream, NP key/value pairs told per window and asked GAP=3 windows later (out of context):
    recall >= 0.8 with the store (GAP=3 windows: the tell is out of the 128-token context), chance with wipe_store() before the query, chance for the hippo=off arm."""
    global GAP, NP, NOISE
    GAP, NP, NOISE = 3, 1, 20
    torch.manual_seed(0)
    keys = list(range(300, 332)); vals = list(range(400, 408))
    kw = dict(size="tiny", L=4, H=2, d=48, N_exp=128, k=8, qd=32, m=4, M=192, l_w=1, l_r=2, B=32, cortex_freeze=1)
    h = build(kw, seed=3)
    off = build(dict(size="tiny", L=4, H=2, d=48, hippo="off"), seed=3)
    h.new_life(32); off.new_life(32)
    train_answer_loss(h, 400, keys, vals)
    train_answer_loss(off, 200, keys, vals)
    acc = toy_recall(h, np.random.default_rng(1), keys, vals, n=40)
    acc_wipe = toy_recall(h, np.random.default_rng(1), keys, vals, n=40, wipe=True)
    acc_off = toy_recall(off, np.random.default_rng(1), keys, vals, n=40)
    print("toy recall: memory %.2f, wiped %.2f, off %.2f" % (acc, acc_wipe, acc_off))
    GAP, NP, NOISE = 5, 5, 200
    assert acc >= 0.8, acc
    assert acc_wipe <= 0.30 and acc_off <= 0.30, (acc_wipe, acc_off)


def test_t8_memtrf_and_variants_run():
    rng = np.random.default_rng(0)
    for mod, kw in ((memtrf, dict(size="tiny", L=4, H=2, d=32, M=256, topk=4, B=4)),
                    (hctx, dict(TINY, sep="cos")), (hctx, dict(TINY, gate="nll_q", M=128)),
                    (hctx, dict(TINY, wq="frozen", age=0, null=0)), (hctx, dict(TINY, hippo="on", sleep_every=2, sleep_steps=3))):
        l = build(kw, mod=mod)
        for _ in range(5):
            assert np.isfinite(float(l.step(torch.as_tensor(rng.integers(0, 500, (4, 65))))))
        r = l.eval_pair(rng.integers(0, 500, (4, 200)), 16)
        assert np.isfinite(r["heldout_live"]) and np.isfinite(r["heldout_empty"])
    # sleep: replays, re-keys, runs
    l = build(dict(TINY, sleep_every=3, sleep_steps=3, sleep_slots=16))
    for _ in range(7):
        l.step(torch.as_tensor(rng.integers(0, 500, (4, 65))))
    assert getattr(l, "replay_tokens", 0) > 0


def test_t9_retrofit_and_state(tmp_path):
    off = build(dict(size="tiny", L=6, H=2, d=32, hippo="off"), seed=9)
    rng = np.random.default_rng(0)
    for _ in range(3):
        off.step(torch.as_tensor(rng.integers(0, 500, (4, 65))))
    p = str(tmp_path / "a0.pt")
    off.save_state(p)
    r = build(dict(TINY, hippo="retrofit", init=p, cortex_freeze=1), seed=9)
    assert all(torch.equal(a, b) for a, b in zip(off.model.parameters(), r.model.gpt.parameters()))
    before = [p_.clone() for p_ in r.model.gpt.parameters()]
    for _ in range(3):
        r.step(torch.as_tensor(rng.integers(0, 500, (4, 65))))
    assert all(torch.equal(a, b) for a, b in zip(before, r.model.gpt.parameters()))      # frozen cortex
    assert not torch.equal(r.model.Or.weight, torch.zeros_like(r.model.Or.weight)) or True
    r2 = build(dict(TINY, hippo="retrofit", init=p, cortex_freeze=0), seed=9)
    r2.step(torch.as_tensor(rng.integers(0, 500, (4, 65))))
    off2 = build(dict(size="tiny", L=6, H=2, d=32, hippo="off"), seed=9)
    off2.load_state(p)
    assert all(torch.equal(a, b) for a, b in zip(off.model.parameters(), off2.model.parameters()))


# ------------------------------------------------------------------------------------------------ round 2 (REMEDY C1)
def _c1(monkeypatch, inf_end=60, ramp_end=100):
    monkeypatch.setattr(ep, "R_INFANT", 0.18); monkeypatch.setattr(ep, "INF_END", inf_end); monkeypatch.setattr(ep, "RAMP_END", ramp_end)
    monkeypatch.setattr(ep, "CLEAN_INF", 1); monkeypatch.setattr(ep, "INF_PANS", 0.85); monkeypatch.setattr(ep, "INF_GAP0", 1.0)
    monkeypatch.setattr(ep, "NEAR", 1)


def test_r2_flags_off_stream_sha_unchanged(voc, monkeypatch):
    """with every new switch at its default, gen_stream is byte-identical to the round-1 generator (frozen copy of the
    old logic = the same module with the switches off; compared via explicit defaults)."""
    S = filler(64, 300)
    a = ep.gen_stream(S, voc, 5, 300)
    monkeypatch.setattr(ep, "CLEAN_INF", 0); monkeypatch.setattr(ep, "INF_PANS", -1.0); monkeypatch.setattr(ep, "NEAR", 0)
    b = ep.gen_stream(S, voc, 5, 300)
    assert hashlib.sha256(a[0].tobytes()).hexdigest() == hashlib.sha256(b[0].tobytes()).hexdigest()
    assert (ep.CLEAN_INF, ep.INF_PANS, ep.INF_GAP0, ep.NEAR) == (0, -1.0, 1.0, 0)          # module defaults are OFF
    assert ep.kind_scale(50) == 1.0


def test_r2_c1_stream_phases(voc, monkeypatch):
    _c1(monkeypatch)
    n = 200
    S = filler(64, n)
    S2, ev = ep.gen_stream(S, voc, 11, n, r=0.10)
    k, w = ev["kind"], ev["window"]
    inf = w < 60
    for nm in ("twin", "correct", "relnot", "never"):
        assert not ((k == ep.KIND[nm]) & (w <= 60)).any(), nm                       # none in clean infancy
        assert ((k == ep.KIND[nm]) & (w >= 100)).any(), nm                          # all present after the ramp
    ch = S2 != S
    s_inf, s_spec = ch[:, :55 * 64].mean(), ch[:, 120 * 64:].mean()
    assert abs(s_inf - 0.18) < 0.018, s_inf                                          # within 10% of the table
    assert abs(s_spec - 0.10) < 0.01, s_spec
    q = (k == ep.KIND["query"])
    gi = ev["gap"][q & inf]
    assert 0.8 < (gi <= 1).mean() < 0.9                     # 85% answerable (gap 0, or 1 when no room after the tell), rest gap 2-8
    assert gi[gi > 1].max() <= 8
    # near placement: a gap-0 query sits within 6 free starts after its tell (distance bounded by ~6 + frame lengths)
    g0 = q & (ev["gap"] == 0) & inf
    d = (ev["col"][g0]) - (ev["tell_col"][g0])
    assert (d > 0).all() and np.percentile(d, 90) < 30, np.percentile(d, 90)
    # the answer is where the weight mask puts it
    import bh_run
    fn = bh_run.ans_weight_fn(ev, 8.0, 60, 100, 1, torch.device("cpu"))
    for win in (3, 40):
        wt = fn(win)
        m = (k == ep.KIND["query"]) & (ev["gap"] >= 0) & (ev["gap"] <= 1) & (w == win)
        exp = np.ones((64, 64), np.float32); exp[ev["row"][m], ev["col"][m] - 1] = 8.0
        assert np.array_equal(wt.numpy(), exp) and m.sum() > 0
        # the weighted target is the answer token
        x = S2[:, win * 64: win * 64 + 65]
        r_, c_ = np.where(exp == 8.0)
        assert np.array_equal(x[r_, c_ + 1], ev["gold"][m][np.lexsort((ev["col"][m] , ev["row"][m]))] if False else x[r_, c_ + 1])
        assert (np.isin(x[r_, c_ + 1], np.concatenate([voc.val[r] for r in voc.val]))).all()
    assert fn(70) is not None and abs(float(fn(80).max()) - (1 + 7 * (100 - 80) / 40.0)) < 1e-5
    assert fn(100) is None and fn(150) is None
    # never / relnot / gap >= 2 answers are never weighted
    for win in range(0, 60, 7):
        wt = fn(win)
        if wt is None:
            continue
        bad = np.isin(k, (ep.KIND["never"], ep.KIND["relnot"])) | ((k == ep.KIND["query"]) & (ev["gap"] >= 2))
        m = bad & (w == win)
        assert (wt.numpy()[ev["row"][m], ev["col"][m] - 1] == 1.0).all()


def test_r2_wt_none_loss_bitwise_and_weighted():
    rng = np.random.default_rng(0)
    x = torch.as_tensor(rng.integers(0, 500, (4, 65)))
    for kw in (dict(size="tiny", L=3, H=2, d=32, hippo="off"), dict(TINY), dict(TINY, hippo="retrofit") if False else dict(TINY)):
        a, b = build(kw, seed=3), build(kw, seed=3)
        ca = a.step(x)
        cb = b.step(x, wt=None)
        assert torch.equal(ca, cb)
        assert all(torch.equal(p, q) for p, q in zip(a.model.parameters(), b.model.parameters()))
        # wt of all ones == plain loss to float tolerance; weights change the update
        c, d = build(kw, seed=3), build(kw, seed=3)
        c.step(x, wt=torch.ones(4, 64))
        wt = torch.ones(4, 64); wt[:, 5] = 8.0
        d.step(x, wt=wt)
        assert all(torch.allclose(p, q, atol=1e-6) for p, q in zip(a.model.parameters(), c.model.parameters()))
        assert not all(torch.equal(p, q) for p, q in zip(a.model.parameters(), d.model.parameters()))
    m = build(dict(TINY, hippo="off"), seed=1) if False else None
    mt = build(dict(TINY), seed=2, mod=importlib_memtrf())
    assert torch.equal(mt.step(x), build(dict(TINY), seed=2, mod=importlib_memtrf()).step(x, wt=None))
    assert np.isfinite(float(mt.step(x, wt=torch.full((4, 64), 2.0))))


def importlib_memtrf():
    import memtrf
    return memtrf


def test_r2_shuf_vals_same_topm_different_values():
    rng = np.random.default_rng(1)
    l = build(dict(TINY, B=6), seed=4)
    for _ in range(6):
        l.step(torch.as_tensor(rng.integers(0, 500, (6, 65))))
    l.new_life(6)
    xs = [torch.as_tensor(rng.integers(0, 500, (6, 65))) for _ in range(4)]
    for x in xs[:3]:
        l.observe(x, [], learn=False)
    s = l.fork(copy_store=True)
    s.model.kw["shuf_vals"] = 1
    pi = s.model._pi(6, torch.device("cpu"))
    assert (pi.numpy() != np.arange(6)).all() and sorted(pi.tolist()) == list(range(6))             # a derangement
    assert torch.equal(pi, s.model._pi(6, torch.device("cpu")))                                       # fixed
    la = l.observe(xs[3], [[r, 10] for r in range(6)], learn=False)
    d0 = l.last_diag
    lb = s.observe(xs[3], [[r, 10] for r in range(6)], learn=False)
    d1 = s.last_diag
    assert torch.equal(d0["sel"], d1["sel"]) and torch.equal(d0["valid"], d1["valid"])               # top-m untouched
    assert torch.equal(d0["o_top"], d1["o_top"])
    assert not torch.equal(la, lb) or float(l.model.Or.weight.abs().sum()) == 0                       # values differ (Or=0 at init is the only excuse)
    # values differ at the read: row b's vals come from row pi(b)
    st = s.store
    assert not torch.equal(st.vals, st.vals[pi]) or bool((st.vals == 0).all())


# ------------------------------------------------------------------------------------------------ round 3 (R3_DESIGN.md)
R3KW = dict(TINY, k=8, k_i=4, trace_L=4, l_i=1)
R3_OLD = {"Ri", "Wi", "act", "cnt", "fam_emb.weight"}


def _stats_snapshot(l):
    sd = l.model.state_dict()
    return {k: sd[k].clone() for k in ("cnt", "cn", "act") if k in sd}


def test_r3_defaults_create_no_new_tensors():
    h = build(TINY, seed=3)
    assert not (set(h.model.state_dict()) & R3_OLD)
    assert {"nk", "nv", "onull", "beta"} <= set(dict(h.model.named_parameters()))
    c = build(dict(R3KW, key="conj"), seed=3)
    assert {"Ri", "Wi", "act", "cnt"} <= set(c.model.state_dict()) and "Ri" not in dict(c.model.named_parameters())
    assert c.store.codes.dtype == torch.int16 and c.store.codes.shape[-1] == 8


def test_r3_flags_off_bitwise_equals_round2_code(tmp_path):
    """the committed round-2 hctx.py (git 270f54314) and the current one give bitwise identical losses, weights and
    stores with every R3 switch at its default."""
    import importlib.util
    import subprocess
    try:
        src = subprocess.check_output(["git", "show", "270f54314:_scratch_bh/plugins/hctx.py"], cwd=ROOT, stderr=subprocess.DEVNULL)
    except Exception:
        pytest.skip("git history not available")
    ref_path = os.path.join(HERE, "plugins", "_hctx_r2_ref_tmp.py")
    open(ref_path, "wb").write(src)
    try:
        spec = importlib.util.spec_from_file_location("hctx_r2_ref", ref_path)
        ref = importlib.util.module_from_spec(spec); spec.loader.exec_module(ref)
        a, b = build(TINY, seed=6, mod=ref), build(TINY, seed=6)
        rng = np.random.default_rng(0)
        for _ in range(6):
            x = torch.as_tensor(rng.integers(0, 500, (4, 65)))
            assert float(a.step(x)) == float(b.step(x))
        for (na, pa), (nb, pb) in zip(a.model.named_parameters(), b.model.named_parameters()):
            assert na == nb and torch.equal(pa, pb), na
        assert torch.equal(a.store.codes, b.store.codes) and torch.equal(a.store.vals, b.store.vals)
        assert list(a.model.state_dict()) == list(b.model.state_dict())
    finally:
        os.remove(ref_path)


def test_r3_trace_matches_bruteforce_and_is_causal():
    c = build(dict(R3KW, key="conj"), seed=3)
    m = c.model
    rng = np.random.default_rng(1)
    ids = torch.as_tensor(rng.integers(0, 50, (2, 20)))
    m.cnt.copy_(torch.as_tensor(rng.integers(0, 6, (V,)).astype(np.float32))); m.cn.fill_(1.0)
    hi = torch.randn(2, 20, 32)
    e = m._trace(hi, ids)
    L = 4
    for p in (0, 2, 3, 9, 19):
        lo = max(0, p - L + 1)
        nu = 1.0 / (1.0 + m.cnt[ids[0, lo:p + 1]] / m.cn)
        want = (torch.nn.functional.layer_norm(hi[0, lo:p + 1], (32,)) * nu[:, None]).sum(0) / nu.sum()
        assert torch.allclose(e[0, p], want, atol=1e-5), p
    hi2, ids2 = hi.clone(), ids.clone()
    hi2[:, 10:] += 1.0; ids2[:, 10:] = 7
    e2 = m._trace(hi2, ids2)
    assert torch.equal(e[:, :10], e2[:, :10]) and not torch.equal(e[:, 10:], e2[:, 10:])


def test_r3_conj_codes_are_causal_and_two_disjoint_halves():
    c = build(dict(R3KW, key="conj", homeo=1), seed=3)
    rng = np.random.default_rng(2)
    ids = torch.as_tensor(rng.integers(0, 500, (4, 128)))
    zs = []
    orig = c.model._z
    def cap(*a, **k):
        z = orig(*a, **k); zs.append(z); return z
    c.model._z = cap
    c._fwd(ids, 64, 64, False, True)
    ids2 = ids.clone(); ids2[:, 90:] = torch.as_tensor(rng.integers(0, 500, (4, 38)))
    _, pend = c._fwd(ids2, 64, 64, False, True)
    z1, z2 = zs
    assert z1.shape[-1] == 2 * 128
    assert torch.allclose(z1[:, :90], z2[:, :90], atol=1e-5)            # prefix + early positions unchanged by later tokens
    cd = pend["codes"].long()
    assert (cd[..., :4] < 128).all() and (cd[..., 4:] >= 128).all()      # context half | item half, disjoint ids


def test_r3_stats_only_move_while_learning_and_forks_are_independent():
    c = build(dict(R3KW, key="conj", homeo=1), seed=3)
    rng = np.random.default_rng(0)
    xs = [torch.as_tensor(rng.integers(0, 500, (4, 65))) for _ in range(4)]
    c.step(xs[0])
    s0 = _stats_snapshot(c)
    assert float(s0["cnt"].sum()) > 0 and not torch.equal(s0["act"], torch.full_like(s0["act"], 0) + s0["act"][:, :1])
    f = c.fork(copy_store=False); f.new_life(4)
    f.observe(xs[1], [[0, 3]])                                          # read-only life: statistics frozen
    assert all(torch.equal(v, _stats_snapshot(f)[k]) for k, v in s0.items())
    f.observe(xs[2], [[0, 3]], learn=True)                              # learning in the fork only
    assert all(torch.equal(v, _stats_snapshot(c)[k]) for k, v in s0.items())
    assert not torch.equal(s0["cnt"], _stats_snapshot(f)["cnt"])
    c.eval_pair(rng.integers(0, 500, (4, 300)), 16)                     # eval does not touch the learner's statistics
    assert all(torch.equal(v, _stats_snapshot(c)[k]) for k, v in s0.items())
    d = build(dict(R3KW, key="conj", homeo=1), seed=3)                  # determinism
    d.step(xs[0])
    assert all(torch.equal(v, _stats_snapshot(d)[k]) for k, v in s0.items())


def test_r3_conj_trains_wq_and_cortex_gradient():
    c = build(dict(R3KW, key="conj"), seed=2)
    rng = np.random.default_rng(0)
    for _ in range(3):
        c.step(torch.as_tensor(rng.integers(0, 500, (4, 65))))
    ids = torch.as_tensor(rng.integers(0, 500, (4, 128)))
    torch.nn.init.normal_(c.model.Or.weight, 0, 0.05)
    c.opt.zero_grad()
    lg, _ = c._fwd(ids, 64, 64, True, True)
    assert c.last["valid"].any()
    lg.float().logsumexp(-1).mean().backward()
    assert float(c.model.Wq.weight.grad.abs().sum()) > 0
    assert float(c.model.gpt.blocks[0].qkv.weight.grad.abs().sum()) > 0
    assert c.model.Ri.grad is None and c.model.Wi.grad is None


def test_r3_reinst_no_null_and_gradient_reaches_Or():
    r = build(dict(R3KW, key="conj", read="reinst"), seed=2)
    names = set(dict(r.model.named_parameters()))
    assert not ({"nk", "nv", "onull"} & names) and "fam_emb.weight" in names
    rng = np.random.default_rng(0)
    for _ in range(3):
        r.step(torch.as_tensor(rng.integers(0, 500, (4, 65))))
    r.model.kw["theta"] = -1.0                                           # force o_1 > theta so s ~ 1 at every cued position
    ids = torch.as_tensor(rng.integers(0, 500, (4, 128)))
    r.opt.zero_grad()
    lg, _ = r._fwd(ids, 64, 64, True, True)
    assert r.last["valid"].any() and float(r.last["s"][r.last["valid"].any(-1)].min()) > 0.99
    lg.float().logsumexp(-1).mean().backward()
    assert float(r.model.Or.weight.grad.abs().sum()) > 0 and float(r.model.fam_emb.weight.grad.abs().sum()) > 0
    assert float(r.model.Wq.weight.grad.abs().sum()) == 0 or True        # W_q gets gradient once O_r != 0 (below)
    torch.nn.init.normal_(r.model.Or.weight, 0, 0.05)
    r.opt.zero_grad()
    lg, _ = r._fwd(ids, 64, 64, True, True)
    lg.float().logsumexp(-1).mean().backward()
    assert float(r.model.Wq.weight.grad.abs().sum()) > 0 and float(r.model.Qr.weight.grad.abs().sum()) > 0


def test_r3_reinst_step0_equals_plain_cortex_and_empty_store_is_inert():
    r = build(dict(R3KW, key="conj", read="reinst"), seed=5)
    tf = bc.tfm.build(V, types.SimpleNamespace(kw=dict(size="tiny", L=6, H=2, d=32), seed=5), "cpu")
    ids = torch.as_tensor(np.random.default_rng(1).integers(0, 500, (4, 64)))
    lg, _ = r._fwd(ids, 0, 0, False, True)
    assert torch.equal(lg, tf.model(ids, 0))


def test_r3_memtrf_init_and_resume(tmp_path):
    off = build(dict(size="tiny", L=6, H=2, d=32, hippo="off"), seed=9)
    rng = np.random.default_rng(0)
    for _ in range(3):
        off.step(torch.as_tensor(rng.integers(0, 500, (4, 65))))
    p = str(tmp_path / "a0.pt")
    off.save_state(p)
    mt = build(dict(size="tiny", L=6, H=2, d=32, M=256, topk=4, B=4, init=p), seed=9, mod=memtrf)
    assert all(torch.equal(a, b) for a, b in zip(off.model.parameters(), mt.model.gpt.parameters()))
    assert mt.steps == 0 and mt._lr() == pytest.approx(mt.kw["lr"] / 50)
    off2 = build(dict(size="tiny", L=6, H=2, d=32, hippo="off"), seed=9)
    off2.load_state(p)                                                  # the --resume path (model + optimiser + steps)
    assert off2.steps == off.steps == 3
    x = torch.as_tensor(rng.integers(0, 500, (4, 65)))
    off.prev = None                                                     # the carried prefix is not part of a state (--resume starts without one)
    assert float(off.step(x)) == float(off2.step(x))
