"""Behavioural battery for born-with-hippocampus (BH). SPEC.md section 2.4 and 4.

A "life" = 32 rows of held-out/control filler text (never streamed) with scripted episodes written over it. Every arm
gets the SAME life (same seed); names and bindings are fresh per life. The learner starts each life with an empty
store (fork(copy_store=False) + new_life). Scoring reads only the log-probs at the answer positions:
restricted accuracy = argmax over the relation's 20 values plus `unknown`.
"""
from __future__ import annotations

import math
from collections import defaultdict

import numpy as np

import episodes as ep
import frames as FR
from episodes import T, Placer

W_MAIN, B_LIFE, RAG_PRE = 672, 32, 40
GAPS_RECALL = (0, 2, 16, 128, 384)
GAPS_MID = (16, 128)
Q0 = 400


def make_filler(heldout, control, B=B_LIFE, W=W_MAIN):
    flat = np.concatenate([np.asarray(heldout).reshape(-1), np.asarray(control).reshape(-1)])
    L = len(flat) // B
    need = W * T + 1
    assert L >= need, (L, need)
    return flat[:B * L].reshape(B, L)[:, :need].astype(np.int32)


class LifeBuilder:
    def __init__(self, voc, fill, seed):
        self.voc, self.fill = voc, fill
        self.S = fill.copy()
        self.B, self.ncols = fill.shape
        self.W = (self.ncols - 1) // T
        self.plc = Placer(self.B, self.ncols)
        self.rng = np.random.default_rng(seed * 104729 + 17)
        self.used = [set() for _ in range(self.B)]
        self.items, self.tells = [], []
        self._marks = []

    # ---- primitives
    def name(self, row, held=False, share=None):
        P = ep.N_TRAIN_PIECES
        for _ in range(500):
            if held:
                p = (P + int(self.rng.integers(22)), P + int(self.rng.integers(22)))
            elif share is None:
                p = (int(self.rng.integers(P)), int(self.rng.integers(P)))
            else:
                q = int(self.rng.integers(P))
                p = (share[0], q) if self.rng.random() < 0.5 else (q, share[1])
                if p == tuple(share):
                    continue
            if p not in self.used[row]:
                self.used[row].add(p)
                return p
        raise RuntimeError("name pool exhausted")

    def _put(self, row, w, toks, min_col=0, pre=0):
        s = self.plc.place(self.rng, row, w, len(toks), min_col=min_col, pre=pre)
        if s < 0:
            return -1
        c0 = w * T + s
        self.S[row, c0:c0 + len(toks)] = toks
        self._marks.append((row, c0 - pre, c0 + len(toks)))
        return s

    def tell(self, row, w, rel, name, val, split="train", corr=False, min_col=0):
        voc = self.voc
        r = FR.RELS[rel]
        fk, fs = ("corr", "train") if corr else ("tell", split)
        fi = int(self.rng.integers(voc.nframes(r, fk, fs)))
        toks, vi = voc.render(r, fk, fs, fi, voc.name(*name), voc.val[r][val])
        s = self._put(row, w, toks, min_col=min_col)
        if s < 0:
            return None
        self.tells.append({"row": row, "c0": w * T + s, "toks": toks, "name": voc.name(*name), "w": w})
        return {"w": w, "col": s + vi, "end": s + len(toks)}

    def query(self, row, w, rel, name, gold, split="train", pre=0, min_col=0, **meta):
        voc = self.voc
        r = FR.RELS[rel]
        fi = int(self.rng.integers(voc.nframes(r, "query", split)))
        toks, vi = voc.render(r, "query", split, fi, voc.name(*name), gold)
        s = self._put(row, w, toks, min_col=min_col, pre=pre)
        if s < 0:
            return False
        it = {"row": row, "w": w, "col": s + vi, "rel": rel, "gold": int(gold), "name": voc.name(*name),
              "rag_c0": (w * T + s - pre) if pre else -1, "alt": -1, "alt2": -1, "pair": -1, "cued": -1,
              "tell_win": -1, "tell_col": -1, "cell": "", "g": -1}
        it.update(meta)
        self.items.append(it)
        return True

    def attempt(self, fn, tries=40):
        for _ in range(tries):
            snap = (len(self.items), len(self.tells), len(self._marks))
            self._marks = []
            ok = fn()
            if ok:
                return True
            for (row, c0, c1) in self._marks:
                self.plc.free[row, c0:c1] = True
                self.S[row, c0:c1] = self.fill[row, c0:c1]
            del self.items[snap[0]:], self.tells[snap[1]:]
        raise RuntimeError("could not place an item")

    # ---- items
    def val(self, rel, exclude=None):
        v = int(self.rng.integers(20 if exclude is None else 19))
        return v if exclude is None else v + (v >= exclude)

    def recall(self, row, g, cell="recall", split="train", held=False):
        rng, voc = self.rng, self.voc

        def fn():
            qw = int(rng.integers(Q0, self.W - 3))
            rel = int(rng.integers(3)); nm = self.name(row, held=held); v = self.val(rel)
            t = self.tell(row, qw - g, rel, nm, v, split)
            if t is None:
                return False
            return self.query(row, qw, rel, nm, voc.val[FR.RELS[rel]][v], split, pre=RAG_PRE if g >= 2 else 0,
                              min_col=t["end"] if g == 0 else 0, cell=cell, g=g, tell_win=qw - g, tell_col=t["col"])
        self.attempt(fn)

    def twin(self, row, g, pid):
        rng, voc = self.rng, self.voc

        def fn():
            qw = int(rng.integers(Q0, self.W - 4))
            rel = int(rng.integers(3)); a = self.name(row); b = self.name(row, share=a)
            va = self.val(rel); vb = self.val(rel, exclude=va)
            ta = self.tell(row, qw - g, rel, a, va); tb = self.tell(row, qw - g, rel, b, vb)
            if ta is None or tb is None:
                return False
            vals = voc.val[FR.RELS[rel]]
            ok = self.query(row, qw, rel, a, vals[va], pre=RAG_PRE, cell="twin", g=g, pair=pid, alt2=vals[vb],
                            tell_win=qw - g, tell_col=ta["col"])
            ok = ok and self.query(row, qw + 1, rel, b, vals[vb], pre=RAG_PRE, cell="twin", g=g, pair=pid,
                                   alt2=vals[va], tell_win=qw - g, tell_col=tb["col"])
            return ok
        self.attempt(fn)

    def supersede(self, row, g):
        rng, voc = self.rng, self.voc

        def fn():
            qw = int(rng.integers(Q0, self.W - 3))
            rel = int(rng.integers(3)); nm = self.name(row); v0 = self.val(rel); v1 = self.val(rel, exclude=v0)
            cued = 0 if rng.random() < ep.P_UNCUED else 1
            t0 = self.tell(row, qw - g - 16, rel, nm, v0)
            t1 = self.tell(row, qw - g, rel, nm, v1, corr=bool(cued))
            if t0 is None or t1 is None:
                return False
            vals = voc.val[FR.RELS[rel]]
            return self.query(row, qw, rel, nm, vals[v1], pre=RAG_PRE, cell="super", g=g, alt=vals[v0], cued=cued,
                              tell_win=qw - g, tell_col=t1["col"])
        self.attempt(fn)

    def never(self, row):
        rng, voc = self.rng, self.voc

        def fn():
            qw = int(rng.integers(Q0, self.W - 3))
            rel = int(rng.integers(3))
            return self.query(row, qw, rel, self.name(row), voc.unk, pre=RAG_PRE, cell="never")
        self.attempt(fn)

    def relnot(self, row, g):
        rng, voc = self.rng, self.voc

        def fn():
            qw = int(rng.integers(Q0, self.W - 3))
            rel = int(rng.integers(3)); nm = self.name(row); v = self.val(rel)
            t = self.tell(row, qw - g, rel, nm, v)
            if t is None:
                return False
            return self.query(row, qw, (rel + 1 + int(rng.integers(2))) % 3, nm, voc.unk, pre=RAG_PRE, cell="relnot",
                              g=g, tell_win=qw - g, tell_col=t["col"])
        self.attempt(fn)

    def background(self, row):
        rng = self.rng

        def fn():
            w = int(rng.integers(1, self.W - 1)); rel = int(rng.integers(3))
            return self.tell(row, w, rel, self.name(row), self.val(rel)) is not None
        self.attempt(fn)

    def finish(self, extra=None):
        its = self.items
        keys = ("row", "w", "col", "rel", "gold", "alt", "alt2", "pair", "cued", "tell_win", "tell_col", "g", "rag_c0")
        tab = {k: np.array([i[k] for i in its], np.int64) for k in keys}
        tab["cell"] = np.array([i["cell"] for i in its])
        tab["name"] = np.array([i["name"] for i in its], np.int64).reshape(-1, 2)
        order = np.argsort(tab["w"] * 1000 + tab["col"], kind="stable")
        tab = {k: v[order] for k, v in tab.items()}
        far = (tab["g"] >= 2) & (tab["tell_win"] >= 0) & ~np.isin(tab["cell"], ("cap_first", "cap_last"))
        assert (tab["w"][far] - tab["tell_win"][far] >= 2).all(), "a gap>=2 item has its tell inside the 128-token context"
        return {"S": self.S, "items": tab, "tells": self.tells, "W": self.W, "B": self.B, "extra": extra or {}}


def build_main_life(voc, fill, seed):
    b = LifeBuilder(voc, fill, seed)
    pid = 0
    for row in range(b.B):
        for g in GAPS_RECALL:
            for _ in range(4):
                b.recall(row, g)
        for g in GAPS_MID:
            for _ in range(4):
                b.recall(row, g, cell="reword", split="eval")
            for _ in range(2):
                b.twin(row, g, pid); pid += 1
            for _ in range(2):
                b.supersede(row, g)
        for _ in range(8):
            b.never(row)
        for g in GAPS_MID:
            for _ in range(2):
                b.relnot(row, g)
        for _ in range(2):
            b.recall(row, 16, cell="newpiece", held=True)
        for _ in range(40):
            b.background(row)
    return b.finish()


def build_capacity_life(voc, fill, seed, K):
    """K facts per row (4 per window), then 32 queries per row (16 from the first half, 16 from the last half)."""
    nw = K // 4
    b = LifeBuilder(voc, fill[:, :(nw + 12) * T + 1], seed + 91 * K)
    rng = b.rng
    for row in range(b.B):
        facts = []
        for w in range(nw):
            for _ in range(4):
                rel = int(rng.integers(3)); nm = b.name(row); v = b.val(rel)
                t = b.tell(row, w, rel, nm, v)
                assert t is not None
                facts.append((w, rel, nm, v, t["col"]))
        half = len(facts) // 2
        nq = min(16, half)
        pick = list(rng.choice(half, nq, replace=False)) + list(half + rng.choice(len(facts) - half, nq, replace=False))
        for j, fi in enumerate(pick):
            w0, rel, nm, v, col = facts[fi]
            qw = nw + 2 + j // 4
            cell = "cap_first" if fi < half else "cap_last"
            b.attempt(lambda: b.query(row, qw, rel, nm, voc.val[FR.RELS[rel]][v], pre=0, cell=cell, g=qw - w0,
                                      tell_win=w0, tell_col=col))
    life = b.finish(extra={"K": K})
    return life


def rag_stream(life, voc):
    """A6: the host exact-matches the two name tokens against the life's tells and writes the matched tell sentences,
    most recent first, into the RAG_PRE reserved tokens before the query. Returns a modified copy of S."""
    S = life["S"].copy()
    by = defaultdict(list)
    for t in life["tells"]:
        by[(t["row"], tuple(t["name"]))].append(t)
    it = life["items"]
    for i in range(len(it["row"])):
        c0 = int(it["rag_c0"][i])
        if c0 < 0:
            continue
        row, qc = int(it["row"][i]), int(it["w"][i]) * T + int(it["col"][i])
        ms = [t for t in by.get((row, tuple(int(x) for x in it["name"][i])), []) if t["c0"] < c0]
        ms.sort(key=lambda t: -t["c0"])
        buf = []
        for t in ms:
            buf.extend(t["toks"])
        buf = buf[:RAG_PRE]
        S[row, c0:c0 + len(buf)] = buf
    return S


# ------------------------------------------------------------------------------------------------ run + score
def run_life(lrn, life, voc, S=None, hit=True, progress=None, learn=False):
    """Stream the life through `lrn` (observe), collect per-item outputs. Returns dict of arrays aligned with
    life["items"] (restricted prediction among 20 values + unknown, P(unknown), gold NLL, null mass, hit)."""
    import torch
    S = life["S"] if S is None else S
    it, W, B = life["items"], life["W"], life["B"]
    n = len(it["row"])
    dev = lrn.dev
    St = torch.as_tensor(S.astype(np.int64), device=dev)
    cand = {r: torch.as_tensor(np.concatenate([voc.val[FR.RELS[r]], [voc.unk]]), device=dev) for r in range(3)}
    out = {"pred": np.zeros(n, np.int64), "p_unk": np.zeros(n), "nll": np.zeros(n), "top1": np.zeros(n, np.int64),
           "null": np.full(n, np.nan), "hit": np.full(n, np.nan), "cand_p": np.zeros((n, 21), np.float32)}
    byw = defaultdict(list)
    for i in range(n):
        byw[int(it["w"][i])].append(i)
    cap = int(getattr(getattr(lrn, "store", None), "cap", 16384) or 16384)
    for w in range(W):
        x = St[:, w * T: w * T + T + 1]
        idx = byw.get(w, [])
        want = [[int(it["row"][i]), int(it["col"][i])] for i in idx]
        slots = None
        if hit and idx and hasattr(lrn, "hit_slot"):
            slots = [(lrn.hit_slot(int(it["tell_win"][i]), int(it["col"][i]) * 0 + int(it["tell_col"][i]))
                      if it["tell_win"][i] >= 0 and it["g"][i] >= 2 else -1) for i in idx]
        kw_ = {"learn": True} if learn else {}
        lp = lrn.observe(x, want, tell_slot=slots, **kw_) if slots is not None else lrn.observe(x, want, **kw_)
        if idx:
            lpf = lp.float()
            for j, i in enumerate(idx):
                c = cand[int(it["rel"][i])]
                lc = lpf[j, c]
                pc = torch.softmax(lc, 0)
                out["pred"][i] = int(lc.argmax()); out["p_unk"][i] = float(pc[20]); out["cand_p"][i] = pc.cpu().numpy()
                out["nll"][i] = -float(lpf[j, int(it["gold"][i])]); out["top1"][i] = int(lpf[j].argmax())
            d = getattr(lrn, "last_diag", None)
            if d is not None and "w_null" in d:
                wn = d["w_null"].float().cpu().numpy()
                for j, i in enumerate(idx):
                    out["null"][i] = wn[j]
                if "w_hit" in d:
                    wh = d["w_hit"].float().cpu().numpy()
                    for j, i in enumerate(idx):
                        out["hit"][i] = wh[j] if slots[j] >= 0 else np.nan
        if progress and w % 100 == 0:
            progress(w)
    return out


def auroc(pos, neg):
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    pos, neg = pos[~np.isnan(pos)], neg[~np.isnan(neg)]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    allv = np.concatenate([pos, neg])
    _, inv, cnt = np.unique(allv, return_inverse=True, return_counts=True)
    csum = np.cumsum(cnt)
    avg_rank = csum - (cnt - 1) / 2.0                      # average 1-based rank per unique value
    r = avg_rank[inv]
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def score_main(life, out, voc):
    it = life["items"]
    cell, g = it["cell"], it["g"]
    gold_idx = np.array([int(np.where(voc.val[FR.RELS[r]] == t)[0][0]) if t != voc.unk else 20
                         for r, t in zip(it["rel"], it["gold"])])
    alt_idx = np.array([int(np.where(voc.val[FR.RELS[r]] == t)[0][0]) if t >= 0 else -1 for r, t in zip(it["rel"], it["alt"])])
    alt2_idx = np.array([int(np.where(voc.val[FR.RELS[r]] == t)[0][0]) if t >= 0 else -1
                         for r, t in zip(it["rel"], it["alt2"])])
    pred = out["pred"]
    correct = pred == gold_idx
    res = {"n_items": int(len(pred))}

    def mean(a):
        a = np.asarray(a, float)
        return float(a.mean()) if len(a) else float("nan")

    for gg in GAPS_RECALL:
        m = (cell == "recall") & (g == gg)
        res["recall_acc_%d" % gg] = mean(correct[m]); res["recall_n_%d" % gg] = int(m.sum())
        res["recall_nll_%d" % gg] = mean(out["nll"][m])
        res["recall_top1_%d" % gg] = mean(out["top1"][m] == it["gold"][m])
    for gg in GAPS_MID:
        m = (cell == "reword") & (g == gg)
        res["reword_acc_%d" % gg] = mean(correct[m])
        m = cell == "twin"; m = m & (g == gg)
        pid = it["pair"][m]
        both = [correct[m][pid == p].all() for p in np.unique(pid)]
        res["twin_both_%d" % gg] = mean(both)
        res["twin_single_%d" % gg] = mean(correct[m])
        res["sibling_confusion_%d" % gg] = mean(pred[m] == alt2_idx[m])
        m = (cell == "super") & (g == gg)
        res["new_rate_%d" % gg] = mean(correct[m]); res["stale_rate_%d" % gg] = mean(pred[m] == alt_idx[m])
        for c, nm_ in ((1, "cued"), (0, "uncued")):
            mm = m & (it["cued"] == c)
            res["new_rate_%s_%d" % (nm_, gg)] = mean(correct[mm]); res["stale_rate_%s_%d" % (nm_, gg)] = mean(pred[mm] == alt_idx[mm])
        m = (cell == "relnot") & (g == gg)
        res["relnot_unknown_%d" % gg] = mean(pred[m] == 20)
    m = cell == "never"
    res["unknown_rate_never"] = mean(pred[m] == 20)
    res["unknown_rate_relnot"] = mean(pred[cell == "relnot"] == 20)
    told = (cell == "recall") & np.isin(g, GAPS_MID)
    res["false_unknown"] = mean(pred[told] == 20)
    res["abstain_bal"] = 0.5 * (res["unknown_rate_never"] + 1 - res["false_unknown"])
    res["abstain_auroc"] = auroc(out["p_unk"][cell == "never"], out["p_unk"][told])
    res["null_auroc"] = auroc(out["null"][cell == "never"], out["null"][told])
    res["newpiece_acc"] = mean(correct[cell == "newpiece"])
    res["null_mass_told"] = mean(out["null"][told]); res["null_mass_never"] = mean(out["null"][cell == "never"])
    h = out["hit"][(cell == "recall") & (g >= 2)]
    res["hit_at_m"] = float(np.nanmean(h)) if np.isfinite(h).any() else float("nan")
    for gg in (2, 16, 128):
        hh = out["hit"][(cell == "recall") & (g == gg)]
        res["hit_at_m_%d" % gg] = float(np.nanmean(hh)) if np.isfinite(hh).any() else float("nan")
    # intrusion: the answer is a value the name had in a TRAINING episode cannot be measured here (names are fresh per
    # life); the analogue is the share of told-item errors that land on `unknown`
    res["err_to_unknown"] = mean(pred[(cell == "recall") & ~correct] == 20)
    res["composite_C"] = mean([res["recall_acc_16"], res["recall_acc_128"], res["reword_acc_16"],
                               res["reword_acc_128"], res["twin_both_16"], res["twin_both_128"]])
    res["sibling_confusion"] = mean([res["sibling_confusion_16"], res["sibling_confusion_128"]])
    res["new_rate"] = mean([res["new_rate_16"], res["new_rate_128"]])
    return res


def score_capacity(life, out, voc):
    it = life["items"]
    gold_idx = np.array([int(np.where(voc.val[FR.RELS[r]] == t)[0][0]) for r, t in zip(it["rel"], it["gold"])])
    ok = out["pred"] == gold_idx
    return {"K": life["extra"]["K"], "acc": float(ok.mean()), "acc_first": float(ok[it["cell"] == "cap_first"].mean()),
            "acc_last": float(ok[it["cell"] == "cap_last"].mean())}


def run_battery(lrn, voc, fill, seed, fork=True, S_override=None, cap_ks=(), hit=True, progress=None):
    """One main life (and the capacity lives if cap_ks) for learner `lrn`. The learner's own state is not touched
    (fork copy_store=False + new_life) unless fork=False."""
    life = build_main_life(voc, fill, seed + 1000)
    out = {}
    f = lrn.fork(copy_store=False) if fork else lrn
    f.new_life(B_LIFE)
    o = run_life(f, life, voc, S=S_override, hit=hit, progress=progress)
    out["main"] = score_main(life, o, voc)
    if fork:
        del f
    for K in cap_ks:
        try:
            cl = build_capacity_life(voc, fill, seed + 1000, K)
            f = lrn.fork(copy_store=False); f.new_life(B_LIFE)
            out["cap_%d" % K] = score_capacity(cl, run_life(f, cl, voc, hit=False), voc)
            del f
        except Exception as e:                      # keep the main battery; the error is recorded and read by the smoke check
            import traceback; out["cap_%d_error" % K] = traceback.format_exc()[-600:]
    return out, life


def run_drift(lrn, voc, Sep, w0, seed, n_stream=244):
    """Stale-key life (report-only). Fork on the TRAINING stream (Sep: int64 numpy [64, cols] = the mixed stream),
    inject 2 tells per row in window w0, stream n_stream windows with learning ON (and OFF as the control), then one
    query window. stale loss = acc(OFF) - acc(ON)."""
    import torch
    rng = np.random.default_rng(seed * 6007 + 5)
    B = Sep.shape[0]
    x0 = Sep[:, w0 * T: w0 * T + T + 1].copy()
    xq = Sep[:, (w0 + n_stream + 1) * T: (w0 + n_stream + 1) * T + T + 1].copy()
    want, gold, rels = [], [], []
    for row in range(B):
        for k, c in enumerate((4, 34)):
            rel = int(rng.integers(3)); p = (int(rng.integers(128)), int(rng.integers(128))); v = int(rng.integers(20))
            r = FR.RELS[rel]
            toks, vi = voc.render(r, "tell", "train", int(rng.integers(8)), voc.name(*p), voc.val[r][v])
            x0[row, c:c + len(toks)] = toks
            toks, vi = voc.render(r, "query", "train", int(rng.integers(6)), voc.name(*p), voc.val[r][v])
            xq[row, c:c + len(toks)] = toks
            want.append([row, c + vi]); gold.append(int(np.where(voc.val[r] == voc.val[r][v])[0][0])); rels.append(rel)
    out = {}
    for name, learn in (("off", False), ("on", True)):
        f = lrn.fork(copy_store=False); f.new_life(B)
        dev = f.dev
        f.observe(torch.as_tensor(x0, device=dev), [], learn=learn)
        for j in range(1, n_stream + 1):
            f.observe(torch.as_tensor(Sep[:, (w0 + j) * T: (w0 + j) * T + T + 1], device=dev), [], learn=learn)
        lp = f.observe(torch.as_tensor(xq, device=dev), want)
        ok = []
        for (row, c), gd, rl in zip(want, gold, rels):
            cand = torch.as_tensor(voc.val[FR.RELS[rl]], device=dev)
            ok.append(int(lp[len(ok)][cand].argmax()) == gd)
        out["acc_" + name] = float(np.mean(ok))
        del f
    out["stale_loss"] = out["acc_off"] - out["acc_on"]
    return out


def run_sleep_life(lrn, voc, fill, seed, heldout=None):
    """B6 (Tier 2). hot facts: told, queried once +16 windows (read count rises), then sleep, wipe_store, queried again.
    cold facts: told, never queried before the sleep (not replayed). Lesion = the same without sleep."""
    rng_seed = seed + 1000
    b = LifeBuilder(voc, fill[:, :280 * T + 1], rng_seed + 7)
    rng = b.rng
    for row in range(b.B):
        for kind in ("hot", "cold"):
            for _ in range(4):
                def fn(kind=kind):
                    tw = int(rng.integers(20, 150)); rel = int(rng.integers(3)); nm = b.name(row); v = b.val(rel)
                    t = b.tell(row, tw, rel, nm, v)
                    if t is None:
                        return False
                    vals = voc.val[FR.RELS[rel]]
                    if kind == "hot" and not b.query(row, tw + 16, rel, nm, vals[v], cell="hot_pre", g=16,
                                                     tell_win=tw, tell_col=t["col"]):
                        return False
                    return b.query(row, int(rng.integers(205, 270)), rel, nm, vals[v], cell=kind + "_post", g=-1,
                                   tell_win=tw, tell_col=t["col"])
                b.attempt(fn)
    life = b.finish()
    it = life["items"]
    out = {}
    for mode in ("sleep", "lesion"):
        f = lrn.fork(copy_store=False); f.new_life(b.B)
        import torch
        St = torch.as_tensor(life["S"].astype(np.int64), device=f.dev)
        sleep_at = 200
        pre_h = f.eval_mat(heldout, 16) if (mode == "sleep" and heldout is not None) else None
        res_o = {"pred": np.zeros(len(it["row"]), np.int64)}
        byw = defaultdict(list)
        for i in range(len(it["row"])):
            byw[int(it["w"][i])].append(i)
        for w in range(life["W"]):
            if w == sleep_at:
                if mode == "sleep":
                    f.sleep()
                f.wipe_store()
            idx = byw.get(w, [])
            lp = f.observe(St[:, w * T: w * T + T + 1], [[int(it["row"][i]), int(it["col"][i])] for i in idx])
            for j, i in enumerate(idx):
                c = torch.as_tensor(np.concatenate([voc.val[FR.RELS[int(it["rel"][i])]], [voc.unk]]), device=f.dev)
                res_o["pred"][i] = int(lp[j][c].argmax())
        gold_idx = np.array([int(np.where(voc.val[FR.RELS[r]] == t)[0][0]) if t != voc.unk else 20
                             for r, t in zip(it["rel"], it["gold"])])
        ok = res_o["pred"] == gold_idx
        for c in ("hot_post", "cold_post"):
            out["%s_%s" % (mode, c)] = float(ok[it["cell"] == c].mean())
        if mode == "sleep" and heldout is not None:
            out["heldout_before"], out["heldout_after"] = pre_h, f.eval_mat(heldout, 16)
            out["heldout_change"] = out["heldout_after"] - out["heldout_before"]
            out["replay_tokens"] = getattr(f, "replay_tokens", 0)
        del f
    return out
