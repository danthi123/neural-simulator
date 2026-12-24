"""Episodic stream generator for born-with-hippocampus (BH). See SPEC.md section 2.

Episodes are written OVER the WikiText yardstick stream in place (no insertion): the layout S (64 rows x 64-token
windows) is unchanged. Every fact exists only in the episode: names are two reserved name pieces, values are drawn
uniformly per episode. No control tokens, no write markers (the hippocampus is blind to the text format).

    voc = build_vocab(i2w)
    S2, ev = gen_stream(S, voc, seed, n_win)        # ev = dict of numpy arrays (the event table)
"""
from __future__ import annotations

import os
import math
from collections import defaultdict

import numpy as np

import frames as FR

T = 64
KIND = {"tell": 0, "query": 1, "correct": 2, "twin": 3, "never": 4, "relnot": 5}
KIND_NAME = {v: k for k, v in KIND.items()}
N_TRAIN_PIECES = 128
INF_END, RAMP_END = int(os.environ.get('BH_INF_END',244)), int(os.environ.get('BH_RAMP_END',977))                    # windows (1M and 4M tokens of 4096)
R_INFANT, R_DEFAULT = float(os.environ.get('BH_R_INFANT',0.25)), 0.10
P_NQ = (0.2, 0.5, 0.2, 0.1)
P_TWIN, P_CORR, P_RELNOT, R_NEVER = 0.15, 0.125, 0.10, 0.30      # per base tell (mix 40/6/5/4/12 of SPEC 2.3)
P_UNCUED = 0.30
# Round-2 curriculum C1 (REMEDY.md). All OFF by default: with none of these set the stream is byte-identical to round 1.
CLEAN_INF = int(os.environ.get('BH_CLEAN_INF', 0))          # twin/corr/relnot/never kinds x f(w): 0 in infancy, linear to 1 at RAMP_END
INF_PANS = float(os.environ.get('BH_INF_PANS', -1))          # >=0: infancy gap mix = P(answerable) else gap 2-8
INF_GAP0 = float(os.environ.get('BH_INF_GAP0', 1.0))         # P(gap 0 | answerable) in that infancy mix
NEAR = int(os.environ.get('BH_NEAR', 0))                     # gap-0 queries go to the 6 nearest free starts after the tell


def kind_scale(w):
    """f(w) of the clean-infancy curriculum (1.0 when off)."""
    if not CLEAN_INF or w >= RAMP_END:
        return 1.0
    if w <= INF_END:
        return 0.0
    return (w - INF_END) / float(RAMP_END - INF_END)
NAME_REUSE_WINDOWS = 512
TABLE_FIELDS = ("row", "window", "start", "col", "kind", "ent", "rel", "gold", "alt", "alt2", "split", "gap", "cued",
                "tell_win", "tell_col", "partner", "n1", "n2")


# ------------------------------------------------------------------------------------------------ vocabulary
class Voc:
    def __init__(self, i2w):
        w2i = {w: i for i, w in enumerate(i2w)}
        self.V = len(i2w)
        names = [w2i["<name_%d>" % k] for k in range(150)]
        self.train_pieces, self.held_pieces = np.array(names[:N_TRAIN_PIECES]), np.array(names[N_TRAIN_PIECES:])
        self.unk = w2i[FR.UNKNOWN]
        assert self.unk == 1586, "the abstention answer id moved"
        self.val = {r: np.array([w2i[v] for v in FR.VALUES[r]]) for r in FR.RELS}
        for r in FR.RELS:
            assert len(set(self.val[r].tolist())) == 20 and self.unk not in self.val[r]
        self.frames = {}                                    # (rel, kind, split) -> list of compiled frames
        for r in FR.RELS:
            for key, lst in FR.FRAMES[r].items():
                kind, _, split = key.partition("_")
                split = split or "train"
                comp = []
                for f in lst:
                    toks = []
                    for w in f.split():
                        toks.append(-1 if w == "{n}" else -2 if w in ("{v}", "{a}") else w2i[w])   # KeyError = not in vocab
                    assert toks.count(-1) == 1 and toks.count(-2) == 1, f
                    if kind == "query":
                        assert toks[-1] == -2, "query frame must end on the answer slot: " + f
                    comp.append(toks)
                self.frames[(r, kind, split)] = comp
        for r in FR.RELS:
            assert len(self.frames[(r, "tell", "train")]) == 8 and len(self.frames[(r, "tell", "eval")]) == 2
            assert len(self.frames[(r, "query", "train")]) == 6 and len(self.frames[(r, "query", "eval")]) == 2
            assert len(self.frames[(r, "corr", "train")]) == 3
        # frame sets are disjoint by construction (different strings); assert it
        for r in FR.RELS:
            for k in ("tell", "query"):
                a = {tuple(f) for f in self.frames[(r, k, "train")]}
                b = {tuple(f) for f in self.frames[(r, k, "eval")]}
                assert not (a & b)

    def name(self, p1, p2):
        return (int(self.train_pieces[p1]) if p1 < N_TRAIN_PIECES else int(self.held_pieces[p1 - N_TRAIN_PIECES]),
                int(self.train_pieces[p2]) if p2 < N_TRAIN_PIECES else int(self.held_pieces[p2 - N_TRAIN_PIECES]))

    def render(self, rel, kind, split, fi, name_toks, value_tok):
        """-> (tokens, index of the value/answer token inside tokens)."""
        f = self.frames[(rel, kind, split)][fi]
        out, vi = [], -1
        for t in f:
            if t == -1:
                out.extend(name_toks)
            elif t == -2:
                vi = len(out); out.append(int(value_tok))
            else:
                out.append(t)
        return out, vi

    def nframes(self, rel, kind, split):
        return len(self.frames[(rel, kind, split)])

    def mean_len(self, kind, split="train"):
        ls = [len(f) + 1 for r in FR.RELS for f in self.frames[(r, kind, split)]]      # name = 2 tokens (placeholder 1)
        return float(np.mean(ls))


def build_vocab(i2w):
    return Voc(i2w)


# ------------------------------------------------------------------------------------------------ placement
class Placer:
    """Row-level free mask. place() puts `ln` tokens inside window w (never crossing the window boundary); `pre`
    additionally requires `pre` free columns before the start (the RAG reservation), which may cross the boundary."""

    def __init__(self, B, ncols):
        self.free = np.ones((B, ncols), bool)

    def place(self, rng, row, w, ln, min_col=0, pre=0):
        a = max(0, w * T - pre)
        seg = self.free[row, a:(w + 1) * T]
        cs = np.concatenate([[0], np.cumsum(~seg)])
        cands = np.arange(min_col, T - ln + 1)
        if len(cands) == 0:
            return -1
        lo = w * T + cands - pre - a
        ok = (cs[lo + ln + pre] - cs[lo]) == 0
        ok &= (lo >= 0)
        cands = cands[ok]
        if NEAR and min_col > 0:
            cands = cands[:6]
        if len(cands) == 0:
            return -1
        s = int(cands[rng.integers(len(cands))])
        self.free[row, w * T + s - pre:w * T + s + ln] = False
        return s


# ------------------------------------------------------------------------------------------------ generator
class Ent:
    __slots__ = ("id", "p", "rel", "cur", "prev", "partner", "last_win", "last_col", "row")

    def __init__(self, id_, row, p, rel, cur, partner=None):
        self.id, self.row, self.p, self.rel, self.cur, self.prev, self.partner = id_, row, p, rel, cur, -1, partner
        self.last_win, self.last_col = -1, -1


class Table:
    def __init__(self):
        self.d = {k: [] for k in TABLE_FIELDS}

    def add(self, **kw):
        for k in TABLE_FIELDS:
            self.d[k].append(kw.get(k, -1))

    def arrays(self):
        return {k: np.asarray(v, np.int64) for k, v in self.d.items()}


def rate_schedule(w, r):
    """target episodic token fraction at window w (infancy 0.25 up to window 244, linear ramp to r by 977)."""
    if w <= INF_END:
        return R_INFANT
    if w >= RAMP_END:
        return r
    return R_INFANT + (r - R_INFANT) * (w - INF_END) / (RAMP_END - INF_END)


def draw_gap(rng, w):
    """windows between a write and its query: SPEC 2.3 (infancy mix fades out with the ramp)."""
    pinf = 1.0 if w <= INF_END else max(0.0, (RAMP_END - w) / (RAMP_END - INF_END))
    if rng.random() < pinf:
        if INF_PANS >= 0:
            if rng.random() < INF_PANS:
                return 0 if rng.random() < INF_GAP0 else int(rng.integers(0, 2))
            return int(rng.integers(2, 9))
        u = rng.random()
        if u < 0.30:
            return int(rng.integers(0, 2))
        return int(rng.integers(2, 9)) if u < 0.80 else int(rng.integers(9, 257))
    if rng.random() < 0.20:
        return int(rng.integers(0, 2))
    return int(min(256, math.floor(math.exp(rng.uniform(math.log(2), math.log(257))))))


def tokens_per_root(voc, f=1.0):
    Lt, Lq, Lc = voc.mean_len("tell"), voc.mean_len("query"), voc.mean_len("corr")
    nq = sum(i * p for i, p in enumerate(P_NQ))
    pt, pc, pr, rn = P_TWIN * f, P_CORR * f, P_RELNOT * f, R_NEVER * f
    return (Lt + nq * Lq + pt * (Lt + nq * Lq + Lq) + pc * (Lc + 1.3 * Lq) + pr * Lq + rn * Lq)


def gen_stream(S, voc, seed, n_win, r=R_DEFAULT, rate_mult=1.0, quiet=True):
    """Write episodes over S[:, :n_win*T+1] in place of a copy. Returns (S2 int32 [B, n_win*T+1], event table dict)."""
    B = S.shape[0]
    ncols = n_win * T + 1
    S2 = np.array(S[:, :ncols], dtype=np.int32)
    if r <= 0 or rate_mult <= 0:
        return S2, Table().arrays()
    rng = np.random.default_rng(seed * 7919 + 11)
    plc = Placer(B, ncols)
    tab = Table()
    pend = defaultdict(list)                          # (row, w) -> [(type, ent, tries)]
    ents = [[] for _ in range(B)]
    used = [dict() for _ in range(B)]
    etok = tokens_per_root(voc) * (1.0 + 0.0)
    eid = [0]

    def fresh_name(row, w, share=None):
        for _ in range(200):
            if share is None:
                p = (int(rng.integers(N_TRAIN_PIECES)), int(rng.integers(N_TRAIN_PIECES)))
            else:
                q = int(rng.integers(N_TRAIN_PIECES))
                p = (share[0], q) if rng.random() < 0.5 else (q, share[1])
                if p == tuple(share):
                    continue
            if used[row].get(p, -10 ** 9) <= w - NAME_REUSE_WINDOWS:
                used[row][p] = w
                return p
        raise RuntimeError("name pool exhausted")

    def write(row, w, s, toks):
        S2[row, w * T + s:w * T + s + len(toks)] = toks

    def put_tell(e, row, w, split, kind, cued=-1, corr=False, min_col=0):
        rel = FR.RELS[e.rel]
        if corr and cued == 1:
            fk, fs = "corr", "train"
        else:
            fk, fs = "tell", split
        fi = int(rng.integers(voc.nframes(rel, fk, fs)))
        nt = voc.name(*e.p)
        toks, vi = voc.render(rel, fk, fs, fi, nt, voc.val[rel][e.cur])
        s = plc.place(rng, row, w, len(toks), min_col=min_col)
        if s < 0:
            return -1
        write(row, w, s, toks)
        alt = voc.val[rel][e.prev] if e.prev >= 0 else -1
        alt2 = voc.val[rel][e.partner.cur] if e.partner is not None else -1
        tab.add(row=row, window=w, start=s, col=s + vi, kind=KIND[kind], ent=e.id, rel=e.rel, gold=voc.val[rel][e.cur],
                alt=alt, alt2=alt2, split=0 if fs == "train" else 1, cued=cued, tell_win=w, tell_col=s + vi,
                partner=e.partner.id if e.partner is not None else -1, n1=nt[0], n2=nt[1])
        e.last_win, e.last_col = w, s + vi
        return s + len(toks)

    def put_query(e, row, w, kind="query", rel_override=None, min_col=0, ask_unknown=False):
        rel_i = e.rel if rel_override is None else rel_override
        rel = FR.RELS[rel_i]
        fi = int(rng.integers(voc.nframes(rel, "query", "train")))
        nt = voc.name(*e.p)
        gold = voc.unk if ask_unknown else voc.val[rel][e.cur]
        toks, vi = voc.render(rel, "query", "train", fi, nt, gold)
        s = plc.place(rng, row, w, len(toks), min_col=min_col)
        if s < 0:
            return -1
        write(row, w, s, toks)
        if ask_unknown:
            alt = alt2 = -1
        else:
            alt = voc.val[rel][e.prev] if e.prev >= 0 else -1
            alt2 = voc.val[rel][e.partner.cur] if e.partner is not None else -1
        gap = -1 if e.last_win < 0 else w - e.last_win
        tab.add(row=row, window=w, start=s, col=s + vi, kind=KIND[kind], ent=e.id, rel=rel_i, gold=gold, alt=alt,
                alt2=alt2, split=0, gap=gap, cued=-1, tell_win=e.last_win, tell_col=e.last_col, partner=e.partner.id if e.partner is not None else -1,
                n1=nt[0], n2=nt[1])
        return s + len(toks)

    def sched(row, w, typ, e, tries=0):
        if w < n_win:
            pend[(row, w)].append((typ, e, tries))

    def sched_queries(e, row, w, end_col=None, n=None):
        """queries of fact e, gap from its latest write (window w); gap 0 = same window after the write."""
        nq = int(rng.choice(4, p=P_NQ)) if n is None else n
        for _ in range(nq):
            g = draw_gap(rng, w)
            if g == 0 and end_col is not None:
                if put_query(e, row, w, min_col=end_col) >= 0:
                    continue
                g = 1
            sched(row, w + max(g, 1) if g == 0 else w + g, "query", e)

    def new_ent(row, p, rel, cur, partner=None):
        e = Ent(eid[0], row, p, rel, cur, partner); eid[0] += 1
        ents[row].append(e)
        return e

    def other_val(cur):
        v = int(rng.integers(19)); return v + (v >= cur)

    fcur = [1.0]

    def do_root(row, w):
        p = fresh_name(row, w)
        rel = int(rng.integers(3))
        e = new_ent(row, p, rel, int(rng.integers(20)))
        end = put_tell(e, row, w, "train", "tell")
        if end < 0:
            ents[row].pop(); return
        sched_queries(e, row, w, end_col=end)
        if rng.random() < P_TWIN * fcur[0]:
            sched(row, w + int(rng.integers(1, 9)), "twin", e)
        if rng.random() < P_CORR * fcur[0]:
            sched(row, w + int(min(128, math.floor(math.exp(rng.uniform(math.log(4), math.log(129)))))), "corr", e)
        if rng.random() < P_RELNOT * fcur[0]:
            sched(row, w + max(1, draw_gap(rng, w)), "relnot", e)

    def run_pending(row, w):
        for typ, e, tries in pend.pop((row, w), []):
            ok = True
            if typ == "query":
                ok = put_query(e, row, w) >= 0
            elif typ == "relnot":
                ok = put_query(e, row, w, kind="relnot", rel_override=int((e.rel + 1 + rng.integers(2)) % 3),
                               ask_unknown=True) >= 0
            elif typ == "corr":
                oc, op = e.cur, e.prev
                e.prev, e.cur = e.cur, other_val(e.cur)
                cued = 0 if rng.random() < P_UNCUED else 1
                ok = put_tell(e, row, w, "train", "correct", cued=cued, corr=True) >= 0
                if not ok:
                    e.cur, e.prev = oc, op                # undo; retried below
                else:
                    sched_queries(e, row, w, end_col=None, n=1 + int(rng.random() < 0.3))
            elif typ == "twin":
                p = fresh_name(row, w, share=e.p)
                tw = new_ent(row, p, e.rel, other_val(e.cur), partner=e)
                old_partner, e.partner = e.partner, tw
                ok = put_tell(tw, row, w, "train", "twin") >= 0
                if not ok:
                    ents[row].pop(); e.partner = old_partner
                else:
                    g = max(2, draw_gap(rng, w)) if rng.random() < 0.8 else 1
                    sched(row, w + g, "query", tw); sched(row, w + g, "query", e)
                    sched_queries(tw, row, w, end_col=None, n=int(rng.choice(3, p=(0.5, 0.4, 0.1))))
            if not ok and tries < 3:
                sched(row, w + 1, typ, e, tries + 1)

    base_etok = etok
    for w in range(n_win):
        fcur[0] = kind_scale(w)
        et = base_etok if not CLEAN_INF else tokens_per_root(voc, fcur[0])
        lam = rate_schedule(w, r) * T / et * rate_mult
        k_roots = rng.poisson(lam, B)
        k_never = rng.poisson(lam * R_NEVER * fcur[0], B)
        for row in range(B):
            run_pending(row, w)
            for _ in range(int(k_roots[row])):
                do_root(row, w)
            for _ in range(int(k_never[row])):
                p = fresh_name(row, w)
                e = Ent(-1, row, p, int(rng.integers(3)), 0)
                put_query(e, row, w, kind="never", ask_unknown=True)
    ev = tab.arrays()
    return S2, ev
