# Capability: Lifelong learning
# Record: brain/research/2026-12-22-growth-native-architecture-design.md (VALENCE-2 §9.3 + Amendment G; before_you_build.sh "VALENCE incremental link closing entity fact store language growth")
# Expected-fail: Lifelong learning is NOT-READY in brain/PREREQUISITES.md (no consolidation, no schema/transfer measures); at 0.25M-4M tokens the KN3 curve is not yet flat, so a growth-slope win was not expected to be decidable here (Amendment G.0 honest limit). Added at commit time, after the run.
"""B0 modified-KN3, B1 = B0 + per-article unigram cache, B2 = B1 + word-class trigram (Amendment G.1 / §9.2).

All three are fitted on the same N-token life prefix the VALENCE-2 arms have read at checkpoint N, over the same fixed
alphabet, with their interpolation weights tuned on dev at each N. Articles are padded with two BOS ids (= V) as context;
BOS is never a scored target.

DEVIATION D3 (B2 classes): no Brown / exchange clustering package is installed (no sklearn either). Classes are k-means
(scipy kmeans2, k = min(1000, n/5)) on SVD(40) of log left/right-neighbour counts over the 500 most frequent words, for
words seen >= 5 times in the prefix; every other alphabet word shares one "rare" class. Off-the-shelf scipy, recorded.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.cluster.vq import kmeans2
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import svds

from brain.experiments.faithful_lm_sameday import _Level, _uniq


def pad(arts, bos):
    return [np.concatenate([[bos, bos], a]).astype(np.int64) for a in arts]


def fit_kn3(shards, Vb):
    """Interpolated KN trigram (continuation counts at lower orders), modified 3-discount form (Chen & Goodman)."""
    A = np.concatenate([r[:-2] for r in shards])
    Bm = np.concatenate([r[1:-1] for r in shards])
    C = np.concatenate([r[2:] for r in shards])
    k3, c3 = _uniq((A * Vb + Bm) * Vb + C)
    bi_raw = _uniq(np.concatenate([r[:-1] * Vb + r[1:] for r in shards]))
    L3 = _Level(k3, c3, Vb)
    bi_cont = _uniq(k3 % (Vb * Vb))
    uni_cont = np.bincount(bi_raw[0] % Vb, minlength=Vb).astype(np.float64)
    L2 = _Level(*bi_cont, Vb)
    return {"L3": L3, "L2": L2, "U": uni_cont, "Vb": Vb,
            "n_entries": int(len(k3) + len(bi_raw[0]) + (uni_cont > 0).sum())}


def kn3_prob(m, a, b, c, D3, D2, D1=0.5):
    u, Vb = m["U"], m["Vb"]
    disc1 = np.minimum(u, D1)
    p1 = (u[c] - disc1[c]) / u.sum() + disc1.sum() / u.sum() / Vb
    p2 = m["L2"].prob(b * Vb + c, p1, D2)
    return m["L3"].prob((a * Vb + b) * Vb + c, p2, D3)


def targets(arts, bos):
    """(a, b, c, article-index, position-in-article) for every token of every article."""
    A, B, C, I, P = [], [], [], [], []
    for i, art in enumerate(arts):
        r = np.concatenate([[bos, bos], art]).astype(np.int64)
        A.append(r[:-2]); B.append(r[1:-1]); C.append(r[2:])
        I.append(np.full(len(art), i)); P.append(np.arange(len(art)))
    return tuple(np.concatenate(x) for x in (A, B, C, I, P))


def cache_prob(tg):
    """Per-article unigram cache: share of the article's previous tokens equal to the target (0 at position 0)."""
    _, _, c, I, P = tg
    out = np.zeros(len(c))
    seen = {}
    last = -1
    for j in range(len(c)):
        if I[j] != last:
            seen, last = {}, I[j]
        if P[j] > 0:
            out[j] = seen.get(int(c[j]), 0) / P[j]
        seen[int(c[j])] = seen.get(int(c[j]), 0) + 1
    return out


def word_classes(prefix_arts, V, min_count=5, k_max=1000, seed=0, n_ctx=500):
    toks = np.concatenate(prefix_arts).astype(np.int64)
    cnt = np.bincount(toks, minlength=V)
    words = np.nonzero(cnt >= min_count)[0]
    K = int(max(2, min(k_max, len(words) // 5)))
    ctx = np.argsort(-cnt)[:n_ctx]
    cidx = -np.ones(V, dtype=np.int64)
    cidx[ctx] = np.arange(n_ctx)
    widx = -np.ones(V, dtype=np.int64)
    widx[words] = np.arange(len(words))
    x = np.concatenate([a[:-1] for a in prefix_arts]).astype(np.int64)
    y = np.concatenate([a[1:] for a in prefix_arts]).astype(np.int64)
    rows, cols = [], []
    m = (widx[y] >= 0) & (cidx[x] >= 0)                 # y's left neighbour
    rows.append(widx[y[m]]); cols.append(cidx[x[m]])
    m = (widx[x] >= 0) & (cidx[y] >= 0)                 # x's right neighbour
    rows.append(widx[x[m]]); cols.append(n_ctx + cidx[y[m]])
    r, c = np.concatenate(rows), np.concatenate(cols)
    M = csr_matrix((np.ones(len(r)), (r, c)), shape=(len(words), 2 * n_ctx))
    M.sum_duplicates()
    M.data = np.log1p(M.data)
    nrm = np.sqrt(np.asarray(M.multiply(M).sum(1)).ravel()) + 1e-9
    M = csr_matrix(M.multiply(1.0 / nrm[:, None]))
    U, S, _ = svds(M, k=40, random_state=seed)
    X = U * S
    X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-9
    rng = np.random.default_rng(seed)
    _, lab = kmeans2(X, K, iter=10, minit="++", seed=rng)
    cls = np.zeros(V, dtype=np.int64)                   # class 0 = rare
    cls[words] = lab + 1
    return cls, K + 1


class Baselines:
    """B0/B1/B2 at one checkpoint N."""

    def __init__(self, sd, prefix_arts, dev_arts, seed, Vtot=None):
        V = Vtot or sd.V                    # alphabet + invented fact ids (they are real types of this life)
        bos = V
        self.V, self.bos = V, bos
        self.m = fit_kn3(pad(prefix_arts, bos), V + 1)
        dv = targets(dev_arts, bos)
        cands = []
        for s in (0.7, 0.8, 0.9, 1.0, 1.1, 1.2):
            m3, m2 = self.m["L3"].coc_discounts(), self.m["L2"].coc_discounts()
            D3 = tuple(min(s * x, k + 1.0) for k, x in enumerate(m3))
            D2 = tuple(min(s * x, k + 1.0) for k, x in enumerate(m2))
            p = kn3_prob(self.m, dv[0], dv[1], dv[2], D3, D2)
            cands.append((float(-np.log(np.maximum(p, 1e-12)).mean()), s, D3, D2))
        self.dev0, self.s, self.D3, self.D2 = min(cands)
        p0d = kn3_prob(self.m, dv[0], dv[1], dv[2], self.D3, self.D2)
        cd = cache_prob(dv)
        hist = dv[4] > 0
        best = None
        for lam in (0.02, 0.05, 0.08, 0.1, 0.12, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5):
            p1 = np.where(hist, (1 - lam) * p0d + lam * cd, p0d)
            v = float(-np.log(p1).mean())
            if best is None or v < best[0]:
                best = (v, lam)
        self.dev1, self.lam = best
        # B2
        self.cls, self.K = word_classes(prefix_arts, V, seed=seed)
        cseq = [self.cls[a] for a in prefix_arts]
        self.cm = fit_kn3(pad(cseq, self.K), self.K + 1)
        toks = np.concatenate(prefix_arts).astype(np.int64)
        cnt = np.bincount(toks, minlength=V).astype(np.float64)
        csum = np.bincount(self.cls, weights=cnt + 0.5, minlength=self.K)
        self.pw_c = (cnt + 0.5) / csum[self.cls]                       # proper over the alphabet within each class
        p1d = np.where(hist, (1 - self.lam) * p0d + self.lam * cd, p0d)
        pcd = self._pclass(dv)
        best = None
        for mu in (0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5):
            v = float(-np.log((1 - mu) * p1d + mu * pcd).mean())
            if best is None or v < best[0]:
                best = (v, mu)
        self.dev2, self.mu = best
        self.bytes = {"B0": self.m["n_entries"] * 12, "B2_class_tables": self.cm["n_entries"] * 12 + V * 4}

    def _pclass(self, tg):
        a, b, c = tg[0], tg[1], tg[2]
        cl = np.concatenate([self.cls, [self.K]])           # BOS -> class BOS
        m3, m2 = self.cm["L3"].coc_discounts(), self.cm["L2"].coc_discounts()
        pc = kn3_prob(self.cm, cl[a], cl[b], cl[c], m3, m2)
        return pc * self.pw_c[c]

    def score(self, arts):
        tg = targets(arts, self.bos)
        p0 = kn3_prob(self.m, tg[0], tg[1], tg[2], self.D3, self.D2)
        cd = cache_prob(tg)
        hist = tg[4] > 0
        p1 = np.where(hist, (1 - self.lam) * p0 + self.lam * cd, p0)
        p2 = (1 - self.mu) * p1 + self.mu * self._pclass(tg)
        return {"B0": -np.log(p0), "B1": -np.log(p1), "B2": -np.log(p2)}

    # ---------------------------------------------------------------- nonce probes (G2 words) for B0 / B1
    def nonce_prob(self, train_ctxs, nonce, left_ctxs):
        """P_B0(nonce | last two tokens of each left context) after the k training contexts were added as counts.
        Only the nonce's own n-gram entries change (DEVIATION D4: the other n-grams of the k probe contexts are not
        added; they are real-word counts of a few dozen tokens against N >= 0.25M)."""
        Vb, bos = self.m["Vb"], self.bos
        c3, c2l, c1l = {}, {}, set()
        for ctx in train_ctxs:
            r = [bos, bos] + [int(x) for x in ctx]
            for j in range(2, len(r)):
                if r[j] == nonce:
                    a, b = r[j - 2], r[j - 1]
                    c3[(a, b)] = c3.get((a, b), 0) + 1
                    c2l.setdefault(b, set()).add(a)
                    c1l.add(b)
        u = self.m["U"]
        D1 = 0.5
        disc_sum = np.minimum(u, D1).sum()
        un = float(len(c1l))
        Us = u.sum() + un
        p1 = (un - min(un, D1)) / Us + (disc_sum + min(un, D1)) / Us / Vb

        def lvl(L, key_ctx, c, D, lower):
            d1, d2, d3 = D
            ci = np.searchsorted(L.ctx_u, key_ctx)
            has = ci < len(L.ctx_u) and L.ctx_u[min(ci, len(L.ctx_u) - 1)] == key_ctx
            tot = L.tot[ci] if has else 0.0
            g = (d1 * L.n_by[0][ci] + d2 * L.n_by[1][ci] + d3 * L.n_by[2][ci]) if has else 0.0
            if c > 0:
                dc = d1 if c == 1 else d2 if c == 2 else d3
                tot += c
                g += dc
                return max(c - dc, 0.0) / tot + g / tot * lower
            return g / tot * lower if has else lower

        out = []
        for left in left_ctxs:
            r = [bos, bos] + [int(x) for x in left]
            a, b = r[-2], r[-1]
            p2 = lvl(self.m["L2"], b, len(c2l.get(b, ())), self.D2, p1)
            p3 = lvl(self.m["L3"], a * Vb + b, c3.get((a, b), 0), self.D3, p2)
            out.append(p3)
        p0 = np.array(out)
        return p0, (1 - self.lam) * p0                     # B1: the nonce is never in a scoring context's cache

    def fact_scores(self, prefix, cands):
        """B1 score of each candidate continuation of a probe prefix (cache = the prefix itself)."""
        r = [self.bos, self.bos] + [int(x) for x in prefix]
        c = np.asarray(cands, dtype=np.int64)
        a = np.full(len(c), r[-2]); b = np.full(len(c), r[-1])
        p0 = kn3_prob(self.m, a, b, c, self.D3, self.D2)
        cache = np.array([sum(1 for x in prefix if x == ci) / len(prefix) for ci in cands])
        return (1 - self.lam) * p0 + self.lam * cache


def nll_mean(x):
    return float(np.mean(x)) if len(x) else math.nan
