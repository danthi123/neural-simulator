# Capability: Lifelong learning
# Record: brain/research/2026-12-22-growth-native-architecture-design.md (VALENCE-2 §9.3 + Amendment G; before_you_build.sh "VALENCE incremental link closing entity fact store language growth")
# Expected-fail: Lifelong learning is NOT-READY in brain/PREREQUISITES.md (no consolidation, no schema/transfer measures); at 0.25M-4M tokens the KN3 curve is not yet flat, so a growth-slope win was not expected to be decidable here (Amendment G.0 honest limit). Added at commit time, after the run.
"""G2 new-word probes (Amendment G.2): nonce stand-ins for real mid-frequency words, k in {1,2,3,5,8} exposures.

Item (per checkpoint, 100 per batch, fresh at each checkpoint, identical for every arm of a seed):
  stand-in s: a real word with 50-500 occurrences in the seed's probe-source region (never read by any life) and >= 5 in
  the life prefix (so it has a distributional class); nonce id = V + i.
  train contexts: 8 occurrences of s, window [pos-12, pos+4) of its article, every s replaced by the nonce.
  positive scoring contexts: 20 other occurrences of s, left window [pos-12, pos) not containing s.
  negative scoring contexts: 20 occurrences of a contrast word from a different coarse class (k-means, 100 classes, on
  the 4M prefix), left windows not containing s.
Criterion: per-item ranking AUC of P(nonce | context), positive vs negative; batch mean >= 0.8. E2C = smallest k whose
batch mean meets it, interpolated in log k; censored at 16.
"""
from __future__ import annotations

import math
import pickle

import numpy as np

KS = (1, 2, 3, 5, 8)
CKPTS = (250_000, 500_000, 1_000_000, 2_000_000, 4_000_000)


def auc(pos, neg):
    pos, neg = np.asarray(pos), np.asarray(neg)
    gt = (pos[:, None] > neg[None, :]).sum()
    eq = (pos[:, None] == neg[None, :]).sum()
    return float((gt + 0.5 * eq) / (len(pos) * len(neg)))


def e2c(mean_auc_by_k, crit=0.8, censor=16.0):
    ks = list(KS)
    prev = None
    for k in ks:
        m = mean_auc_by_k[str(k)] if isinstance(next(iter(mean_auc_by_k)), str) else mean_auc_by_k[k]
        if m >= crit:
            if prev is None:
                return float(k)
            k0, m0 = prev
            f = (crit - m0) / (m - m0) if m > m0 else 1.0
            return float(math.exp(math.log(k0) + f * (math.log(k) - math.log(k0))))
        prev = (k, m)
    return censor


def make_items(sd, coarse_cls, seed, n_items=100, n_ckpt=len(CKPTS)):
    """Deterministic per seed. Returns {ckpt_index: [item, ...]}."""
    rng = np.random.default_rng(seed * 1000 + 7)
    src_g = sd.src_global
    src = sd.src
    starts = list(sd.src_starts) + [len(src)]
    art_of = np.zeros(len(src), dtype=np.int64)
    for i in range(len(starts) - 1):
        art_of[starts[i]:starts[i + 1]] = i
    gcnt = np.bincount(src_g, minlength=len(sd.global_words))
    life_cnt = np.bincount(sd.life, minlength=sd.V)
    a_ids = sd.g2a
    ok = (gcnt >= 50) & (gcnt <= 500)
    cand = [g for g in np.nonzero(ok)[0] if a_ids[g] > 0 and life_cnt[a_ids[g]] >= 5 and coarse_cls[a_ids[g]] > 0
            and sd.global_words[g].isalpha()]
    rng.shuffle(cand)
    pos_by = {}
    for j, g in enumerate(src_g):
        if ok[g]:
            pos_by.setdefault(int(g), []).append(j)
    contrast_pool = [g for g in cand]
    items_all = {}
    used = set()
    ci = 0
    for ck in range(n_ckpt):
        items = []
        while len(items) < n_items and ci < len(cand):
            g = int(cand[ci]); ci += 1
            if g in used:
                continue
            P = pos_by[g]
            # left windows must stay in one article and not contain the stand-in before the slot
            good = [p for p in P if p - 12 >= starts[art_of[p]] and g not in set(src_g[p - 12:p].tolist())]
            if len(good) < 28:
                continue
            cls_s = coarse_cls[a_ids[g]]
            contrast = None
            for _ in range(50):
                h = int(contrast_pool[rng.integers(len(contrast_pool))])
                if h != g and coarse_cls[a_ids[h]] != cls_s:
                    hp = [p for p in pos_by[h] if p - 12 >= starts[art_of[p]] and g not in set(src_g[p - 12:p].tolist())]
                    if len(hp) >= 20:
                        contrast = (h, hp)
                        break
            if contrast is None:
                continue
            used.add(g)
            nonce = sd.V + len(items)
            sel = rng.permutation(good)
            tr, po = sel[:8], sel[8:28]
            ne = rng.permutation(contrast[1])[:20]
            train = []
            for p in tr:
                end = min(p + 4, starts[art_of[p] + 1])
                w = src[p - 12:end].astype(np.int64).copy()
                w[src_g[p - 12:end] == g] = nonce
                train.append(w)
            items.append({"stand_in": sd.global_words[g], "contrast": sd.global_words[contrast[0]], "nonce": nonce,
                          "train": train, "pos": [src[p - 12:p].astype(np.int64) for p in po],
                          "neg": [src[p - 12:p].astype(np.int64) for p in ne]})
        items_all[ck] = items
    return items_all


def valence_word_probe(model, items):
    """Run in a fork of the life: train k contexts per nonce (round-robin), score positive/negative contexts."""
    res = {}
    done = 0
    for k in KS:
        for j in range(done, k):
            for it in items:
                model.read_doc(it["train"][j], learn=True)
        done = k
        aucs = []
        for it in items:
            ps, ns = [], []
            for ctxs, out in ((it["pos"], ps), (it["neg"], ns)):
                for left in ctxs:
                    model.read_doc(left, learn=False)
                    out.append(model.prob(it["nonce"]))
            aucs.append(auc(ps, ns))
        res[str(k)] = {"mean_auc": float(np.mean(aucs)), "aucs": aucs}
    mean = {k: v["mean_auc"] for k, v in res.items()}
    return {"by_k": res, "mean_auc": mean, "e2c": e2c(mean)}


def baseline_word_probe(bl, items):
    res0, res1 = {}, {}
    for k in KS:
        a0, a1 = [], []
        for it in items:
            tr = it["train"][:k]
            p0p, p1p = bl.nonce_prob(tr, it["nonce"], it["pos"])
            p0n, p1n = bl.nonce_prob(tr, it["nonce"], it["neg"])
            a0.append(auc(p0p, p0n)); a1.append(auc(p1p, p1n))
        res0[str(k)] = float(np.mean(a0)); res1[str(k)] = float(np.mean(a1))
    return {"B0": {"mean_auc": res0, "e2c": e2c(res0)}, "B1": {"mean_auc": res1, "e2c": e2c(res1)}}


def save(obj, path):
    with open(path, "wb") as f:
        pickle.dump(obj, f)


def load(path):
    with open(path, "rb") as f:
        return pickle.load(f)


# ====================================================================== G3 / G4 fact stream (part of the main life)
INV0 = 200            # invented ids start at V + INV0 (nonces use V .. V + 99)


def make_facts(sd, seed):
    """Invented entities in fixed relation frames (DEVIATION D8: hand-written frames, not mined WT103 frames).
    G3: 200 persons x 3 exposures (+100 x 1 exposure, reported) between 0.25M and 0.5M; 100 of the 200 corrected
    (2 exposures) between 1.0M and 1.1M. G4 two-hop: 100 probe chains (hop facts only, in different articles) and 100
    training chains whose composed frame IS shown, so the path pair can be learned; the probe chains' composed frame
    is never shown."""
    rng = np.random.default_rng(seed * 31 + 5)
    V = sd.V
    nxt = [V + INV0]
    w2i = {}

    def tok(s):
        out = []
        for x in s.split():
            if x.startswith("@"):
                if x not in w2i:
                    w2i[x] = nxt[0]; nxt[0] += 1
                out.append(w2i[x])
            else:
                g = sd.global_words.index(x) if x not in _GW_CACHE else _GW_CACHE[x]
                _GW_CACHE[x] = g
                out.append(int(sd.g2a[g]))
        return np.asarray(out, dtype=np.int64)

    places = ["@P%d" % i for i in range(60)]
    countries = ["@C%d" % i for i in range(30)]
    docs_window, docs_corr = [], []
    g3 = []
    for i in range(300):
        x, p = "@X%d" % i, places[rng.integers(len(places))]
        g3.append({"x": x, "p": p, "n_exp": 3 if i < 200 else 1})
    for e in range(3):
        for f in g3:
            if e < f["n_exp"]:
                docs_window.append(tok("%s is a person . %s was born in %s ." % (f["x"], f["x"], f["p"])))
    for f in g3[:100]:
        newp = places[(places.index(f["p"]) + 1 + rng.integers(len(places) - 1)) % len(places)]
        f["p_new"] = newp
        for _ in range(2):
            docs_corr.append(tok("%s is a person . %s was born in %s ." % (f["x"], f["x"], newp)))
    g4 = []
    for i in range(200):
        x, p, c = "@Y%d" % i, "@Q%d" % i, countries[rng.integers(len(countries))]
        g4.append({"x": x, "p": p, "c": c, "train": i >= 100})
        docs_window.append(tok("%s is a city . %s is a city in the north . %s is the capital of %s ." % (p, p, p, c)))
        docs_window.append(tok("%s is a person . %s was born in %s ." % (x, x, p)))
        if i >= 100:
            docs_window.append(tok("%s is a person . %s was born in the country of %s ." % (x, x, c)))
    n3 = 700                                                          # 300 + 200 + 200 G3 exposure docs, by round
    order = rng.permutation(len(docs_window) - n3) + n3
    docs_window = docs_window[:n3] + [docs_window[j] for j in order]
    return {"docs_window": docs_window, "docs_corr": docs_corr, "g3": g3, "g4": g4, "w2i": w2i,
            "n_inv": nxt[0] - V - INV0, "places": places, "countries": countries,
            "tok": None}


_GW_CACHE = {}


def life_sequence(sd, facts, total=4_000_000 + 40_000):
    """The life as one token array + article starts, with the fact docs spliced in between articles: the G3/G4 window
    docs spread over the article gaps in [0.25M, 0.5M), the corrections over [1.0M, 1.1M)."""
    arts = articles(sd.life, sd.life_starts)
    st = list(sd.life_starts)
    gaps_w = [i for i, s in enumerate(st) if 250_000 <= s < 500_000]
    gaps_c = [i for i, s in enumerate(st) if 1_000_000 <= s < 1_100_000]
    ins = {}
    for docs, gaps in ((facts["docs_window"], gaps_w), (facts["docs_corr"], gaps_c)):
        for j, d in enumerate(docs):
            ins.setdefault(gaps[j * len(gaps) // len(docs)], []).append(d)
    seq, starts, pos = [], [], 0
    for i, a in enumerate(arts):
        for d in ins.get(i, ()):
            seq.append(d); starts.append(pos); pos += len(d)
        seq.append(a.astype(np.int64)); starts.append(pos); pos += len(a)
        if pos >= total:
            break
    return np.concatenate(seq), np.asarray(starts, dtype=np.int64)


def articles(tokens, starts):
    ends = list(starts[1:]) + [len(tokens)]
    return [tokens[s:e] for s, e in zip(starts, ends) if e > s]


def _fact_queries(facts, sd, w2i):
    gi = lambda x: int(sd.g2a[_GW_CACHE[x]]) if not x.startswith("@") else w2i[x]
    enc = lambda s: np.asarray([gi(x) for x in s.split()], dtype=np.int64)
    rng = np.random.default_rng(11)
    q = []
    for f in facts["g3"]:
        others = [p for p in facts["places"] if p not in (f["p"], f.get("p_new"))]
        cands = [f["p"]] + ([f["p_new"]] if "p_new" in f else []) + list(rng.choice(others, 19 - ("p_new" in f), replace=False))
        q.append(("g3", f, enc("%s is a person . %s was born in" % (f["x"], f["x"])), [w2i[c] for c in cands]))
    for f in facts["g4"]:
        others = [c for c in facts["countries"] if c != f["c"]]
        cands = [f["c"]] + list(rng.choice(others, 19, replace=False))
        q.append(("g4", f, enc("%s is a person . %s was born in the country of" % (f["x"], f["x"])), [w2i[c] for c in cands]))
    return q


def _summarise_facts(rows, facts, w2i):
    out = {}
    g3_3 = [r for r in rows if r[0] == "g3" and r[1]["n_exp"] == 3]
    unc = [r for r in g3_3 if "p_new" not in r[1]]
    cor = [r for r in g3_3 if "p_new" in r[1]]
    one = [r for r in rows if r[0] == "g3" and r[1]["n_exp"] == 1]
    top = lambda r, key: float(r[2] == w2i[r[1][key]])
    out["g3_recall_3exp_all200_orig"] = float(np.mean([top(r, "p") for r in g3_3]))
    out["g3_recall_3exp_uncorrected100"] = float(np.mean([top(r, "p") for r in unc]))
    out["g3_recall_1exp"] = float(np.mean([top(r, "p") for r in one]))
    out["g3_corr_new_top1"] = float(np.mean([top(r, "p_new") for r in cor]))
    out["g3_corr_old_top1"] = float(np.mean([top(r, "p") for r in cor]))
    g4p = [r for r in rows if r[0] == "g4" and not r[1]["train"]]
    g4t = [r for r in rows if r[0] == "g4" and r[1]["train"]]
    out["g4_twohop_probe_recall"] = float(np.mean([top(r, "c") for r in g4p]))
    out["g4_twohop_trained_recall"] = float(np.mean([top(r, "c") for r in g4t]))
    return out


def valence_fact_probe(model, facts, sd):
    w2i = facts["w2i"]
    rows = []
    for kind, f, prefix, cands in _fact_queries(facts, sd, w2i):
        model.read_doc(prefix, learn=False)
        sc = [model.prob(c) for c in cands]
        rows.append((kind, f, cands[int(np.argmax(sc))]))
    out = _summarise_facts(rows, facts, w2i)
    # history read-out of the store (DEVIATION D9: the store is read directly; no learned "formerly" path at Step 0)
    hist = []
    for f in facts["g3"][:100]:
        x, old = w2i[f["x"]], w2i[f["p"]]
        hist.append(any(h == x and c[2] and old in c[2] for (h, pk), c in model.bind.items() if h == x))
    out["g3_corr_old_in_history"] = float(np.mean(hist)) if hist else float("nan")
    return out


def baseline_fact_probe(score_fn, facts, sd):
    """score_fn(prefix_tokens, cand_ids) -> scores (B1 at the checkpoint, vocabulary extended to the invented ids)."""
    w2i = facts["w2i"]
    rows = []
    for kind, f, prefix, cands in _fact_queries(facts, sd, w2i):
        sc = score_fn(prefix, cands)
        rows.append((kind, f, cands[int(np.argmax(sc))]))
    return _summarise_facts(rows, facts, w2i)
