# Capability: Lifelong learning
# Record: brain/research/2026-12-22-growth-native-architecture-design.md (VALENCE-2 §9.3 + Amendment G; before_you_build.sh "VALENCE incremental link closing entity fact store language growth")
# Expected-fail: Lifelong learning is NOT-READY in brain/PREREQUISITES.md (no consolidation, no schema/transfer measures); at 0.25M-4M tokens the KN3 curve is not yet flat, so a growth-slope win was not expected to be decidable here (Amendment G.0 honest limit). Added at commit time, after the run.
"""VALENCE-2 Step 0 data: WikiText-103 raw, whitespace tokens, article order, per-seed blocks, fixed alphabet (Amendment G).

Seed blocks (DEVIATION from §9.1, recorded in the RESULT): §9.1 offsets the stream start by seed x 1M tokens, which makes
seeds 42/43 share 3M of their 4M lives and puts seeds 100-102 past the end of WT103 train (103M). Here each seed gets its
own disjoint 8M-token block, starting at an article boundary: tokens [0, 4M) of the block are the life, [4M, 8M) are the
probe-source region (nonce stand-in contexts; never seen by any life).

Alphabet (Amendment G.1): types seen >= 2 times in the seed's 4M-token life prefix, plus <unk> = id 0. Same for every arm
and every checkpoint N.
"""
from __future__ import annotations

import os
import re

import numpy as np
import pyarrow.parquet as pq

WT = "/home/dant123/Projects/Lift-Gate-Glue/data/wikitext103/wikitext-103-raw-v1/"
CACHE = "/home/dant123/Projects/sim/_scratch/valence2_cache"
BLOCK = 8_000_000
LIFE = 4_000_000
SEED_BLOCK = {42: 0, 43: 1, 44: 2, 100: 3, 101: 4, 102: 5}
_HEAD = re.compile(r"^ = [^=].* = $")


def _articles(files, max_tokens=None):
    """Yield lists of whitespace tokens, one per article (a top-level ' = Title = ' line starts a new article)."""
    cur, n = [], 0
    for f in files:
        for line in pq.read_table(WT + f).column("text").to_pylist():
            s = line.rstrip("\n")
            if _HEAD.match(s) and cur:
                yield cur
                n += len(cur)
                cur = []
                if max_tokens and n >= max_tokens:
                    return
            cur.extend(s.split())
    if cur:
        yield cur


def _encode(arts, vocab):
    ids, starts = [], []
    pos = 0
    for a in arts:
        starts.append(pos)
        for w in a:
            i = vocab.get(w)
            if i is None:
                i = vocab[w] = len(vocab)
            ids.append(i)
        pos += len(a)
    return np.asarray(ids, dtype=np.int32), np.asarray(starts, dtype=np.int64)


def build_cache(n_blocks=6):
    """Encode the first n_blocks x 8M train tokens + first 100k test/validation tokens with one global string vocab."""
    os.makedirs(CACHE, exist_ok=True)
    path = os.path.join(CACHE, "wt103_blocks.npz")
    if os.path.exists(path):
        return path
    vocab = {}
    tr_ids, tr_st = _encode(_articles(["train-00000-of-00002.parquet", "train-00001-of-00002.parquet"],
                                      max_tokens=n_blocks * BLOCK + 50_000), vocab)
    te_ids, te_st = _encode(_articles(["test-00000-of-00001.parquet"], max_tokens=120_000), vocab)
    dv_ids, dv_st = _encode(_articles(["validation-00000-of-00001.parquet"], max_tokens=120_000), vocab)
    words = np.array(sorted(vocab, key=vocab.get), dtype=object)
    np.savez(path, tr_ids=tr_ids, tr_st=tr_st, te_ids=te_ids, te_st=te_st, dv_ids=dv_ids, dv_st=dv_st)
    with open(os.path.join(CACHE, "words.txt"), "w") as f:
        for w in words:
            f.write(w + "\n")
    return path


def _cut(ids, starts, lo, hi):
    """Slice [lo, hi) of a token array and return (tokens, article-start offsets relative to lo)."""
    st = starts[(starts >= lo) & (starts < hi)] - lo
    if len(st) == 0 or st[0] != 0:
        st = np.concatenate([[0], st])
    return ids[lo:hi], st.astype(np.int64)


class SeedData:
    """Everything one seed needs, already mapped to the fixed alphabet (0 = <unk>)."""

    def __init__(self, seed, life=LIFE, test_tokens=100_000, dev_tokens=100_000):
        z = np.load(build_cache())
        words = open(os.path.join(CACHE, "words.txt")).read().split("\n")[:-1]
        tr_st = z["tr_st"]
        b = SEED_BLOCK[seed]
        lo = int(tr_st[np.searchsorted(tr_st, b * BLOCK)])          # block starts at an article boundary
        gl_life, self.life_starts = _cut(z["tr_ids"], tr_st, lo, lo + life)
        gl_src, self.src_starts = _cut(z["tr_ids"], tr_st, lo + LIFE, lo + BLOCK)
        cnt = np.bincount(gl_life, minlength=len(words))
        keep = np.nonzero(cnt >= 2)[0]
        g2a = np.zeros(len(words), dtype=np.int32)
        g2a[keep] = np.arange(1, len(keep) + 1, dtype=np.int32)
        self.V = len(keep) + 1
        self.words = ["<unk>"] + [words[i] for i in keep]
        self.g2a = g2a
        self.life = g2a[gl_life]
        self.src = g2a[gl_src]
        self.src_global = gl_src                                    # stand-ins are chosen by real word, OOV or not
        te, self.test_starts = _cut(z["te_ids"], z["te_st"], 0, test_tokens)
        dv, self.dev_starts = _cut(z["dv_ids"], z["dv_st"], 0, dev_tokens)
        self.test, self.dev = g2a[te], g2a[dv]
        self.global_words = words
        self.seed = seed
        self.block_offset = lo


def articles(tokens, starts):
    """Split a token array into per-article arrays."""
    ends = list(starts[1:]) + [len(tokens)]
    return [tokens[s:e] for s, e in zip(starts, ends) if e > s]


def prefix_articles(tokens, starts, n):
    """Articles of the first n tokens (the last one may be cut)."""
    out = []
    for a, s in zip(articles(tokens, starts), starts):
        if s >= n:
            break
        out.append(a[: n - s])
    return out


if __name__ == "__main__":
    import time
    t = time.time()
    build_cache()
    d = SeedData(42)
    print("V", d.V, "life", len(d.life), "arts", len(d.life_starts), "test", len(d.test), "unk-rate test",
          float((d.test == 0).mean()), "%.1fs" % (time.time() - t))
