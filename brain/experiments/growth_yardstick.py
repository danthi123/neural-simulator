# Capability: Language
# Record: brain/research/2026-12-22-faithful-language-sameday-experiment.md (Amendment B: the local gain is learned
#   edges on a fixed random recurrent net); before_you_build 12-22 "growth curve streaming single pass forgetting
#   language model baselines"; design + result: brain/research/2026-12-22-growth-curve-yardstick.md
# Expected-fail: n/a; growth over time is the owner primary metric (VALENCE-2 Amendment G) (a yardstick, not a mechanism test: it measures existing learners so a new one has a bar).
"""Growth-curve yardstick on WikiText-103: single-pass STREAMING (each token seen once, no epochs), four learners
on the SAME token order: bptt n=1024, eprop_kp_E n=1024 (fixed random recurrence, local E/readout learning),
eprop_kp_E n=8192, and a Kneser-Ney trigram whose counts grow as the stream passes.

Readouts at checkpoints 1, 2, 4, ..., 64M and the end of the stream:
  R1 held-out NLL (WikiText val+test)            R2 slope per doubling over the last 3 checkpoints
  R3 forgetting: NLL on the first 1M streamed tokens vs right after they were seen (and vs a never-streamed control)
  R4 uptake: a fork of the learner sees 50 novel name->(city, job) facts once and 50 three times; recall-probe NLL
     immediately and 1M stream tokens later, against 50 never-shown control names. Names are reserved vocab ids that
     never occur in the stream; the same facts are used at every checkpoint (forks never feed back into the main run).

    python -m brain.experiments.growth_yardstick prep --out _scratch_gy/data.npz
    python -m brain.experiments.growth_yardstick net --arm bptt --n 1024 --data _scratch_gy/data.npz --out O.json
    python -m brain.experiments.growth_yardstick kn --data _scratch_gy/data.npz --out O.json
    python -m brain.experiments.growth_yardstick report O1.json O2.json ... --out R.json

Search harness (additions, 12-22; every arm above is unchanged when these flags are off):
    python -m brain.experiments.growth_yardstick net --arm plugin --plugin P.py [--plugin-kw '{"n": 1024}'] ...
        a learner defined in a file (API: _scratch_gs/plugins/README.md; build(V, args, device) -> learner)
    python -m brain.experiments.growth_yardstick prep_ts --data _scratch_gy/data.npz --out _scratch_gy/ts.npz
        TinyStories in the SAME 16k vocab (OOV -> <unk>), last stories held out (never streamed)
    --shift-tokens N  (net / kn; default 0 = off): R5 topic shift. After the main stream, keep streaming TinyStories
        for N tokens; TinyStories held-out NLL at 0, 0.25M, 0.5M, 1M, 2M of shift, then WikiText held-out / first1M
        / control again (retention).
"""
from __future__ import annotations

import argparse
import copy
import glob
import hashlib
import json
import math
import os
import re
import socket
import time

import numpy as np

WT = "/home/dant123/Projects/Lift-Gate-Glue/data/wikitext103/wikitext-103-raw-v1/"
WORD_RE = re.compile(r"[a-z']+")             # the record's tokenizer (_emerge_wkv_lm_derisk._LC_WORD_RE)
V = 16000
N_NAMES = 150                                # reserved novel-name ids: A shown 1x, B shown 3x, C never shown
VOCAB_TOKENS = 10_000_000                    # vocab from the first 10M train tokens (file order) only
B_STREAMS, T_WIN = 64, 64                    # 64 parallel streams x 64-step windows = 4096 tokens per update
CONTROL_TOKENS = 1_000_000                   # last 1M train tokens: never streamed (R3 matched control)
LATER_TOKENS = 1_000_000                     # uptake re-probe distance
SKIP = 16
CKPTS_M = (1, 2, 4, 8, 16, 32, 64)
CITIES = ("paris", "london", "berlin", "rome", "madrid", "vienna", "moscow", "tokyo", "cairo", "dublin", "boston",
          "chicago", "sydney", "toronto", "glasgow", "lisbon", "athens", "prague", "warsaw", "oslo")
JOBS = ("farmer", "teacher", "soldier", "doctor", "lawyer", "painter", "sailor", "priest", "writer", "singer",
        "merchant", "engineer", "poet", "judge", "banker", "nurse", "carpenter", "architect", "musician", "pilot")
PREQ_TOKENS = 1_000_000                      # prequential (score-then-learn) loss is binned per 1M stream tokens
TS_TXT = "/home/dant123/Projects/sim/data/corpus/tinystories.txt"
TS_HELDOUT_TOKENS = 262_144                  # R5: last whole stories, >= this many tokens, never streamed
SHIFT_CKPTS = (0, 250_000, 500_000, 1_000_000, 2_000_000)
TS_PREQ_TOKENS = 250_000
NEW_ARGS_DEFAULT = {"plugin": None, "plugin_kw": None, "shift_tokens": 0, "ts": None, "ts_txt": None,
                    "ckpts": None}


# ------------------------------------------------------------------------------------------------ data
def _rows(split):
    import pyarrow.parquet as pq
    for f in sorted(glob.glob(WT + split + "-*.parquet")):
        for s in pq.read_table(f, columns=["text"]).column("text").to_pylist():
            yield WORD_RE.findall(s.lower())


def build_vocab(rows, n_tokens=VOCAB_TOKENS, size=V, n_names=N_NAMES):
    from collections import Counter
    c, seen = Counter(), 0
    for toks in rows:
        take = toks[:n_tokens - seen]
        c.update(take); seen += len(take)
        if seen >= n_tokens:
            break
    words = [w for w, _ in c.most_common(size - 1 - n_names)]
    return words + ["<unk>"] + ["<name_%d>" % i for i in range(n_names)], seen


def encode(rows, w2i, unk):
    out = []
    for toks in rows:
        out.append(np.fromiter((w2i.get(w, unk) for w in toks), dtype=np.int32, count=len(toks)))
    return np.concatenate(out)


def prep(out):
    i2w, seen = build_vocab(_rows("train"))
    w2i = {w: i for i, w in enumerate(i2w)}
    unk = w2i["<unk>"]
    train = encode(_rows("train"), w2i, unk)
    heldout = np.concatenate([encode(_rows("validation"), w2i, unk), encode(_rows("test"), w2i, unk)])
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    np.savez(out, train=train, heldout=heldout, i2w=np.array(i2w))
    info = {"n_train": int(len(train)), "n_heldout": int(len(heldout)), "vocab_tokens_seen": seen,
            "unk_rate_train": float((train == unk).mean()), "unk_rate_heldout": float((heldout == unk).mean()),
            "sha": hashlib.sha256(train.tobytes() + heldout.tobytes()).hexdigest()[:16], "host": socket.gethostname()}
    json.dump(info, open(out + ".json", "w"), indent=1); print(json.dumps(info))


def prep_ts(data, out, txt=TS_TXT, n_heldout=TS_HELDOUT_TOKENS):
    """R5 data: TinyStories tokenized like WikiText (WORD_RE, lower case) into the yardstick's vocab (from `data`);
    OOV -> <unk>. Stories are split on <|endoftext|>; the LAST whole stories totalling >= n_heldout tokens are the
    held-out split, the rest (file order) is the shift stream."""
    with np.load(data) as z:
        i2w = [str(w) for w in z["i2w"]]
    w2i = {w: i for i, w in enumerate(i2w)}
    unk = w2i["<unk>"]
    stories = [WORD_RE.findall(s.lower()) for s in open(txt, encoding="utf-8", errors="replace").read().split("<|endoftext|>")]
    stories = [s for s in stories if s]
    k, tot = len(stories), 0
    while k > 0 and tot < n_heldout:
        k -= 1; tot += len(stories[k])
    train, heldout = encode(stories[:k], w2i, unk), encode(stories[k:], w2i, unk)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    np.savez(out, train=train, heldout=heldout)
    info = {"n_train": int(len(train)), "n_heldout": int(len(heldout)), "n_stories": len(stories),
            "n_heldout_stories": len(stories) - k, "unk_rate_train": float((train == unk).mean()),
            "unk_rate_heldout": float((heldout == unk).mean()), "src": os.path.abspath(txt),
            "vocab_from": os.path.abspath(data), "sha": hashlib.sha256(train.tobytes() + heldout.tobytes()).hexdigest()[:16],
            "host": socket.gethostname()}
    json.dump(info, open(out + ".json", "w"), indent=1); print(json.dumps(info))
    return info


def ts_layout(path, shift_tokens, B=B_STREAMS, T=T_WIN):
    """R5 shift stream: ts train cut into B contiguous shards (as the main stream), checkpoints in shift tokens."""
    with np.load(path) as z:
        tr, ho = z["train"], z["heldout"]
    L = len(tr) // B
    S = tr[:L * B].reshape(B, L).astype(np.int64)
    w_per = lambda tok: max(1, round(tok / (B * T)))
    cap = min(w_per(shift_tokens), (L - 1) // T)
    ck = [(0, 0)] + [(t, w_per(t)) for t in SHIFT_CKPTS if t and w_per(t) < cap]
    ck.append((cap * B * T, cap))
    return {"S": S, "ckpts": ck, "cap": cap, "heldout": ho[:len(ho) // B * B].reshape(B, -1).astype(np.int64)}


def _meta_args(args):
    """vars(args) for the result meta; the search-harness flags are left out at their defaults so an old arm's json
    is unchanged."""
    return {k: v for k, v in vars(args).items()
            if k != "files" and not (k in NEW_ARGS_DEFAULT and v == NEW_ARGS_DEFAULT[k])}


def load_plugin(path):
    import importlib.util
    name = "gy_plugin_%s" % hashlib.sha256(os.path.abspath(path).encode()).hexdigest()[:10]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod


def build_plugin(args, dev):
    """--arm plugin: build(V, args, device) from --plugin; args.kw = the parsed --plugin-kw dict."""
    args.kw = json.loads(args.plugin_kw) if isinstance(args.plugin_kw, str) else dict(args.plugin_kw or {})
    lrn = load_plugin(args.plugin).build(V, args, dev)
    if getattr(lrn.net, "owner", None) is None:
        lrn.net.owner = lrn
    assert getattr(lrn.net, "sparse", False), "plugin learner.net must set sparse=True (eval routes to net.owner)"
    return lrn


def run_shift(lrn, D, args, dev, before):
    """R5 for a net/plugin learner: stream TinyStories (score-then-learn, the learner's state carries over), eval TS
    held-out at the shift checkpoints, then WikiText held-out / first1M / control again."""
    import torch
    TS = ts_layout(args.ts, args.shift_tokens)
    S = torch.as_tensor(TS["S"], device=dev)
    T, net, t0 = T_WIN, lrn.net, time.time()
    ck = {w: tok for tok, w in TS["ckpts"]}
    step = max(1, round(TS_PREQ_TOKENS / (B_STREAMS * T)))
    recs, preq, acc, nacc = [], [], 0.0, 0
    recs.append({"ts_tokens": 0, "ts_tokens_exact": 0, "ts_heldout": eval_mat(net, TS["heldout"])})
    for w in range(TS["cap"]):
        ce = lrn.step(S[:, w * T: w * T + T + 1])
        acc += float(ce); nacc += 1
        if (w + 1) % step == 0 or (w + 1) in ck:
            preq.append({"ts_tokens": (w + 1) * T * B_STREAMS, "nll": acc / nacc}); acc, nacc = 0.0, 0
        if (w + 1) in ck:
            recs.append({"ts_tokens": ck[w + 1], "ts_tokens_exact": (w + 1) * T * B_STREAMS,
                         "ts_heldout": eval_mat(net, TS["heldout"]), "secs": time.time() - t0})
            print(json.dumps({"shift": recs[-1]}), flush=True)
    after = {"heldout": eval_mat(net, D["heldout"]), "first1M": eval_mat(net, D["first1M"]),
             "control": eval_mat(net, D["control"])}
    return _shift_out(TS, recs, preq, before, after, args, time.time() - t0)


def _shift_out(TS, recs, preq, before, after, args, secs):
    return {"ts": os.path.abspath(args.ts), "ts_sha": json.load(open(args.ts + ".json"))["sha"],
            "shift_tokens": args.shift_tokens, "windows": TS["cap"], "ckpts": recs, "preq": preq,
            "wt_before": before, "wt_after": after,
            "retention_loss_heldout": after["heldout"] - before["heldout"],
            "retention_loss_first1M": after["first1M"] - before["first1M"],
            "first1M_adv_before": before["control"] - before["first1M"],
            "first1M_adv_after": after["control"] - after["first1M"], "secs": secs}


def kn_shift(cnt, D, args):
    """R5 for the KN trigram: TinyStories counts keep growing on top of the WikiText counts."""
    TS = ts_layout(args.ts, args.shift_tokens)
    S, T, t0 = TS["S"], T_WIN, time.time()
    sc = kn_scorer(cnt)
    before = {k: kn_nll(sc, D[k]) for k in ("heldout", "first1M", "control")}
    recs, preq, done = [{"ts_tokens": 0, "ts_tokens_exact": 0, "ts_heldout": kn_nll(sc, TS["heldout"])}], [], 0
    step = max(1, round(TS_PREQ_TOKENS / (B_STREAMS * T)))
    ck = {w: tok for tok, w in TS["ckpts"]}
    for wb in sorted(set(list(range(step, TS["cap"] + 1, step)) + [w for w in ck if w])):
        lo, hi = done * T, wb * T
        tg = ngram_keys(S, lo, hi, 3)
        a, b, c = tg // (V * V), (tg // V) % V, tg % V
        preq.append({"ts_tokens": wb * T * B_STREAMS, "nll": float(-np.log(np.maximum(sc(a, b, c), 1e-12)).mean())})
        cnt.add_stream(S, lo, hi); done = wb
        sc = kn_scorer(cnt)
        if wb in ck:
            recs.append({"ts_tokens": ck[wb], "ts_tokens_exact": wb * T * B_STREAMS,
                         "ts_heldout": kn_nll(sc, TS["heldout"]), "secs": time.time() - t0})
            print(json.dumps({"shift": recs[-1]}), flush=True)
    after = {k: kn_nll(sc, D[k]) for k in ("heldout", "first1M", "control")}
    return _shift_out(TS, recs, preq, before, after, args, time.time() - t0)


def layout(train, heldout, i2w, max_tokens=None, B=B_STREAMS, T=T_WIN, ckpts_m=None):
    """THE stream order, shared by every arm. The stream is train[:-CONTROL] cut into B contiguous shards read in
    parallel; window w = S[:, wT : wT+T+1]. Returns S, checkpoints [(label_tokens, window)], cap window, and the
    eval matrices. max_tokens caps how far the MAIN run streams (smoke); the layout itself never changes.
    ckpts_m (SPEED-EXACT X2, default None = every CKPTS_M checkpoint): keep only these checkpoints (millions of tokens, a
    subset of CKPTS_M) plus the final cap one; each kept checkpoint's window and records are identical to a full run's
    (the stream and the training do not depend on which checkpoints are scored; scoring is read-only). For explore runs."""
    stream, control = train[:-CONTROL_TOKENS], train[-CONTROL_TOKENS:]
    L = len(stream) // B
    S = stream[:L * B].reshape(B, L).astype(np.int64)
    total_w = (L - 1) // T
    w_per = lambda tok: max(1, round(tok / (B * T)))
    cap = total_w - w_per(LATER_TOKENS) - 3                              # room for the last checkpoint's fork
    if max_tokens:
        cap = min(cap, w_per(max_tokens))
    ck = [(m * 1_000_000, w_per(m * 1_000_000)) for m in CKPTS_M if w_per(m * 1_000_000) < cap
          and (ckpts_m is None or m in ckpts_m)]
    ck.append((cap * B * T, cap))
    w1 = w_per(1_000_000)
    first = S[:, :w1 * T + 1]                                            # exactly the tokens streamed by the 1M ckpt
    as_streams = lambda a: a[:len(a) // B * B].reshape(B, -1).astype(np.int64)
    names = np.array([i for i, w in enumerate(i2w) if w.startswith("<name_")])
    return {"S": S, "ckpts": ck, "cap": cap, "first1M": first, "control": as_streams(control),
            "heldout": as_streams(heldout), "names": names, "w1M": w1}


def facts(i2w, seed=2026):
    """150 novel names -> (city, job). Fact = [name, of, city, was, a, job]. A (50) shown 1x, B (50) 3x, C control."""
    w2i = {w: i for i, w in enumerate(i2w)}
    cities = [w2i[c] for c in CITIES if c in w2i]
    jobs = [w2i[j] for j in JOBS if j in w2i]
    names = [w2i["<name_%d>" % i] for i in range(N_NAMES)]
    rng = np.random.default_rng(seed)
    F = np.array([[nm, w2i["of"], cities[rng.integers(len(cities))], w2i["was"], w2i["a"], jobs[rng.integers(len(jobs))]]
                  for nm in names], dtype=np.int64)
    return {"F": F, "A": np.arange(0, 50), "B": np.arange(50, 100), "C": np.arange(100, 150),
            "n_cities": len(cities), "n_jobs": len(jobs)}


def injection_windows(S, w0, fx, seed=7, T=T_WIN):
    """Three stream windows (w0, w0+1, w0+2) with facts written over stream text: window 0 holds A and B, windows 1
    and 2 hold B again (so A is seen 1x, B 3x, spaced one update apart). Fact k of a window goes to row k % 64,
    starting at column 8 + 6 * (k // 64)."""
    rng = np.random.default_rng(seed)
    out = []
    for i, sets in enumerate((("A", "B"), ("B",), ("B",))):
        x = S[:, (w0 + i) * T:(w0 + i) * T + T + 1].copy()
        idx = rng.permutation(np.concatenate([fx[s] for s in sets]))
        for k, f in enumerate(idx):
            r, c = k % x.shape[0], 8 + 6 * (k // x.shape[0])
            x[r, c:c + 6] = fx["F"][f]
        out.append(x)
    return out


def probe_matrix(fx, heldout):
    """Probe = 8 tokens of held-out text (neutral context) + the fact. Scored: city (col 10) and job (col 13)."""
    pre = np.asarray(heldout[0, :8])
    return np.stack([np.concatenate([pre, f]) for f in fx["F"]]), (10, 13)


# ------------------------------------------------------------------------------------------------ KN trigram
def ngram_keys(S, lo, hi, k, Vv=V):
    """Keys of the order-k n-grams of every row of S whose LAST position p satisfies lo < p <= hi (p >= k-1)."""
    p0 = max(lo + 1, k - 1)
    if p0 > hi:
        return np.zeros(0, np.int64)
    key = np.zeros((S.shape[0], hi - p0 + 1), np.int64)
    for j in range(k):
        key = key * Vv + S[:, p0 - (k - 1) + j: hi + 1 - (k - 1) + j]
    return key.reshape(-1)


class Counts:
    """Exact incremental n-gram counts: sorted unique keys + counts per order, merged as the stream passes."""

    def __init__(self):
        self.k = {o: np.zeros(0, np.int64) for o in (1, 2, 3)}
        self.c = {o: np.zeros(0, np.int64) for o in (1, 2, 3)}

    def add_keys(self, o, keys, weight=1):
        if len(keys) == 0:
            return
        allk = np.concatenate([self.k[o], keys])
        allc = np.concatenate([self.c[o], np.full(len(keys), weight, np.int64)])
        u, inv = np.unique(allk, return_inverse=True)
        self.k[o], self.c[o] = u, np.bincount(inv, allc).astype(np.int64)

    def add_stream(self, S, lo, hi):
        for o in (1, 2, 3):
            self.add_keys(o, ngram_keys(S, lo, hi, o))

    def add_seqs(self, seqs, weight):
        for o in (1, 2, 3):
            self.add_keys(o, ngram_keys(np.asarray(seqs), -1, seqs.shape[1] - 1, o), weight)

    def copy(self):
        c = Counts()
        c.k, c.c = dict(self.k), dict(self.c)
        return c


def kn_scorer(cnt, Vv=V):
    """Interpolated modified Kneser-Ney trigram (continuation lower orders, Chen-Goodman closed-form discounts from
    the CURRENT count-of-counts, x1.0 = the Amendment B dev pick), same formulas as faithful_lm_sameday."""
    from brain.experiments.faithful_lm_sameday import _Level, _uniq
    k3, c3 = cnt.k[3], cnt.c[3]
    if len(k3) == 0:
        return lambda a, b, c: np.full(len(c), 1.0 / Vv)
    L3 = _Level(k3, c3, Vv)
    bi_cont = _uniq(k3 % (Vv * Vv))
    uni = np.bincount(cnt.k[2] % Vv, minlength=Vv).astype(np.float64)
    L2 = _Level(*bi_cont, Vv)
    D3, D2 = L3.coc_discounts(), L2.coc_discounts()
    disc1 = np.minimum(uni, 0.5)

    def score(a, b, c):
        p1 = (uni[c] - disc1[c]) / uni.sum() + disc1.sum() / uni.sum() / Vv
        return L3.prob((a * Vv + b) * Vv + c, L2.prob(b * Vv + c, p1, D2), D3)
    score.D = (D3, D2)
    return score


def kn_nll(score, M, skip=SKIP):
    a, b, c = M[:, skip - 2:-2].reshape(-1), M[:, skip - 1:-1].reshape(-1), M[:, skip:].reshape(-1)
    return float(-np.log(np.maximum(score(a, b, c), 1e-12)).mean())


def kn_probe(score, P, cols, fx):
    out = {}
    for s in ("A", "B", "C"):
        Q = P[fx[s]]
        out[s] = {nm: float(-np.log(np.maximum(score(Q[:, c - 2], Q[:, c - 1], Q[:, c]), 1e-12)).mean())
                  for nm, c in zip(("city", "job"), cols)}
    return out


def run_kn(D, fx, args):
    S, T = D["S"], T_WIN
    P, cols = probe_matrix(fx, D["heldout"])
    cnt, done, ckpts, preq, t0 = Counts(), 0, [], [], time.time()
    step = max(1, round(PREQ_TOKENS / (B_STREAMS * T)))
    bounds = sorted(set(list(range(step, D["cap"] + 1, step)) + [w for _, w in D["ckpts"]]))
    for wb in bounds:
        lo, hi = done * T, wb * T
        sc = kn_scorer(cnt)                                   # prequential: score the chunk BEFORE adding it
        tg = ngram_keys(S, lo, hi, 3)
        a, b, c = tg // (V * V), (tg // V) % V, tg % V
        preq.append({"tokens": wb * T * B_STREAMS, "nll": float(-np.log(np.maximum(sc(a, b, c), 1e-12)).mean())})
        cnt.add_stream(S, lo, hi); done = wb
        lab = [t for t, w in D["ckpts"] if w == wb]
        if not lab:
            continue
        sc = kn_scorer(cnt)
        rec = {"tokens": lab[0], "window": wb, "tokens_exact": wb * T * B_STREAMS,
               "heldout": kn_nll(sc, D["heldout"]), "control": kn_nll(sc, D["control"]),
               "first1M": kn_nll(sc, D["first1M"]), "probes": {"pre": kn_probe(sc, P, cols, fx)}}
        inj = cnt.copy()
        inj.add_seqs(fx["F"][fx["A"]], 1); inj.add_seqs(fx["F"][fx["B"]], 3)
        rec["probes"]["inj"] = kn_probe(kn_scorer(inj), P, cols, fx)
        inj.add_stream(S, hi, hi + D["w1M"] * T)
        rec["probes"]["later"] = kn_probe(kn_scorer(inj), P, cols, fx)
        rec["n_trigram_types"], rec["secs"] = int(len(cnt.k[3])), time.time() - t0
        ckpts.append(rec); print(json.dumps({k: v for k, v in rec.items() if k != "probes"}), flush=True)
    out = {"arm": "kn3", "n": None, "checkpoints": ckpts, "preq": preq, "secs": time.time() - t0}
    if getattr(args, "shift_tokens", 0):
        out["shift"] = kn_shift(cnt, D, args)
    return out


# ------------------------------------------------------------------------------------------------ networks
def eprop_E_window(net, x, tr, K):
    """faithful_lm_sameday.eprop_window(arm='eprop_kp_E') with the B x V x n input trace replaced by a ring of the
    last K windows' (ids, decayed psi-weights): exact whenever K >= windows seen, else the dropped part is weighted
    <= max(1-a)^(K*T) (a_min 0.03, K=4, T=64 -> 4e-4). W_rec frozen, no W_rec trace."""
    import torch
    import torch.nn.functional as F
    with torch.no_grad():
        Bsz, T = x.shape[0], x.shape[1] - 1
        d = net.d
        h, Hp, Ps, Hs = tr["h"], [], [], []
        for t in range(T):
            Hp.append(h)
            h, th = net.step(h, x[:, t])
            Ps.append(net.a * (1 - th * th)); Hs.append(h)
        tr["h"] = h
        Ps, Hs = torch.stack(Ps, 1), torch.stack(Hs, 1)
        lg = net.logits(Hs)
        tgt = x[:, 1:]
        ce = F.cross_entropy(lg.reshape(-1, net.V), tgt.reshape(-1))
        delta = torch.softmax(lg, -1)
        delta.scatter_add_(-1, tgt.unsqueeze(-1), -torch.ones_like(delta[..., :1]))
        delta /= Bsz * T
        net.Wout.grad = delta.reshape(-1, net.V).T @ Hs.reshape(-1, net.n)
        net.c.grad = delta.sum((0, 1))
        net.Bkp.grad = net.Wout.grad.T.clone()
        L = delta @ net.Bkp.T
        del lg, delta
        R, acc = torch.empty_like(L), torch.zeros_like(L[:, 0])
        for s in range(T - 1, -1, -1):
            acc = L[:, s] + d * acc; R[:, s] = acc
        PR, w0 = Ps * R, d * R[:, 0]
        net.Wrec.grad = None
        gE = torch.zeros_like(net.Ein)
        for ids, Wd in tr["ring"]:
            gE.index_add_(0, ids.reshape(-1), (w0[:, None, :] * Wd).reshape(-1, net.n))
        net.Ein.grad = gE.index_add_(0, x[:, :T].reshape(-1), PR.reshape(-1, net.n))
        net.b.grad = (w0 * tr["b"]).sum(0) + PR.sum((0, 1))
        W = Ps * (d ** torch.arange(T - 1, -1, -1, device=d.device, dtype=d.dtype).unsqueeze(-1))
        dT = d ** T
        for _, Wd in tr["ring"]:
            Wd.mul_(dT)
        tr["ring"] = (tr["ring"] + [(x[:, :T].clone(), W)])[-K:]
        tr["b"] = dT * tr["b"] + W.sum(1)
        return ce


class Learner:
    """One streaming learner: net + optimisers + carried traces; step() = one window, score-then-learn."""

    def __init__(self, arm, n, lr, wd, seed, device, K=4, Vv=V, dtype=None):
        import torch
        from brain.experiments.faithful_lm_sameday import Net
        self.arm, self.K = arm, K
        torch.manual_seed(seed)
        kw = {} if dtype is None else {"dtype": dtype}
        self.net = Net(n, Vv, seed, np.full(Vv, -math.log(Vv)), device, **kw)   # uniform output bias: no peeking
        net = self.net
        plastic = [p for p in net.main() if not (arm == "eprop_kp_E" and p is net.Wrec)]
        self.opt = torch.optim.AdamW(plastic, lr=lr, weight_decay=wd)
        self.optB = torch.optim.AdamW([net.Bkp], lr=lr, weight_decay=wd) if arm == "eprop_kp_E" else None
        if arm == "bptt":
            net.Bkp.requires_grad_(False)
        z = lambda *s: torch.zeros(*s, device=net.a.device, dtype=net.a.dtype)
        self.tr = {"h": z(B_STREAMS, n), "b": z(B_STREAMS, n), "ring": []}
        self.init_E = net.Ein.detach().cpu().clone()               # kept on the host: VRAM goes to the fork
        self.Wrec0 = net.Wrec.detach().cpu().clone()
        del net.B0                                                 # random-feedback matrix: unused by these arms

    def step(self, x):
        import torch
        from brain.experiments.faithful_lm_sameday import bptt_window
        net = self.net
        ce = bptt_window(net, x, self.tr) if self.arm == "bptt" else eprop_E_window(net, x, self.tr, self.K)
        gn = torch.sqrt(sum((p.grad.float() ** 2).sum().double() for p in net.main() if p.grad is not None))
        coef = torch.clamp(1.0 / (gn + 1e-6), max=1.0).to(net.a.dtype)
        for p in net.main() + ([net.Bkp] if self.optB else []):
            if p.grad is not None:
                p.grad.mul_(coef)
        self.opt.step()
        if self.optB:
            self.optB.step()
        return ce.detach()

    def fork(self):
        keep = (self.init_E, self.Wrec0)
        self.init_E = self.Wrec0 = None                            # not copied into the fork
        try:
            return copy.deepcopy(self)
        finally:
            self.init_E, self.Wrec0 = keep


def eval_mat(net, M, skip=SKIP, chunk=64):
    import torch
    if getattr(net, "sparse", False):
        return net.owner.eval_mat(M, skip, chunk)
    with torch.no_grad():
        S = torch.as_tensor(M, device=net.a.device)
        h = torch.zeros(S.shape[0], net.n, device=net.a.device, dtype=net.a.dtype)
        tot, cnt = 0.0, 0
        for t0 in range(0, S.shape[1] - 1, chunk):
            Hs = []
            for t in range(t0, min(t0 + chunk, S.shape[1] - 1)):
                h, _ = net.step(h, S[:, t]); Hs.append(h)
            lp = torch.log_softmax(net.logits(torch.stack(Hs, 1)), -1)
            tg = S[:, t0 + 1:t0 + 1 + len(Hs)]
            nl = -lp.gather(-1, tg.unsqueeze(-1)).squeeze(-1)
            keep = torch.arange(t0 + 1, t0 + 1 + len(Hs), device=S.device) >= skip
            tot += nl[:, keep].double().sum().item(); cnt += int(keep.sum()) * S.shape[0]
        return tot / cnt


def net_probe(net, P, cols, fx):
    import torch
    if getattr(net, "sparse", False):
        return net.owner.probe(P, cols, fx)
    with torch.no_grad():
        X = torch.as_tensor(P, device=net.a.device)
        h = torch.zeros(X.shape[0], net.n, device=net.a.device, dtype=net.a.dtype)
        nl = {}
        for t in range(max(cols)):
            h, _ = net.step(h, X[:, t])
            if t + 1 in cols:
                nl[t + 1] = -torch.log_softmax(net.logits(h), -1).gather(-1, X[:, t + 1:t + 2]).squeeze(-1).double().cpu().numpy()
    return {s: {nm: float(nl[c][fx[s]].mean()) for nm, c in zip(("city", "job"), cols)} for s in ("A", "B", "C")}


def run_net(D, fx, args):
    import torch
    torch.backends.cuda.matmul.allow_tf32 = bool(args.tf32)
    torch.backends.cudnn.allow_tf32 = bool(args.tf32)
    dev = torch.device(args.device)
    t0 = time.time()
    if args.arm == "eprop_kp_E_sparse":
        from brain.experiments.growth_sparse import SparseLearner
        store = torch.bfloat16 if args.store == "bf16" else torch.float32
        lrn = SparseLearner(args.n, V, args.k, args.f, args.block, args.lr, args.wd, args.seed, dev, K=args.K,
                            store=store, logp_uni=np.full(V, -math.log(V)))
        lrn.net.owner = lrn
    elif args.arm == "plugin":
        lrn = build_plugin(args, dev)
    else:
        lrn = Learner(args.arm, args.n, args.lr, args.wd, args.seed, dev, K=args.K)
    t_init = time.time() - t0
    S = torch.as_tensor(D["S"], device=dev)
    P, cols = probe_matrix(fx, D["heldout"])
    T, cap = T_WIN, D["cap"]
    ck = {w: tok for tok, w in D["ckpts"]}
    step = max(1, round(PREQ_TOKENS / (B_STREAMS * T)))
    ckpts, preq, acc, nacc, nan, t0 = [], [], torch.zeros((), device=dev, dtype=torch.float64), 0, False, time.time()
    t_eval = 0.0
    for w in range(cap):
        ce = lrn.step(S[:, w * T: w * T + T + 1])
        acc += ce.double(); nacc += 1
        if (w + 1) % step == 0 or (w + 1) in ck:
            m = float(acc / nacc)
            preq.append({"tokens": (w + 1) * T * B_STREAMS, "nll": m}); acc.zero_(); nacc = 0
            if not math.isfinite(m):
                nan = True; break
        if (w + 1) not in ck:
            continue
        te = time.time()
        net = lrn.net
        rec = {"tokens": ck[w + 1], "window": w + 1, "tokens_exact": (w + 1) * T * B_STREAMS,
               "heldout": eval_mat(net, D["heldout"]), "control": eval_mat(net, D["control"]),
               "first1M": eval_mat(net, D["first1M"]), "probes": {"pre": net_probe(net, P, cols, fx)}}
        if not args.fork:                                          # lr pick only: no uptake probes
            rec["eval_secs"] = time.time() - te; t_eval += rec["eval_secs"]; rec["secs"] = time.time() - t0
            ckpts.append(rec); continue
        fk = lrn.fork()
        for x in injection_windows(D["S"], w + 1, fx):
            fk.step(torch.as_tensor(x, device=dev))
        rec["probes"]["inj"] = net_probe(fk.net, P, cols, fx)
        for v in range(w + 4, w + 4 + D["w1M"]):
            fk.step(S[:, v * T: v * T + T + 1])
        rec["probes"]["later"] = net_probe(fk.net, P, cols, fx)
        del fk
        import gc; gc.collect()                                    # the sparse fork has a net<->learner reference cycle
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        rec["eval_secs"] = time.time() - te; t_eval += rec["eval_secs"]
        rec["secs"] = time.time() - t0
        if args.arm == "eprop_kp_E_sparse":
            rec["dEin"], rec["dWrec"] = lrn.dEin(), 0.0                # W_rec is fixed by construction
        elif args.arm == "plugin":
            rec.update(lrn.stats() if hasattr(lrn, "stats") else {})
        else:
            rec["dEin"] = float((net.Ein.detach().cpu() - lrn.init_E).norm())
            rec["dWrec"] = float((net.Wrec.detach().cpu() - lrn.Wrec0).norm())
        ckpts.append(rec); print(json.dumps({k: v for k, v in rec.items() if k != "probes"}), flush=True)
        if args.out:
            json.dump({"partial": True, "checkpoints": ckpts, "preq": preq}, open(args.out + ".partial", "w"))
    secs = time.time() - t0
    out = {"arm": args.arm, "n": args.n, "lr": args.lr, "wd": args.wd, "seed": args.seed, "K": args.K, "nan": nan,
           "checkpoints": ckpts, "preq": preq, "secs": secs, "init_secs": t_init, "eval_secs": t_eval,
           "train_secs": secs - t_eval, "windows": cap, "tokens_streamed": cap * T * B_STREAMS,
           "train_ms_per_Mtok": 1e3 * (secs - t_eval) / max(1e-9, cap * T * B_STREAMS / 1e6)}
    if args.arm == "eprop_kp_E_sparse":
        out.update({"k": args.k, "f": args.f, "block": args.block, "store": args.store, "active_frac": args.k / args.n,
                    "secs_per_Mtok": out["train_ms_per_Mtok"] / 1e3})
    if args.arm == "plugin":
        out.update({"plugin": os.path.abspath(args.plugin), "plugin_kw": args.kw,
                    "name": getattr(lrn, "name", os.path.splitext(os.path.basename(args.plugin))[0]),
                    "plugin_info": lrn.info() if hasattr(lrn, "info") else {},
                    "secs_per_Mtok": out["train_ms_per_Mtok"] / 1e3})
    if getattr(args, "shift_tokens", 0) and not nan:
        out["shift"] = run_shift(lrn, D, args, dev, {k: ckpts[-1][k] for k in ("heldout", "first1M", "control")})
    if dev.type == "cuda":
        out["peak_vram_gb"] = torch.cuda.max_memory_allocated() / 2 ** 30
    return out


# ------------------------------------------------------------------------------------------------ report
def slope_last3(cps, key="heldout"):
    """Least-squares slope of NLL vs log2(tokens) over the last three checkpoints: nats per doubling."""
    pts = [(math.log2(c["tokens_exact"]), c[key]) for c in cps[-3:]]
    if len(pts) < 2:
        return None
    x = np.array([p[0] for p in pts]); y = np.array([p[1] for p in pts])
    return float(np.polyfit(x, y, 1)[0])


def _key(r):
    return r["arm"] + ("" if r.get("n") is None else "_n%d" % r["n"]) + ("_k%d" % r["k"] if "k" in r else "")


def _up(c, phase, s, a):
    return c["probes"][phase]["C"][a] - c["probes"][phase][s][a]


def summarize(runs):
    """One arm, one or more seeds. Per checkpoint: mean over seeds (and min/max) of every readout."""
    cps0 = runs[0]["checkpoints"]
    rows = []
    for i, c0 in enumerate(cps0):
        cs = [r["checkpoints"][i] for r in runs]
        f = {"heldout": lambda c: c["heldout"], "control": lambda c: c["control"], "first1M": lambda c: c["first1M"],
             "first1M_adv": lambda c: c["control"] - c["first1M"]}
        for ph in ("inj", "later"):
            for s in ("A", "B"):
                for a in ("city", "job"):
                    f["up_%s_%s_%s" % (ph, s, a)] = (lambda ph, s, a: lambda c: _up(c, ph, s, a))(ph, s, a)
                    f["nll_%s_%s_%s" % (ph, s, a)] = (lambda ph, s, a: lambda c: c["probes"][ph][s][a])(ph, s, a)
            for a in ("city", "job"):
                f["nll_%s_C_%s" % (ph, a)] = (lambda ph, a: lambda c: c["probes"][ph]["C"][a])(ph, a)
        row = {"tokens": c0["tokens"], "tokens_exact": c0["tokens_exact"], "n_seeds": len(runs)}
        for k, fn in f.items():
            v = [fn(c) for c in cs]
            row[k], row[k + "_min"], row[k + "_max"] = float(np.mean(v)), float(min(v)), float(max(v))
        preqs = []
        for r in runs:
            pr = [p["nll"] for p in r["preq"] if c0["tokens_exact"] - 1_100_000 < p["tokens"] <= c0["tokens_exact"]]
            preqs.append(pr[-1] if pr else float("nan"))
        row["preq_last1M"] = float(np.mean(preqs))
        rows.append(row)
    per_seed_slope = [slope_last3(r["checkpoints"]) for r in runs]
    pair = []
    for i in range(1, len(rows)):
        dl = math.log2(rows[i]["tokens_exact"] / rows[i - 1]["tokens_exact"])
        pair.append({"from": rows[i - 1]["tokens"], "to": rows[i]["tokens"],
                     "per_doubling": (rows[i]["heldout"] - rows[i - 1]["heldout"]) / dl})
    return {"arm": runs[0]["arm"], "n": runs[0].get("n"), "seeds": [r.get("seed") for r in runs], "rows": rows,
            "R2_slope_last3_per_seed": per_seed_slope, "R2_slope_last3_mean": float(np.mean(per_seed_slope)),
            "R2_slope_by_interval": pair,
            "R3_first1M_right_after": rows[0]["first1M"], "R3_first1M_final": rows[-1]["first1M"],
            "R3_first1M_change": rows[-1]["first1M"] - rows[0]["first1M"],
            "R3_adv_right_after": rows[0]["first1M_adv"], "R3_adv_final": rows[-1]["first1M_adv"],
            "R3_adv_peak": max(r["first1M_adv"] for r in rows)}


def report(files, out):
    from tools.verdict import Verdict
    runs = [json.load(open(f)) for f in files]
    groups = {}
    for r in runs:
        groups.setdefault(_key(r), []).append(r)
    summ = {k: summarize(v) for k, v in groups.items()}
    v = Verdict("growth yardstick: instrument valid (one stream, held-out disjoint, probes unseen, finite, all ckpts)")
    ref = runs[0]
    for r in runs:
        key = "%s s%s" % (_key(r), r.get("seed"))
        m = r.get("meta", {})
        v.require("host recorded %s" % key, bool(m.get("host")), expect=True)
        v.require("same data sha %s" % key, m.get("data_sha"), expect=ref["meta"]["data_sha"])
        v.require("same checkpoints %s" % key, [c["tokens_exact"] for c in r["checkpoints"]],
                  expect=[c["tokens_exact"] for c in ref["checkpoints"]])
        v.require("full stream, no cap %s" % key, m.get("max_tokens") is None, expect=True)
        v.require("finite %s" % key, not r.get("nan", False), expect=True)
        v.require("names absent from stream/held-out %s" % key, m.get("names_unseen"), expect=True)
        if r["arm"] in ("eprop_kp_E", "eprop_kp_E_sparse"):
            v.require("W_rec frozen exactly %s" % key, r["checkpoints"][-1]["dWrec"], expect=0.0)
            v.reaches("E moved %s" % key, 0.0, r["checkpoints"][-1]["dEin"])
        if r["arm"] == "bptt":
            v.reaches("W_rec moved %s" % key, 0.0, r["checkpoints"][-1]["dWrec"])
    alive = {k: s["R2_slope_last3_mean"] < -0.01 for k, s in summ.items()}
    dec = v.decide(go=True, verbose=False)
    res = {"meta": {"host": socket.gethostname(), "files": files,
                    "rule": "growth alive = mean held-out slope over the last 3 checkpoints < -0.01 nats per doubling"},
           "summary": summ, "growth_alive_last3": alive, "verdict": dec, "preconditions": dec["preconditions"]}
    json.dump(res, open(out, "w"), indent=1)
    open(os.path.splitext(out)[0] + ".md", "w").write(tables(summ))
    return res


def tables(summ):
    base = ("kn3", "bptt_n1024", "eprop_kp_E_n1024", "eprop_kp_E_n8192")
    order = [k for k in base if k in summ] + sorted(k for k in summ if k not in base)
    lab = {k: "%s (%d seed%s)" % (k, len(summ[k]["seeds"]), "s" if len(summ[k]["seeds"]) > 1 else "") for k in order}
    toks = [r["tokens"] for r in summ[order[0]]["rows"]]
    M = lambda t: "%.1fM" % (t / 1e6) if t % 1_000_000 else "%dM" % (t // 1_000_000)
    out = []

    def table(title, field, fmt="%.3f", rng=False):
        out.append("\n**%s**\n" % title)
        out.append("| tokens | " + " | ".join(lab[k] for k in order) + " |")
        out.append("|---|" + "---|" * len(order))
        for i, t in enumerate(toks):
            cells = []
            for k in order:
                r = summ[k]["rows"][i]
                c = fmt % r[field]
                if rng and r["n_seeds"] > 1:
                    c += " (%s-%s)" % (fmt % r[field + "_min"], fmt % r[field + "_max"])
                cells.append(c)
            out.append("| %s | %s |" % (M(t), " | ".join(cells)))
    table("R1 held-out NLL (WikiText val+test, nats/word; mean (min-max) over seeds)", "heldout", rng=True)
    table("Prequential (score-then-learn) NLL on the last 1M stream tokens before the checkpoint (seed mean)", "preq_last1M")
    out.append("\n**R2 slope of held-out NLL per doubling of experience (nats; negative = still improving)**\n")
    out.append("| interval | " + " | ".join(lab[k] for k in order) + " |")
    out.append("|---|" + "---|" * len(order))
    for i, p in enumerate(summ[order[0]]["R2_slope_by_interval"]):
        out.append("| %s->%s | %s |" % (M(p["from"]), M(p["to"]), " | ".join(
            "%+.3f" % summ[k]["R2_slope_by_interval"][i]["per_doubling"] for k in order)))
    out.append("| **last 3 ckpts (fit)** | %s |" % " | ".join(
        "**%+.3f** (%s)" % (summ[k]["R2_slope_last3_mean"], ", ".join("%+.3f" % x for x in summ[k]["R2_slope_last3_per_seed"]))
        for k in order))
    table("R3 NLL on the FIRST 1M streamed tokens (right after = the 1M row)", "first1M", rng=True)
    table("R3 specific memory of the first 1M: NLL(never-streamed train tail) - NLL(first 1M) (nats; >0 = remembers)",
          "first1M_adv", fmt="%+.3f")
    for a, what in (("city", "city (1 word after the name: trigram-reachable)"), ("job", "job (4 words after the name)")):
        out.append("\n**R4 uptake, %s: recall NLL of shown names (A 1x, B 3x) vs never-shown control names C; "
                   "gain = NLL(C) - NLL(A/B), nats (seed mean)**\n" % what)
        out.append("| tokens | " + " | ".join("%s imm 1x / 3x | %s +1M 1x / 3x" % (lab[k], k) for k in order) + " |")
        out.append("|---|" + "---|---|" * len(order))
        for i, t in enumerate(toks):
            cells = []
            for k in order:
                r = summ[k]["rows"][i]
                cells.append("%+.2f / %+.2f" % (r["up_inj_A_%s" % a], r["up_inj_B_%s" % a]))
                cells.append("%+.2f / %+.2f" % (r["up_later_A_%s" % a], r["up_later_B_%s" % a]))
            out.append("| %s | %s |" % (M(t), " | ".join(cells)))
    out.append("\n**R4 absolute recall NLL right after injection (city: A 1x / B 3x / C control; ln 20 = 3.00 is "
               "chance among the 20 cities)**\n")
    out.append("| tokens | " + " | ".join(lab[k] for k in order) + " |")
    out.append("|---|" + "---|" * len(order))
    for i, t in enumerate(toks):
        out.append("| %s | %s |" % (M(t), " | ".join("%.2f / %.2f / %.2f" % (
            summ[k]["rows"][i]["nll_inj_A_city"], summ[k]["rows"][i]["nll_inj_B_city"], summ[k]["rows"][i]["nll_inj_C_city"])
            for k in order)))
    out.append("\n**R4 absolute recall NLL 1M stream tokens after injection (city: A 1x / B 3x / C control)**\n")
    out.append("| tokens | " + " | ".join(lab[k] for k in order) + " |")
    out.append("|---|" + "---|" * len(order))
    for i, t in enumerate(toks):
        out.append("| %s | %s |" % (M(t), " | ".join("%.2f / %.2f / %.2f" % (
            summ[k]["rows"][i]["nll_later_A_city"], summ[k]["rows"][i]["nll_later_B_city"],
            summ[k]["rows"][i]["nll_later_C_city"]) for k in order)))
    return "\n".join(out) + "\n"


# ------------------------------------------------------------------------------------------------ main
def load(args):
    with np.load(args.data) as z:
        i2w = [str(w) for w in z["i2w"]]
        cm = getattr(args, "ckpts", None)
        cm = None if cm is None else {int(x) for x in str(cm).split(",") if x}
        assert cm is None or cm <= set(CKPTS_M), "--ckpts must be a subset of %s" % (CKPTS_M,)
        D = layout(z["train"], z["heldout"], i2w, args.max_tokens, ckpts_m=cm)
    fx = facts(i2w)
    nm = set(D["names"].tolist())
    unseen = not (np.isin(D["S"], list(nm)).any() or np.isin(D["heldout"], list(nm)).any()
                  or np.isin(D["control"], list(nm)).any())
    meta = {"data": os.path.abspath(args.data), "data_sha": json.load(open(args.data + ".json"))["sha"],
            "host": socket.gethostname(), "ckpts": D["ckpts"], "cap_windows": D["cap"],
            "stream_tokens_total": int(D["S"].size), "heldout_tokens": int(D["heldout"].size),
            "control_tokens": int(D["control"].size), "first1M_tokens": int(D["first1M"].size),
            "names_unseen": bool(unseen), "n_cities": fx["n_cities"], "n_jobs": fx["n_jobs"],
            "streams": B_STREAMS, "window": T_WIN}
    return D, fx, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prep", "net", "kn", "report", "prep_ts"])
    ap.add_argument("files", nargs="*")
    ap.add_argument("--data"); ap.add_argument("--out")
    ap.add_argument("--arm", choices=["bptt", "eprop_kp_E", "eprop_kp_E_sparse", "plugin"]); ap.add_argument("--n", type=int, default=1024)
    ap.add_argument("--lr", type=float); ap.add_argument("--wd", type=float); ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--K", type=int, default=4); ap.add_argument("--tf32", type=int, default=1)
    ap.add_argument("--fork", type=int, default=1)
    ap.add_argument("--ckpts", default=None, help="explore runs: comma list of checkpoints in M tokens (subset of %s); default all" % (CKPTS_M,))
    ap.add_argument("--k", type=int, default=1024); ap.add_argument("--f", type=int, default=128)
    ap.add_argument("--block", type=int, default=64); ap.add_argument("--store", choices=["fp32", "bf16"], default="fp32")
    ap.add_argument("--max-tokens", type=int); ap.add_argument("--device", default="cuda")
    ap.add_argument("--plugin"); ap.add_argument("--plugin-kw")
    ap.add_argument("--shift-tokens", type=int, default=0); ap.add_argument("--ts"); ap.add_argument("--ts-txt")
    args = ap.parse_args()
    if args.cmd == "prep":
        return prep(args.out)
    if args.cmd == "prep_ts":
        return prep_ts(args.data, args.out, args.ts_txt or TS_TXT)
    if args.shift_tokens and not args.ts:
        args.ts = os.path.join(os.path.dirname(os.path.abspath(args.data)), "ts.npz")
    if args.cmd == "report":
        res = report(args.files, args.out)
        print(json.dumps(res["growth_alive_last3"]), res["verdict"]["status"], res["verdict"]["undefined_reasons"][:5])
        return
    D, fx, meta = load(args)
    assert meta["names_unseen"], "a reserved name id occurs in the stream or held-out set"
    if args.cmd == "kn":
        out = run_kn(D, fx, args)
    else:
        assert args.arm != "plugin" or args.plugin, "--arm plugin needs --plugin <file.py>"
        if args.arm != "plugin" and args.lr is None:
            args.lr, args.wd = (0.003, 0.01) if args.arm == "bptt" else (0.01, 0.05)
        if args.arm != "plugin" and args.wd is None:
            args.wd = 0.05
        out = run_net(D, fx, args)
    out["meta"] = {**meta, **_meta_args(args)}
    json.dump(out, open(args.out, "w"), indent=1)
    print("DONE", args.out, round(out["secs"]), "s")


if __name__ == "__main__":
    main()
