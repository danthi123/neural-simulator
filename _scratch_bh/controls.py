"""POSITIVE-CONTROL LADDER for born-with-hippocampus B0 (round 2). See CONTROLS.md.

  python _scratch_bh/controls.py p0   --out results/ctrl/P0.json          # CPU: oracle on the battery + train stream, name-id stats
  python _scratch_bh/controls.py rung --name P2 --tokens 8e6 --out ...    # GPU: train A0 (hippo off, tfm_small, seed 42) on a rung stream

Rungs (all A0 = plain tfm_small, plain next-token loss unless noted; stream seed = model seed = 42):
  P1   pure induction: the query repeats the tell verbatim ("n1 n2 lives in V" ... "n1 n2 lives in [V]"), gap 0, dense
  P2   real tell frame + real (different) query frame, gap 0, dense
  P2a  as P2 with ONE tell frame and ONE query frame per relation
  P3   P2 + answer-position loss weight (--ans-w)
  P12  first third P1 then P2
  P4   mixed WikiText + episodes (gen_stream) with a dense answerable infancy and a slow ramp
Defaults are OFF: this file does not touch bh_run.py, episodes.py or the plugins.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [ROOT, os.path.join(HERE, "plugins"), HERE]

import battery as bt                                           # noqa: E402
import episodes as ep                                          # noqa: E402
import frames as FR                                            # noqa: E402
from brain.experiments import growth_yardstick as gy           # noqa: E402

T, B_STREAMS = gy.T_WIN, gy.B_STREAMS
NAME0 = 15850                                                  # reserved name ids V-150..V-1


def log(*a):
    print(*a, flush=True)


def load_all(max_tokens=16_000_000, data=None):
    data = data or os.path.join(ROOT, "_scratch_gy", "data.npz")
    ns = argparse.Namespace(data=data, max_tokens=max_tokens)
    D, fx, meta = gy.load(ns)
    with np.load(data) as z:
        i2w = [str(w) for w in z["i2w"]]
    voc = ep.build_vocab(i2w)
    return D, voc, i2w


# ------------------------------------------------------------------------------------------------ stream generator
def gen_ctrl(base, voc, seed, n_win, mode, dens=1.0, max_gap=8, nB=None):
    """Write gap-0 episodes (tell, a few wiki tokens, query) over `base` (wiki) in place of a copy.
    mode: P1 | P2 | P2a | P12 (P1 for the first third of windows) | callable(w)->mode. dens = P(a row-window has episodes).
    Returns S2 int32 [B, n_win*T+1], items dict (answer positions), tell spans, episodic token share."""
    B = base.shape[0] if nB is None else nB
    ncols = n_win * T + 1
    S2 = np.array(base[:B, :ncols], dtype=np.int32)
    rng = np.random.default_rng(seed * 7919 + 101)
    rows, wins, cols, rels, golds = [], [], [], [], []
    spans, ntok = [], 0
    for w in range(n_win):
        m = mode(w) if callable(mode) else ("P1" if (mode == "P12" and w < n_win // 3) else ("P2" if mode == "P12" else mode))
        for row in range(B):
            if dens < 1.0 and rng.random() > dens:
                continue
            pos, used = int(rng.integers(0, 4)), set()
            while True:
                rel = int(rng.integers(3)); rn = FR.RELS[rel]
                while True:
                    p = (int(rng.integers(ep.N_TRAIN_PIECES)), int(rng.integers(ep.N_TRAIN_PIECES)))
                    if p not in used:
                        used.add(p); break
                v = int(rng.integers(20)); val = voc.val[rn][v]
                fi = 0 if m == "P2a" else int(rng.integers(voc.nframes(rn, "tell", "train")))
                tt, tvi = voc.render(rn, "tell", "train", fi, voc.name(*p), val)
                if m == "P1":
                    qt, qvi = tt, tvi
                else:
                    fq = 0 if m == "P2a" else int(rng.integers(voc.nframes(rn, "query", "train")))
                    qt, qvi = voc.render(rn, "query", "train", fq, voc.name(*p), val)
                g = int(rng.integers(0, max_gap))
                L = len(tt) + g + len(qt)
                if pos + L > T:
                    break
                c0 = w * T + pos
                S2[row, c0:c0 + len(tt)] = tt
                q0 = c0 + len(tt) + g
                S2[row, q0:q0 + len(qt)] = qt
                rows.append(row); wins.append(w); cols.append(pos + len(tt) + g + qvi); rels.append(rel); golds.append(int(val))
                spans.append((row, c0, c0 + len(tt))); ntok += len(tt) + len(qt)
                pos += L + int(rng.integers(0, 4))
    n = len(rows)
    items = {"row": np.array(rows, np.int64), "w": np.array(wins, np.int64), "col": np.array(cols, np.int64),
             "rel": np.array(rels, np.int64), "gold": np.array(golds, np.int64), "g": np.zeros(n, np.int64),
             "tell_win": np.array(wins, np.int64), "tell_col": np.full(n, -1, np.int64),
             "cell": np.array(["recall"] * n)}
    return S2, items, spans, ntok / float(B * n_win * T)


def life_of(S, items, voc):
    return {"S": S, "items": items, "W": (S.shape[1] - 1) // T, "B": S.shape[0], "tells": [], "extra": {}}


def notell(S, base, spans):
    S2 = S.copy()
    for (row, a, b) in spans:
        S2[row, a:b] = base[row, a:b]
    return S2


# ------------------------------------------------------------------------------------------------ eval
def gold_idx(it, voc):
    return np.array([int(np.where(voc.val[FR.RELS[r]] == t)[0][0]) if t != voc.unk else 20
                     for r, t in zip(it["rel"], it["gold"])])


def metrics(it, out, voc, mask=None):
    """acc21: battery definition (argmax over the relation's 20 values + unknown). acc20: argmax over the 20 values only.
    nll20: gold NLL renormalised over the 20 values (chance ln20 = 2.996). nll_full: gold NLL over the whole vocab."""
    gi = gold_idx(it, voc)
    cp = out["cand_p"].astype(np.float64)
    p20 = cp[:, :20] / np.maximum(cp[:, :20].sum(1, keepdims=True), 1e-30)
    m = np.ones(len(gi), bool) if mask is None else mask
    if m.sum() == 0:
        return {"n": 0}
    sel = lambda a: float(np.mean(a[m]))
    return {"n": int(m.sum()), "acc21": sel(out["pred"] == gi), "acc20": sel(p20.argmax(1) == gi),
            "nll20": sel(-np.log(np.maximum(p20[np.arange(len(gi)), np.minimum(gi, 19)], 1e-30))),
            "nll_full": sel(out["nll"]), "p_unk": sel(out["p_unk"])}


def bat_life(voc, fill, seed, W=80, per=8):
    """battery-format life (real battery LifeBuilder, held-out wiki filler, fresh names): g=0 TRAIN frames, g=0 EVAL
    frames (reworded), g=1, and the induction form (query = the tell verbatim)."""
    old = bt.Q0
    bt.Q0 = 4
    try:
        b = bt.LifeBuilder(voc, fill[:, :W * T + 1], seed)
        for row in range(b.B):
            for _ in range(per):
                b.recall(row, 0, cell="recall")
            for _ in range(per // 2):
                b.recall(row, 0, cell="reword", split="eval")
                b.recall(row, 1, cell="g1")
            for _ in range(per // 2):
                def fn(row=row):
                    qw = int(b.rng.integers(4, b.W - 3))
                    rel = int(b.rng.integers(3)); nm = b.name(row); v = b.val(rel)
                    t = b.tell(row, qw, rel, nm, v)
                    if t is None:
                        return False
                    toks = b.tells[-1]["toks"]
                    vi = t["col"] - (t["end"] - len(toks))
                    s = b._put(row, qw, toks, min_col=t["end"])
                    if s < 0:
                        return False
                    b.items.append({"row": row, "w": qw, "col": s + vi, "rel": rel, "gold": int(voc.val[FR.RELS[rel]][v]),
                                    "name": voc.name(*nm), "rag_c0": -1, "alt": -1, "alt2": -1, "pair": -1, "cued": -1,
                                    "tell_win": qw, "tell_col": t["col"], "cell": "ind", "g": 0})
                    return True
                b.attempt(fn)
        return b.finish()
    finally:
        bt.Q0 = old


class Evaluator:
    def __init__(self, voc, D, seed, mix_modes=("P1", "P2")):
        self.voc = voc
        self.fill = bt.make_filler(D["heldout"], D["control"])
        self.lives = {}
        n = 40
        for m in mix_modes:
            S, it, sp, share = gen_ctrl(self.fill, voc, seed + 7777, n, m, nB=32)
            self.lives["in_" + m] = life_of(S, it, voc)
            if m == "P2":
                self.lives["in_P2_notell"] = life_of(notell(S, self.fill, sp), it, voc)
        self.lives["bat"] = bat_life(voc, self.fill, seed + 5000)

    def run(self, lrn):
        res = {}
        prev, win, B = lrn.prev, lrn.win, lrn.B
        try:
            for name, life in self.lives.items():
                lrn.new_life(life["B"])
                o = bt.run_life(lrn, life, self.voc, hit=False)
                it = life["items"]
                if name == "bat":
                    for c in ("recall", "reword", "g1", "ind"):
                        res["bat_" + c] = metrics(it, o, self.voc, it["cell"] == c)
                else:
                    res[name] = metrics(it, o, self.voc)
        finally:
            lrn.prev, lrn.win, lrn.B = prev, win, B
        return res


# ------------------------------------------------------------------------------------------------ training
def step_w(lrn, x, wt):
    """TfmLearner.step with a per-token loss weight wt [B, T] (mean over tokens of ce*wt). wt=None -> lrn.step."""
    import torch
    import torch.nn.functional as F
    if wt is None:
        return lrn.step(x)
    inp, tgt = x[:, :-1], x[:, 1:]
    ctx = inp if lrn.prev is None or lrn.prev.shape[0] != inp.shape[0] else torch.cat([lrn.prev, inp], 1)
    lg = lrn._logits(ctx, ctx.shape[1] - inp.shape[1])
    ce = F.cross_entropy(lg.float().reshape(-1, lrn.V), tgt.reshape(-1), reduction="none").view(tgt.shape)
    loss = (ce * wt).mean()
    lrn.opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(lrn.model.parameters(), lrn.kw["clip"])
    for g in lrn.opt.param_groups:
        g["lr"] = lrn._lr()
    lrn.opt.step()
    lrn.steps += 1
    lrn.prev = inp[:, -lrn.P:].detach().clone()
    return (ce.mean()).detach()


def ans_weights(S_shape, items, w_ans, dev):
    """weights [B, ncols-1] aligned with targets: value w_ans at answer positions, 1 elsewhere. tgt index j = S col j+1."""
    import torch
    wt = np.ones((S_shape[0], S_shape[1] - 1), np.float32)
    ab = items["w"] * T + items["col"] - 1
    wt[items["row"], ab] = w_ans
    return torch.as_tensor(wt, device=dev)


def build_stream(args, D, voc):
    n_win = int(round(args.tokens / (B_STREAMS * T)))
    base = D["S"]
    info = {}
    if args.name == "P4":
        r_inf = args.r_infant
        old = (ep.R_INFANT, ep.INF_END, ep.RAMP_END, ep.draw_gap, ep.P_TWIN, ep.P_CORR, ep.P_RELNOT, ep.R_NEVER, ep.Placer.place)
        ep.R_INFANT, ep.INF_END, ep.RAMP_END = r_inf, args.inf_end, n_win
        orig = old[3]
        p_ans, p_gap0 = args.p_answerable, args.p_gap0
        if args.clean:
            ep.P_TWIN = ep.P_CORR = ep.P_RELNOT = ep.R_NEVER = 0.0

        def dg(rng, w):
            if w <= ep.INF_END:
                if rng.random() < p_ans:
                    return 0 if (p_gap0 is not None and rng.random() < p_gap0) else int(rng.integers(0, 2))
                return int(rng.integers(2, 9))
            return orig(rng, w)
        ep.draw_gap = dg
        if args.near:
            orig_place = old[8]

            def place(self, rng, row, w, ln, min_col=0, pre=0):
                if min_col <= 0:
                    return orig_place(self, rng, row, w, ln, min_col=min_col, pre=pre)
                a = max(0, w * T - pre)
                seg = self.free[row, a:(w + 1) * T]
                cs = np.concatenate([[0], np.cumsum(~seg)])
                cands = np.arange(min_col, T - ln + 1)
                if len(cands) == 0:
                    return -1
                lo = w * T + cands - pre - a
                ok = ((cs[lo + ln + pre] - cs[lo]) == 0) & (lo >= 0)
                cands = cands[ok][:6]                      # the 6 nearest free slots after the tell
                if len(cands) == 0:
                    return -1
                s_ = int(cands[rng.integers(len(cands))])
                self.free[row, w * T + s_ - pre:w * T + s_ + ln] = False
                return s_
            ep.Placer.place = place
        try:
            S, evt = ep.gen_stream(base, voc, args.seed, n_win)
        finally:
            (ep.R_INFANT, ep.INF_END, ep.RAMP_END, ep.draw_gap, ep.P_TWIN, ep.P_CORR, ep.P_RELNOT, ep.R_NEVER, ep.Placer.place) = old
        gap = evt["gap"]; kind = evt["kind"]
        q = kind == ep.KIND["query"]
        a1 = q & (gap <= 1) & (evt["window"] < min(args.inf_end, n_win))
        dist = (evt["window"][a1] * T + evt["col"][a1]) - (evt["tell_win"][a1] * T + evt["tell_col"][a1])
        info = {"infancy_answerable_per_step": float(a1.sum() / max(1, min(args.inf_end, n_win))),
                "infancy_tell_to_answer_dist_median": float(np.median(dist)), "infancy_dist_p90": float(np.percentile(dist, 90)),
                "n_events": int(len(kind)), "frac_queries_answerable_in_ctx": float(np.mean(gap[q] <= 1)),
                "n_query": int(q.sum()), "n_never": int((kind == ep.KIND["never"]).sum())}
        it = {"row": evt["row"][q], "w": evt["window"][q], "col": evt["col"][q], "rel": evt["rel"][q], "gold": evt["gold"][q]}
        return S, it, info
    S, it, sp, share = gen_ctrl(base, voc, args.seed, n_win, args.name if args.name != "P3" else "P2", dens=args.dens)
    info = {"episodic_share": share, "n_items": int(len(it["row"])), "n_windows": n_win}
    return S, it, info


def do_rung(args):
    import torch
    import hctx
    dev = torch.device(args.device)
    torch.backends.cuda.matmul.allow_tf32 = True
    D, voc, i2w = load_all(max_tokens=max(16_000_000, int(args.tokens)))
    t0 = time.time()
    S_np, items, info = build_stream(args, D, voc)
    log("stream", S_np.shape, info, "gen secs", round(time.time() - t0, 1))
    kw = json.loads(args.kw) if args.kw else {}
    if args.size:
        kw["size"] = args.size
    lrn = hctx.OffLearner(gy.V, kw, args.seed, dev)
    ev = Evaluator(voc, D, args.seed)
    S = torch.as_tensor(S_np, device=dev).long()
    wt = ans_weights(S_np.shape, items, args.ans_w, dev) if args.ans_w != 1.0 else None
    n_win = (S_np.shape[1] - 1) // T
    ck_tok = sorted({int(float(x) * 1e6) for x in args.eval_at.split(",") if x})
    ck = {max(1, round(t / (B_STREAMS * T))): t for t in ck_tok}
    ck[n_win] = n_win * B_STREAMS * T
    out = {"rung": args.name, "tag": args.tag or args.name, "args": vars(args), "info": info, "kw": kw,
           "params": lrn.n_params, "checkpoints": [], "preq": []}
    out["checkpoints"].append({"tokens": 0, **ev.run(lrn)})
    acc, nacc = 0.0, 0
    for w in range(n_win):
        ce = step_w(lrn, S[:, w * T:w * T + T + 1], None if wt is None else wt[:, w * T:w * T + T])
        acc += float(ce); nacc += 1
        if (w + 1) in ck:
            rec = {"tokens": ck[w + 1], "train_nll": acc / nacc, **ev.run(lrn)}
            acc, nacc = 0.0, 0
            out["checkpoints"].append(rec)
            log(args.tag or args.name, rec["tokens"], "train", round(rec["train_nll"], 3),
                {k: (round(v["acc20"], 3), round(v["nll20"], 3)) for k, v in rec.items() if isinstance(v, dict) and v.get("n")})
            json.dump(out, open(args.out + ".partial", "w"))
    out["secs"] = time.time() - t0
    if args.battery:
        old = bt.Q0
        res, _ = bt.run_battery(lrn, voc, ev.fill, args.seed, cap_ks=())
        out["battery"] = res["main"]
        log("battery recall_acc_0", res["main"]["recall_acc_0"], "nll0", res["main"]["recall_nll_0"],
            "heldout", lrn.eval_mat(D["heldout"], gy.SKIP))
        out["heldout_live"] = lrn.eval_mat(D["heldout"], gy.SKIP)
    json.dump(out, open(args.out, "w"), indent=1)
    log("DONE", args.out, round(time.time() - t0), "s")


# ------------------------------------------------------------------------------------------------ P0 oracle (CPU)
class Parser:
    """Exact frame matcher over a token row: tells/corrections (every frame, all splits) and queries."""

    def __init__(self, voc):
        self.voc = voc
        self.valset = {r: set(voc.val[FR.RELS[r]].tolist()) for r in range(3)}
        self.tell_fr, self.query_fr = [], []                       # (rel, tokens)
        for r in range(3):
            rn = FR.RELS[r]
            for kind, store in (("tell", self.tell_fr), ("corr", self.tell_fr), ("query", self.query_fr)):
                for split in ("train", "eval"):
                    for f in voc.frames.get((rn, kind, split), []):
                        store.append((r, self._expand(f)))

    @staticmethod
    def _expand(f):
        out = []
        for t in f:
            out.extend(["N", "N"] if t == -1 else ["V"] if t == -2 else [t])
        return out

    def match_at(self, row, fr):
        """boolean array over start positions s where `fr` matches row[s:s+len(fr)] (N = a name id, V = any in-vocab)."""
        n, L = len(row), len(fr)
        ok = np.ones(n - L + 1, bool)
        for j, t in enumerate(fr):
            seg = row[j:n - L + 1 + j]
            if t == "N":
                ok &= seg >= NAME0
            elif t == "V":
                ok &= seg < NAME0
            else:
                ok &= seg == t
        return ok

    def parse_tells(self, row):
        """list of (start, end, rel, name(a,b), value) sorted by start."""
        out = []
        for r, fr in self.tell_fr:
            idx = np.where(self.match_at(row, fr))[0]
            ni = [j for j, t in enumerate(fr) if t == "N"]; vi = fr.index("V")
            for s in idx:
                v = int(row[s + vi])
                if v in self.valset[r]:
                    out.append((int(s), int(s) + len(fr), r, (int(row[s + ni[0]]), int(row[s + ni[1]])), v))
        out.sort()
        return out

    def parse_queries(self, row):
        """dict answer_position -> (rel, name, query_start). The answer slot is the LAST token of every query frame."""
        out = {}
        for r, fr in self.query_fr:
            idx = np.where(self.match_at(row, fr))[0]
            ni = [j for j, t in enumerate(fr) if t == "N"]
            for s in idx:
                out[int(s) + len(fr) - 1] = (r, (int(row[s + ni[0]]), int(row[s + ni[1]])), int(s))
        return out


def oracle_answers(voc, S):
    """For each row, every parsed query: the oracle reads the latest earlier tell/correction with the same name and
    relation from the TOKENS (not from the event table). Returns dict row -> {answer_pos: predicted token}."""
    P = Parser(voc)
    res = {}
    for row in range(S.shape[0]):
        r_ = S[row].astype(np.int64)
        tells = P.parse_tells(r_)
        qs = P.parse_queries(r_)
        by = {}
        for (s, e, rel, nm, v) in tells:
            by.setdefault((nm, rel), []).append((s, v))
        pred = {}
        for pos, (rel, nm, qs0) in qs.items():
            c = [v for (s, v) in by.get((nm, rel), []) if s + 2 < qs0]     # tell finished before the query began
            pred[pos] = c[-1] if c else voc.unk
        res[row] = pred
    return res


class OracleLearner:
    """a learner API that answers from the context tokens through the parser (P0 eval sanity)."""

    def __init__(self, voc, S, V=16000):
        self.voc, self.V, self.dev = voc, V, __import__("torch").device("cpu")
        self.ans = oracle_answers(voc, S)
        self.win, self.B = 0, S.shape[0]

    def new_life(self, B):
        self.win, self.B = 0, B

    def fork(self, copy_store=False):
        return self

    def observe(self, x, want, learn=False, tell_slot=None):
        import torch
        lp = torch.full((len(want), self.V), math.log(1e-6))
        for j, (row, col) in enumerate(want):
            tok = self.ans[int(row)].get(self.win * T + int(col), self.voc.unk)
            lp[j, tok] = math.log(0.99)
        self.win += 1
        return lp


def do_p0(args):
    D, voc, i2w = load_all()
    res = {}
    fill = bt.make_filler(D["heldout"], D["control"])
    # (a) oracle on the real battery life (all cells) and on the control lives
    life = bt.build_main_life(voc, fill, 42 + 1000)
    orc = OracleLearner(voc, life["S"])
    o = bt.run_life(orc, life, voc, hit=False)
    sc = bt.score_main(life, o, voc)
    res["oracle_main_battery"] = {k: sc[k] for k in sc if k.startswith(("recall_acc", "reword_acc", "twin_both", "new_rate",
                                                                          "unknown_rate_never", "relnot_unknown", "newpiece"))}
    res["oracle_main_battery_gold_nll_recall_g0"] = sc["recall_nll_0"]
    ev = Evaluator(voc, D, 42)
    for name, lf in ev.lives.items():
        if name == "in_P2_notell":
            continue
        orc = OracleLearner(voc, lf["S"])
        o = bt.run_life(orc, lf, voc, hit=False)
        if name == "bat":
            for c in ("recall", "reword", "g1", "ind"):
                res["oracle_bat_" + c] = metrics(lf["items"], o, voc, lf["items"]["cell"] == c)
        else:
            res["oracle_" + name] = metrics(lf["items"], o, voc)
    # (b) the oracle on the real TRAINING stream (round 1, 10% share): the event table's gold vs the token-parsed answer
    z = np.load(os.path.join(HERE, "streams", "s42_r0.1_n4166.npz"))
    S = z["S"]; evt = {k[3:]: z[k] for k in z.files if k.startswith("ev_")}
    ans = oracle_answers(voc, S)
    kind, row, win, col, gold = evt["kind"], evt["row"], evt["window"], evt["col"], evt["gold"]
    agree, tot, bykind = 0, 0, {}
    for i in range(len(kind)):
        if kind[i] in (ep.KIND["query"], ep.KIND["never"], ep.KIND["relnot"]):
            pr = ans[int(row[i])].get(int(win[i]) * T + int(col[i]), None)
            ok = (pr == int(gold[i]))
            k = ep.KIND_NAME[int(kind[i])]
            a = bykind.setdefault(k, [0, 0]); a[0] += int(ok); a[1] += 1
    res["oracle_train_stream_agreement_with_event_gold"] = {k: {"agree": v[0], "n": v[1], "rate": v[0] / max(1, v[1])}
                                                           for k, v in bykind.items()}
    # (c) gap structure of the round-1 training stream: the share of answer tokens a 128-token context can answer
    q = evt["kind"] == ep.KIND["query"]
    gp = evt["gap"][q]
    res["train_stream_queries"] = {"n": int(q.sum()), "gap<=1": float(np.mean(gp <= 1)),
                                   "per_window_row_gap<=1": float((gp <= 1).sum() / (S.shape[0] * ((S.shape[1] - 1) // T))),
                                   "n_never": int((evt["kind"] == ep.KIND["never"]).sum()),
                                   "n_relnot": int((evt["kind"] == ep.KIND["relnot"]).sum())}
    # (d) name-piece frequency in the first 16M tokens (3906 windows) and embedding norms in the A0 end state
    n_win = 3906
    cnt = np.bincount(S[:, :n_win * T].reshape(-1), minlength=gy.V)
    names = cnt[NAME0:NAME0 + 128]
    res["name_piece_counts_16M"] = {"min": int(names.min()), "median": float(np.median(names)), "max": int(names.max()),
                                    "median_word_count_top500": float(np.median(np.sort(cnt[:NAME0])[::-1][:500])),
                                    "median_word_count_rank_2000": float(np.sort(cnt[:NAME0])[::-1][2000])}
    # embeddings of the round-1 A0 end state (CPU)
    import torch
    sd = torch.load(os.path.join(HERE, "states", "A0_s42_end.pt"), map_location="cpu", weights_only=False)["model"]
    E = sd["emb.weight"].float()
    en = E.norm(dim=1)
    rank_by_cnt = np.argsort(-cnt[:NAME0])
    res["emb_norm_A0_end"] = {"name_pieces_mean": float(en[NAME0:NAME0 + 128].mean()), "held_pieces_mean": float(en[NAME0 + 128:].mean()),
                              "top100_words_mean": float(en[rank_by_cnt[:100]].mean()),
                              "words_rank_1000_2000_mean": float(en[rank_by_cnt[1000:2000]].mean()),
                              "init_expected": 0.02 * math.sqrt(E.shape[1])}
    En = torch.nn.functional.normalize(E[NAME0:NAME0 + 128], dim=1)
    cs = En @ En.T
    res["name_emb_mean_offdiag_cos_A0_end"] = float((cs.sum() - 128) / (128 * 127))
    res["out_bias_c_name_pieces_mean_A0_end"] = float(sd["c"][NAME0:NAME0 + 128].float().mean())
    res["out_bias_c_other_mean_A0_end"] = float(sd["c"][:NAME0].float().mean())
    json.dump(res, open(args.out, "w"), indent=1)
    log(json.dumps(res, indent=1))


# ------------------------------------------------------------------------------------------------ P0 on states (GPU)
def do_p0_states(args):
    """answer-column / split check on existing A0 states: in-sample train windows vs battery frames, and an independent
    offset check (manual forward at col-1 vs observe's logp)."""
    import torch
    import hctx
    dev = torch.device(args.device)
    D, voc, i2w = load_all()
    res = {}
    z = np.load(os.path.join(HERE, "streams", "s42_r0.1_n4166.npz"))
    S = z["S"]; evt = {k[3:]: z[k] for k in z.files if k.startswith("ev_")}
    St = torch.as_tensor(S, device=dev).long()
    for st in args.states.split(","):
        lrn = hctx.OffLearner(gy.V, {}, 42, dev)
        lrn.load_state(os.path.join(HERE, "states", st))
        # in-sample TRAIN windows 3000-3300: gap<=1 queries, restricted metrics + independent offset check
        kind, gap, win, col, row, gold, rel = (evt[k] for k in ("kind", "gap", "window", "col", "row", "gold", "rel"))
        recs, mism, offs = [], 0, {-1: [], 0: [], 1: []}
        lrn.prev = None
        for w in range(3000, 3300):
            idx = np.where((win == w) & (kind == ep.KIND["query"]) & (gap <= 1))[0]
            want = [[int(row[i]), int(col[i])] for i in idx]
            x = St[:, w * T:w * T + T + 1]
            inp = x[:, :-1]
            ctx = inp if lrn.prev is None else torch.cat([lrn.prev, inp], 1)
            with torch.no_grad():
                h, lg = lrn.hidden(ctx, ctx.shape[1] - inp.shape[1])
                full = torch.log_softmax(lg.float(), -1)
            lp = lrn.observe(x, want)
            for j, i in enumerate(idx):
                r, c = int(row[i]), int(col[i])
                g = int(gold[i])
                assert int(S[r, w * T + c]) == g, "gold is not at the answer column"
                recs.append((float(-lp[j, g]), int(lp[j].argmax()) == g, float(-full[r, c - 1, g])))
                for d in (-1, 0, 1):
                    cc = c - 1 + d
                    if 0 <= cc < full.shape[1]:
                        offs[d].append(float(-full[r, cc, g]))
        a = np.array(recs)
        res[st] = {"in_sample_gap<=1_n": len(a), "nll_observe": float(a[:, 0].mean()), "top1": float(a[:, 1].mean()),
                   "nll_manual_forward_same_pos": float(a[:, 2].mean()),
                   "gold_nll_at_logit_col-2": float(np.mean(offs[-1])), "gold_nll_at_logit_col-1(correct)": float(np.mean(offs[0])),
                   "gold_nll_at_logit_col": float(np.mean(offs[1]))}
        ev = Evaluator(voc, D, 42)
        lrn.prev, lrn.win = None, 0
        res[st]["evaluator"] = ev.run(lrn)
        old = bt.Q0
        r_, _ = bt.run_battery(lrn, voc, ev.fill, 42, cap_ks=())
        res[st]["battery_recall_g0"] = {k: r_["main"][k] for k in ("recall_acc_0", "recall_nll_0", "recall_top1_0")}
        log(st, json.dumps(res[st]["battery_recall_g0"]), {k: v for k, v in res[st].items() if k not in ("evaluator",)})
    json.dump(res, open(args.out, "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["p0", "p0states", "rung"])
    ap.add_argument("--name", default="P2"); ap.add_argument("--tag", default=None)
    ap.add_argument("--tokens", type=float, default=4e6)
    ap.add_argument("--out", required=True); ap.add_argument("--device", default="cuda")
    ap.add_argument("--kw", default=None); ap.add_argument("--size", default=None)
    ap.add_argument("--ans-w", type=float, default=1.0); ap.add_argument("--dens", type=float, default=1.0)
    ap.add_argument("--eval-at", default="0.25,0.5,1,2,3,4,6,8,12")
    ap.add_argument("--battery", type=int, default=1)
    ap.add_argument("--r-infant", type=float, default=0.4); ap.add_argument("--inf-end", type=int, default=977)
    ap.add_argument("--p-answerable", type=float, default=0.85); ap.add_argument("--p-gap0", type=float, default=None)
    ap.add_argument("--clean", type=int, default=0); ap.add_argument("--near", type=int, default=0); ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--states", default="A0_s42_end.pt,B0fix1_A0_s42_end.pt")
    args = ap.parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    args.tokens = int(args.tokens)
    {"p0": do_p0, "p0states": do_p0_states, "rung": do_rung}[args.cmd](args)


if __name__ == "__main__":
    main()
