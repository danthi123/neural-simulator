"""Runner for born-with-hippocampus (BH). SPEC.md sections 3, 4, 6, 8.

  train    A0/A1/A2/A3/A4 + Tier-2 variants: stream the mixed (WikiText + episodes) stream once, checkpoints at
           1/2/4/8/16M with held-out NLL (live + empty store) and the battery at --battery-at.
  battery  A5 (kNN-LM), A6 (host RAG), A7 (continual fine-tune): no training stream, battery only, from an A0 state.

Usage (from the worktree root): python -u -m _scratch_bh.bh_run train --arm A1 --seed 42 --out results/A1_s42.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "plugins"))
sys.path.insert(0, ROOT)

import battery as bt                                           # noqa: E402
import episodes as ep                                          # noqa: E402
from brain.experiments import growth_yardstick as gy           # noqa: E402

T, B_STREAMS = gy.T_WIN, gy.B_STREAMS
N_WIN_STREAM = 3906 + 260                                      # 16M budget + the drift life's 244+ windows
PLUG = {"hctx": os.path.join(HERE, "plugins", "hctx.py"), "memtrf": os.path.join(HERE, "plugins", "memtrf.py")}

# arm -> (plugin, kw). Tier-2 arms are single-component ablations of A1.
ARMS = {
    "A0": ("hctx", {"hippo": "off"}),
    "A1": ("hctx", {}),
    "A2": ("hctx", {"hippo": "retrofit", "cortex_freeze": 1}),
    "A3": ("hctx", {"hippo": "retrofit", "cortex_freeze": 0}),
    "A4": ("memtrf", {}),
    "A1-cos": ("hctx", {"sep": "cos"}),
    "A1-age0": ("hctx", {"age": 0}),
    "A1-null0": ("hctx", {"null": 0}),
    "A1-wqfrozen": ("hctx", {"wq": "frozen"}),
    "A1-MTlike": ("hctx", {"sep": "cos", "age": 0, "null": 0}),
    "A1-gate": ("hctx", {"gate": "nll_q", "M": 4096}),
    "A1-sleep": ("hctx", {"sleep_every": 256}),
    # round 3 (R3_DESIGN.md): retrofit arms start from an A0 state (--init), co-trained arms from scratch
    "R3-conj": ("hctx", {"hippo": "retrofit", "cortex_freeze": 0, "key": "conj"}),
    "R3-conj-reinst": ("hctx", {"hippo": "retrofit", "cortex_freeze": 0, "key": "conj", "read": "reinst"}),
    "A1-conj": ("hctx", {"key": "conj"}),
    "A1-conj-reinst": ("hctx", {"key": "conj", "read": "reinst"}),
    "A1-warm": ("hctx", {"m_warm": 32, "m_warm_until": 977 * 4096 // 4096}),      # remedy knob (risk 1)
}


def sha_of(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()[:16]


def load_stream(D, i2w, seed, voc, r=ep.R_DEFAULT, cache_dir=os.path.join(HERE, "streams")):
    """the mixed stream for this seed (cached): int32 [64, N_WIN_STREAM*64+1] + event table."""
    os.makedirs(cache_dir, exist_ok=True)
    c1 = (ep.CLEAN_INF, ep.INF_PANS, ep.INF_GAP0, ep.NEAR) != (0, -1.0, 1.0, 0)
    path = os.path.join(cache_dir, "s%d_r%g_n%d%s%s.npz" % (
        seed, r, N_WIN_STREAM, ("_i%g_%d_%d" % (ep.R_INFANT, ep.INF_END, ep.RAMP_END)) if (ep.R_INFANT, ep.INF_END, ep.RAMP_END) != (0.25, 244, 977) else "",
        ("_c%d_p%g_g%g_nr%d" % (ep.CLEAN_INF, ep.INF_PANS, ep.INF_GAP0, ep.NEAR)) if c1 else ""))
    if os.path.exists(path):
        z = np.load(path)
        return z["S"], {k[3:]: z[k] for k in z.files if k.startswith("ev_")}
    S2, ev = ep.gen_stream(D["S"], voc, seed, N_WIN_STREAM, r=r)
    np.savez(path + ".tmp.npz", S=S2, **{"ev_" + k: v for k, v in ev.items()})
    os.replace(path + ".tmp.npz", path)
    return S2, ev


def ans_weight_fn(ev, ans_w, until, ramp_end, gapmax, dev):
    """teacher-side loss mask (REMEDY C1): wt(w) -> [B_STREAMS, T] float32 or None (plain loss). Weight ans_w on the answer
    tokens of told queries with 0 <= gap <= gapmax, until window `until`, linear to 1 at `ramp_end`, then None."""
    import torch
    if ans_w == 1.0 or not len(ev["row"]):
        return lambda w: None
    sel = (ev["kind"] == ep.KIND["query"]) & (ev["gap"] >= 0) & (ev["gap"] <= gapmax)
    win, row, col = ev["window"][sel], ev["row"][sel], ev["col"][sel]
    o = np.argsort(win, kind="stable"); win, row, col = win[o], row[o], col[o]

    def fn(w):
        if w >= ramp_end:
            return None
        a = ans_w if w <= until else 1.0 + (ans_w - 1.0) * (ramp_end - w) / float(ramp_end - until)
        if a == 1.0:
            return None
        i0, i1 = np.searchsorted(win, w, "left"), np.searchsorted(win, w, "right")
        wt = np.ones((B_STREAMS, T), np.float32)
        wt[row[i0:i1], col[i0:i1] - 1] = a
        return torch.as_tensor(wt, device=dev)
    return fn


def make_learner(arm, kw_extra, seed, dev, init=None):
    import torch
    plug, kw = ARMS[arm]
    kw = {**kw, **(kw_extra or {})}
    if init:
        kw["init"] = init
    args = argparse.Namespace(kw=kw, seed=seed, plugin_kw=kw)
    return gy.load_plugin(PLUG[plug]).build(gy.V, args, dev), kw


def log(*a):
    print(*a, flush=True)


def ckpt_windows(cap, max_tokens):
    w_per = lambda tok: max(1, round(tok / (B_STREAMS * T)))
    ck = {w_per(m * 1_000_000): m * 1_000_000 for m in gy.CKPTS_M if w_per(m * 1_000_000) < cap}
    ck[cap] = cap * B_STREAMS * T
    return ck


def do_train(args):
    import torch
    torch.backends.cuda.matmul.allow_tf32 = bool(args.tf32)
    torch.backends.cudnn.allow_tf32 = bool(args.tf32)
    dev = torch.device(args.device)
    ns = argparse.Namespace(data=args.data, max_tokens=args.max_tokens)
    D, fx, meta = gy.load(ns)
    with np.load(args.data) as z:
        i2w = [str(w) for w in z["i2w"]]
    voc = ep.build_vocab(i2w)
    S_ep, ev = load_stream(D, i2w, args.seed, voc, args.r)
    log("stream", S_ep.shape, "sha", sha_of(S_ep[:, :4096]), "events", len(ev["row"]))
    fill = bt.make_filler(D["heldout"], D["control"])
    cap = D["cap"]
    start = args.start_window
    lrn, kw = make_learner(args.arm, json.loads(args.kw) if args.kw else {}, args.seed, dev, init=args.init)
    if args.resume:                                  # R3: continue an A0/A1 state (model + optimiser + steps) at --start-window
        assert start > 0, "--resume needs --start-window"
        lrn.load_state(args.resume)
        assert lrn.steps == start, (lrn.steps, start)
    S = torch.as_tensor(S_ep, device=dev).long()
    cks = {w: t for w, t in ckpt_windows(cap, args.max_tokens).items() if w > start}
    bat_at = {int(float(x) * 1e6) for x in args.battery_at.split(",") if x}
    last_ck = max(cks)
    t0 = time.time(); t_eval = 0.0
    out = {"arm": args.arm, "seed": args.seed, "kw": kw, "checkpoints": [], "preq": [], "nan": False,
           "params": getattr(lrn, "n_params", None), "info": lrn.info() if hasattr(lrn, "info") else {},
           "meta": {"data_sha": meta["data_sha"], "stream_sha": sha_of(S_ep[:, :N_WIN_STREAM * 4096 // 64]),
                    "start_window": start, "args": vars(args), "host": meta["host"]}}
    wfn = ans_weight_fn(ev, args.ans_w, args.ans_w_until, args.ans_w_ramp, args.ans_w_gapmax, dev)
    acc, nacc = torch.zeros((), device=dev, dtype=torch.float64), 0
    wacc, wn = 0.0, 0
    step_p = max(1, round(gy.PREQ_TOKENS / (B_STREAMS * T)))
    path_partial = args.out + ".partial"
    for w in range(start, cap):
        wt = wfn(w)
        if wt is None:
            ce = lrn.step(S[:, w * T: w * T + T + 1])
        else:
            ce = lrn.step(S[:, w * T: w * T + T + 1], wt=wt)
            wacc += float(lrn.last_wloss); wn += 1
        acc += ce.double(); nacc += 1
        if (w + 1) % step_p == 0 or (w + 1) in cks:
            m = float(acc / nacc); acc.zero_(); nacc = 0
            out["preq"].append({"tokens": (w + 1) * T * B_STREAMS, "nll": m, "wnll": (wacc / wn) if wn else None, "n_weighted_steps": wn})
            wacc, wn = 0.0, 0
            if not math.isfinite(m):
                out["nan"] = True; break
        if args.save_at and (w + 1) == int(args.save_at_window) and args.save_path:
            lrn.save_state(args.save_path); log("saved", args.save_path)
        if (w + 1) not in cks:
            continue
        te = time.time()
        tok = cks[w + 1]
        rec = {"tokens": tok, "window": w + 1}
        pair = lrn.eval_pair(D["heldout"], gy.SKIP)
        rec.update(pair)
        rec["control_live"] = lrn.eval_mat(D["control"], gy.SKIP)
        rec.update(lrn.stats() if hasattr(lrn, "stats") else {})
        if tok in bat_at or (w + 1) == last_ck and args.battery_last:
            full = (w + 1) == last_ck
            res, life = bt.run_battery(lrn, voc, fill, args.seed, cap_ks=(16, 256, 1024) if full and args.capacity else (),
                                       progress=None)
            rec["battery"] = res
            if full and args.sleep_life and int(kw.get("sleep_every", 0)) > 0:
                try:
                    rec["sleep"] = bt.run_sleep_life(lrn, voc, fill, args.seed, D["heldout"])
                except Exception:
                    import traceback; rec["sleep_error"] = traceback.format_exc()[-600:]
            if full and args.drift and args.arm not in ("A0",):
                try:
                    rec["drift"] = bt.run_drift(lrn, voc, S_ep.astype(np.int64), cap + 2, args.seed, n_stream=args.drift_windows)
                except Exception:
                    import traceback; rec["drift_error"] = traceback.format_exc()[-600:]
            log("battery", json.dumps({k: round(v, 3) for k, v in res["main"].items() if k in
                                       ("recall_acc_0", "recall_acc_16", "recall_acc_128", "recall_acc_384",
                                        "composite_C", "abstain_bal", "twin_both_16", "new_rate", "hit_at_m")}))
        rec["eval_secs"] = time.time() - te; t_eval += rec["eval_secs"]; rec["secs"] = time.time() - t0
        out["checkpoints"].append(rec)
        log(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items()
                        if k not in ("battery", "drift")}))
        json.dump({"partial": True, **{k: out[k] for k in ("checkpoints", "preq")}}, open(path_partial, "w"))
    secs = time.time() - t0
    nwin = cap - start
    out.update({"secs": secs, "eval_secs": t_eval, "train_secs": secs - t_eval, "windows": nwin,
                "tokens_streamed": nwin * T * B_STREAMS,
                "secs_per_Mtok": (secs - t_eval) / max(1e-9, nwin * T * B_STREAMS / 1e6)})
    if dev.type == "cuda":
        out["peak_vram_gb"] = torch.cuda.max_memory_allocated() / 2 ** 30
    if args.save_end and args.save_path_end:
        lrn.save_state(args.save_path_end)
    json.dump(out, open(args.out, "w"), indent=1)
    log("DONE", args.out, round(secs), "s")


def pick_and_run(lrn_factory, voc, fill, seed, grid, key="composite_C"):
    """dev life (seed + 1000 + 1000) over the grid; returns best value, all dev scores. lrn_factory(v) -> learner."""
    best, scores = None, {}
    for v in grid:
        life = bt.build_main_life(voc, fill, seed + 2000)
        l = lrn_factory(v)
        f = l.fork(copy_store=False) if hasattr(l, "fork") else l
        f.new_life(bt.B_LIFE)
        o = bt.run_life(f, life, voc, learn=getattr(l, "_learn_obs", False), hit=False)
        sc = bt.score_main(life, o, voc)
        scores[str(v)] = sc[key]
        if best is None or sc[key] > scores[str(best)]:
            best = v
        del f
    return best, scores


def do_battery(args):
    import torch
    import hctx
    from knnlm import KnnLM
    dev = torch.device(args.device)
    ns = argparse.Namespace(data=args.data, max_tokens=args.max_tokens)
    D, fx, meta = gy.load(ns)
    with np.load(args.data) as z:
        i2w = [str(w) for w in z["i2w"]]
    voc = ep.build_vocab(i2w)
    fill = bt.make_filler(D["heldout"], D["control"])
    if args.arm != "A1-shuf":
        base = hctx.OffLearner(gy.V, {**({"size": args.size} if args.size else {}), **(json.loads(args.kw) if args.kw else {})}, args.seed, dev)
        base.load_state(args.state)
    t0 = time.time()
    out = {"arm": args.arm, "seed": args.seed, "state": args.state, "meta": {"data_sha": meta["data_sha"], "host": meta["host"]}}
    cp = {"tokens": 0, "window": 0}
    if args.arm == "A5":
        class Fac:
            def __call__(self, lam):
                return KnnLM(base, lam=lam)
        lam, dev_scores = pick_and_run(Fac(), voc, fill, args.seed, (0.1, 0.25, 0.5))
        lrn = KnnLM(base, lam=lam)
        out["picked"] = {"lam": lam, "dev": dev_scores}
        res, life = bt.run_battery(lrn, voc, fill, args.seed, fork=True)
    elif args.arm == "A1-shuf":
        # shuffled-memory control: the A1 end state, store VALUES deranged across rows at every read (REMEDY 3)
        lrn = hctx.HCtxLearner(gy.V, {**({"size": args.size} if args.size else {}), **(json.loads(args.kw) if args.kw else {}), "shuf_vals": 1}, args.seed, dev)
        lrn.load_state(args.state)
        base = lrn
        cp.update({"tokens": base.steps * T * B_STREAMS, "window": base.steps})
        res, life = bt.run_battery(lrn, voc, fill, args.seed, cap_ks=(), fork=True)
        cp["heldout_live_shuf"] = lrn.eval_pair(D["heldout"], gy.SKIP)
        lrn.model.kw["shuf_vals"] = 0
        cp["heldout_live_unshuf"] = lrn.eval_pair(D["heldout"], gy.SKIP)
        lrn.model.kw["shuf_vals"] = 1
    elif args.arm == "A6":
        cp.update({"tokens": base.steps * T * B_STREAMS, "window": base.steps})
        life = bt.build_main_life(voc, fill, args.seed + 1000)
        S_rag = bt.rag_stream(life, voc)
        f = base.fork(); f.new_life(bt.B_LIFE)
        res = {"main": bt.score_main(life, bt.run_life(f, life, voc, S=S_rag, hit=False), voc)}
        res["n_rag_items"] = int((life["items"]["rag_c0"] >= 0).sum())
    elif args.arm == "A7":
        class Fac:
            def __call__(self, lr):
                l = base.fork(); l.kw["lr"] = lr; l._learn_obs = True
                return l
        lr, dev_scores = pick_and_run(Fac(), voc, fill, args.seed, (1e-4, 3e-4, 1e-3))
        life = bt.build_main_life(voc, fill, args.seed + 1000)
        f = base.fork(); f.kw["lr"] = lr; f.new_life(bt.B_LIFE)
        res = {"main": bt.score_main(life, bt.run_life(f, life, voc, learn=True, hit=False), voc)}
        out["picked"] = {"lr": lr, "dev": dev_scores}
    else:
        raise SystemExit("unknown battery arm " + args.arm)
    cp["battery"] = res
    if args.arm == "A1-shuf":
        cp.update(cp["heldout_live_shuf"])
    else:
        cp["heldout_live"] = cp["heldout_empty"] = base.eval_mat(D["heldout"], gy.SKIP)
    out["checkpoints"] = [cp]
    out["secs"] = time.time() - t0
    json.dump(out, open(args.out, "w"), indent=1)
    log("DONE", args.out, round(out["secs"]), "s", json.dumps({k: round(v, 3) for k, v in res["main"].items() if k in
        ("recall_acc_0", "recall_acc_2", "recall_acc_16", "recall_acc_128", "composite_C")}))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "battery"])
    ap.add_argument("--arm", required=True); ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--data", default=os.path.join(ROOT, "_scratch_gy", "data.npz")); ap.add_argument("--out", required=True)
    ap.add_argument("--max-tokens", type=int, default=16_000_000); ap.add_argument("--device", default="cuda")
    ap.add_argument("--tf32", type=int, default=1); ap.add_argument("--kw", default=None)
    ap.add_argument("--r", type=float, default=ep.R_DEFAULT)
    ap.add_argument("--battery-at", default="4,8,16"); ap.add_argument("--battery-last", type=int, default=1)
    ap.add_argument("--capacity", type=int, default=1); ap.add_argument("--sleep-life", type=int, default=1); ap.add_argument("--drift", type=int, default=1)
    ap.add_argument("--drift-windows", type=int, default=244)
    ap.add_argument("--resume", default=None); ap.add_argument("--start-window", type=int, default=0); ap.add_argument("--init", default=None)
    ap.add_argument("--save-at", type=int, default=0); ap.add_argument("--save-at-window", type=int, default=3515)
    ap.add_argument("--save-path", default=None)
    ap.add_argument("--ans-w", type=float, default=1.0); ap.add_argument("--ans-w-until", type=int, default=1953)
    ap.add_argument("--ans-w-ramp", type=int, default=2686); ap.add_argument("--ans-w-gapmax", type=int, default=1)
    ap.add_argument("--save-end", type=int, default=0); ap.add_argument("--save-path-end", default=None)
    ap.add_argument("--state", default=None); ap.add_argument("--size", default=None)
    args = ap.parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    {"train": do_train, "battery": do_battery}[args.cmd](args)


if __name__ == "__main__":
    main()
