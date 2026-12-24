"""Addressing diagnostic (round 3): is the cross-window failure addressing, read-path gradient, or value content?

For told items of the main battery life (recall cell, gaps 2/16/128/384) it measures, at the QUERY read position:
  - the top-32 code of the query position vs the code STORED at the told slot (the TELL code): set overlap |a&b|/32,
    soft overlap o (what beta multiplies), and the rank of the told slot among all visible slots of the row;
  - the same for random visible slots (the chance rate);
  - attention mass on the told slot / NULL when it is in the read set (hit);
  - value content: a ridge probe (5-fold CV) from the stored value vector of the told slot to the told value;
  - oracle read: the told slot is forced into the read set (diagnostic only; model._oracle) and recall accuracy re-scored.
Usage: python addressing.py --state S --kind A1|A0 --tag T --out OUT.json [--rows R] [--device cuda]
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "plugins")); sys.path.insert(0, ROOT)
import battery as bt                                           # noqa: E402
import episodes as ep                                          # noqa: E402
import frames as FR                                            # noqa: E402
from brain.experiments import growth_yardstick as gy           # noqa: E402

T = ep.T


def make(kind, state, dev):
    import hctx
    kw = {}
    if kind == "A0":                       # plain cortex from an A0 state: the A1 interface (Wq) stays at its RANDOM init
        kw = {"hippo": "retrofit", "init": state}
    lrn = hctx.HCtxLearner(gy.V, kw, 42, dev)
    if kind == "A1":
        lrn.load_state(state)
    return lrn


def run(lrn, voc, life, oracle, rows_n, tag):
    import torch
    dev = lrn.dev
    it, W = life["items"], life["W"]
    S = torch.as_tensor(life["S"][:rows_n].astype(np.int64), device=dev)
    keep = np.where((it["cell"] == "recall") & (it["row"] < rows_n))[0]
    byw = {}
    for i in keep:
        byw.setdefault(int(it["w"][i]), []).append(int(i))
    cand = {r: torch.as_tensor(np.concatenate([voc.val[FR.RELS[r]], [voc.unk]]), device=dev) for r in range(3)}
    gold_idx = {int(i): int(np.where(voc.val[FR.RELS[it["rel"][i]]] == it["gold"][i])[0][0]) for i in keep}
    k = int(lrn.kw["k"])
    N = int(lrn.kw["N_exp"])
    model = lrn.model
    lrn.new_life(rows_n)
    rec = {}                                            # item -> dict
    vals_rows = []
    cur = {"items": [], "slots": []}
    orig_z, orig_read = model._z, model._read
    zbox = {}

    def zz(hw):
        z = orig_z(hw); zbox["z"] = z; return z

    def rd(x, z, npre, wnow, store, store_on, want_pos, tell_slot):
        if cur["items"] and store.count > 0 and not oracle:
            with torch.no_grad():
                for i, s in zip(cur["items"], cur["slots"]):
                    row, col = int(it["row"][i]), int(it["col"][i])
                    pos = npre + col - 1
                    tv, ti = z[row, pos].float().topk(k + 1)
                    thr = tv[k]
                    ctil = torch.zeros(N, device=dev)
                    ctil[ti[:k]] = torch.relu(tv[:k] - thr)
                    ctil = ctil / (ctil.sum() + 1e-6)
                    qmask = torch.zeros(N, dtype=torch.bool, device=dev); qmask[ti[:k]] = True
                    codes = store.codes[row].long()                         # [cap, k]
                    sw = store.sw[row]
                    vis = (sw >= 0) & (sw < wnow)
                    o_all = ctil[codes].sum(-1)
                    ov_all = qmask[codes].sum(-1).float() / k
                    r_ = o_all + (sw.float() / float(max(1, wnow + 1))) * 1e-6
                    d = {"g": int(it["g"][i]), "rel": int(it["rel"][i]), "n_vis": int(vis.sum())}
                    alive = s >= 0 and bool(vis[s]) and int(sw[s]) == int(it["tell_win"][i])
                    d["alive"] = alive
                    d["ov_chance"] = float(ov_all[vis].mean()); d["o_chance"] = float(o_all[vis].mean())
                    d["ov_p99"] = float(torch.quantile(ov_all[vis].float(), 0.99)); d["ov_max"] = float(ov_all[vis].max())
                    d["o_max"] = float(o_all[vis].max())
                    if alive:
                        d["ov"] = float(ov_all[s]); d["o"] = float(o_all[s])
                        d["rank"] = int(1 + (vis & (r_ > r_[s])).sum())
                        d["rank_ov"] = int(1 + (vis & (ov_all > ov_all[s])).sum())
                        d["tell_code_self_ov"] = 1.0
                        vals_rows.append((i, store.vals[row, s].float().cpu().numpy()))
                    rec[i] = d
        return orig_read(x, z, npre, wnow, store, store_on, want_pos, tell_slot)

    model._z, model._read = zz, rd
    correct = {}
    attn_hit, attn_null, pgold = {}, {}, {}
    t0 = time.time()
    try:
        for w in range(W):
            idx = byw.get(w, [])
            x = S[:, w * T: w * T + T + 1]
            if not idx:
                lrn.observe(x, [])
                continue
            slots = [lrn.hit_slot(int(it["tell_win"][i]), int(it["tell_col"][i])) if int(it["g"][i]) >= 2 else -1 for i in idx]
            cur["items"], cur["slots"] = idx, slots
            want = [[int(it["row"][i]), int(it["col"][i])] for i in idx]
            model._oracle = None
            if oracle:
                ok = [j for j, i in enumerate(idx) if 2 <= int(it["g"][i]) <= 128]
                if ok:
                    rr = torch.as_tensor([want[j][0] for j in ok], device=dev)
                    pp = torch.as_tensor([lrn.P + want[j][1] - 1 for j in ok], device=dev)
                    ss = torch.as_tensor([slots[j] for j in ok], device=dev)
                    model._oracle = (rr, pp, ss)
            lp = lrn.observe(x, want, tell_slot=slots)
            model._oracle = None
            lpf = lp.float()
            d_ = lrn.last_diag
            for j, i in enumerate(idx):
                c = cand[int(it["rel"][i])]
                pc = torch.softmax(lpf[j, c], 0)
                correct[i] = int(int(pc.argmax()) == gold_idx[i])
                pgold[i] = float(pc[gold_idx[i]])
                if d_ is not None and slots[j] >= 0 and d_["attn"].shape[-1] > 1:
                    row = want[j][0]; pos = lrn.P + want[j][1] - 1
                    sl = d_["sel"][row, pos]
                    m = (sl == slots[j]) & d_["valid"][row, pos]
                    attn_null[i] = float(d_["attn"][row, pos, 0])
                    if bool(m.any()):
                        attn_hit[i] = float(d_["attn"][row, pos, 1 + int(m.nonzero()[0, 0])])
    finally:
        model._z, model._read = orig_z, orig_read
        model._oracle = None
    return {"it": it, "keep": keep, "rec": rec, "correct": correct, "attn_hit": attn_hit, "attn_null": attn_null,
            "pgold": pgold, "vals": vals_rows, "gold_idx": gold_idx, "secs": time.time() - t0}


def probe(res, voc, lam=10.0, folds=5):
    """ridge probe: stored value vector of the told slot -> told value (restricted to the relation's 20 values)."""
    it = res["it"]
    if len(res["vals"]) < 50:
        return {"n": len(res["vals"])}
    ids = [i for i, _ in res["vals"]]
    X = np.stack([v for _, v in res["vals"]]).astype(np.float64)
    y = np.array([res["gold_idx"][i] for i in ids]); rel = np.array([int(it["rel"][i]) for i in ids])
    lab = rel * 20 + y
    X = (X - X.mean(0)) / (X.std(0) + 1e-6)
    rng = np.random.default_rng(0); perm = rng.permutation(len(ids)); f = np.array_split(perm, folds)
    acc, accs = [], []
    for te in f:
        tr = np.setdiff1d(perm, te)
        Y = np.zeros((len(tr), 60)); Y[np.arange(len(tr)), lab[tr]] = 1
        A = X[tr].T @ X[tr] + lam * len(tr) * np.eye(X.shape[1]) * 0.01
        Wt = np.linalg.solve(A, X[tr].T @ Y)
        sc = X[te] @ Wt
        for q, t in enumerate(te):
            r = rel[t]; acc.append(int(np.argmax(sc[q, r * 20:(r + 1) * 20]) == y[t]))
    return {"n": len(ids), "acc_cv": float(np.mean(acc)), "chance": 0.05}


def summarize(res, it, voc):
    out = {}
    rec = res["rec"]
    for g in (2, 16, 128, 384):
        ids = [i for i in res["keep"] if int(it["g"][i]) == g]
        n = len(ids)
        if not n:
            continue
        al = [i for i in ids if i in rec and rec[i]["alive"]]
        o = {"n": n, "acc": float(np.mean([res["correct"][i] for i in ids])), "n_alive": len(al),
             "p_gold_mean": float(np.mean([res["pgold"][i] for i in ids]))}
        ah_all = [res["attn_hit"][i] for i in ids if i in res["attn_hit"]]
        o["n_in_set_all"] = len(ah_all)
        o["attn_on_told_slot_when_in_set_all"] = float(np.mean(ah_all)) if ah_all else None
        an = [res["attn_null"][i] for i in ids if i in res["attn_null"]]
        o["attn_null_mean_all"] = float(np.mean(an)) if an else None
        if al:
            rk = np.array([rec[i]["rank"] for i in al]); rv = np.array([rec[i]["rank_ov"] for i in al])
            nv = np.array([rec[i]["n_vis"] for i in al])
            o.update({"ov_tell_query": float(np.mean([rec[i]["ov"] for i in al])),
                      "ov_chance": float(np.mean([rec[i]["ov_chance"] for i in al])),
                      "ov_p99_slots": float(np.mean([rec[i]["ov_p99"] for i in al])),
                      "ov_max_slots": float(np.mean([rec[i]["ov_max"] for i in al])),
                      "o_tell_query": float(np.mean([rec[i]["o"] for i in al])),
                      "o_chance": float(np.mean([rec[i]["o_chance"] for i in al])),
                      "o_max_slots": float(np.mean([rec[i]["o_max"] for i in al])),
                      "n_vis": float(nv.mean()),
                      "rank_median": float(np.median(rk)), "rank_p25": float(np.percentile(rk, 25)), "rank_p75": float(np.percentile(rk, 75)),
                      "rank_over_nvis_median": float(np.median(rk / nv)),
                      "rank_ov_median": float(np.median(rv)),
                      "hit_rank_le_8": float((rk <= 8).mean()), "hit_rank_le_1": float((rk <= 1).mean()),
                      "hit_rank_le_64": float((rk <= 64).mean()), "chance_rank_le_8": float(np.mean(8.0 / nv)),
                      "frac_ov_gt_chance_p99": float(np.mean([rec[i]["ov"] > rec[i]["ov_p99"] for i in al]))})
            ah = [res["attn_hit"][i] for i in al if i in res["attn_hit"]]
            o["attn_on_told_slot_when_in_set"] = float(np.mean(ah)) if ah else None
            o["n_in_set"] = len(ah)
            o["attn_null_mean"] = float(np.mean([res["attn_null"][i] for i in al if i in res["attn_null"]]))
            sub = [i for i in al if i in res["attn_hit"]]
            o["acc_when_in_set"] = float(np.mean([res["correct"][i] for i in sub])) if sub else None
            sub2 = [i for i in al if i not in res["attn_hit"]]
            o["acc_when_not_in_set"] = float(np.mean([res["correct"][i] for i in sub2])) if sub2 else None
        out["g%d" % g] = o
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required=True); ap.add_argument("--kind", choices=["A0", "A1"], required=True)
    ap.add_argument("--tag", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--rows", type=int, default=32); ap.add_argument("--device", default="cuda")
    ap.add_argument("--no-oracle", type=int, default=0)
    ap.add_argument("--data", default=os.path.join(ROOT, "_scratch_gy", "data.npz"))
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    import torch
    dev = torch.device(a.device)
    D, fx, meta = gy.load(argparse.Namespace(data=a.data, max_tokens=16_000_000))
    with np.load(a.data) as z:
        i2w = [str(w) for w in z["i2w"]]
    voc = ep.build_vocab(i2w)
    fill = bt.make_filler(D["heldout"], D["control"])
    life = bt.build_main_life(voc, fill, a.seed + 1000)
    lrn = make(a.kind, a.state, dev)
    out = {"tag": a.tag, "state": a.state, "kind": a.kind, "rows": a.rows, "steps": lrn.steps}
    if a.kind == "A1":
        out["beta"] = float(lrn.model.beta.detach()); out["onull"] = float(lrn.model.onull.detach())
    r1 = run(lrn, voc, life, False, a.rows, a.tag)
    out["normal"] = summarize(r1, life["items"], voc)
    out["normal_secs"] = r1["secs"]
    out["value_probe"] = probe(r1, voc)
    if not a.no_oracle and a.kind == "A1":
        r2 = run(lrn, voc, life, True, a.rows, a.tag)
        out["oracle"] = {k: {"acc": v["acc"], "p_gold_mean": v["p_gold_mean"], "n": v["n"],
                             "attn_on_told_slot_when_in_set": v.get("attn_on_told_slot_when_in_set_all"), "n_in_set": v.get("n_in_set_all"),
                             "attn_null_mean": v.get("attn_null_mean_all")} for k, v in summarize(r2, life["items"], voc).items()}
        # oracle pass skips the analysis hook; attn_* come from last_diag only
        out["oracle_secs"] = r2["secs"]
    json.dump(out, open(a.out, "w"), indent=1)
    print("DONE", a.out, round(r1["secs"]), "s", flush=True)


if __name__ == "__main__":
    main()
