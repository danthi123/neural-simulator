"""Round-3 Step 0 (R3_DESIGN.md sections 2-3): addressing + reinstatement read-outs of code variants, NO training.

For a state (A0-8M retrofit start with the interface at its random init, or an A1 state) and a list of code variants,
on the main battery life (seed+1000) and the DEV life (seed+2000), it records at the QUERY read position of every told
item (recall g 2/16/128/384, twin, never):
  - rank / hit@1 / hit@8 of the told slot among all visible slots (soft overlap o, ties broken by recency as in the read),
  - set overlap vs chance, twin margin o(own told slot) - o(partner's told slot) at the twin query,
  - o_1 (best visible overlap) for told vs never items (familiarity), the mixture probe of the fixed reinstated content
    sum softmax(8 o_i) v_i over the top 8, and (with --census) the competitor census of the slots that outrank the told slot.
Event-table labels are used for scoring and the census only; nothing is fed to the model.

Usage: python r3_step0.py --state S --kind A0|A1 --tag T --variants prev,conj_l1_hab,... --out OUT.json [--census 1]
Variant names: prev | conj_l{0,1}_{hab,flat}[_homeo]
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
import addressing as AD                                        # noqa: E402
import battery as bt                                           # noqa: E402
import episodes as ep                                          # noqa: E402
import frames as FR                                            # noqa: E402
from brain.experiments import growth_yardstick as gy           # noqa: E402

T = ep.T
GAPS = (2, 16, 128, 384)


def variant_kw(name):
    if name == "prev":
        return {}
    p = name.split("_")
    assert p[0] == "conj", name
    return {"key": "conj", "l_i": int(p[1][1:]), "nu": p[2], "homeo": int("homeo" in p[3:])}


def make(kind, state, vkw, dev):
    import hctx
    import torch
    kw = {"hippo": "retrofit", "init": state, **vkw} if kind == "A0" else dict(vkw)
    lrn = hctx.HCtxLearner(gy.V, kw, 42, dev)
    if kind == "A1":
        sd = torch.load(state, map_location=dev, weights_only=False)
        miss = lrn.model.load_state_dict(sd["model"], strict=False)
        assert not miss.unexpected_keys and all(k in ("Ri", "Wi", "act", "cnt", "cn") for k in miss.missing_keys), miss
        lrn.steps = sd["steps"]
    return lrn


def warm(lrn, S, nwin):
    """learner statistics (token counts, unit rates) from the first `nwin` training windows, no weight update."""
    import torch
    if not lrn.model.conj:
        return
    S = torch.as_tensor(S[:, :nwin * T + 1], device=lrn.dev).long()
    lrn.new_life(S.shape[0])
    with torch.no_grad():
        for w in range(nwin):
            inp = S[:, w * T: w * T + T]
            ctx, npre = lrn._ctx(inp)
            lrn._fwd(ctx, npre, ctx.shape[1] - inp.shape[1], True, True)       # learn=True: statistics update, no optimiser
            lrn.prev = inp[:, -lrn.P:].clone()
            lrn.win += 1
    lrn.new_life(S.shape[0])


def span_labels(life, cap_pos):
    """per row, per stream position: id of the event (tell or query) the token belongs to, -1 outside (wiki)."""
    it = life["items"]
    B, ncols = life["S"].shape
    lab = np.full((B, ncols), -1, np.int64)
    names, kinds = [], []
    for t in life["tells"]:
        e = len(names); names.append(tuple(t["name"])); kinds.append("tell")
        lab[t["row"], t["c0"]: t["c0"] + len(t["toks"])] = e
    for i in range(len(it["row"])):
        e = len(names); names.append(tuple(it["name"][i])); kinds.append("query")
        c = int(it["w"][i]) * T + int(it["col"][i])
        lab[it["row"][i], max(0, c - 14): c + 1] = e
    return lab, names, kinds


def run(lrn, voc, life, rows_n, census):
    import torch
    dev = lrn.dev
    it = life["items"]
    S = torch.as_tensor(life["S"][:rows_n].astype(np.int64), device=dev)
    cells = ("recall", "twin", "never")
    keep = np.where(np.isin(it["cell"], cells) & (it["row"] < rows_n) & ((it["g"] >= 2) | (it["cell"] == "never")))[0]
    byw = {}
    for i in keep:
        byw.setdefault(int(it["w"][i]), []).append(int(i))
    partner = {}
    for i in np.where((it["cell"] == "twin") & (it["row"] < rows_n))[0]:
        partner.setdefault(int(it["pair"][i]), []).append(int(i))
    gold_idx = {}
    for i in keep:
        if it["cell"][i] != "never":
            gold_idx[int(i)] = int(np.where(voc.val[FR.RELS[it["rel"][i]]] == it["gold"][i])[0][0])
    model = lrn.model
    cap = lrn.store.cap
    lrn.new_life(rows_n)
    lab, names, kinds = span_labels(life, cap) if census else (None, None, None)
    rec, mix = {}, []
    cur = {"items": [], "slots": []}
    orig_read = model._read

    def slot_pos(s, count):                       # ring slot -> (window, col) of the value token it holds
        c = s + cap * ((count - 1 - s) // cap)
        if c < 63:
            return 0, c + 1
        return (c - 63) // 64 + 1, (c - 63) % 64

    def rd(x, z, npre, wnow, store, store_on, want_pos, tell_slot):
        if cur["items"] and store.count > 0:
            with torch.no_grad():
                for i, s in zip(cur["items"], cur["slots"]):
                    row, col = int(it["row"][i]), int(it["col"][i])
                    pos = npre + col - 1
                    ctil = model._ctil(z[row, pos].float())
                    qmask = ctil > 0
                    codes = store.codes[row].long()
                    sw = store.sw[row]
                    vis = (sw >= 0) & (sw < wnow)
                    o_all = ctil[codes].sum(-1)
                    ov_all = qmask[codes].sum(-1).float() / codes.shape[1]
                    r_ = o_all + (sw.float() / float(max(1, wnow + 1))) * 1e-6
                    r_ = torch.where(vis, r_, torch.full_like(r_, -1e9))
                    d = {"cell": str(it["cell"][i]), "g": int(it["g"][i]), "n_vis": int(vis.sum()),
                         "o1": float(o_all[vis].max()), "ov_chance": float(ov_all[vis].mean()), "o_chance": float(o_all[vis].mean())}
                    if s >= 0:
                        d["alive"] = bool(vis[s]) and int(sw[s]) == int(it["tell_win"][i])
                    else:
                        d["alive"] = False
                    if d["alive"]:
                        d["o"] = float(o_all[s]); d["ov"] = float(ov_all[s])
                        d["rank"] = int(1 + (r_ > r_[s]).sum())
                        if it["cell"][i] == "recall":
                            top = r_.topk(8)
                            w8 = torch.softmax(8.0 * o_all[top.indices], 0)
                            mixv = (w8[:, None] * store.vals[row, top.indices].float()).sum(0)
                            mix.append((i, mixv.cpu().numpy(), store.vals[row, s].float().cpu().numpy()))
                        if census and it["cell"][i] == "recall" and d["rank"] > 1:
                            out = (r_ > r_[s]).nonzero().squeeze(-1)[:200]
                            nm = tuple(it["name"][i]); cnt = {"other_entity": 0, "same_entity": 0, "wiki": 0}
                            for sl in out.tolist():
                                wi, co = slot_pos(sl, store.count)
                                e = lab[row, wi * T + co] if wi * T + co < lab.shape[1] else -1
                                if e < 0:
                                    cnt["wiki"] += 1
                                elif names[e] == nm:
                                    cnt["same_entity"] += 1
                                else:
                                    cnt["other_entity"] += 1
                            d["census"] = cnt; d["census_n"] = int(len(out))
                    if it["cell"][i] == "twin":
                        pj = [j for j in partner.get(int(it["pair"][i]), []) if j != i]
                        if pj and s >= 0:
                            j = pj[0]
                            sj = lrn.hit_slot(int(it["tell_win"][j]), int(it["tell_col"][j]))
                            if bool(vis[sj]) and int(sw[sj]) == int(it["tell_win"][j]):
                                d["o_partner"] = float(o_all[sj]); d["ov_partner"] = float(ov_all[sj])
                    rec[i] = d
        return orig_read(x, z, npre, wnow, store, store_on, want_pos, tell_slot)

    model._read = rd
    t0 = time.time()
    try:
        for w in range(life["W"]):
            idx = byw.get(w, [])
            x = S[:, w * T: w * T + T + 1]
            if not idx:
                lrn.observe(x, [])
                continue
            slots = [lrn.hit_slot(int(it["tell_win"][i]), int(it["tell_col"][i])) if it["cell"][i] != "never" else -1 for i in idx]
            cur["items"], cur["slots"] = idx, slots
            lrn.observe(x, [[int(it["row"][i]), int(it["col"][i])] for i in idx])
            cur["items"], cur["slots"] = [], []
    finally:
        model._read = orig_read
    return {"rec": rec, "mix": mix, "gold_idx": gold_idx, "it": it, "secs": time.time() - t0}


def mix_probe(res, voc, which, folds=5, lam=10.0):
    """ridge probe (5-fold CV, as addressing.probe) from the fixed mixture (which=1) or the told slot alone (which=2) to the told value."""
    it = res["it"]
    data = res["mix"]
    if len(data) < 50:
        return {"n": len(data)}
    ids = [d[0] for d in data]
    r = {"it": it, "vals": [(d[0], d[which]) for d in data], "gold_idx": res["gold_idx"]}
    return AD.probe(r, voc, lam=lam, folds=folds)


def auroc(pos, neg):
    return bt.auroc(pos, neg)


def summarize(res, voc):
    rec = res["rec"]
    out = {}
    for g in GAPS:
        ids = [i for i, d in rec.items() if d["cell"] == "recall" and d["g"] == g]
        al = [i for i in ids if rec[i]["alive"]]
        if not ids:
            continue
        o = {"n": len(ids), "n_alive": len(al)}
        if al:
            rk = np.array([rec[i]["rank"] for i in al]); nv = np.array([rec[i]["n_vis"] for i in al])
            o.update({"hit8": float((rk <= 8).mean()), "hit1": float((rk <= 1).mean()), "rank_median": float(np.median(rk)),
                      "chance_hit8": float(np.mean(8.0 / nv)), "ov_told": float(np.mean([rec[i]["ov"] for i in al])),
                      "ov_chance": float(np.mean([rec[i]["ov_chance"] for i in al])), "o_told": float(np.mean([rec[i]["o"] for i in al])),
                      "o_chance": float(np.mean([rec[i]["o_chance"] for i in al])),
                      "o1_told": float(np.median([rec[i]["o1"] for i in al]))})
        out["recall_g%d" % g] = o
    for g in (16, 128):
        tw = [rec[i] for i in rec if rec[i]["cell"] == "twin" and rec[i]["g"] == g and "o_partner" in rec[i] and rec[i]["alive"]]
        if tw:
            mg = np.array([d["o"] - d["o_partner"] for d in tw])
            out["twin_g%d" % g] = {"n": len(tw), "frac_margin_pos": float((mg > 0).mean()), "margin_mean": float(mg.mean()),
                                   "frac_tie": float((mg == 0).mean())}
    told = [rec[i]["o1"] for i in rec if rec[i]["cell"] == "recall" and rec[i]["g"] in (16, 128)]
    never = [rec[i]["o1"] for i in rec if rec[i]["cell"] == "never"]
    if told and never:
        out["familiarity"] = {"auroc_told_vs_never": float(auroc(told, never)), "o1_told_median": float(np.median(told)),
                              "o1_never_median": float(np.median(never)), "n_told": len(told), "n_never": len(never)}
    out["mixture_probe"] = mix_probe(res, voc, 1)
    out["told_slot_probe"] = mix_probe(res, voc, 2)
    cs = [(rec[i]["census"], rec[i]["census_n"]) for i in rec if "census" in rec[i]]
    if cs:
        tot = sum(n for _, n in cs)
        out["census"] = {"n_items": len(cs), "n_outranking_slots": tot,
                         **{k: float(sum(c[k] for c, _ in cs) / max(1, tot)) for k in ("other_entity", "same_entity", "wiki")}}
    return out


def set_theta(res_dev):
    f = res_dev.get("familiarity")
    return None if not f else 0.5 * (f["o1_told_median"] + f["o1_never_median"])


def s_split(res, theta, kappa=20.0):
    rec = res["rec"]
    sg = lambda o: 1.0 / (1.0 + np.exp(-kappa * (o - theta)))
    told = [sg(rec[i]["o1"]) for i in rec if rec[i]["cell"] == "recall" and rec[i]["g"] in (16, 128)]
    never = [sg(rec[i]["o1"]) for i in rec if rec[i]["cell"] == "never"]
    return {"theta": theta, "kappa": kappa, "s_told_median": float(np.median(told)), "s_never_median": float(np.median(never))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required=True); ap.add_argument("--kind", choices=["A0", "A1"], required=True)
    ap.add_argument("--tag", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--variants", default="prev,conj_l0_hab,conj_l1_hab,conj_l1_flat,conj_l1_hab_homeo,conj_l0_hab_homeo")
    ap.add_argument("--rows", type=int, default=32); ap.add_argument("--device", default="cuda")
    ap.add_argument("--census", type=int, default=0); ap.add_argument("--warm", type=int, default=250)
    ap.add_argument("--dev-life", type=int, default=1)
    ap.add_argument("--data", default=os.path.join(ROOT, "_scratch_gy", "data.npz")); ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    import torch
    import bh_run
    dev = torch.device(a.device)
    D, fx, meta = gy.load(argparse.Namespace(data=a.data, max_tokens=16_000_000))
    with np.load(a.data) as z:
        i2w = [str(w) for w in z["i2w"]]
    voc = ep.build_vocab(i2w)
    fill = bt.make_filler(D["heldout"], D["control"])
    S_ep, ev = bh_run.load_stream(D, i2w, a.seed, voc)
    lives = {"main": bt.build_main_life(voc, fill, a.seed + 1000)}
    if a.dev_life:
        lives["dev"] = bt.build_main_life(voc, fill, a.seed + 2000)
    out = {"tag": a.tag, "state": a.state, "kind": a.kind, "rows": a.rows, "warm_windows": a.warm, "variants": {}}
    for vn in a.variants.split(","):
        t0 = time.time()
        lrn = make(a.kind, a.state, variant_kw(vn), dev)
        warm(lrn, S_ep, a.warm)
        vo = {"kw": variant_kw(vn)}
        resd = {}
        if lrn.model.conj:
            cnt = lrn.model.cnt / lrn.model.cn.clamp(min=1e-6)
            names = torch.as_tensor(np.concatenate([voc.train_pieces, voc.held_pieces]), device=dev).long()
            fr = torch.as_tensor(np.concatenate([voc.val[r] for r in FR.RELS]), device=dev).long()
            vo["stats"] = {"cnt_per_4096_name_pieces_train_median": float(cnt[torch.as_tensor(voc.train_pieces, device=dev).long()].median()),
                           "cnt_value_tokens_median": float(cnt[fr].median()), "cnt_max": float(cnt.max()),
                           "act_max_ratio_ctx": float(lrn.model.act[0].max() / lrn.model.act[0].mean()),
                           "act_max_ratio_item": float(lrn.model.act[1].max() / lrn.model.act[1].mean())}
        for ln, life in lives.items():
            lrn.new_life(a.rows)
            res = run(lrn, voc, life, a.rows, bool(a.census) and ln == "main")
            vo[ln] = summarize(res, voc)
            vo[ln]["secs"] = res["secs"]
            resd[ln] = res
        if "dev" in vo:
            th = set_theta(vo["dev"])
            vo["theta_dev"] = th
            if th is not None:
                vo["main"]["s_split_theta_dev"] = s_split(resd["main"], th)
        out["variants"][vn] = vo
        print(vn, "main hit8/hit1 g16:", vo["main"].get("recall_g16", {}).get("hit8"), vo["main"].get("recall_g16", {}).get("hit1"),
              "g128:", vo["main"].get("recall_g128", {}).get("hit8"), "secs", round(time.time() - t0), flush=True)
        json.dump(out, open(a.out, "w"), indent=1)
        del lrn
        torch.cuda.empty_cache()
    print("DONE", a.out, flush=True)


if __name__ == "__main__":
    main()
