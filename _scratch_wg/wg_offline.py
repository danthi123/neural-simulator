#!/usr/bin/env python3
"""WG Stage 0 scorer (WG_DESIGN.md section 4.1): ERG = argmax plus an encoding-reactivation guard, on the classify.py
replay (--part dev) and the rbench dumps (--part rbench). CPU only, no switch, no brain/ edit. Bars: wg_bars.py.
WG_CACHE_ONLY=1 is required: any uncached text raises instead of loading a model."""
import argparse, json, os, sys, time
from types import SimpleNamespace
import torch, torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); WT = os.path.dirname(HERE); WN = os.path.join(WT, "_scratch_wn")
sys.path[:0] = [WN, WT]
from brain import recall_choice as RC
from wn_offline import near_set
import reader

if os.environ.get("WG_CACHE_ONLY") != "1":
    sys.exit("WG_CACHE_ONLY=1 required (no model load in this round)")


def _no_load(self):
    raise RuntimeError("WG_CACHE_ONLY: uncached text; VOID (no model load)")


reader.Read._load = _no_load


def erg_winner(objs, b, G):
    """Winner of a FIRED choice: recall_choice.chain_head from the argmax b over the encoding edges inside G."""
    return RC.chain_head(objs, b, G)


def nodes(created, react):
    return [SimpleNamespace(created=c, supersedes=[] if r is None else [{"idx": r}]) for c, r in zip(created, react)]


def react_edges(S, full, honly, texts, created, perm, heard):
    """react[n] = the production choice's argmax over the episodes stored before n, cue = n's heard part; None if the
    episode is permanent, rule D does not fire, or nothing was stored before."""
    out = []
    for n in range(len(texts)):
        r = None
        if not perm[n] and n:
            _, info = RC.decide(S, full[:n], created[:n], list(range(n)), honly[n], heard(texts[n]))
            if info["z"] is not None and info["z"] >= RC.Z0:
                r = info["argmax"]
        out.append(r)
    return out


def edge_stats(react, perm):
    lived = sum(not p for p in perm)
    n = sum(r is not None for r in react)
    return {"episodes": len(perm), "lived": lived, "with_edge": n, "share": round(n / lived, 4) if lived else 0.0}


def part_dev(out):
    import classify as C
    from classify_words import heard
    ref = {(r["run"], r["cp"], r["qid"], r["q"]): r for r in json.load(open(os.path.join(WN, "rows.json")))
           if r["set"] == "primary"}
    wn = {(r["run"], r["cp"], r["qid"], r["q"]): r for r in json.load(open(os.path.join(WN, "off/llr.json")))["rows"]}
    OUT, stores = [], []
    for c in C.replay([x for x in C.RUNS if x[0] == "primary"]):
        name, day, S, texts, created, full, honly, idx, eps = (
            c[k] for k in ("name", "day", "S", "texts", "created", "full", "honly", "idx", "eps"))
        if not c["items"]:
            continue
        t0 = time.time()
        perm = [bool(eps[i]["permanent"]) for i in idx]
        react = react_edges(S, full, honly, texts, created, perm, heard)
        objs = nodes(created, react)
        stores.append({"run": name, "cp": day, "created_sorted": created == sorted(created), **edge_stats(react, perm),
                       "react": react, "texts": texts})
        for x in c["items"]:
            r, p, q, Xq, kinds, good = (x[k] for k in ("r", "p", "q", "Xq", "kinds", "good"))
            j, info = RC.decide(S, full, created, list(range(len(texts))), Xq, q)
            jdv, s, _, _ = C.decide_variant(S, full, created, Xq, q)
            b, G, z = near_set(s)
            assert jdv == j and info["argmax"] == b and info["near_idx"] == G
            jk = C.decide_variant(S, full, created, Xq, q, kap=0.25)[0]
            w, path = (None, []) if j is None else erg_winner(objs, b, G)
            key = (name, day, r["qid"], q)
            m, o = ref.get(key), wn[key]
            kind = lambda i: "none" if i is None else kinds[i]                                  # noqa: E731
            txt = lambda i: None if i is None else texts[i]                                     # noqa: E731
            cols = {"prod": j, "erg": w, "argmax": None if j is None else b, "kap0.25": jk, "rgr": o["j"]["rgr"]}
            order = torch.argsort(s, descending=True).tolist()
            br = max(good, key=lambda i: float(s[i])) if good else None
            OUT.append({"run": name, "life": c["life"], "seed": c["seed"], "cp": day, "qid": r["qid"], "q": q,
                        "ptype": p["type"], "z": round(float(z), 4), "G": G, "b": b, "path": path, "moved": w != j,
                        "edges_into_G": [i for i in G if react[i] in G and react[i] is not None],
                        "edges_into_b": [i for i in G if react[i] == b],
                        "j": cols, "kind": {k: kind(v) for k, v in cols.items()},
                        "text": {k: txt(v) for k, v in cols.items()},
                        "best_right": None if br is None else {"i": br, "text": texts[br], "rank": order.index(br) + 1},
                        "ref": None if m is None else {"j": m["variants"]["prod"]["j"], "kind": m["variants"]["prod"]["kind"],
                                                       "winner_kind": m["winner_kind"], "best_right": m["best_right"],
                                                       "winner": m["winner"]}})
        print(f"{name} cp{day}: rows {len(OUT)} eps {len(texts)} edges {stores[-1]['with_edge']}/{stores[-1]['lived']} "
              f"moved {sum(o['moved'] for o in OUT)} new_tok {C.R.tok_new} t {time.time() - t0:.0f}s", flush=True)
    json.dump({"rows": OUT, "stores": stores, "uncached": C.R.n_new}, open(out, "w"))
    print("DONE", len(OUT), "uncached", C.R.n_new, flush=True)


def part_rbench(out):
    from brain.experiments import rbench as B
    from classify_words import heard
    d = os.path.join(WT, "brain/experiments/results/rbench")
    saved = json.load(open(os.path.join(d, "rbench_score.json")))["judged"]["S1_HWQ"]
    old = json.load(open(os.path.join(WN, "off/rbench.json")))["trunks"]
    KEYS = ("prod", "erg", "argmax", "kap0.25", "rgr")
    res = {"trunks": {}}
    ms = {k: [] for k in KEYS}
    for name in B.TRUNKS_DEFAULT:
        t0 = time.time()
        tb = B.TB(torch.load(os.path.join(d, f"{name}.pt"), map_location="cpu", weights_only=False, mmap=True))
        labels = json.load(open(os.path.join(d, f"{name}.labels.json")))["labels"]
        sp = B.S1Space(tb, "off", "res", RC.LAYER, "hf", "none")
        Eh = [sp.Ehat[i] for i in tb.cand]
        perm = [bool(e["permanent"]) for e in tb.eps]
        created = [e["created"] for e in tb.eps]
        react = []
        for n in range(tb.E):
            r = None
            cand = [i for i in tb.cand if i < n]
            if not perm[n] and cand:
                text = tb.eps[n].get("text")
                h = f"eph:{n}" if f"eph:{n}" in tb.d["offsets"] else f"ep:{n}"
                assert h.startswith("eph") or "\n\nAssistant: " not in text, (name, n)
                X = tb.rows("off", "res", RC.LAYER, h)
                Qraw, Qhat = sp.cue_vec(X, heard(text))
                mE = torch.cat(sp.PE[:n]).mean(0)
                s = RC.pool_scores(Qraw, Qhat, [F.normalize(sp.PE[i] - mE, dim=1) for i in cand], "sal")[0]
                if RC.rule_D(s, [created[i] for i in cand], RC.Z0, RC.KAP) is not None:
                    r = cand[int(torch.argmax(s))]
            react.append(r)
        objs = nodes(created, react)
        ch = {k: [] for k in ms}
        rows = []
        for n, t in enumerate(tb.qtext):
            Qraw, Qhat = sp.cue_vec(tb.rows("off", "res", RC.LAYER, f"q:{n}"), t)
            s = RC.pool_scores(Qraw, Qhat, Eh, "sal")[0]
            pos = RC.rule_D(s, tb.created, RC.Z0, RC.KAP)
            pk = RC.rule_D(s, tb.created, RC.Z0, 0.25)
            bpos, Gpos, _ = near_set(s)
            j = None if pos is None else tb.cand[pos]
            b = None if pos is None else tb.cand[bpos]
            w, path = (None, []) if j is None else erg_winner(objs, b, [tb.cand[k] for k in Gpos])
            ch["prod"].append(j); ch["erg"].append(w); ch["argmax"].append(b)
            ch["kap0.25"].append(None if pk is None else tb.cand[pk]); ch["rgr"].append(old[name]["choices"]["rgr"][n])
            if w != j:
                lab = labels[n]
                rows.append({"q": t, "wall": lab["wall"], "src": lab["src"], "old": lab["old"], "prod_i": j, "erg_i": w,
                             "prod": tb.eps[j].get("text"), "erg": tb.eps[w].get("text"), "path": path})
        m = {k: B.metrics(B.VR(v, True), labels) for k, v in ch.items()}
        for k in ms:
            ms[k].append(m[k])
        res["trunks"][name] = {"metrics": m, "moved": rows, "table": edge_stats(react, perm), "react": react,
                               "choices": ch, "created_sorted": created == sorted(created),
                               "prod_equals_saved": ch["prod"] == saved["choices"][name],
                               "texts": [e.get("text") for e in tb.eps]}
        print(f"{name}: prod==saved {ch['prod'] == saved['choices'][name]} edges {res['trunks'][name]['table']['with_edge']}/"
              f"{res['trunks'][name]['table']['lived']} moved {len(rows)} t {time.time() - t0:.0f}s", flush=True)
        del tb, sp
    res["pooled"] = {k: B.pooled(v) for k, v in ms.items()}
    json.dump(res, open(out, "w"))
    print("DONE", json.dumps(res["pooled"]), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=("dev", "rbench"), required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    (part_dev if a.part == "dev" else part_rbench)(os.path.abspath(a.out))
