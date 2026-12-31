#!/usr/bin/env python3
"""WN offline test (WN_DESIGN.md section 4): reactivation-gated recency (RGR) on the classify.py replay (--part llr) and
on the rbench dumps (--part rbench). CPU only, report only: no switch, no brain/ edit. Bars: wn_bars.py."""
import argparse, json, os, sys, time
import torch, torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); WT = os.path.dirname(HERE)
sys.path[:0] = [HERE, WT]
from brain import recall_choice as RC
from brain import assembly_tie as AT


def linked_winner(s, G, b, created, perm, tab, asm):
    """RGR on a FIRED choice: the newer trace takes the tie only when it is b's assembly partner. s / created / perm are
    indexed by episode; G = rule D's near set; b = the pooled argmax; tab, asm = assembly_tie.pair_table's.
    -> (winner, {partner, pair_z, in_G})."""
    p = next((i for k in asm if b in k for i in k if i != b), None)
    if p is None or perm[b] or perm[p]:
        return b, {"partner": None, "pair_z": None, "in_G": None}
    info = {"partner": p, "pair_z": float(tab[frozenset((b, p))]["z"]), "in_G": p in G}
    if p in G and (created[p], float(s[p])) > (created[b], float(s[b])):
        return p, info
    return b, info


def near_set(s):
    """(b, G, z) of a score vector, as recall_choice.rule_D / decide."""
    med = RC.qmedian(s); mad = RC.qmedian((s - med).abs())
    b = int(torch.argmax(s))
    z = (float(s[b]) - med) / (1.4826 * mad + 1e-6)
    return b, [k for k in range(len(s)) if float(s[k]) >= float(s[b]) - RC.KAP * mad], z


def table_stats(tab, asm, perm):
    n = sum(not x for x in perm)
    return {"episodes": len(perm), "lived": n, "pairs": len(tab), "assemblies": len(asm),
            "share_lived_in_assembly": round(2 * len(asm) / n, 4) if n else 0.0, "source": "lazy"}


def part_llr(out):
    import classify as C
    ref = {(r["run"], r["cp"], r["qid"], r["q"]): r for r in json.load(open(os.path.join(HERE, "rows.json")))
           if r["set"] == "primary"}
    runs = [x for x in C.RUNS if x[0] == "primary"]
    OUT, stores = [], []
    for c in C.replay(runs):
        name, day, S, texts, created, full, idx, eps = (c[k] for k in ("name", "day", "S", "texts", "created", "full", "idx", "eps"))
        if not c["items"]:
            continue
        t0 = time.time()
        perm = [bool(eps[i]["permanent"]) for i in idx]
        mu = S.mu(full[0].shape[1])
        tab, asm, _ = AT.pair_table(AT.trace_matrix(full, mu), perm, AT.Z0)
        stores.append({"run": name, "cp": day, **table_stats(tab, asm, perm), "build_s": round(time.time() - t0, 2)})
        for x in c["items"]:
            r, p, q, Xq, kinds, good = (x[k] for k in ("r", "p", "q", "Xq", "kinds", "good"))
            j, s, _, _ = C.decide_variant(S, full, created, Xq, q)
            jarg = C.decide_variant(S, full, created, Xq, q, argmax=True)[0]
            jk = C.decide_variant(S, full, created, Xq, q, kap=0.25)[0]
            b, G, z = near_set(s)
            link = {"partner": None, "pair_z": None, "in_G": None}
            w = None
            if j is not None:
                w, link = linked_winner(s, G, b, created, perm, tab, asm)
            kind = lambda i: "none" if i is None else kinds[i]                                  # noqa: E731
            txt = lambda i: None if i is None else texts[i]                                     # noqa: E731
            pv = tab.get(frozenset((b, j))) if j is not None and j != b else None
            order = torch.argsort(s, descending=True).tolist()
            br = max(good, key=lambda i: float(s[i])) if good else None
            m = ref.get((name, day, r["qid"], q))
            OUT.append({"run": name, "life": c["life"], "seed": c["seed"], "cp": day, "qid": r["qid"], "q": q,
                        "ptype": p["type"], "keys": x["keys"], "z": round(float(z), 4), "G": G, "b": b,
                        "partner": link["partner"], "pair_z": link["pair_z"], "partner_in_G": link["in_G"],
                        "pair_z_b_rule_d": None if pv is None else float(pv["z"]), "moved": w != j,
                        "j": {"prod": j, "rgr": w, "argmax": jarg, "kap0.25": jk},
                        "kind": {"prod": kind(j), "rgr": kind(w), "argmax": kind(jarg), "kap0.25": kind(jk)},
                        "text": {"prod": txt(j), "rgr": txt(w), "argmax": txt(jarg), "kap0.25": txt(jk), "b": texts[b]},
                        "permanent": {k: bool(v is not None and perm[v]) for k, v in (("prod", j), ("rgr", w), ("argmax", jarg))},
                        "best_right": None if br is None else {"text": texts[br], "rank": order.index(br) + 1,
                                                               "score": round(float(s[br]), 4)},
                        "score": {k: None if v is None else round(float(s[v]), 4) for k, v in (("prod", j), ("rgr", w))},
                        "ref": None if m is None else {"j": m["variants"]["prod"]["j"], "kind": m["variants"]["prod"]["kind"]}})
        json.dump({"rows": OUT, "stores": stores}, open(out, "w"))
        print(f"{name} cp{day}: rows {len(OUT)} assemblies {len(asm)} moved {sum(o['moved'] for o in OUT)} "
              f"new_tok {C.R.tok_new} t {time.time() - t0:.0f}s", flush=True)
    print("DONE", len(OUT), flush=True)


def part_rbench(out):
    from brain.experiments import rbench as B
    d = os.path.join(WT, "brain/experiments/results/rbench")
    saved = json.load(open(os.path.join(d, "rbench_score.json")))["judged"]["S1_HWQ"]
    res = {"saved_cell": saved["group"], "trunks": {}}
    ms = {k: [] for k in ("prod", "rgr", "argmax", "kap0.25")}
    for name in B.TRUNKS_DEFAULT:
        t0 = time.time()
        tb = B.TB(torch.load(os.path.join(d, f"{name}.pt"), map_location="cpu", weights_only=False, mmap=True))
        labels = json.load(open(os.path.join(d, f"{name}.labels.json")))["labels"]
        sp = B.S1Space(tb, "off", "res", RC.LAYER, "hf", "none")
        Eh = [sp.Ehat[i] for i in tb.cand]
        perm = [bool(e["permanent"]) for e in tb.eps]
        created = [e["created"] for e in tb.eps]
        tab, asm, _ = AT.pair_table(AT.trace_matrix([sp.raw[f"ep:{i}"] for i in range(tb.E)], sp.mu), perm, AT.Z0)
        ch = {k: [] for k in ms}
        rows = []
        for n, t in enumerate(tb.qtext):
            Qraw, Qhat = sp.cue_vec(tb.rows("off", "res", RC.LAYER, f"q:{n}"), t)
            s = RC.pool_scores(Qraw, Qhat, Eh, "sal")[0]
            pos = RC.rule_D(s, tb.created, RC.Z0, RC.KAP)
            pk = RC.rule_D(s, tb.created, RC.Z0, 0.25)
            bpos, Gpos, _ = near_set(s)
            j = None if pos is None else tb.cand[pos]
            b = tb.cand[bpos]
            w, link = None, {"partner": None, "pair_z": None, "in_G": None}
            if j is not None:
                s_ep = {tb.cand[k]: float(s[k]) for k in range(len(tb.cand))}
                w, link = linked_winner(s_ep, [tb.cand[k] for k in Gpos], b, created, perm, tab, asm)
            ch["prod"].append(j); ch["rgr"].append(w); ch["argmax"].append(None if j is None else b)
            ch["kap0.25"].append(None if pk is None else tb.cand[pk])
            if w != j:
                lab = labels[n]
                rows.append({"q": t, "kind": lab["kind"], "wall": lab["wall"], "src": lab["src"], "old": lab["old"],
                             "prod": tb.eps[j].get("text"), "rgr": tb.eps[w].get("text"), "prod_i": j, "rgr_i": w,
                             "pair_z": link["pair_z"]})
        m = {k: B.metrics(B.VR(v, True), labels) for k, v in ch.items()}
        for k in ms:
            ms[k].append(m[k])
        res["trunks"][name] = {"metrics": m, "moved": rows, "table": table_stats(tab, asm, perm),
                               "choices": ch, "prod_equals_saved": ch["prod"] == saved["choices"][name]}
        print(f"{name}: prod==saved {ch['prod'] == saved['choices'][name]} moved {len(rows)} "
              f"assemblies {len(asm)} t {time.time() - t0:.0f}s", flush=True)
        del tb, sp
        json.dump(res, open(out, "w"))
    res["pooled"] = {k: B.pooled(v) for k, v in ms.items()}
    res["judge_mean_TOP1"] = {k: sum(res["trunks"][t]["metrics"][k]["TOP1"] for t in B.JUDGE) / len(B.JUDGE) for k in ms}
    json.dump(res, open(out, "w"))
    print("DONE", json.dumps(res["pooled"]), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=("llr", "rbench"), required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    (part_llr if a.part == "llr" else part_rbench)(os.path.abspath(a.out))
