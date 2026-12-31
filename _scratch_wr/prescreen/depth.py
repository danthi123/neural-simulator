import json, collections as C
D = json.load(open("_scratch_wg/s0/dev.json")); st = {(s["run"], s["cp"]): s for s in D["stores"]}
G = ("R","T","V"); seen = {}
for r in D["rows"]: seen.setdefault((r["life"], r["cp"], r["qid"]), r)
cnt = C.Counter(); bylife = C.Counter()
for k, r in seen.items():
    react = st[(r["run"], r["cp"])]["react"]; j = r["j"]["prod"]; br = r["best_right"]["i"] if r["best_right"] else None
    g = r["kind"]["prod"] in G
    anc = []; cur = j
    while cur is not None and react[cur] is not None and len(anc) < 50:
        cur = react[cur]; anc.append(cur)
    for d in (1, 2, 3, 99):
        h = g or (br is not None and br in anc[:d]); cnt[d] += h
        if d == 1: bylife[r["life"]] += h - g
    cnt["anc_len_sum"] += len(anc); cnt["abstain"] += j is None
print(dict(cnt), dict(bylife))
B = json.load(open("_scratch_wg/s0/rbench.json")); c = C.Counter()
import os
for name, t in B["trunks"].items():
    L = json.load(open(f"brain/experiments/results/rbench/{name}.labels.json"))["labels"]; react = t["react"]
    for n, l in enumerate(L):
        j = t["choices"]["prod"][n]
        if j is None or l["src"] is None: continue
        p = react[j]
        c["fired_told"] += 1
        c["parent_is_sib"] += p is not None and p in (l.get("sibs") or [])
        c["parent_is_old"] += p is not None and p == l.get("old")
        c["has_parent"] += p is not None
        if l["wall"] == "update": c["upd_fired"] += 1; c["upd_win_new_parent_old"] += j == l["src"] and p == l["old"]
print(dict(c))
