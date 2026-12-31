import json, glob, collections as C
B = json.load(open("_scratch_wg/s0/rbench.json"))
cnt = C.Counter()
for name, t in B["trunks"].items():
    react = t["react"]
    L = json.load(open(f"brain/experiments/results/rbench/{name}.labels.json"))["labels"]
    seen = set()
    for l in L:
        if l["wall"] == "update" and l["old"] is not None:
            cnt["upd"] += 1; cnt["upd_reminds_old"] += react[l["src"]] == l["old"]
        if l.get("sibs") and l["src"] is not None:
            for s in l["sibs"]:
                if (l["src"], s) in seen: continue
                seen.add((l["src"], s)); cnt["sibpair"] += 1
                cnt["sib_linked"] += react[s] == l["src"] or react[l["src"]] == s
    cnt["eps"] += len(react); cnt["edges"] += sum(r is not None for r in react)
print(dict(cnt))
