import json
D = json.load(open("_scratch_wg/s0/dev.json")); st = {(s["run"], s["cp"]): s for s in D["stores"]}
G = ("R","T","V"); seen = {}
for r in D["rows"]: seen.setdefault((r["life"], r["cp"], r["qid"]), r)
res = set()
for k, r in seen.items():
    react = st[(r["run"], r["cp"])]["react"]; j = r["j"]["prod"]; br = r["best_right"]["i"] if r["best_right"] else None
    if j is not None and r["kind"]["prod"] not in G and br is not None and react[j] == br:
        res.add((r["life"], r["qid"], r["q"])); print(r["life"], r["cp"], r["q"])
print("unique probes", len(res))
